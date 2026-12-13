"""GPU worker and CPU archive. Run in a private working directory."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

NAME = "EXP-15_ispass_preflight_4090_pps_fix_and_portable_bundle"
MAIN = ("qwen", "llama", "mistral", "qwen3")
M0 = "m0_alignment_compile_and_roofline"
B3 = "b3_rtx4090_21cells"
P0 = "p0_cloud_dryrun_qwen_4k_b32"
U, S, D = "Unconstrained", "Shared_PA", "BF16_Dense"


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def write(path, x):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, allow_nan=False, separators=(",", ":"))+"\n")
    tmp.replace(path)


def log(event, **kw):
    row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **kw)
    print(row, flush=True)
    with open("events", "a") as f:
        print(json.dumps(row), file=f)


class Monitor:
    def __init__(self, uuid, cap):
        self.sm, self.peak, self.procs = [], 0, []
        self.done, self.temp = False, 0
        for query in ("--query-compute-apps=pid", "--query-gpu=clocks.sm,memory.used,temperature.gpu"):
            proc = subprocess.Popen(["stdbuf", "-oL", "nvidia-smi", "-i", uuid, query,
                                     "--format=csv,noheader,nounits", "--loop-ms=100"],
                                    stdout=subprocess.PIPE, text=True)
            self.procs.append(proc)
            threading.Thread(target=self.poll, args=(proc, cap, query.endswith("pid")),
                             daemon=True).start()

    def poll(self, proc, cap, pids):
        try:
            for line in proc.stdout:
                if pids:
                    if line.strip() and int(line) != os.getpid():
                        raise RuntimeError("Other compute process, yielding GPU")
                else:
                    sm, mib, self.temp = map(int,line.split(","))
                    self.sm.append(sm)
                    self.peak = max(self.peak, mib*2**20)
                    if self.peak >= cap:
                        raise RuntimeError("Device memory limit")
        finally:
            if not self.done:
                log("GPU_end", device_peak_bytes=self.peak, reason=str(sys.exc_info()[1]))
                os._exit(73)

    def stop(self):
        self.done = True
        for p in self.procs:
            p.terminate()
            p.wait()

    def cool(self, threshold=78, target=73):
        start = time.monotonic()
        if self.temp>=threshold:
            while self.temp>target and time.monotonic()-start<18:
                time.sleep(0.1)
        return time.monotonic()-start


def gpu(args, bundle):
    import torch, triton, transformers
    import exp_15_m0
    cap = int(args.cap_gib*2**30)
    prop = torch.cuda.get_device_properties(0)
    uuid = "GPU-"+str(prop.uuid).removeprefix("GPU-")
    hw = read("hw.json", {})
    if (torch.cuda.device_count()!=1 or args.device not in prop.name or
            hw.get("uuid",uuid)!=uuid or cap>=prop.total_memory):
        raise RuntimeError("Wrong GPU allocation or cap")
    hist = hw.setdefault("sessions",[])
    hw.update(uuid=uuid, name=prop.name, memory_bytes=prop.total_memory, cap_bytes=cap,
              peak_GB_s=args.peak_gbs, python=sys.version.split()[0], torch=str(torch.__version__),
              triton=triton.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
              driver=subprocess.check_output(["nvidia-smi","-i",uuid,"--query-gpu=driver_version",
                                              "--format=csv,noheader"],text=True).strip())
    used = args.used_seconds if args.used_seconds is not None else sum(s["seconds"] for s in hist)
    remaining = int(args.limit-used-(time.monotonic()-args.start)-6)
    if remaining < 1:
        raise RuntimeError("GPU time exhausted")
    signal.alarm(remaining)
    session = dict(job=os.environ.get("SLURM_JOB_ID"), seconds=args.limit-used)
    hist.append(session)
    write("hw.json",hw)
    mon = Monitor(uuid,cap)
    log("GPU_start",uuid=uuid)
    try:
        random.seed(42)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
        torch.cuda.set_per_process_memory_fraction((cap-640*2**20)/prop.total_memory)
        m0 = read("m0.json",{})
        if "compile_profile" not in m0:
            log("M0_start")
            exp_15_m0.run(bundle,m0,lambda:write("m0.json",m0),args.peak_gbs)
            log("M0_end",device_peak_bytes=mon.peak)
        if not args.only_m0:
            decode(args,bundle,m0,mon,cap)
    except Exception as ex:
        session["error"] = str(ex)
        raise
    finally:
        mon.stop()
        session.update(seconds=time.monotonic()-args.start,device_peak_bytes=mon.peak,
                       allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                       reserved_peak_bytes=torch.cuda.max_memory_reserved())
        write("hw.json",hw)
        log("GPU_end",uuid=uuid,device_peak_bytes=mon.peak)


def clear():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def model_path(bundle, m, paths):
    if m in paths:
        return paths[m], None
    from huggingface_hub import snapshot_download
    spec = bundle["models"][m]
    cache = Path.cwd()/("worker-weights-"+m)
    path = snapshot_download(spec["repo_id"], revision=spec["revision"], cache_dir=str(cache),
                             allow_patterns=["*.safetensors","*.safetensors.index.json","config.json"])
    return path, cache


def cleanup(m, cache, enabled):
    target = Path.cwd()/("worker-weights-"+m)
    if target.resolve()!=target or (cache is not None and cache!=target):
        raise ValueError("Unexpected weight cache path")
    if enabled and cache:
        shutil.rmtree(cache)
    return dict(model=m, dry_run=not enabled, worker_cache=target.name,
                external_weights_protected=True, removed=bool(cache and enabled))


def sizes(m,n):
    if n==4096:
        return (1,4,16,32) if m=="qwen" else (1,4,16)
    return (1,4,16) if m=="qwen" else (1,4)


def decode(args,bundle,m0,mon,cap):
    import torch
    from transformers import AutoModelForCausalLM
    from exp_15_engine import Engine
    from exp_15_measure import setup, interleave, quality, recovery
    paths = read(args.model_paths) if args.model_paths else {}
    opts = (m0["dense_num_stages"],m0["dense_num_warps"])
    def warm_files():
        for m in args.models:
            if m in paths:
                for file in Path(paths[m]).glob("*.safetensors"):
                    with file.open("rb") as f:
                        while f.read(16*2**20):
                            pass
    threading.Thread(target=warm_files,daemon=True).start()
    for m in args.models:
        path = m+"-cells.json"
        rows = read(path,{})
        def save():
            write(path,rows)
        if args.retime and "cleanup" in rows:
            prior = rows[args.retime]
            rows[args.retime] = {k:prior[k] for k in ("tuning","book0","book0_passed") if k in prior}
            rows[args.retime]["pre_cooling_attempt"] = prior
            rows.pop("cleanup")
        if "cleanup" in rows:
            continue
        spec, books = bundle["models"][m],bundle["books"][m]
        refs = bundle["references"].get(m,{})
        weights,cache = model_path(bundle,m,paths)
        model = AutoModelForCausalLM.from_pretrained(weights,torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",local_files_only=True).eval().requires_grad_(False).cuda()
        engine = Engine(model,bundle["allocation"][m],opts,cap)
        if ([len(model.model.layers),2,engine.h]!=spec["shape"] or engine.g!=spec["GQA"]
                or any(x.dtype!=torch.bfloat16 for x in model.parameters())):
            raise ValueError("Incompatible weights")
        for n in (4096,16384):
            for b in sizes(m,n):
                label = f"{n}/{b}"
                row = rows.setdefault(label,{})
                if row.get("clocks_sm_mean_difference_pct",0)>2:
                    row = rows[label] = dict(clock_rejected_attempt=row)
                if "summary" in row:
                    continue
                p0 = b==32
                block = "P0" if p0 else "B3"
                def event(name,**kw):
                    log(name,model=m,cell=label,**kw)
                event(block+"_start")
                prompts = [books[i%16] for i in range(b)]
                if b>1:
                    small = engine.cell(n,1)
                    r = small.residency
                    dense = r["device_used_before_caches_bytes"]+b*sum(r["cache_bytes"].values())<cap
                    for method in ((U,S,D) if dense else (U,S)):
                        for book in books[:min(b,16)]:
                            if (method,book["id"]) not in engine.prefixes:
                                mon.cool(83,77)
                                small.prefill(method,[book])
                    del small
                    clear()
                while "summary" not in row:
                    cell = engine.cell(n,b)
                    row.update(ids=[x["id"] for x in prompts],residency=cell.residency)
                    if p0:
                        row["dense_shortfall_bytes"] = cell.residency["dense_shortfall_bytes"]
                        slots = cell.ids[False,1].cpu().tolist()
                        slots = [p for batch in slots for p in batch]+list(range((cell.ctrl+1)*b,(cell.ctrl+2)*b))
                        row["unique_physical_slots"] = len(set(slots))
                        row["independent_rows"] = len(set(slots))==len(slots) and row["ids"][:16]==row["ids"][16:]
                    default = 1 if n==4096 or b*engine.h<16 else 4
                    mon.cool()
                    for method in cell.methods:
                        setup(cell,method,prompts,row,default)
                    old = refs.get("hoisted_pps1_ms",{}).get(label)
                    if old and args.device=="RTX 4090":
                        row["hoisted_recovery"] = recovery(row["tuning"],old)
                        save()
                        if any(v["speedup"]<=1 for v in row["hoisted_recovery"].values()):
                            raise RuntimeError(f"KILL: {m} {label} HoistedLUT PPS=1 did not recover")
                    if n==16384 and b==1 and refs and not row.get("book0_passed"):
                        quality(cell,row,refs,save)
                    if p0 and row.get("rounds"):
                        row["resumed_after_round"] = len(row["rounds"])
                    interleave(cell,row,mon,event,save,args.peak_gbs,pause=p0)
                    if row.get("clocks_sm_mean_difference_pct",0)>2:
                        rejected = {k:row.pop(k) for k in ("rounds","summary","clocks_sm_mean_difference_pct")}
                        row.setdefault("clock_rejected_groups",[]).append(rejected)
                        interleave(cell,row,mon,event,save,args.peak_gbs)
                    del cell
                    clear()
                    if "summary" not in row:
                        rows = read(path)
                        row = rows[label]
                event(block+"_end",device_peak_bytes=mon.peak)
        del engine,model
        clear()
        rows["cleanup"] = cleanup(m,cache,args.clean_model_cache)
        save()


def archive(args,bundle):
    import yaml
    hw = read("hw.json")
    sessions = hw["sessions"]
    events = [dict(utc=bundle["prepare_"+k+"_utc"],event="prepare_"+k) for k in ("start","end")]
    events.extend(json.loads(s) for s in Path("events").read_text().splitlines())
    if sessions and all(x["job"] for x in sessions) and shutil.which("sacct"):
        raw = subprocess.check_output(["sacct","-XnP","-j",",".join(x["job"] for x in sessions),
                                       "-o","JobIDRaw,ElapsedRaw,State,Start,End"],text=True)
        jobs = {j:(int(s),state,start,end) for j,s,state,start,end in
                (r.split("|") for r in raw.splitlines())}
        for x in sessions:
            x["seconds"],x["state"],x["local_start"],x["local_end"] = jobs[x["job"]]
    m0 = read("m0.json",{})
    rows = {m:read(m+"-cells.json",{}) for m in args.models}
    hooks = {m:r.pop("cleanup",None) for m,r in rows.items()}
    residency = {m:{c:r["residency"] for c,r in cells.items()} for m,cells in rows.items()}
    allcells = [r for cells in rows.values() for r in cells.values()]
    p0 = rows.get("qwen",{}).pop("4096/32",{})
    if p0:
        p0["cache_cleanup"] = hooks["qwen"]
    if Path("qwen_initial.json").exists():
        m0["initial_compile_profile"] = read("m0_initial.json")["compile_profile"]
        rows["qwen"].setdefault("4096/1",{})["stopped_initial_attempt"] = read("qwen_initial.json")["4096/1"]
    quality = [v for r in allcells for v in r.get("book0",{}).values()]
    clocks = [r["clocks_sm_mean_difference_pct"] for r in allcells if "summary" in r]
    lut = bundle["slot_check"]
    checks = dict(
        alignment=m0.get("max_abs_err",1)<=5e-3,
        quality=len(quality)==8 and all(q["pack_max_abs_err"]==0 and q["seal_count"]==2
                                         and q["relative_diff_pct"]<=10
                                         and q.get("same_pps_control",q)["relative_diff_pct"]<=2
                                         for q in quality),
        inputs=len(lut)==5 and all(v["slot_diff"]==0 for c in lut.values() for v in c.values())
               and bundle["tokenizer_match"] and not bundle["test_split_touched"],
        clocks=len(clocks)==22 and max(clocks)<=2)
    recovery = [v for r in allcells for v in r.get("hoisted_recovery",{}).values()]
    profile = m0.get("compile_profile",{})
    spills = {m:[v[str(p)][0]["n_spills"] for p in (1,2,4,8)]
              for m,v in profile.items() if m.endswith("HoistedLUT")}
    gates = dict(recovery_comparisons=len(recovery),
                 speedup_ge_1p20_and_beats_best_fused=sum(x["speedup"]>=1.2 and x["beats_best_fused"]
                                                          for x in recovery),
                 lower_pps1_spills=bool(spills) and all(v[0]<min(v[1:]) for v in spills.values()),
                 dense_within_sdpa_limit=not m0.get("sdpa_pivot_required",True),
                 portable_p0=bool(p0.get("independent_rows") and p0.get("resumed_after_round")==1
                                  and p0.get("dense_shortfall_bytes",0)>0 and hooks.get("qwen")
                                  and hooks["qwen"]["dry_run"] and Path(args.bundle).stat().st_size<50_000_000))
    peaks = [e.get("device_peak_bytes",0) for e in events+sessions]
    cfg = dict(experiment=NAME,hardware=hw,gpu_seconds=sum(x["seconds"] for x in sessions),
        gpu_limit_s=args.limit,device_peak_bytes=max(peaks),device_limit_bytes=hw["cap_bytes"],
        seed=42,weights_frozen=True,dtype="torch.bfloat16",allow_bf16_reduced_precision_reduction=True,
        L_page=128,W=1,g=128,format="BF16_32b SoA",K="channel",V="token",enable_thinking=False,
        test_split_touched=bundle["test_split_touched"],split=bundle["split"],models=bundle["models"],
        executed_models=list(args.models),budget=bundle["budget"],lut_source=bundle["lut_source"],
        slot_check=lut,tokenizer_match=bundle["tokenizer_match"],bundle_bytes=Path(args.bundle).stat().st_size,
        dense_num_stages=m0.get("dense_num_stages"),dense_num_warps=m0.get("dense_num_warps"),
        residency=residency,cleanup=hooks,checks=checks,gates=gates,
        prior_gpu_uuid="GPU-ff863e95-211d-3e8b-e28a-d2a946656551",
        memory_peak_source="Maximum logged device use from 100 ms polling.",
        hoisted_pps1="One masked BF16 path. Full sealed pages dispatch once per K and V plane with aligned code loads and two ordered 64-token tiles.",
        alignment="FP64, unrounded. 31/32/33 pages, active 64/128, GQA 4/5.",
        roofline="Seed 42 synthetic BF16, full context. 15 rotating full-stack graph replays, 128 MiB L2 sweep. Common Dense stages minimize geometric latency ratio subject to SDPA gate.",
        prefill="Raw frozen token IDs. Physical weight permutations. Reuse per-book per-method B=1 prefill outside timing. Independent KV rows.",
        scan="Random(42), PPS 1/2/4/8, median of 5 first-step stack CUDA graph replays. Heuristic 1 if 4K or B*h<16, else 4.",
        e2e="2s warmup, 3 U/S/(Dense) rounds, 256 teacher-forced steps. Includes append and two real seals at 127/255. Excludes prefill and weight reorder.",
        attention="Separate 256-step read and merge replay with first-step Q, real KV and active lengths. Fraction estimates replay mean over uninstrumented E2E mean. Logical KV bytes include scale and min, exclude descriptors, queries and scratch.",
        kld="KL(dense || method), 256 live outputs, book 0, tuned winners. For >2% to 10% drift rerun affected winners with prior PPS including Dense. Control must be within 2%.",
        clocks="Unlocked. nvidia-smi every 100 ms. Pooled U/S difference relative to S. After thermal throttling, cool outside timing before hot rounds and warm up again. Rejected groups retained separately.",
        completed=len(clocks)==22 and len(quality)==8 and all(len(r['rounds'])==3 for r in allcells))
    cfg["go"] = (cfg["completed"] and all(checks.values()) and cfg["gpu_seconds"]<=args.limit
                 and cfg["device_peak_bytes"]<hw["cap_bytes"] and gates["portable_p0"]
                 and gates["speedup_ge_1p20_and_beats_best_fused"]==24
                 and gates["lower_pps1_spills"] and gates["dense_within_sdpa_limit"])
    if "initial_compile_profile" in m0:
        cfg["attempts"] = ("First attempt stopped after qwen 4K/1 round 1. The initial scan and profile "
                           "are excluded. Dense, SDPA and Uniform roofline data were unaffected and retained. "
                           "The next attempt was interrupted for thermal throttling. qwen 16K/4 was repeated "
                           "in full. All GPU job durations count toward the limit.")
        if "pre_cooling_attempt" in rows["qwen"].get("16384/1",{}):
            cfg["attempts"] += (" qwen 16K/1 had >2% differences in individual rounds. Its timing "
                                "was repeated after cooling with the original scan and quality retained.")
    events.sort(key=lambda x:x["utc"])
    events.append(dict(self_checks=checks))
    out = Path("out")
    out.mkdir(exist_ok=True)
    write(out/"metrics.json",{M0:m0,B3:rows,P0:p0})
    (out/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False,default_flow_style=None,width=110))
    (out/"diag.log").write_text("".join(json.dumps(e)+"\n" for e in events))
    print(cfg["completed"],cfg["go"],checks,gates,cfg["gpu_seconds"],cfg["device_peak_bytes"])


if __name__ == "__main__":
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("gpu","archive"))
    p.add_argument("--bundle",default="exp15_bundle.json")
    p.add_argument("--model-paths",help="Optional JSON mapping of model keys to local weights")
    p.add_argument("--clean-model-cache",action="store_true",help="Remove only worker-owned downloads")
    p.add_argument("--only-m0",action="store_true")
    p.add_argument("--retime",help="Repeat one completed cell's timing, keeping its scan and quality")
    p.add_argument("--device",choices=("RTX 4090","A800"),default="RTX 4090")
    p.add_argument("--models",nargs="+",default=MAIN,choices=(*MAIN,"qwen25_14b"))
    p.add_argument("--peak-gbs",type=float,default=1008)
    p.add_argument("--cap-gib",type=float,default=23.5)
    p.add_argument("--limit",type=int,default=2400)
    p.add_argument("--used-seconds",type=float)
    args = p.parse_args()
    args.start = start
    if args.retime and len(args.models)!=1:
        p.error("--retime requires a single --models key")
    if args.device=="RTX 4090" and (args.cap_gib>23.5 or args.limit>2400 or args.peak_gbs!=1008):
        p.error("EXP-15 requires <23.5 GiB, <=2400 s and 1008 GB/s")
    globals()[args.stage](args,read(args.bundle))
