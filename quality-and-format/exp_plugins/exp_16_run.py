"""EXP-16. Run A then B on one visible device; completed cells are checkpoints."""
import argparse
import ctypes as ct
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import threading
import time

import torch
import transformers
import triton
import yaml

import exp_16_m0 as m0
import exp_16_measure as meter
from exp_16_engine import Engine, QUANT, DENSE as D

U, S = QUANT
NAME = "EXP-16_fair_kernel_protocol_and_dispatch_ablation_4090"
GATES, DISPATCH, B3 = "stage_a_gates_and_m0", "stage_a_dispatch_ablation", "stage_b_b3_21cells"
MAIN = ("qwen3", "qwen", "llama", "mistral")
DENSE_OPTS = (2, 4)
OUT = Path("out")


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def event(name, **kw):
    line = json.dumps(dict(utc=utc(), event=name, **kw), separators=(",", ":"))
    print(line, flush=True)
    with (OUT/"diag.log").open("a") as f:
        print(line, file=f)


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def bandwidth():
    gpu = ct.CDLL("libcuda.so.1")
    vals = []
    for key in (36, 37):  # CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, GLOBAL_MEMORY_BUS_WIDTH
        v = ct.c_int()
        if gpu.cuDeviceGetAttribute(ct.byref(v), key, 0):
            raise RuntimeError("Cannot read device memory clock / bus width")
        vals.append(v.value)
    return dict(memory_clock_kHz=vals[0], memory_bus_bits=vals[1],
                peak_GB_s=vals[0]*vals[1]/4e6)


class Monitor:
    def __init__(self, uuid, cap):
        self.sm, self.temp, self.peak, self.cap = [], 0, 0, cap
        self.nv = ct.CDLL("libnvidia-ml.so.1")
        self.dev = ct.c_void_p()
        if self.nv.nvmlInit_v2() or self.nv.nvmlDeviceGetHandleByUUID(uuid.encode(), ct.byref(self.dev)):
            raise RuntimeError("NVML device initialization failed")
        self.done = threading.Event()
        self.sample()
        self.procs = subprocess.Popen(["stdbuf","-oL","nvidia-smi","-i",uuid,
            "--query-compute-apps=pid","--format=csv,noheader,nounits","--loop-ms=200"],
            stdout=subprocess.PIPE,text=True)
        threading.Thread(target=self.watch, daemon=True).start()
        threading.Thread(target=self.poll, daemon=True).start()

    def watch(self):
        # Only this job, including its ncu child worker, may compute on the card.
        try:
            for line in self.procs.stdout:
                if not line.strip():
                    continue
                pid = int(line)
                while pid != os.getpid():
                    if pid <= 1:
                        raise RuntimeError("GPU in use, yielding")
                    try:
                        pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[1])
                    except FileNotFoundError:
                        break
        finally:
            if not self.done.is_set():
                print("GPU process conflict or monitor stopped", flush=True)
                os._exit(73)

    def sample(self):
        sm, temp = ct.c_uint(), ct.c_uint()
        mem = (ct.c_ulonglong * 3)()  # total, free, used
        if (self.nv.nvmlDeviceGetClockInfo(self.dev,1,ct.byref(sm)) or
            self.nv.nvmlDeviceGetTemperature(self.dev,0,ct.byref(temp)) or
            self.nv.nvmlDeviceGetMemoryInfo(self.dev,ct.byref(mem))):
            raise RuntimeError("NVML sample failed")
        self.temp = temp.value
        self.peak = max(self.peak, mem[2])
        if self.peak >= self.cap:
            raise MemoryError("Device memory limit")
        return sm.value,temp.value

    def poll(self):
        try:
            while not self.done.wait(.01):
                self.sm.append(self.sample()[0])
        except Exception as exc:
            print(exc,flush=True)
            os._exit(74)

    def cool(self, threshold=78, target=73):
        start = time.monotonic()
        if self.temp >= threshold:
            while self.temp > target:
                time.sleep(.1)
        return time.monotonic()-start

    def stop(self):
        self.done.set()
        self.procs.terminate()
        self.procs.wait()


def plan(device):
    cells = {}
    for m in MAIN:
        cells[m] = {}
        for n,b in ((16384,1),(16384,4),(16384,16),(4096,1),(4096,4),(4096,16)):
            if (n,b)==(16384,16) and m!="qwen":
                continue
            dual = (n,b)==(16384,16) or (m!="qwen" and (n,b) in ((4096,16),(16384,4)))
            cells[m][f"{n}/{b}"] = "US" if dual and device=="RTX 4090" else "USD"
    return cells


def engine_for(m, paths, bundle, cap):
    model = transformers.AutoModelForCausalLM.from_pretrained(paths[m],torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",local_files_only=True).eval().requires_grad_(False).cuda()
    return Engine(model,bundle["allocation"][m],DENSE_OPTS,cap)


def build(engine, books, n, b, order, mon):
    if b > 1:
        small = engine.cell(n,1)
        for method in ((U,S,D) if order=="USD" else (U,S)):
            for book in books[:b]:
                if (method,book["id"]) not in engine.prefixes:
                    mon.cool(83,77)
                    small.prefill(method,[book])
        del small
        clear()
    cell = engine.cell(n,b)
    if len(cell.methods)!=len(order):
        raise MemoryError(f"Unexpected residency: {cell.residency}")
    return cell


def kl(dense,logits):
    vals = []
    for i in range(0,256,32):
        r = dense[i:i+32].float().log_softmax(-1)
        p = logits[i:i+32].float().log_softmax(-1)
        vals.append((r.exp()*(r-p)).sum(-1))
    return torch.cat(vals).mean().item()


@torch.inference_mode()
def book0(cell, row, refs, m, save):
    wins = cell.choices.copy()
    dt = wins[D][1]
    hd = refs["kld_pps"][D]
    # The historical Qwen3 comparison used quant=1 and Dense=8.
    dense = {}
    for p in sorted({4,dt,hd} | ({8} if m=="qwen3" else set())):
        cell.capture(D,D,p)
        dense[p] = cell.run(D,quality=True)[0]
    data = row["book0"] = dict(id=row["ids"][0],dense_fixed_PPS=4,dense_tuned_PPS=dt,
        KL_dense4_vs_dense_tuned=kl(dense[4],dense[dt]),
        dense_self_relative_pct=None,dense_self_relative_note="KL(Dense4 || Dense4) = 0",
        EXP14_PPS=refs["kld_pps"],methods={})
    for method in QUANT:
        ref = refs["kld"][method]
        hq = refs["kld_pps"][method]
        kernels = data["methods"][method] = {}
        scan = row["tuning"][method]["scan"]
        for mode in sorted(set(v["mode"] for v in scan)):
            tuned = min((v for v in scan if v["mode"]==mode),key=lambda v:v["median_ms"])["PPS"]
            legacy = m=="qwen3" and mode.endswith("Factored_Hoisted")
            out = kernels[mode] = dict(tuned_PPS=tuned,EXP14_KLD=ref,
                EXP14_quant_PPS=refs["kld_pps"][method],by_PPS={})
            for p in dict.fromkeys([hq,4,tuned]+([1] if legacy else [])):
                cell.capture(method,mode,p)
                logits,errors = cell.run(method,quality=True)
                values = {str(dp):kl(v,logits) for dp,v in dense.items()}
                del logits
                out["by_PPS"][str(p)] = dict(KL_by_dense_PPS=values,seal_count=len(errors),
                    signed_vs_EXP14_pct={dp:100*(v/ref-1) for dp,v in values.items()},
                    dense_tuned_vs_dense4_pct=100*(values[str(dt)]/values["4"]-1),
                    pack_max_abs_err=max(errors),pack_errors=errors)
                if p==4:
                    out["fixed_relative_diff_pct"] = 100*abs(values["4"]/ref-1)
                if p==hq:
                    drift = out["historical_relative_diff_pct"] = 100*abs(values[str(hd)]/ref-1)
                    if not drift<=2:
                        save()
                        raise RuntimeError(f"KILL book0 {m} {mode} drift {drift}%")
            def effects(q,d):
                def val(q,d):
                    return out["by_PPS"][str(q)]["KL_by_dense_PPS"][str(d)]
                base = val(4,4)
                return dict(quant_PPS=q,dense_PPS=d,fixed_baseline=base,
                    quant_only_delta=val(q,4)-base,dense_only_delta=val(4,d)-base,
                    quant_only_pct=100*(val(q,4)/base-1),dense_only_pct=100*(val(4,d)/base-1),
                    interaction_delta=val(q,d)-val(q,4)-val(4,d)+base,
                    joint_KLD=val(q,d),joint_vs_EXP14_pct=100*(val(q,d)/ref-1))
            out["tuned_effects"] = effects(tuned,dt)
            if legacy:
                out["EXP15_PPS_effects"] = effects(1,8)
                cell.capture(method,method+"_EXP15_PPS1",1)
                logits,errors = cell.run(method,quality=True)
                old4,old8 = kl(dense[4],logits),kl(dense[8],logits)
                del logits
                out["EXP15_fused_score_replay"] = dict(quant_PPS=1,KL_dense4=old4,KL_dense8=old8,
                    quant_path_delta=old4-out["EXP15_PPS_effects"]["fixed_baseline"],
                    dense_reference_delta=old8-old4,
                    fused_minus_rounded_at_1_8=old8-out["EXP15_PPS_effects"]["joint_KLD"],
                    joint_vs_EXP14_pct=100*(old8/ref-1),seal_count=len(errors),pack_max_abs_err=max(errors))
    for method in cell.methods:
        cell.capture(method,*wins[method])
    row["book0_passed"] = True
    save()


def representative(data, bundle, paths, mon, save):
    label = "llama/4096/4"
    scan = data[GATES]["roofline"][label]["scan"]
    rows = data[DISPATCH].setdefault("representative_e2e",{}).setdefault(label,{})
    engine = engine_for("llama",paths,bundle,mon.cap)
    books = bundle["books"]["llama"][:4]
    cell = build(engine,books,4096,4,"USD",mon)
    for method in QUANT:
        cell.prefill(method,books)
        cell.capture(method,method+"_Cartesian_Hoisted",4)
    variants = [("A_cartesian_factored",U,[(k,False) for k in meter.MODES[U][:2]])]
    for k in meter.MODES[S][:2]:
        variants.append(("B_"+k,S,[(k,False),(k,True)]))
    for name,method,cases in variants:
        for policy in ("fixed_4","tuned_clear_l2"):
            key = name+"/"+policy
            if key in rows:
                continue
            choices = {}
            for family,paired in cases:
                kernel = method+"_"+family
                subset = [v for v in scan if v["kernel"]==kernel and bool(v["paired"])==paired]
                p = 4 if policy=="fixed_4" else min(subset,key=lambda v:v["clear_l2"]["median_ms"])["pps"]
                mode = (S if paired else U)+"_"+family
                choices[family+f"/paired={paired}"] = (mode,p)
            print("E2E",key,choices,flush=True)
            rows[key] = meter.paired_e2e(cell,method,choices,mon)
            save()
    del cell,engine
    clear()


def decode(cfg,data,bundle,paths,mon,save):
    for m,cells in cfg["residency_plan"].items():
        results = data[B3].setdefault(m,{})
        if all("attention" in results.get(k,{}) for k in cells):
            continue
        engine = engine_for(m,paths,bundle,mon.cap)
        for label, order in cells.items():
            row = results.setdefault(label,{})
            if "attention" in row:
                continue
            print("B3",m,label,flush=True)
            n,b = map(int,label.split("/"))
            books = bundle["books"][m][:b]
            cell = build(engine,books,n,b,order,mon)
            row.update(ids=[x["id"] for x in books],residency=cell.residency)
            default = 1 if n==4096 or b*engine.h<16 else 4
            for method in cell.methods:
                mon.cool()
                meter.setup(cell,method,books,row,default,mon)
            if n==16384 and b==1 and not row.get("book0_passed"):
                book0(cell,row,bundle["references"][m],m,save)
            meter.interleave(cell,row,mon,lambda name,**kw:event(name,model=m,cell=label,**kw),
                             save,cfg["hardware"]["peak_GB_s"])
            del cell
            clear()
        del engine
        clear()


def checks(cfg,data):
    a = data[GATES]
    pairs = [(data[B3][m][k],cfg["protocol"]["triple" if kind=="USD" else "dual"])
             for m,plans in cfg["residency_plan"].items() for k,kind in plans.items()]
    def complete(row,orders):
        rounds = row["rounds"]
        return (bool(rounds) and [x["order"] for x in rounds]==orders*(len(rounds)//len(orders))
                and all(list(r["methods"])==[meter.NAMES[z] for z in r["order"]] for r in rounds))
    gaps = [row["clocks_sm_signed_difference_pct"] for row,_ in pairs]
    cfg["clock_sign_counts"] = dict(U_gt_S=sum(v>0 for v in gaps),U_eq_S=gaps.count(0),
        U_lt_S=sum(v<0 for v in gaps),mean_signed_pct=sum(gaps)/len(gaps),
        mean_abs_pct=sum(map(abs,gaps))/len(gaps),max_abs_pct=max(map(abs,gaps)))
    return dict(fp64=a["max_abs_err"]<=5e-3,
        pack_and_book0=(a["seal_count"]==2 and a["pack_max_abs_err"]==0 and
            all(data[B3][m]["16384/1"]["book0_passed"] for m in cfg["residency_plan"]) and
            all(v["seal_count"]==(0 if m==D else 2) for row,_ in pairs
                for r in row["rounds"] for m,v in r["methods"].items())),
        replay=(a["replay_max_abs_err"]==0 and all(row["attention"]["max_abs_err"]==0 for row,_ in pairs)),
        protocol_and_clocks=(a["protocol"]["passed"] and max(map(abs,gaps))<=2 and
            all(complete(row,order) and all(complete(row["attention"][pol],order)
                for pol in ("hot","clear_128MiB")) and
                all(len(v["scan"])==len(meter.PPS)*len(meter.MODES[m]) for m,v in row["tuning"].items())
                for row,order in pairs)))


def snapshot(bundle):
    paths = [*sorted(Path(__file__).parent.glob("exp_16_*.py")),bundle]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def run(args):
    signal.alarm(args.limit)
    bundle = json.loads(args.bundle.read_text())
    paths = json.loads(args.model_paths.read_text())
    if bundle["test_split_touched"] or not bundle["tokenizer_match"]:
        raise ValueError("Unexpected input bundle")
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    prop = torch.cuda.get_device_properties(0)
    uuid = "GPU-"+str(prop.uuid).removeprefix("GPU-")
    cap = int(args.cap_gib*2**30) if args.cap_gib else int(prop.total_memory-512*2**20)
    if torch.cuda.device_count()!=1 or args.device not in prop.name or uuid!=args.uuid or cap>=prop.total_memory:
        raise RuntimeError("Unexpected GPU or cap")
    hw = dict(uuid=uuid,name=prop.name,sm=prop.major*10+prop.minor,memory_bytes=prop.total_memory,
        cap_bytes=cap,torch=str(torch.__version__),triton=triton.__version__,
        transformers=transformers.__version__,cuda=torch.version.cuda,**bandwidth())
    torch.cuda.set_per_process_memory_fraction((cap-640*2**20)/prop.total_memory)
    OUT.mkdir(exist_ok=True)
    conf,met = OUT/"config.yaml",OUT/"metrics.json"
    cfg = yaml.safe_load(conf.read_text()) if conf.exists() else dict(
        experiment=NAME,hardware=hw,seed=42,weights_frozen=True,dtype="torch.bfloat16",
        allow_bf16_reduced_precision_reduction=True,L_page=128,W=1,g=128,format="BF16_32b SoA",
        K="channel",V="token",enable_thinking=False,test_split_touched=False,split=bundle["split"],
        budget=bundle["budget"],lut_source=bundle["lut_source"],models={m:bundle["models"][m] for m in MAIN},
        safety_limit_s=args.limit,stage_b_soft_target_s=3300,stages={},residency_plan=plan(args.device),
        protocol=meter.protocol_gate(),PPS=list(meter.PPS),kernels={k:list(v) for k,v in meter.MODES.items()},
        precompile=Path("compile.log").read_text().strip() if Path("compile.log").exists() else None,
        dense_num_stages=DENSE_OPTS[0],dense_num_warps=DENSE_OPTS[1],
        prefill="Frozen book suffix, B=1 per book and physical table, independent KV rows.",
        scan="Random(42) within method, first-step Q, median of five stack replays with merge.",
        e2e="256 teacher-forced steps with append and real quantized seals at 127 and 255. Prefill, weight reorder and warmup excluded.",
        clocks="Unlocked NVML, 10 ms poll and endpoints. Pooled gap relative to S. Cool at 78 to 73 C before warmup. Up to 3 whole groups on gap >2%, repeat cooling at 74 to 69 C.",
        intervals="Observed min/max paired round ratios within each complete group.",
        attention="Winning first-step Q, 256 active lengths, segment snapshots restored before replay. Mirrored read warmup. Hot and 128 MiB sweep before each timed stack, all cells. Clock window includes sweep.",
        scaled_scores="Explicit FP32 mul.rn before subtracting row max on sealed pages. Qwen3 book 0 separately replays EXP-15 fused score scaling at quant PPS=1.",
        kld="Mean KL(Dense || quant) of 256 book-0 live outputs. Fixed 4 and per-kernel tuned PPS crossed with fixed 4 and tuned Dense. Qwen3 includes historical 1/8.",
        book0_gate="User revision. At most 2% absolute relative drift at the historical EXP-14 quant and Dense PPS of each frozen table.",
        EXP14_PPS={m:bundle["references"][m]["kld_pps"] for m in MAIN},
        completed=False)
    if cfg["hardware"]!=hw or ("sha256" in cfg and cfg["sha256"]!=snapshot(args.bundle)):
        raise RuntimeError("Cannot resume changed hardware, code or inputs")
    data = json.loads(met.read_text()) if met.exists() else {GATES:{},DISPATCH:{},B3:{}}
    mon = Monitor(uuid,cap)
    try:
        for stage in ("A","B"):
            info = cfg["stages"].setdefault(stage,dict(seconds=0,device_peak_bytes=0,completed=False))
            if info["completed"]:
                continue
            start = time.monotonic()
            prior = info["seconds"]
            mon.peak = 0
            mon.sample()
            info.setdefault("start_utc",utc())
            info.setdefault("jobs",[]).append(os.environ.get("SLURM_JOB_ID"))
            event(stage+"_start",uuid=uuid)

            def save():
                dump(met,json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
                info["seconds"] = prior+time.monotonic()-start
                info["device_peak_bytes"] = max(info["device_peak_bytes"],mon.peak)
                dump(conf,yaml.safe_dump(cfg,sort_keys=False,default_flow_style=None,width=105))

            save()
            if stage=="A":
                a,ab = data[GATES],data[DISPATCH]
                m0.gates(a,save)
                a["replay_max_abs_err"] = meter.replay_gate(bundle)
                a["protocol"] = meter.protocol_gate()
                save()
                m0.run(bundle,a,ab,save,hw["peak_GB_s"],args.bundle,monitor=mon)
                clear()
                representative(data,bundle,paths,mon,save)
                cfg["sha256"] = snapshot(args.bundle)
            else:
                decode(cfg,data,bundle,paths,mon,save)
                cfg["checks"] = checks(cfg,data)
                cfg["completed"] = True
            info.update(end_utc=utc(),completed=True)
            save()
            event(stage+"_end",uuid=uuid,device_peak_bytes=info["device_peak_bytes"])
        event("self_checks",**cfg["checks"])
    finally:
        mon.stop()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,default=Path("exp15_bundle.json"))
    p.add_argument("--model-paths",type=Path,required=True)
    p.add_argument("--uuid",required=True)
    p.add_argument("--device",choices=("RTX 4090","A800"),default="RTX 4090")
    p.add_argument("--limit",type=int,default=5400)
    p.add_argument("--cap-gib",type=float)
    args = p.parse_args()
    if args.device=="RTX 4090":
        args.cap_gib = args.cap_gib or 23.5
        if args.cap_gib>23.5 or not 0<args.limit<=5400:
            p.error("EXP-16 device/time cap exceeded")
    run(args)
