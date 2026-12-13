"""EXP-14 CLI in its private cloud directory: prepare, gpu, archive."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

NAME = "EXP-14_cal_final_head_shuffle_and_live_continuous_decode"
ORIGINAL = "cb129fa3-b9f9-f464-65ed-2a494f4e6d77"
ROOT = Path.home()/"workspace"
DIRS = {n:next(ROOT.glob(f"EXP-{n}_*")) for n in (10,11,12,13)}
sys.path.extend(map(str,DIRS.values()))
MAIN = ("qwen","llama","mistral","qwen3")
SECTIONS = ("module_a_within_layer_shuffle", "module_b1_b2_live_quality",
            "module_b3_interleaved_decode_latency")
CAP = int(23.5*2**30)


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def write(path, x):
    tmp = Path(str(path)+".tmp")
    tmp.write_text(json.dumps(x,allow_nan=False,separators=(",",":"))+"\n")
    tmp.replace(path)


def log(event, **fields):
    row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **fields)
    print(row, flush=True)
    with open("events","a") as f:
        print(json.dumps(row),file=f)


def prepare():
    from exp_11_quality import physical_maps
    prior = read(DIRS[13]/"in.json")
    scores = read(DIRS[12]/"out/config.yaml")["B3"]["NLGN_Unverified_scores"]
    cfg = dict(experiment=NAME, seed=42, dtype="torch.bfloat16", weights_frozen=True,
               test_split_touched=False, split="EXP-11 Dev_Val PG-19", models={}, ids={},
               frozen="EXP-13 NLGN_Unverified (4 books x R=8) and Shared_PA, EXP-12 B3 slot_diff=0",
               allocation={}, page=128, W=1, g=128, format="BF16_32b SoA", K="channel", V="token",
               allow_bf16_reduced_precision_reduction=True, enable_thinking=False,
               gpu_limit_s=5400, device_limit_bytes=CAP,
               module_a=dict(lengths=[4096,16384],budgets=["2.625","3.000"],n=16,seeds=list(range(101,106)),
                 shuffle="Python Random(seed) reset per model/budget, paired permutation per layer. Sample SD.",
                 score="255 tail predictions plus identical final prefix prediction, denominator 256. Arithmetic book means.",
                 controls="All three controls remeasured on the same logical prefix. Layer_b rounds up to whole layer-axis groups."),
               module_b=dict(prefill=[3840,16128],steps=256,budget="3.000",B1_n=16,B2_n=2,
                 prompts="First B frozen books for B3, first two for B2. Raw token IDs, no chat template.",
                 cache="Sink, recent and active BF16 slots plus (prefill_pages-2)+2 packed pages. Append, attend, then pack old recent at steps 127 and 255. Dense boundaries have no packing.",
                 weights="In-place physical Q/K/V and O reorder outside prefill/decode timing. No inverse gather.",
                 prefill_reuse="Batch rows restore the same method's real B=1 prefill by book ID.",
                 KLD="KL(dense||method), 256 live decode outputs. M2b_positions sums decode 0..254 / 256 (M2b prefix term zero). Prefill KL reported separately.",
                 PPL="exp(mean NLL) on the 256 frozen suffix targets, predicted by prefix and decode 0..254. Arithmetic book means.",
                 greedy="256 autoregressive tokens, first from prefill, zero-based divergence. Record exact final-128 periods up to 32.",
                 tune="Median of five full attention-stack CUDA Graph replays at first real step. Compare best kernel at old PPS. B1/B2 use B3 winners.",
                 timing="2s warmup, U/S/dense order, teacher forcing. CUDA event intervals include append, model and seal. Exclude prefill, restore and weight selection. B2 includes argmax and logit copy.",
                 clocks="nvidia-smi clocks.sm and memory.used every 100 ms. Unlocked.",
                 alignment="Seed 42, 31/32/33 pages, final 64/128 tokens, all paths and PPS, FP64 torch reference rounded to BF16.",
                 pack_validation="Both real seals, all layers and heads on frozen book index 15, each compressed method, model and length. Count seals on every run."))
    for m in MAIN:
        spec = cfg["models"][m] = prior["specs"][m]
        l,_,h = spec["shape"]
        old = read(DIRS[13]/f"m2-{m}.json")["m2b"]["pg19"]
        # EXP-11 do_prepare writes exactly val and cal. Only val.dense is used.
        val = read(DIRS[11]/"private"/f"data-{m}.json")["val"]
        books = [dict(id=x["id"],ids=x["ids"][-16384:]) for x in val["dense"]]
        split = val["split"]
        ids = cfg["ids"][m] = [b["id"] for b in books]
        if (split["test_split_touched"] or ids!=split["pg19_frozen_ids"] or len(ids)!=16
            or any(len(x["ids"])!=16384 for x in books)
            or any(ids!=[x["id"] for x in r["per_book"]] for r in old.values())):
            raise ValueError("Frozen Dev_Val cohort mismatch")
        tables = cfg["allocation"][m] = {}
        for budget in ("2.625","3.000"):
            tab = tables[budget] = {k:v for k,v in prior["tables"][m][budget].items()
                                       if not k.startswith("Budget_Verify")}
            k = round((float(budget)-2.25)*l*h)
            ref = physical_maps(scores[m],l,h,k)
            for a,b in (("Unconstrained","NLGN_Unverified"),("Shared_PA","Shared_PA")):
                if list(ref[a]) != tab[b] or prior["slot_check"][m][budget][a]["slot_diff"]:
                    raise ValueError("EXP-12/13 allocation mismatch")
            groups = sorted(range(0,2*l*h,h),key=lambda i:(-sum(scores[m][i:i+h]),i))
            selected = set(groups[:math.ceil(k/h)])
            tab["Layer_b"] = [3 if i-i%h in selected else 0 for i in range(2*l*h)]
            tab["Layer_b_actual_bpe"] = 2.25+len(selected)/l
        write(m+"-val.json",dict(books=books,old=old))
    write("cfg.json",cfg)


class Monitor:
    def __init__(self, uuid):
        self.sm, self.peak = [], 0
        self.proc = subprocess.Popen(["stdbuf","-oL","nvidia-smi","-i","GPU-"+uuid,
             "--query-gpu=clocks.sm,memory.used","--format=csv,noheader,nounits","--loop-ms=100"],
             stdout=subprocess.PIPE,text=True)
        threading.Thread(target=self.poll,daemon=True).start()
        if os.getenv("EXP14_SHARED"):
            threading.Thread(target=self.shared,args=(uuid,),daemon=True).start()

    def shared(self, uuid):
        while self.proc.poll() is None:
            cmd = ["nvidia-smi","-i","GPU-"+uuid,"--query-compute-apps=pid","--format=csv,noheader"]
            p = subprocess.run(cmd,capture_output=True,text=True)
            if p.returncode or set(p.stdout.split())-{str(os.getpid())}:
                print("Yielding shared device",flush=True)
                os._exit(73)
            time.sleep(2)

    def poll(self):
        for line in self.proc.stdout:
            mhz,mib = map(int,line.split(","))
            self.sm.append(mhz)
            self.peak = max(self.peak,mib*2**20)
            if self.peak >= CAP:
                print("Device memory cap reached",flush=True)
                os._exit(71)


def gpu():
    start = time.monotonic()
    job = os.environ["SLURM_JOB_ID"]
    prev = [p.stem.split("-")[1] for p in Path().glob("slurm-*.log") if p.stem!="slurm-"+job]
    used = int(os.getenv("EXP14_USED_SECONDS","0"))
    if prev and not used:
        used = sum(map(int,subprocess.check_output(
            ["sacct","-XnP","-j",",".join(prev),"-o","ElapsedRaw"],text=True).split()))
    signal.alarm(max(1,5390-used-int(time.monotonic()-start)))
    import torch, triton, transformers
    from exp_12_part_a import _load_model
    from exp_14_kernels import alignment
    from exp_14_engine import Engine
    from exp_14_measure import quality, interleave, setup, U,S,D
    from exp_14_shuffle import run as shuffle
    cfg = read("cfg.json")
    p = torch.cuda.get_device_properties(0)
    uuid = str(p.uuid).removeprefix("GPU-")
    hw = read("hw.json",{})
    if torch.cuda.device_count()!=1 or "RTX 4090" not in p.name or hw.get("gpu_uuid",uuid)!=uuid:
        raise RuntimeError("Wrong GPU allocation")
    hw.update(gpu_uuid=uuid, original_uuid=ORIGINAL, replacement=uuid!=ORIGINAL, device=p.name,
              shared_idle_device=bool(os.getenv("EXP14_SHARED")),
              total_bytes=p.total_memory, python=sys.version.split()[0],torch=torch.__version__,
              transformers=transformers.__version__,triton=triton.__version__,cuda=torch.version.cuda,
              driver=subprocess.check_output(["nvidia-smi","-i","GPU-"+uuid,"--query-gpu=driver_version",
                                            "--format=csv,noheader"],text=True).strip())
    write("hw.json",hw)
    log("GPU_start",gpu_uuid=uuid,job=job)
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
    torch.cuda.set_per_process_memory_fraction(22.8*2**30/p.total_memory)
    mon = Monitor(uuid)
    def peak():
        return dict(device_peak_bytes=mon.peak, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
    def clear():
        gc.collect()
        torch.cuda.empty_cache()
    def warm():
        for m in MAIN:
            for file in Path(cfg["models"][m]["path"]).glob("*.safetensors"):
                with file.open("rb") as f:
                    while f.read(16*2**20):
                        pass
    threading.Thread(target=warm,daemon=True).start()
    try:
        if not Path("alignment.json").exists():
            log("alignment_start")
            write("alignment.json",alignment())
            log("alignment_end",**peak())
        for m in MAIN:
            path = m+"-res.json"
            res = read(path,dict(a={},q={},t={}))
            if "hist" in res:
                continue
            def save():
                write(path,res)
            data = read(m+"-val.json")
            books = data["books"]
            clear()
            model = _load_model(cfg["models"][m])
            engine = Engine(model,cfg["allocation"][m])
            for n in (4096,16384):
                sizes = (1,4,16) if n==4096 or m=="qwen" else (1,4)
                q = res["q"].setdefault(str(n),{})
                if all("summary" in res["t"].get(f"{n}/{b}",{}) for b in sizes):
                    continue
                keep = {U:max(sizes),S:max(sizes),D:16 if m=="qwen" and n==4096 else 4}
                for b in sizes:
                    label = f"{n}/{b}"
                    t = res["t"].setdefault(label,{})
                    if b>1 and "summary" in t:
                        continue
                    def event(e,**kw):
                        log(e,model=m,cell=label,**kw)
                    cell = engine.cell(n,b)
                    t.update(residency=cell.residency,ids=cfg["ids"][m][:b])
                    if b==1:
                        if "B1_mean" not in q:
                            event("B1_B2_start")
                            quality(cell,books,data["old"][str(n)],t,q,keep,save)
                            event("B1_B2_end",**peak())
                            bad = sum(v["B1_mean"]["Unconstrained_drift_vs_M2b_pct"]>15
                                      for a in MAIN for v in read(a+"-res.json",{}).get("q",{}).values()
                                      if "B1_mean" in v)
                            if bad >= 4:
                                raise RuntimeError("KILL: KLD drift above 15% in >=4/8 cells")
                        else:
                            for method in cell.methods:
                                for book in books[:keep[method]]:
                                    cell.prefill(method,[book])
                                setup(cell,method,books[:1],t,1)
                    if "summary" not in t:
                        event("B3_start")
                        if b>1:
                            default = 1 if n==4096 or b*engine.h<16 else 4
                            for method in cell.methods:
                                setup(cell,method,books[:b],t,default)
                        rounds = 2 if Path("two_rounds").exists() else 3
                        interleave(cell,t,rounds,mon,event,save)
                        event("B3_end",**peak())
                    del cell
                    clear()
            engine.select(D)
            del engine
            clear()
            log("A_start",model=m)
            res["hist"] = shuffle(model,books,cfg["allocation"][m],res["a"],save)
            save()
            log("A_end",model=m,**peak())
            del model
            print("elapsed:",time.monotonic()-start,flush=True)
    finally:
        mon.proc.terminate()
        mon.proc.wait()
        log("GPU_end",gpu_uuid=uuid,**peak())


def archive():
    from tokenizers import Tokenizer
    cfg = read("cfg.json")
    events = [json.loads(line) for line in Path("events").read_text().splitlines()]
    jobs = sorted(p.stem.split("-")[1] for p in Path().glob("slurm-*.log"))
    raw = subprocess.check_output(["sacct","-XnP","-j",",".join(jobs),"-o","JobIDRaw,ElapsedRaw,State"],text=True)
    jobs = [dict(job=j,seconds=int(t),state=s) for j,t,s in (l.split("|") for l in raw.splitlines())]
    cfg.update(hardware=read("hw.json"),jobs=jobs,gpu_seconds=sum(j["seconds"] for j in jobs),
               **{k:max(r.get(k,0) for r in events) for k in
                  ("device_peak_bytes","peak_allocated_bytes","peak_reserved_bytes")})
    res = {m:read(m+"-res.json",dict(a={},q={},t={})) for m in MAIN}
    for m,part in res.items():
        if not part["q"]:
            continue
        tokenizer = Tokenizer.from_file(str(Path(cfg["models"][m]["path"])/"tokenizer.json"))
        for cell in part["q"].values():
            for row in cell.get("B2_per_book",[]):
                ref = row.get("BF16_Dense",{}).get("tokens")
                for method in ("BF16_Dense","Shared_PA","Unconstrained"):
                    if method not in row:
                        continue
                    v = row[method]
                    tokens = v.pop("tokens")
                    v.update(match_by_step=[int(t==r) for t,r in zip(tokens,ref,strict=True)],
                             unique_tokens=len(set(tokens)),
                             replacement_characters=tokenizer.decode(tokens,skip_special_tokens=False).count("\ufffd"))
    cfg["module_b"]["greedy"] += " Save match bits, distinct-token and replacement-character counts. Token sequences stay on the server."
    cfg["module_b"]["dense_num_stages"] = 1
    cfg["module_b"]["widespread_drift_guard"] = ">=4 of 8 cells over +15% KLD relative to M2b"
    metrics = {name:{m:v[key] for m,v in res.items()} for name,key in zip(SECTIONS,"aqt")}
    cfg["residency"] = {m:{c:r["residency"] for c,r in v["t"].items()} for m,v in res.items()}
    cfg["rounds"] = {m:{c:len(r.get("rounds",[])) for c,r in v["t"].items()} for m,v in res.items()}
    a = read("alignment.json")
    complete = all(v.get("hist")==0 and len(v["t"])==(6 if m=="qwen" else 5)
                   and all("summary" in t and len(t["rounds"])>=2 for t in v["t"].values())
                   for m,v in res.items())
    pack = [err for v in res.values() for r in v["q"].values() for err in r.get("pack_max_abs_err",{}).values()]
    checks = dict(attention_checkpoint_max_abs_err=a, histogram_diff=0 if complete else None,
                  pack=dict(max_abs_err=max(pack,default=None),verified_method_cells=len(pack),seals_per_compressed_run=2),
                  split=dict(dev_val_ids_match=True,test_split_touched=False))
    cfg["completed"] = bool(complete and a and max(a.values())<=0.005 and len(pack)==16 and max(pack)==0
                            and cfg["gpu_seconds"]<=5400 and cfg["device_peak_bytes"]<CAP)
    out = Path("out")
    out.mkdir(exist_ok=True)
    write(out/"metrics.json",metrics)
    import yaml
    (out/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True,
                                                  default_flow_style=None,width=120))
    (out/"diag.log").write_text(Path("events").read_text()+json.dumps(dict(self_checks=checks))+"\n")
    print(cfg["completed"],cfg["gpu_seconds"],cfg["device_peak_bytes"],checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","gpu","archive"))
    globals()[p.parse_args().stage]()
