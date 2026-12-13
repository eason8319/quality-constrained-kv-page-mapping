"""EXP-13 CLI. Run prepare, gpu, archive in the experiment's private workspace."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
from datetime import datetime, timezone

ROOT = Path.home()/"workspace"
NAME = "EXP-13_cal_closure_unified_nlgn_triton_write_and_pps_causality"
ORIGINAL = "cb129fa3-b9f9-f464-65ed-2a494f4e6d77"
DIRS = {n:next(ROOT.glob(f"EXP-{n}_*")) for n in (10,11,12)}
sys.path.extend(map(str,DIRS.values()))
from exp_13_inputs import inputs, load, ports, MAIN

SECTIONS = ("m1_unified_nlgn_triton","m2_pure_offline_reordering","m3_write_and_monolithic_e2e",
            "m4_matched_shape_pps_causality","m5_asymmetric_port_design_space")
NCU = ("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum","l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
       "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
       "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct","smsp__inst_executed.sum",
       "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")


def write(path, data):
    tmp = Path(str(path)+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    tmp.replace(path)


def log(event, **fields):
    row = dict(time_utc=datetime.now(timezone.utc).isoformat(),event=event,**fields)
    print(row,flush=True)
    with open("events","a") as f:
        print(json.dumps(row),file=f)


def prepare():
    log("M5_start")
    c,t,d,old = inputs(DIRS[11]/"out", DIRS[12]/"out")
    write("in.json",dict(specs=c["models"],tables=t,slot_check=d,protocol=c["Part_A"]["triton_protocol"]))
    write("old.json",old)
    write("m5.json",ports(c["models"],t))
    log("M5_end")


def hardware():
    import torch, triton, transformers
    p = torch.cuda.get_device_properties(0)
    uuid = str(p.uuid).removeprefix("GPU-")
    if torch.cuda.device_count()!=1 or "RTX 4090" not in p.name:
        raise RuntimeError("Expected one allocated RTX 4090")
    if Path("hw.json").exists() and uuid!=load("hw.json")["gpu_uuid"]:
        raise RuntimeError("Wrong UUID on resume")
    torch.cuda.set_per_process_memory_fraction(min((23*2**30)/p.total_memory,1))
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
    return dict(device=p.name,gpu_uuid=uuid,original_uuid=ORIGINAL,remeasure_endpoints=uuid!=ORIGINAL,
          total_device_bytes=p.total_memory,torch=torch.__version__,triton=triton.__version__,
          transformers=transformers.__version__,cuda=torch.version.cuda,python=sys.version.split()[0],
          driver=subprocess.check_output(["nvidia-smi","-i","GPU-"+uuid,"--query-gpu=driver_version",
                                          "--format=csv,noheader"],text=True).strip())


def profile(inp):
    hardware()
    from exp_13_speed import ncu
    result = {}
    ncu("llama",inp["specs"]["llama"],inp["tables"]["llama"],result,lambda:write("launch.json",result))


def counters():
    log("M4_ncu_start")
    args = ["ncu","--profile-from-start","off","--clock-control","none","--csv","--page","raw",
            "--metrics",",".join(NCU),sys.executable,__file__,"profile"]
    p = subprocess.run(args,capture_output=True,text=True)
    raw = p.stdout+"\n"+p.stderr
    Path("profile.csv").write_text(raw)
    notes = [s for s in raw.splitlines() if s.startswith("==") and "Profiling " not in s]
    if "ERR_NVGPUCTRPERM" in raw:
        result = dict(ncu_available=False,reason="ERR_NVGPUCTRPERM",scope="Static SASS and matched-shape timings only")
    else:
        if p.returncode:
            raise RuntimeError("ncu: "+raw[-1200:])
        result = load("launch.json")
        rows = list(csv.reader(s for s in raw.splitlines() if s.startswith('"')))
        hdr = rows[0]
        data = [dict(zip(hdr,r)) for r in rows[1:] if r and r[0].isdigit()]
        for launch,r in zip(result["launches"],data,strict=True):
            if launch["kernel"] not in r["Kernel Name"]:
                raise ValueError("NCU launch order")
            launch["metrics"] = {k:float(r[k].replace(",","")) for k in NCU}
            launch["global_load_sector_bytes"] = 32*launch["metrics"][NCU[-1]]
        result.update(ncu_available=True,clock_control="none",cache_control="all",
                      scope="Single-layer subkernel counters. Stall percentages per active warp, not additive across launches.")
    log("M4_ncu_end",output=notes,ncu_available=result["ncu_available"])
    write("counters.json",result)


def gpu(inp):
    if Path("kill.json").exists():
        raise RuntimeError(load("kill.json"))
    import torch
    import exp_13_speed as speed
    import exp_13_write as wr
    hw = hardware()
    write("hw.json",hw)
    log("GPU_start",gpu_uuid=hw["gpu_uuid"],job=os.getenv("SLURM_JOB_ID"))
    samples = open("device_mib","a")
    monitor = subprocess.Popen(["nvidia-smi","-i","GPU-"+hw["gpu_uuid"],"--query-gpu=memory.used",
                                "--format=csv,noheader,nounits","--loop-ms=200"],stdout=samples)
    for spec in inp["specs"].values():
        spec["remeasure_endpoints"] = hw["remeasure_endpoints"]
    def run(m,stage,section,fn,*args):
        path = Path(f"{section}-{m}.json")
        data = load(path) if path.exists() else {}
        if stage in data.get("done",[]):
            return None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        log(stage+"_start",model=m)
        try:
            ret = fn(m,inp["specs"][m],inp["tables"][m],data,lambda:write(path,data),*args)
            data.setdefault("done",[]).append(stage)
            write(path,data)
            return ret
        finally:
            log(stage+"_end",model=m,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())
    try:
        for m in MAIN:
            run(m,"M1_gate","m1",speed.gate)
        for m in MAIN:
            run(m,"M3a","m3",wr.m3a)
        def warm():
            for m in MAIN:
                for file in Path(inp["specs"][m]["path"]).glob("*.safetensors"):
                    with file.open("rb") as src:
                        while src.read(16*2**20):
                            pass
        threading.Thread(target=warm,daemon=True).start()
        for m in MAIN:
            run(m,"M1","m1",speed.m1)
        gc.collect()
        torch.cuda.empty_cache()
        if not Path("counters.json").exists():
            try:
                counters()
            except Exception as e:
                print("NCU pending repair",repr(e),flush=True)
        for m in MAIN[:2]:
            run(m,"M4","m4",speed.m4)
        from exp_13_quality import run as quality
        for m in MAIN:
            model = run(m,"M2","m2",quality)
            run(m,"M3b","m3",wr.m3b,load(f"m1-{m}.json"),model)
            del model
        if not Path("counters.json").exists():
            counters()
    except RuntimeError as e:
        if str(e).startswith("KILL:"):
            write("kill.json",str(e))
        raise
    finally:
        monitor.terminate()
        monitor.wait()
        samples.close()
        log("GPU_end",gpu_uuid=hw["gpu_uuid"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","gpu","profile","archive"])
    stage=parser.parse_args().stage
    if stage=="prepare":
        prepare()
    elif stage=="archive":
        from exp_13_archive import archive
        archive()
    else:
        globals()[stage](load("in.json"))
