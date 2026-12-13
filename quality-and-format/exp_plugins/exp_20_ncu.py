"""EXP-20 B3 standalone NCU application-replay driver and worker."""
import argparse
import csv
from pathlib import Path
import json
import math
import os
import re
import shutil
from statistics import fmean
import subprocess
import sys
import tempfile
import time

from exp_16_measure import S, U
from exp_20_micro import choices


METRICS = {
    "duration_ns": ("gpu__time_duration.sum",),
    "registers_per_thread": ("launch__registers_per_thread",),
    "achieved_occupancy_pct": ("sm__warps_active.avg.pct_of_peak_sustained_active",
                               "smsp__warps_active.avg.pct_of_peak_sustained_active"),
    "instructions": ("smsp__inst_executed.sum","sm__inst_executed.sum"),
    "L2_hit_pct": ("lts__t_sector_hit_rate.pct",),
    "L2_bytes": ("lts__t_bytes.sum","lts__t_sectors.sum"),
    "dram_read_bytes": ("dram__bytes_read.sum","dram__sectors_read.sum"),
    "dram_write_bytes": ("dram__bytes_write.sum","dram__sectors_write.sum"),
    "local_load_bytes": ("l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum","l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"),
    "local_store_bytes": ("l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum","l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"),
}
for stall in ("no_instruction","long_scoreboard","short_scoreboard","wait","barrier"):
    terms = (stall,"no_instructions") if stall=="no_instruction" else (stall,)
    METRICS["stall_"+stall+"_pct"]=tuple(f"smsp__warp_issue_stalled_{s}_per_warp_active.pct" for s in terms)


def _metrics(ncu):
    proc=subprocess.run([ncu,"--query-metrics","--query-metrics-mode","all","--devices","0"],
                        text=True,capture_output=True)
    known=set(re.findall(r"\b[a-z][a-z0-9]*__[a-zA-Z0-9_]+(?:\.[A-Za-z_0-9]+)*",proc.stdout))
    chosen={}
    for name, options in METRICS.items():
        found=next((s for s in options if s in known),None)
        if not found:
            # launch metrics come from the profiler, rather than the chip query.
            found=options[0] if name!="local_load_bytes" and name!="local_store_bytes" else options[1]
        chosen[name]=found
    for extra in ("launch__registers_per_thread_allocated","launch__occupancy_limit_registers",
                  "sm__warps_active.avg.per_cycle_active","smsp__warps_active.avg.per_cycle_active"):
        if extra in known:
            chosen[extra]=extra
    return chosen, dict(query_returncode=proc.returncode, enumerated_metric_count=len(known))


def _cases(model):
    for method in (S,U):
        for condition in ("clean","gemm"):
            for key,choice in choices(model,method).items():
                yield method,condition,key,choice


class _PrefillMonitor:
    def __init__(self, ram_bytes):
        self.ram_bytes=ram_bytes

    def cool(self, threshold, target):
        def temp():
            return int(subprocess.check_output(["nvidia-smi","-i",os.environ["CUDA_VISIBLE_DEVICES"],
                       "--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],text=True).strip())
        if temp()>=threshold:
            while temp()>target:
                time.sleep(.5)


def _worker(args):
    from functools import partial
    import torch
    import exp_16_run as base
    from exp_16_kernels import read
    from exp_18_factor import _interferer
    from exp_18_matrix import build
    from exp_18_run import hardware,resources
    from exp_17_measure import _warm_graph
    from exp_20_micro import capture,stack
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
    hw=hardware(True)
    assert hw["cap_bytes"]==args.cap
    bundle=json.loads(args.bundle.read_text())
    paths={m:v["path"] for m,v in json.loads(args.manifest.read_text()).items()}
    level=4096 if args.model=="llama" else 16384
    engine=base.engine_for(args.model,paths,bundle,args.cap)
    mon=_PrefillMonitor(resources()["ram_bytes"])
    metadata={}
    with torch.inference_mode():
        for method in (S,U):
            cell=build(engine,bundle["books"][args.model],level,4, "S" if method==S else "U",mon)
            cell.prepare_tune(method)
            for condition in ("clean","gemm"):
                after,_=_interferer(cell,condition)
                for key,(family,pps,paired) in choices(args.model,method).items():
                    info=[]
                    read(cell.queries[method][17],cell.layers[method][17],cell.ids[False,0],
                         cell.active_len,cell.ws,method+"_"+family,pps,*engine.options,
                         metadata=info,paired=paired)
                    metadata[f"{method}/{condition}/{key}"]=info
                    graph=capture(cell,partial(stack,cell,method,family,pps,paired,after))
                    _warm_graph(graph)
                    torch.cuda.profiler.start()
                    graph.replay()
                    torch.cuda.synchronize()
                    torch.cuda.profiler.stop()
                    del graph
                del after
            del cell
            base.clear()
    args.metadata.write_text(json.dumps(metadata))


def _csv(raw):
    records=list(csv.reader(s for s in raw.splitlines() if s.lstrip().startswith('"')))
    for i,h in enumerate(records):
        if "Kernel Name" in h and "gpu__time_duration.sum" in h:
            rows=[dict(zip(h,r)) for r in records[i+2:] if r and r[0].isdigit()]
            return rows,dict(zip(h,records[i+1]))
    raise ValueError("NCU raw hardware-counter table missing")


def _decode(model,records,units,mapping,metadata):
    layers=32 if model=="llama" else 28
    k=0
    cases={}
    for method,condition,key,choice in _cases(model):
        slug=f"{method}/{condition}/{key}"
        pair={}
        times={"stage1":[],"merge":[]}
        for i in range(layers):
            for j,part in enumerate(("stage1","merge")):
                r=records[k]
                kernel="_merge" if part=="merge" else ("_cartesian" if choice[0].startswith("Cart") else "_factored")
                if kernel not in r["Kernel Name"]:
                    raise ValueError(f"NCU launch sequence mismatch at {slug} layer {i}: {r['Kernel Name']}")
                times[part].append(float(r[mapping["duration_ns"]].replace(",","")))
                if i==17:
                    vals={}
                    for alias,metric in mapping.items():
                        raw=r.get(metric,"").replace(",","").strip()
                        try:
                            v=float(raw)
                        except ValueError:
                            v=None
                        if v is not None and not math.isfinite(v):
                            v=None
                        if v is not None and alias.endswith("_bytes") and "__" in metric and "sectors" in metric:
                            v*=32
                        vals[alias]=v
                    pair[part]=dict(id=r.get("ID"),kernel=r["Kernel Name"],metrics=vals,
                                    triton_static=metadata[slug][j])
                k+=1
        for part,ts in times.items():
            pair[part]["duration_across_layers_ns"]=ts
            pair[part]["layer17_over_mean_duration"]=ts[17]/fmean(ts)
        cases[slug]=pair
    if k!=len(records):
        raise ValueError(f"Expected {k} stage/merge graph nodes, received {len(records)}")
    return cases


def profile(model,bundle_path,manifest_path,cap_bytes,row,log,save):
    tool=shutil.which("ncu")
    if not tool:
        row.update(passed=False,reason="ncu executable unavailable")
        save()
        return
    mapping,query=_metrics(tool)
    row.update(metric_names=mapping,query=query, model=model, layer_index=17, passed=False,
               replay_mode="application", cache_control="none",clock_control="none",graph_profiling="node",
               static_registers="Triton compiled n_regs", launch_registers="NCU registers per thread",
               occupancy="measured active warps averaged over active cycles")
    with tempfile.TemporaryDirectory(prefix="exp20-ncu-") as work:
        meta=Path(work)/"metadata.json"
        cmd=[tool,"--clock-control","none","--cache-control","none","--replay-mode","application",
             "--profile-from-start","off","--graph-profiling","node","--kernel-name-base","function",
             "--kernel-name","regex:_(cartesian|factored|merge)",
             "--csv","--page","raw","--print-units","base","--metrics",",".join(dict.fromkeys(mapping.values())),
             sys.executable,"-B",__file__,"--model",model,"--bundle",str(Path(bundle_path).resolve()),
             "--manifest",str(Path(manifest_path).resolve()),"--cap",str(cap_bytes),"--metadata",str(meta)]
        row["version"]=subprocess.check_output([tool,"--version"],text=True).strip()
        log("B3_start",model_name=model,metrics=mapping)
        proc=subprocess.run(cmd,text=True,capture_output=True)
        raw=proc.stdout+"\n"+proc.stderr
        # Keep the unabridged profiler capture on the server for checking exact counter
        # units, application-replay pairing and driver-specific metric availability.
        raw_path=Path(f"B3_{model}_ncu.csv")
        raw_path.write_text(raw)
        row["server_raw_capture"]=str(raw_path)
        if proc.returncode or "ERR_NVGPUCTRPERM" in raw:
            row.update(reason=raw[-3000:],returncode=proc.returncode)
        else:
            try:
                records,units=_csv(raw)
                row["native_units"]={k:units.get(k) for k in mapping.values()}
                cases=_decode(model,records,units,mapping,json.loads(meta.read_text()))
                row["cases"]=cases
                row["unavailable"]={c:{part:[m for m in METRICS if v["metrics"][m] is None]
                                        for part,v in pair.items()} for c,pair in cases.items()}
                row["passed"]=all(not missing for ps in row["unavailable"].values() for missing in ps.values())
            except (KeyError,IndexError,ValueError,OSError) as exc:
                row["reason"]=str(exc)
                row["raw_tail"]=raw[-2200:]
    log("B3_done",model_name=model,passed=row["passed"],reason=row.get("reason"))
    save()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model",choices=("llama","qwen"),required=True)
    cli.add_argument("--cap",type=int,required=True)
    for flag in ("bundle","manifest","metadata"):
        cli.add_argument("--"+flag,type=Path,required=True)
    _worker(cli.parse_args())
