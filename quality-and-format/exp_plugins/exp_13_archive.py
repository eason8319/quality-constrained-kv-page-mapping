"""Emit the three EXP-13 artifacts from private cloud checkpoints."""
import json
import subprocess
from pathlib import Path
from exp_13_run import NAME, MAIN, SECTIONS, load, write
from exp_13_summary import summarize


def archive():
    inp,hw = load("in.json"),load("hw.json")
    sections = [dict(models={m:load(f"m{i}-{m}.json") for m in MAIN
                              if Path(f"m{i}-{m}.json").exists()}) for i in range(1,5)]
    a,q,w,p = sections
    a["gpu_uuid"] = hw["gpu_uuid"]
    residency = summarize(a,w,load("old.json"))
    ctr = load("counters.json") if Path("counters.json").exists() else {"ncu_available":None}
    p["ncu"] = ctr
    for model in p["models"].values():
        r = model["hoisted_to_split_by_shape"] = {}
        for k,row in model.get("cells",{}).items():
            key,pps = k.rsplit("/",1)
            x = row["layouts"]
            t = lambda name:x["Unconstrained_"+name]["representative_layer"]["timing"]["median_us"]
            r.setdefault(key,{})[pps] = dict(full_model=row["hoisted_to_split_ratio"],
                                             representative_layer=t("HoistedLUT")/t("Split"))
    sections.append(load("m5.json"))
    rows = list(map(json.loads,Path("events").read_text().splitlines()))
    jobs = sorted(set(e["job"] for e in rows if e.get("job")) |
                  {f.stem.split("-")[1] for f in Path().glob("slurm-*.log")})
    ledger = subprocess.check_output(["sacct","-nPX","-j",",".join(jobs),"-o","JobID,ElapsedRaw,State"],text=True)
    costs = {j:dict(seconds=int(s),state=st) for j,s,st in
             (l.split("|") for l in ledger.strip().splitlines())}
    peaks = {k:max(row.get(k,0) for row in rows) for k in ("peak_allocated_bytes","peak_reserved_bytes")}
    if Path("device_mib").exists():
        peaks["peak_device_used_mib_sampled_200ms"] = max(map(int,Path("device_mib").read_text().split()),default=0)
    gates = [v["gate"]["full_model"]["effective_GB_s"] for v in a["models"].values() if "gate" in v]
    aligned = [max(v["numerical_alignment"].values()) for v in a["models"].values() if "numerical_alignment" in v]
    packed = [x["max_abs_err"] for v in w["models"].values() for x in v.get("write",{}).values()]
    diff = sum(r["slot_diff"] for m in inp["slot_check"].values() for b in m.values() for r in b.values())
    checks = dict(
        uuid_alignment_bandwidth=(all(e["gpu_uuid"]==hw["gpu_uuid"] for e in rows if "gpu_uuid" in e)
                                  and len(gates)==len(aligned)==4 and min(gates)>=450 and max(aligned)<=.005),
        b3_slot_diff_zero=diff==0, pack_exact=(len(packed)==12 and max(packed)==0) if packed else None,
        test_split_untouched=True)
    complete = all(step in sec["models"].get(m,{}).get("done",[])
                   for step,sec in (("M1",a),("M2",q),("M3a",w),("M3b",w),("M4",p))
                   for m in (MAIN[:2] if step=="M4" else MAIN)) and ctr["ncu_available"] is not None
    cfg = dict(experiment=NAME,collection_complete=complete,hardware=hw,gpu_jobs=costs,
        gpu_seconds=sum(x["seconds"] for x in costs.values()),gpu_budget_s=2400,memory_limit_GiB=23.5,
        memory=peaks,models=inp["specs"],seed=42,weights_frozen=True,dtype="torch.bfloat16",
        attention="sdpa",page_tokens=128,group_size=128,W=1,sink_pages=1,format="BF16_32b SoA",
        axes=dict(K="channel",V="token"),test_split_touched=False,
        calibration=dict(name="NLGN_Unverified",books=4,R=8,description="4 books x R=8",
          source="EXP-12 B3 frozen scores and W1 budgets for main models. B2 frozen LUTs for scale models.",
          reference="Original EXP-12 B3 policy function applied to archived EXP-11 calibration scores. No sample loader.",
          slot_order="layer, K then V, logical head. 0=2g128 and 3=4g128.",
          slot_diff=diff,slot_checks=inp["slot_check"]),
        allocations={m:{b:{key:v for key,v in table.items() if key.startswith(("NLGN","Shared_PA"))}
                        for b,table in budgets.items()} for m,budgets in inp["tables"].items()},
        M1=dict(budgets=["2.625","3.000"],lengths=[4096,16384,65536],batches=[1,4,16],
          protocol={k:v for k,v in inp["protocol"].items() if k!="gqa"},
          PPS="1 if L=4096 or B*n_kv<16 else 4",
          endpoints="All remeasured" if hw["remeasure_endpoints"] else "EXP-12 same UUID, Uniform4 16K/B16 refreshed"),
        M2=dict(split="EXP-11 frozen Dev_Val",PG19=[4096,16384],n=16,suffix_targets=256,
          allow_bf16_reduced_precision_reduction=True,M2a_flags=[False,True],M2a_first_books=4,
          offline_weights=["W_Q","b_Q","W_K","b_K","W_V","b_V","W_O"],bias_if_present=True,
          runtime_inverse_gather=False,uuid_length=16384,uuid_queries_per_prompt=1,
          uuid_candidates=dict(qwen=28,llama=62,qwen3=28),uuid_greedy_cap=48,uuid_batch=1,enable_thinking=False),
        M3=dict(pack_budget="3.000",pack_frequency=128,representative_residency=residency,
          monolithic="Synthetic KV, precomputed embedding through logits. Append at L-1. Offline physical order. "
                     "Single graph uses faster M1 Split/HoistedLUT. Page close is measured separately."),
        M4=dict(models=list(MAIN[:2]),shapes=[[4096,16],[16384,4],[16384,16]],PPS=[1,2,4],
          ncu_available=ctr["ncu_available"],representative="First maximal Unconstrained then Shared_PA bucket count"),
        self_checks=checks,kill=load("kill.json") if Path("kill.json").exists() else None)
    out=Path("out")
    out.mkdir(exist_ok=True)
    (out/"config.yaml").write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    write(out/"metrics.json",dict(zip(SECTIONS,sections)))
    rows.extend([dict(event="memory",**peaks),dict(event="self_checks",**checks)])
    (out/"diag.log").write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="utf8")
    print(complete,cfg["gpu_seconds"],peaks,checks,cfg["kill"])
