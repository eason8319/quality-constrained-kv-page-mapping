"""EXP-20 D. Read archived summaries on CPU and write one digest."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import yaml


FROZEN = {"exp_16_kernels.py":"275149c5d0d59c98dcbd9258845ccedd0b69d54e812d2a9e78485a7d6ef5bb00",
          "exp15_bundle.json":"99ec015cd1e76ed40fedeb0856fadf430811340290b62502f27f6e3f04785d53",
          "exp_18_factor.py":"c1376a2ef11fb5a9f96c5aceca886132f038acd0ea8b0debb222ff0b79b1400b",
          "exp_19_measure.py":"19a6e86b029a9c3c4d0333fcf871776ad3e45dedf6ed93a240c297f8f3abbb20"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen():
    root=Path(__file__).resolve().parent
    return {n:digest(Path(n) if n.endswith(".json") else root/n) for n in FROZEN}


def ranks(xs):
    return [1+sum(y<x for y in xs)+(xs.count(x)-1)/2 for x in xs]


def rho(a,b):
    a,b=ranks(a),ranks(b)
    ma,mb=statistics.mean(a),statistics.mean(b)
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(
        sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))


def run(args):
    start=time.monotonic()
    assert frozen()==FROZEN
    sources={}
    def read(folder,name="metrics.json"):
        p=folder/name
        sources[str(p)]=digest(p)
        return (yaml.safe_load if name.endswith("yaml") else json.loads)(p.read_text(encoding="utf8"))
    exp19=read(args.exp19)["cells"]
    cfg19=read(args.exp19,"config.yaml")
    step=read(args.exp18b)["step0"]
    cfg18=read(args.exp18b,"config.yaml")
    a18=read(args.exp18a)["factorial"]
    design={f'{m}/{v["context"]}/{v["batch"]}' for m,v in a18.items() if "interference" in v}
    ncu=read(args.exp16)["stage_a_dispatch_ablation"]["ncu"]
    exp12=read(args.exp12)
    tables={}
    by_cell={}
    pooled={k:[] for k in ("probe","isolated","screen")}
    rules=[]
    for key in cfg19["cell_order"]:
        r=exp19[key]
        union=r["union"]
        vals={m:[r[m]["ms_per_step"][c] for c in union] for m in pooled}
        for m in pooled:
            pooled[m].extend(ranks(vals[m]))
        by_cell[key]=dict(union=union,k=len(union),ms_per_step=vals,
                          **{f"{m}_rho":rho(vals[m],vals["screen"]) for m in ("probe","isolated")})
        rules.append(dict(cell=key,group="correction" if r["length"]==4096 else "negative_control",
                          method=r["residency"]["resident"],PPS=cfg19["PPS"],families=cfg19["families"],
                          exp18_probe_design_overlap=key in design,
                          union_rule_matches=set(union)==({f"Cartesian_Hoisted/{p}" for p in cfg19["PPS"]}|
                                                        set(r["Iso_Top2"])|set(r["Probe_Top2"]))))
    count=sum(r["k"] for r in by_cell.values())
    tables["exp19_union_spearman"]=dict(cells=by_cell,total_candidates=count,
        mean_cell_rho={m:statistics.mean(r[m+"_rho"] for r in by_cell.values()) for m in ("probe","isolated")},
        pooled_within_cell_rank_spearman={m:rho(pooled[m],pooled["screen"]) for m in ("probe","isolated")})
    rows=[]
    for v in ncu["launches"]:
        cols=dict(dram_read_bytes=v["metrics"]["dram__bytes_read.sum"],
                  dram_write_bytes=v["metrics"]["dram__bytes_write.sum"],
                  local_load_bytes=v["local_load_bytes"],local_store_bytes=v["local_store_bytes"])
        rows.append({**{k:v[k] for k in ("mode","paired","pps","kernel")},**cols})
    tables["exp16_stage_a_ncu"]=dict(launches=rows,
        by_configuration=[dict(mode=m,paired=pair,pps=p,**{
            c:sum(r[c] for r in rows if (r["mode"],r["paired"],r["pps"])==(m,pair,p)) for c in cols})
            for m,pair,p in dict.fromkeys((r["mode"],r["paired"],r["pps"]) for r in rows)],
        cache_control=ncu["cache_control"],evict_before_read_bytes=ncu["evict_before_read_bytes"])
    profile=[]
    for method,p in (("Unconstrained_Cartesian_Hoisted",1),("Shared_PA_Cartesian_Hoisted",8),
                     ("Unconstrained_Cartesian_Hoisted",8),("Unconstrained_Factored_Hoisted",8)):
        for k in step["compile_profile"][method][str(p)]:
            profile.append(dict(mode=method,pps=p,**k,**step["sass"][k["sass_key"]]))
    tables["sm80_spills"]=dict(scope=step["profile_layer"], observation="static SASS loop-local loads and stores",
                               kernels=profile)
    curves=[]
    for source,key in (("partB_64k_iso_byte","pg19_nested"),("partB_scale_and_gqa","pg19")):
        for model,block in exp12[source].items():
            for n,vals in block.get(key,{}).items():
                for name,row in vals.items():
                    if not name.startswith("iso/") or not name.endswith("/W1"):
                        continue
                    budget=name.split("/")[1]
                    oracle=block.get("oracle",{}).get(budget,{}).get("by_length",{}).get(n,{})
                    curves.append(dict(model=model,length=int(n),budget=budget,W=1,n=row["n"],mean_KLD=row["mean"],
                                       source=source,**oracle))
    tables["w1_stack_and_selection"]=dict(W1=curves,hardware_and_software={
        "EXP19_4090":cfg19["hardware"],"EXP18B_A800":cfg18["hardware"]},heldout_rules=rules,
        frozen_probe_design_cells=sorted(design),selection_source="EXP-19 cell_order and recorded blind top-two union")
    assert count==26 and len(rules)==6 and ncu["available"] and frozen()==FROZEN
    out=dict(frozen_hashes=FROZEN,test_split_touched=False,book0_rerun=False,source_sha256=sources,tables=tables,
             cpu_wall_s=time.monotonic()-start)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")
    tmp.replace(args.out)
    print(count,len(curves),out["cpu_wall_s"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("exp12","exp16","exp18a","exp18b","exp19","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    run(cli.parse_args())
