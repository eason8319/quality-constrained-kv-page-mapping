"""EXP-12 B4. Analytical BF16_32b SoA read-port model, with no GPU dependencies."""
import argparse
import json
from pathlib import Path


BUDGETS = ("2.625","3.000")
PAIRS = ("2,2","2,4","4,2","4,4")


def efficiency(k_bytes,v_bytes,rigid_capacity_bytes):
    useful = k_bytes+v_bytes
    return dict(K_bytes=k_bytes,V_bytes=v_bytes,useful_bytes=useful,
                rigid_capacity_bytes=rigid_capacity_bytes,idle_lane_bytes=rigid_capacity_bytes-useful,
                rigid_stall_fraction=1-useful/rigid_capacity_bytes,unified_stall_fraction=0.0,
                rigid_extra_cycles_over_unified=rigid_capacity_bytes/useful-1)


def _traffic(state,layers,heads):
    if len(state) != 2*layers*heads or set(state)-{0,3}:
        raise ValueError("Expected frozen 0/3-encoded [layer,K/V,head] LUT")
    all_k,all_v,all_capacity,layer_pool_capacity = 0,0,0,0
    totals = {p:[0,0,0] for p in PAIRS}
    rows = []
    for l in range(layers):
        traffic = {p:[0,0,0] for p in PAIRS}
        capacity = 0
        for h in range(heads):
            kb,vb = [4 if state[(2*l+a)*heads+h] == 3 else 2 for a in (0,1)]
            k,v = 2048*kb+512,2048*vb+512
            group = traffic[f"{kb},{vb}"]
            group[0] += 1
            group[1] += k
            group[2] += v
            capacity += 2*max(k,v)
        kl,vl = sum(t[1] for t in traffic.values()),sum(t[2] for t in traffic.values())
        pooled = 2*max(kl,vl)
        rows.append(dict(layer=l,by_pair=_groups(traffic,heads,kl+vl),
                         per_head_rigid=efficiency(kl,vl,capacity),
                         within_layer_pool_rigid=efficiency(kl,vl,pooled)))
        for p,row in traffic.items():
            for i,x in enumerate(row):
                totals[p][i] += x
        all_k += kl
        all_v += vl
        all_capacity += capacity
        layer_pool_capacity += pooled
    whole = {}
    for length in (4096,16384,32768,65536):
        ctrl = length//128-2
        # One sink and one recent BF16 page. Each individual protected K or V
        # head page is 128 tokens x 128 channels x 2 bytes.
        dense_per_axis = 2*32768*layers*heads
        k,v = ctrl*all_k+dense_per_axis,ctrl*all_v+dense_per_axis
        whole[str(length)] = dict(per_head_rigid=efficiency(k,v,ctrl*all_capacity+2*dense_per_axis),
            within_layer_pool_rigid=efficiency(k,v,ctrl*layer_pool_capacity+2*dense_per_axis))
    return dict(high_slots=state.count(3),by_pair=_groups(totals,layers*heads,all_k+all_v),
                per_head_rigid=efficiency(all_k,all_v,all_capacity),
                within_layer_pool_rigid=efficiency(all_k,all_v,layer_pool_capacity),
                per_layer=rows,W1_whole_cache_by_cached_tokens=whole)


def _groups(groups,heads,useful):
    return {p:dict(head_pairs=n,pair_fraction=n/heads,K_bytes=k,V_bytes=v,
                   traffic_bytes=k+v,traffic_fraction=(k+v)/useful) for p,(n,k,v) in groups.items()}


def _quality(pg,prefix):
    out = {}
    for n in ("4096","16384"):
        row = pg[n]
        original,paired = (row[f"{prefix}/{name}"] for name in ("Unconstrained","Shared_PA"))
        if original["n"] != paired["n"]:
            raise ValueError("Shared_PA quality comparison uses different cohorts")
        a,b = original["mean"],paired["mean"]
        out[n] = dict(n=original["n"],Unconstrained_KLD=a,Shared_PA_KLD=b,
                      delta_KLD=b-a,relative_KLD_penalty=b/a-1 if a else None)
    return out


def _model(tables,shape,pg,scale):
    layers,_,heads = shape
    name = "NLGN_Unverified" if scale else "Budget_Verify"
    budgets = {}
    for budget in BUDGETS:
        table = tables[budget]
        plain = table[name]
        result = budgets[budget] = dict(high_slots=plain.count(3),Unconstrained=_traffic(plain,layers,heads))
        prefix = budget if scale else f"shared/{budget}/W1"
        def pair(rows,tag,target):
            reference = rows[name]
            paired = rows["Shared_PA"]
            if reference.count(3) != paired.count(3):
                raise ValueError("Port model expects equal-byte Shared_PA comparison")
            target["Shared_PA"] = _traffic(paired,layers,heads)
            target["Shared_PA_quality_cost"] = _quality(pg,tag)
        if "Shared_PA" in table:
            result["comparison"] = "exact_at_requested_k"
            pair(table,prefix,result)
        else:
            result["comparison"] = "odd_k_no_exact_Shared_PA"
            adjacent = result["adjacent_even_references"] = {}
            for k,row in table["adjacent_even"].items():
                item = adjacent[k] = dict(high_slots=int(k),
                    effective_ctrl_bpe=2.25+2*int(k)/len(plain),comparison="matched_within_adjacent_even_k",
                    Unconstrained=_traffic(row[name],layers,heads))
                pair(row,f"{prefix}/adjacent_k{k}",item)
    return dict(shape=shape,W=1,calibration=name,
                quality_source="EXP-12 B2 Dev_Val" if scale else "EXP-11 Dev_Val",budgets=budgets)


def port_report(cfg11,luts11,metrics11,scale_luts=None,scale_metrics=None):
    """Inputs are EXP-11 archive roots; optional B2 tables and metrics are keyed by model."""
    out = dict(
        units="Per-layer, by-pair and top-level traffic is bytes for one controlled 128-token page",
        format="One 128x128 head plane uses 2048*b payload bytes and 512 BF16 scale/min metadata bytes",
        rigid_model="Equal-rate dedicated K/V ports; each head waits for both planes before the next head. "
                    "Capacity = 2*sum(layer,head) max(K,V). Idle fraction = 1 - useful_bytes/capacity.",
        within_layer_pool_model="Alternative scheduling: the two dedicated ports may pool different heads "
                                "within a layer. Capacity = 2*sum(layer) max(sum_head K,sum_head V).",
        unified_model="A unified read port at the same aggregate byte rate has zero K/V imbalance stalls. "
                      "The model excludes bank conflicts, launch costs, compute, and memory latency.",
        whole_cache="W=1, one BF16 sink and one BF16 recent page; length is cached tokens before attention",
        models={})
    for arch,tables in luts11["models"].items():
        pg = metrics11["module3_shared_order_and_triton"][arch]["quality"]["pg19"]
        out["models"][arch] = _model(tables,cfg11["models"][arch]["shape"],pg,False)
    shapes = {"qwen25_14b":[48,2,8],"qwen25_3b":[36,2,2]}
    for arch,tables in (scale_luts or {}).items():
        out["models"][arch] = _model(tables,shapes[arch],scale_metrics[arch]["pg19"],True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp11-out",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--scale-luts",type=Path,help="JSON mapping from model to B2 tables")
    parser.add_argument("--scale-metrics",type=Path,help="JSON mapping from model to B2 metrics")
    args = parser.parse_args()
    def read(p):
        return json.loads(p.read_text(encoding="utf-8"))
    archive = [read(args.exp11_out/f) for f in ("config.yaml","luts.json","metrics.json")]
    report = port_report(*archive,scale_luts=read(args.scale_luts) if args.scale_luts else None,
                         scale_metrics=read(args.scale_metrics) if args.scale_metrics else None)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(report,separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8")
        temp.replace(args.output)
    else:
        print(json.dumps({m:{b:r["Unconstrained"]["per_head_rigid"]["rigid_stall_fraction"]
                             for b,r in x["budgets"].items()} for m,x in report["models"].items()}))


if __name__ == "__main__":
    main()
