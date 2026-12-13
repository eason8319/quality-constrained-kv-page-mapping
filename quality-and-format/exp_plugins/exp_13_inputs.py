"""Frozen calibration inputs and equal-aggregate-bandwidth port accounting."""
import json
from pathlib import Path
from statistics import fmean

from exp_11_quality import geometry, physical_maps
from exp_12_test import _policy_matrix  # pure policy builder, no dataset I/O

MAIN = ("qwen", "llama", "mistral", "qwen3")
BUDGETS = ("2.625", "3.000")
RATIOS = ((1, 1), (6, 5), (5, 4), (4, 3))


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def inputs(out11, out12):
    cfg = load(out12 / "config.yaml")
    prior = load(out11 / "luts.json")["models"]
    proxy = load(out11 / "metrics.json")["module2_selective_calib"]
    tables = load(out12 / "luts.json")["models"]
    checks = {}
    for m in MAIN:
        info = cfg["models"][m]
        layers, _, heads = info["shape"]
        scores = cfg["B3"]["NLGN_Unverified_scores"][m]
        # Reference is the original B3 policy builder, fed the original calibration
        # output. W1 rank is independent of the sequence length.
        ref, _ = _policy_matrix(m, info, proxy[m]["proxy_scores"]["NLGN_Unverified"], prior[m], 30)
        tables[m], checks[m] = {}, {}
        for b in BUDGETS:
            k = cfg["B3"]["byte_tables"][m]["30"][b]["W1"]["k"]
            maps = physical_maps(scores, layers, heads, k)
            table = tables[m][b] = {}
            checks[m][b] = {}
            for src, dst in (("Unconstrained", "NLGN_Unverified"), ("Shared_PA", "Shared_PA")):
                state = list(maps[src])
                table[dst] = state
                table[dst+"_physical_to_logical"] = geometry(state, layers, heads)["physical_to_logical"]
                diff = sum(x != y for x,y in zip(state,ref[f"{src}@{b}"]["state"],strict=True))
                checks[m][b][src] = dict(slots=len(state),high_slots=k,slot_diff=diff)
                if diff:
                    raise ValueError(f"{m}/{b}/{src}: {diff} mismatched slots")
            table.update(Budget_Verify=prior[m][b]["Budget_Verify"],
                         Budget_Verify_Shared_PA=prior[m][b]["Shared_PA"])
    # Only decode the first section of the archived metrics (4090 timings).
    with (out12 / "metrics.json").open(encoding="utf8") as f:
        raw = f.read().split('"partB_64k_iso_byte"',1)[0]
    old = json.JSONDecoder().raw_decode(raw.split('"partA_4090_triton_and_e2e"',1)[1].lstrip(": \n"))[0]
    return cfg, tables, checks, old


def ports(models, tables):
    def entry(cap, size):
        return dict(capacity_bytes=cap, idle_fraction=1-size/cap,
                    extra_cycles_over_unified=cap/size-1,
                    unified_break_even_bandwidth_fraction=size/cap)

    def rates(rows, count=1, dense_axis=0):
        k = count * sum(x for r in rows for x,y in r) + dense_axis
        v = count * sum(y for r in rows for x,y in r) + dense_axis
        out = dict(K_bytes=k, V_bytes=v, unified=entry(k+v,k+v), dedicated={})
        for a,b in RATIOS:
            capacity = lambda x,y: (a+b)*max(x*b,y*a)
            lock = sum(capacity(x,y) for r in rows for x,y in r)
            pool = sum(capacity(*map(sum,zip(*r))) for r in rows)
            out["dedicated"][f"{a}:{b}"] = {
                key:entry((count*c+capacity(dense_axis,dense_axis))/(a*b), k+v)
                for key,c in (("head_lockstep",lock),("layer_pool",pool))}
        return out

    data = {}
    for m,info in models.items():
        layers,_,heads = info["shape"]
        by_load = data[m] = {}
        for b in BUDGETS:
            lut = tables[m][b]["NLGN_Unverified"]
            def plane(i):
                return 8704 if lut[i] == 3 else 4608
            rows = [[(plane(i+j),plane(i+heads+j)) for j in range(heads)]
                    for i in range(0,len(lut),2*heads)]
            by_load["controlled/"+b] = rates(rows)
            for length in (4096,16384,32768,65536):
                by_load[f"W1/{b}/{length}"] = rates(rows,length//128-2,2*32768*layers*heads)
        for name,size in (("Uniform_4g128",8704),("BF16",32768)):
            by_load[name] = rates([[(size,size)]],layers*heads)
    means = {}
    for load_name,row in data[MAIN[0]].items():
        means[load_name] = {
            r:{mode:{field:fmean(d[load_name]["dedicated"][r][mode][field] for d in data.values())
                     for field in ("idle_fraction","extra_cycles_over_unified",
                                   "unified_break_even_bandwidth_fraction")}
               for mode in sched} for r,sched in row["dedicated"].items()}
    return dict(models=data, six_model_equal_weight_mean=means, unified_idle_fraction=0,
        traffic="128x128 head plane, 2048*b+512 bytes or 32768 dense. Sink and recent pages are separate symmetric transfers.",
        schedule="K:V rates a:b. Capacity is the sum of (a+b)*max(K/a,V/b) per head or per layer per page.",
        break_even="Unified rate divided by total dedicated rate at equal transfer time = useful/capacity. Only K/V imbalance modeled.")
