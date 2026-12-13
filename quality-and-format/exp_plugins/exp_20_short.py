"""EXP-20A short decode baselines and synthetic seven-projection probe."""
from collections import defaultdict
from functools import partial
import gc
from math import sqrt
from statistics import fmean, median
from time import perf_counter
from types import SimpleNamespace

import torch

import exp_16_measure as meter
import exp_16_m0 as m0
from exp_16_engine import Cell, _ints
from exp_16_kernels import Layer, read, workspace
from exp_16_measure import S, U
from exp_17_measure import _warm_graph
from exp_18_factor import _interferer
import exp_19_measure as heldout


# The portable bundle specifies the attention geometry, not the MLP width.
# These widths come from the seven real BF16 matrix shapes saved in EXP-19.
INTERMEDIATE = {"llama": 14336, "mistral": 14336, "qwen3": 12288, "qwen": 18944}
CELLS = ("qwen/4096/4", "mistral/4096/4", "qwen3/4096/16", "llama/4096/16",
         "qwen/16384/4", "mistral/16384/4")


def _ranks(values, keys):
    order = sorted(keys, key=values.__getitem__)
    ranks = {}
    i = 0
    while i < len(order):
        j = i+1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        ranks.update(dict.fromkeys(order[i:j], (i+j-1)/2))
        i = j
    return ranks


def rho(left, right):
    keys = sorted(left.keys() & right.keys())
    if len(keys) < 2:
        return None
    x, y = _ranks(left, keys), _ranks(right, keys)
    center = (len(keys)-1)/2
    denom = sqrt(sum((x[k]-center)**2 for k in keys)*sum((y[k]-center)**2 for k in keys))
    return sum((x[k]-center)*(y[k]-center) for k in keys)/denom if denom else None


def _warm(graph, seconds):
    if seconds == .35:
        return _warm_graph(graph)
    torch.cuda.synchronize()
    end = perf_counter()+seconds
    while perf_counter() < end:
        for _ in range(4):
            graph.replay()
        torch.cuda.synchronize()


def _visits(block):
    for group in [*block["rejected_groups"], block]:
        yield from group["rounds"]


def _time_call(costs, key, fn, *args):
    begin = perf_counter()
    value = fn(*args)
    torch.cuda.synchronize()
    costs[key] += perf_counter()-begin
    return value


def _finish_wall(block, costs, start, prefill, by_candidate):
    rounds = list(_visits(block))
    costs["cooling_s"] = sum(r["cooling_s"] for r in rounds)
    costs["candidate_visits_wall_s"] = sum(by_candidate.values())
    total = perf_counter()-start
    # The values in costs are disjoint. Skip-step, sampling and logging
    # overheads outside the named blocks are retained in the total.
    costs["other_wall_s"] = total-sum(costs.values())
    pure = defaultdict(float)
    for r in rounds:
        for key, rec in r["runs"].items():
            pure[key] += sum(rec["samples_ms"])*1e-3
    block.update(timing=dict(costs), prefill_wall_s=prefill,
                 one_time_prep_s=prefill+costs.get("initial_state_s",0),
                 graph_capture_s=costs["graph_capture_s"], warmup_s=costs["warmup_s"],
                 reset_s=costs.get("reset_s",0), cooling_s=costs["cooling_s"],
                 per_candidate_timing_s=dict(cuda_by_candidate=dict(pure), total=sum(pure.values()),
                     mean=fmean(pure.values()), host_wall_by_candidate=dict(by_candidate)),
                 total_wall_excl_prefill_s=total, total_wall_incl_prefill_s=total+prefill)


def _choices(method):
    if method == U:
        return heldout.CANDIDATES
    if method != S:
        raise ValueError(method)
    return {f"{family}/{p}": (f"{S}_{family}", p)
            for family in ("Cartesian_Hoisted", "Factored_Hoisted", "2bucket") for p in meter.PPS}


def _matrix_shapes(hidden, kv, inter):
    return [(hidden, hidden), (hidden, kv), (hidden, kv), (hidden, hidden),
            (hidden, inter), (hidden, inter), (inter, hidden)]


class _Synthetic:
    _graph = Cell._graph

    def __init__(self, bundle, model, length, batch, method):
        spec = bundle["models"][model]
        nlayer, _, h = spec["shape"]
        g, dim = spec["GQA"], spec["head_dim"]
        if dim != 128:
            raise ValueError("Frozen kernels require head_dim 128")
        hidden, kv = h*g*dim, h*dim
        shapes = _matrix_shapes(hidden, kv, INTERMEDIATE[model])
        lut = bundle["allocation"][model]["3.000"]
        pages, ctrl = length//128, length//128-4
        rng = torch.Generator(device="cuda").manual_seed(42)

        def random_bf(*shape):
            return torch.empty(shape, device="cuda", dtype=torch.bfloat16).normal_(generator=rng)

        blocks, layers, queries = [], [], []
        for layer_id in range(nlayer):
            projections = [SimpleNamespace(weight=random_bf(n,k)) for k,n in shapes]
            q,k,v,o,gate,up,down = projections
            blocks.append(SimpleNamespace(self_attn=SimpleNamespace(q_proj=q,k_proj=k,v_proj=v,o_proj=o),
                          mlp=SimpleNamespace(gate_proj=gate,up_proj=up,down_proj=down)))
            pairs = m0._layout(lut, m0.U if method == U else m0.S, layer_id, h)["pairs"]
            layer = Layer(pairs, batch, ctrl)
            layer.code.random_(0, 256, generator=rng)
            layer.meta[...,0].uniform_(.01,.25,generator=rng)
            layer.meta[...,1].uniform_(-1,0,generator=rng)
            layer.dense.normal_(generator=rng)
            layers.append(layer)
            queries.append(random_bf(batch,h,g,dim))
        self.b = batch
        self.engine = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=blocks)))
        self.layers, self.queries = layers, queries
        # EXP-18 ResidentCell segment zero, including the sink and the two BF16 tail pages.
        self.ids = _ints([[-1-i, *range(i*ctrl, (i+1)*ctrl), -1-batch-i, -1-2*batch-i]
                          for i in range(batch)])
        self.ws = workspace(batch,h,g,pages+1)
        self.active = _ints([1])
        self.stream = torch.cuda.Stream()
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(33)]


@torch.inference_mode()
def synth(bundle, model, length, batch, method, mon, log, warm_seconds=.35):
    # Synthetic runs precede loading any checkpoint in a separate process.
    if any(any(c.__name__ == "PreTrainedModel" and c.__module__.startswith("transformers")
               for c in type(obj).__mro__) for obj in gc.get_objects()):
        raise ValueError("Kill: live pretrained model in synthetic phase")
    torch.cuda.synchronize()
    mon.reset_peak()
    start = perf_counter()
    costs, visits = defaultdict(float), defaultdict(float)
    cell = _time_call(costs,"initial_state_s",_Synthetic,bundle,model,length,batch,method)
    after, info = _time_call(costs,"interferer_init_s",_interferer,cell,"gemm")
    options = _choices(method)

    def stack(choice):
        for i,(q,layer) in enumerate(zip(cell.queries,cell.layers,strict=True)):
            read(q,layer,cell.ids,cell.active,cell.ws,*choice)
            after(i)

    capture = perf_counter()
    graphs = {}
    for key, choice in options.items():
        stack(choice)
        graphs[key] = cell._graph(partial(stack,choice),temporary=True)
    torch.cuda.synchronize()
    costs["graph_capture_s"] = perf_counter()-capture

    def measure(key):
        rec = {}
        begin = perf_counter()
        with meter.window(mon,rec):
            cell.events[0].record()
            for i in range(32):
                graphs[key].replay()
                cell.events[i+1].record()
            cell.events[32].synchronize()
        visits[key] += perf_counter()-begin
        rec["samples_ms"] = [cell.events[i].elapsed_time(cell.events[i+1]) for i in range(32)]
        return rec

    order = list(options)
    block = heldout._mirror([order,order[::-1]],
            lambda k:_time_call(costs,"warmup_s",_warm,graphs[k],warm_seconds),
            measure,mon,log,"synth_gemm",(69,64) if batch==16 else (74,69),2)
    ranks = sorted(order,key=block["ms_per_step"].get)
    mon.point()
    block.update(Synth_Best=ranks[0],Synth_Top2=ranks[:2],interferer=info,real_weights_loaded=False,
                 prefill=False,seed=42,peak_bytes=mon.peak,method=method,revision=bundle["models"][model]["revision"],
                 intermediate_size=INTERMEDIATE[model],random_weight_dtype="bfloat16",
                 data_distribution="iid N(0,1) weights/Q/BF16 pages; byte-uniform packed code; uniform scales [0.01,0.25], offsets [-1,0]")
    graphs.clear()
    del cell, after
    torch.cuda.empty_cache()
    _finish_wall(block,costs,start,0,visits)
    block["synth_probe_wall_s"] = block["total_wall_excl_prefill_s"]
    return block


def _short_k(cell, steps, prefill, mon, log):
    torch.cuda.synchronize()
    start = perf_counter()
    costs, visits = defaultdict(float), defaultdict(float)
    def prepare():
        cell.pool = torch.cuda.graph_pool_handle()
        cell._reset(U)
    _time_call(costs,"initial_state_s",prepare)
    capture = perf_counter()
    graphs = {}
    for key,choice in heldout.CANDIDATES.items():
        call = partial(cell._step,U,*choice,0)
        call()
        graphs[key] = cell._graph(call)
    torch.cuda.synchronize()
    costs["graph_capture_s"] = perf_counter()-capture

    def warm(key):
        cell._reset(U)
        _warm(graphs[key],.35)

    def measure(key):
        _time_call(costs,"reset_s",cell._reset,U)
        _time_call(costs,"skip_step_s",graphs[key].replay)
        begin = perf_counter()
        rec = dict(skip_steps=1,seal_count=0)
        with meter.window(mon,rec):
            cell.events[0].record()
            for i in range(1,steps+1):
                cell.pos.fill_(cell.length-256+i)
                cell.active_len.fill_(i+1)
                cell.token.copy_(cell.tail[U][i,:,None])
                graphs[key].replay()
                cell.events[i].record()
            cell.events[steps].synchronize()
        visits[key] += perf_counter()-begin
        rec["samples_ms"] = [cell.events[i].elapsed_time(cell.events[i+1]) for i in range(steps)]
        return rec

    order = list(heldout.CANDIDATES)
    first_wall = []
    def timed_log(event,**kw):
        if event == "round" and not first_wall:
            first_wall.append(perf_counter()-start)
        log(event,**kw)
    block = heldout._mirror([order,order[::-1]],lambda k:_time_call(costs,"warmup_s",warm,k),
                            measure,mon,timed_log,f"short_{steps}",(69,64) if cell.b==16 else (74,69),2)
    graphs.clear()
    torch.cuda.empty_cache()
    _finish_wall(block,costs,start,prefill,visits)
    first = next(_visits(block))["ms_per_step"]
    block.update(K=steps,first_round_best=min(first,key=first.get),first_round_ms_per_step=first,
                 first_round_wall_excl_prefill_s=first_wall[0],first_round_wall_incl_prefill_s=first_wall[0]+prefill,
                 best=min(block["ms_per_step"],key=block["ms_per_step"].get))
    return block


def _confirm(cell, a, b, mon, log):
    graphs = {}
    cell.pool = torch.cuda.graph_pool_handle()
    for key in (a,b):
        cell.capture(U,*heldout.CANDIDATES[key])
        graphs[key] = cell.graphs[U]

    def select(key):
        cell.graphs[U], cell.choices[U] = graphs[key], heldout.CANDIDATES[key]

    def warm(key):
        select(key)
        cell.warmup(U,seconds=.35)

    def measure(key):
        select(key)
        rec = {}
        rec.update(cell.run(U,measure=meter.window(mon,rec)))
        if rec["seal_count"] != 2:
            raise ValueError("Kill: full decode seal count")
        return rec

    pair = [a,b]
    block = heldout._mirror([pair,pair[::-1],pair[::-1],pair],warm,measure,mon,log,
                            f"confirm {a} vs {b}",(69,64) if cell.b==16 else (74,69),.5)
    block.update(A=a,B=b,pack_max_abs_err=heldout._check_packed(cell))
    cell.graphs.clear()
    cell.choices.clear()
    return block


def _regret(ref, confirmations, key):
    oracle = ref["Oracle_Best"]
    pairs = [("exp19_confirmation",p) for p in ref["confirmation"]]+[
             ("exp20_confirmation",p) for p in confirmations.values()]
    times,source = ref["screen"]["ms_per_step"],"exp19_union_screen"
    for name,p in pairs:
        if {p["A"],p["B"]} == {key,oracle}:
            times,source = p["ms_per_step"],name
            break
    delta = times[key]-times[oracle]
    return dict(candidate=key,oracle=oracle,hit=key==oracle,source=source,
                e2e_regret_us=1000*delta,e2e_regret_pct=100*delta/times[oracle])


def _historical_wall(ref):
    block = ref["probe"]
    rounds = list(_visits(block))
    gpu_s = sum(sum(v["samples_ms"])*.001 for r in rounds for v in r["runs"].values())
    cool = sum(r["cooling_s"] for r in rounds)
    wall = ref["probe_wall_s"]
    return dict(prefill_wall_s=ref["prefill_wall_s"],total_wall_excl_prefill_s=wall,
                total_wall_incl_prefill_s=wall+ref["prefill_wall_s"],cooling_s=cool,
                candidate_gpu_s=gpu_s,graph_capture_s=None, warmup_s=None,reset_s=None,
                remaining_undivided_wall_s=wall-cool-gpu_s,
                source="EXP-19 measured probe wall, per-round cooling and CUDA events; capture and warmup wall not separately recorded")


@torch.inference_mode()
def short(cell, ref19, synth_row, prefill_wall_s, row, mon, log, save):
    hidden = cell.h*cell.g*128
    shapes = _matrix_shapes(hidden,cell.h*128,INTERMEDIATE[ref19["model"]])
    matrices = ref19["probe"]["interferer"]["mm_shapes_MKN"]
    if matrices != [[cell.b,k,n] for k,n in shapes]:
        raise ValueError("Synthetic dimensions disagree with the frozen probe")
    for layer in cell.engine.model.model.layers:
        a,ff = layer.self_attn,layer.mlp
        projs = (a.q_proj,a.k_proj,a.v_proj,a.o_proj,ff.gate_proj,ff.up_proj,ff.down_proj)
        if any(tuple(proj.weight.shape)!=(n,k) for proj,(k,n) in zip(projs,shapes,strict=True)):
            raise ValueError("Synthetic dimensions disagree with loaded layer")
    row.update(real_projection_shapes_verified=True,Oracle_Best=ref19["Oracle_Best"],
               historical_gemm_probe=_historical_wall(ref19))
    blocks = row.setdefault("short_e2e",{})
    for k in (16,32):
        if str(k) not in blocks:
            blocks[str(k)] = _short_k(cell,k,prefill_wall_s,mon,log)
            save()
    needed = {b[field] for b in blocks.values() for field in ("best","first_round_best")}
    needed.add(synth_row["Synth_Best"])
    extra = row.setdefault("outside_union_confirmation",{})
    for key in sorted(needed-set(ref19["union"])):
        if key not in extra:
            extra[key] = _confirm(cell,key,ref19["Oracle_Best"],mon,log)
            save()
    hist=ref19["probe"]["ms_per_step"]
    oracle=ref19["screen"]["ms_per_step"]
    row.update(synth=synth_row,exp19_union=list(oracle))
    synth_row.update(oracle_comparison=_regret(ref19,extra,synth_row["Synth_Best"]),
                     rho_exp19_real_probe_12=rho(hist,synth_row["ms_per_step"]),
                     rho_exp19_e2e_union=rho(oracle,synth_row["ms_per_step"]))
    for b in blocks.values():
        for dest,win,times in (("unmirrored","first_round_best","first_round_ms_per_step"),
                               ("mirrored","best","ms_per_step")):
            b[dest] = dict(**_regret(ref19,extra,b[win]),rho_real_probe_12=rho(b[times],hist),
                           rho_oracle_union=rho(b[times],oracle))
        b["short_over_real_probe_wall"] = dict(
            excl_prefill=b["total_wall_excl_prefill_s"]/row["historical_gemm_probe"]["total_wall_excl_prefill_s"],
            incl_prefill=b["total_wall_incl_prefill_s"]/row["historical_gemm_probe"]["total_wall_incl_prefill_s"])
    row["passed"] = (all(b["passed"] for b in blocks.values()) and synth_row["passed"] and
                     all(c["passed"] for c in extra.values()))
    save()
    return row


def summarize(rows):
    covered = set(rows)==set(CELLS) and all("passed" in r for r in rows.values())
    result = dict(coverage=covered,decision="Incomplete")
    if not covered:
        return result
    synth = [r["synth"] for r in rows.values()]
    conf = [c for r in rows.values() for c in r["outside_union_confirmation"].values()]
    correctness = all(not b["real_weights_loaded"] for b in synth) and all(
        c["pack_max_abs_err"]==0 and all(v["seal_count"]==2 for entry in _visits(c)
                                        for v in entry["runs"].values()) for c in conf)
    gates = all(r["passed"] for r in rows.values())
    hits = sum(b["oracle_comparison"]["hit"] for b in synth)
    worst = max(b["oracle_comparison"]["e2e_regret_pct"] for b in synth)
    advantages = {k:{p:sum(r["short_e2e"][k]["short_over_real_probe_wall"][p]>1
                          for r in rows.values()) for p in ("excl_prefill","incl_prefill")} for k in ("16","32")}
    result.update(correctness=correctness,clocks_and_telemetry=gates,synth_hits=hits,synth_total=len(rows),
                  synth_max_regret_pct=worst,real_probe_faster_cells=advantages)
    if not correctness:
        result["decision"]="Kill"
    elif not gates:
        result["decision"]="Clock gate failed"
    elif worst>.15 or advantages["16"]["excl_prefill"]==0:
        result["decision"]="Pivot"
    elif hits>=5 and worst<=.05 and all(v["incl_prefill"]==len(rows) and v["excl_prefill"]==len(rows)
                                        for v in advantages.values()):
        result["decision"]="Go"
    else:
        result["decision"]="Review measured wall/regret tradeoff"
    return result
