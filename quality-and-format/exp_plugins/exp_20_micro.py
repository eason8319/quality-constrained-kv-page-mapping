"""EXP-20 B. Profile the kernels of a replayed full-layer graph on the pinned GPU."""
from collections import Counter
from contextlib import nullcontext
from functools import partial
from statistics import fmean
from time import perf_counter

import torch

from exp_16_kernels import read
import exp_16_measure as meter
from exp_16_measure import U, S
from exp_17_measure import _warm_graph
from exp_18_factor import _interferer, _stream
from exp_19_measure import _mirror


STREAM_MIB = (0, 4, 16, 32, 48, 64, 72, 96, 128)
PARTS = ("stage1_read_ms", "merge_ms", "gemm_interferer_ms", "other_ms")


def choices(model, method):
    if method == S:
        pps = (8,) if model == "qwen" else (1, 4)
        return {f"{tag}{p}": ("Cartesian_Hoisted", p, tag == "T")
                for p in pps for tag in ("T", "F")}
    p = 8 if model == "qwen" else 1
    options = {f"Cart/{p}": ("Cartesian_Hoisted", p, False),
               f"Fact/{p}": ("Factored_Hoisted", p, False)}
    if p == 1:
        options["Cart/4"] = ("Cartesian_Hoisted", 4, False)
    return options


def _contrasts(model, method):
    if method == S:
        return (("F1", "T1"), ("F4", "T4"), ("F1", "F4"))
    pairs = [("Cart/1", "Cart/4"), ("Cart/1", "Fact/1")]
    if model == "llama":
        pairs.append(("Fact/1", "Cart/4"))
    return pairs


def stack(cell, method, family, pps, paired, after, indices=None):
    for i in range(len(cell.layers[method])) if indices is None else indices:
        read(cell.queries[method][i], cell.layers[method][i], cell.ids[False, 0], cell.active_len,
             cell.ws, method+"_"+family, pps, *cell.engine.options, paired=paired)
        after(i)


def capture(cell, call):
    call()
    return cell._graph(call, temporary=True)


def _profile(graph, repeats, mon):
    # One replay enqueues the whole graph. There are no host callbacks between its layers.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    _warm_graph(graph)
    rec = {}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
        with meter.window(mon, rec):
            events[0].record()
            for _ in range(repeats):
                graph.replay()
            events[1].record()
            events[1].synchronize()
    durations, counts = Counter(), Counter()
    for e in profiler.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            durations[e.name] += e.time_range.elapsed_us() / (1000 * repeats)
            counts[e.name] += 1
    if not counts:
        raise RuntimeError("CUPTI unavailable: no CUDA activities for graph replay")
    rec.update(profiled_event_ms=events[0].elapsed_time(events[1])/repeats,
               kernel_ms_per_replay=dict(durations), kernel_counts=dict(counts), profile_replays=repeats)
    return rec


def _group(graphs, cell, mon, log, phase, gate):
    def measure(k):
        rec = {}
        with meter.window(mon, rec):
            cell.events[0].record()
            for i in range(32):
                graphs[k].replay()
                cell.events[i+1].record()
            cell.events[32].synchronize()
        rec["samples_ms"] = [cell.events[i].elapsed_time(cell.events[i+1]) for i in range(32)]
        return rec
    order = list(graphs)
    return _mirror([order, order[::-1]], lambda k: _warm_graph(graphs[k]), measure,
                   mon, log, phase, (69, 64) if cell.b == 16 else (74, 69), gate)


def _breakdown(record, gemm_names, nlayers, active):
    times = dict.fromkeys(PARTS, 0.)
    counts = Counter()
    for name, value in record["kernel_ms_per_replay"].items():
        part = ("stage1_read_ms" if "_cartesian" in name or "_factored" in name else
                "merge_ms" if "_merge" in name else
                "gemm_interferer_ms" if name in gemm_names else "other_ms")
        times[part] += value
        counts[part] += record["kernel_counts"][name]
    n = record["profile_replays"] * nlayers
    if counts["stage1_read_ms"]!=n or counts["merge_ms"]!=n or (active and counts["gemm_interferer_ms"] < 7*n):
        raise RuntimeError(f"CUPTI graph node census mismatch: expected {n} layers, found {dict(counts)}")
    return dict(**times, counts=dict(counts), profiled_event_minus_kernel_sum_ms=
                record["profiled_event_ms"]-sum(times.values()))


def _b1(cell, model, method, opts, condition, mon, log):
    after, info = _interferer(cell, condition)
    graphs = {k:capture(cell, partial(stack, cell, method, *choice, after)) for k,choice in opts.items()}
    block = _group(graphs, cell, mon, log, "B1_"+condition, 2)
    block.update(interferer=info, profiler_samples={}, closure={}, profiled=False)
    nlayers = len(cell.layers[method])
    try:
        # Resolve GEMM symbols from the exact seven projections, including architecture-dependent names.
        gram = condition == "gemm"
        gemm_names = set()
        if gram:
            ref = capture(cell, lambda: [after(i) for i in range(nlayers)])
            names = _profile(ref, 2, mon)
            gemm_names = set(names["kernel_counts"])
            block["gemm_reference"] = names
            del ref
        profile = block["profiler_samples"]
        for k, graph in graphs.items():
            profile[k] = dict(rounds=[])
        order = list(graphs)
        for seq in (order, order[::-1]):
            mon.cool(69, 64) if cell.b == 16 else mon.cool(74, 69)
            for k in seq:
                sample = _profile(graphs[k], 8, mon)
                sample.update(_breakdown(sample, gemm_names, nlayers, gram))
                profile[k]["rounds"].append(sample)
        for k,r in profile.items():
            r.update({part:fmean(s[part] for s in r["rounds"]) for part in
                      (*PARTS, "profiled_event_ms","profiled_event_minus_kernel_sum_ms")})
        for a,b in _contrasts(model, method):
            delta = {part:profile[a][part]-profile[b][part] for part in PARTS}
            measured = block["ms_per_step"][a]-block["ms_per_step"][b]
            profiled = profile[a]["profiled_event_ms"]-profile[b]["profiled_event_ms"]
            total = sum(delta[k] for k in PARTS[:3])
            block["closure"][f"{a} minus {b}"] = dict(
                delta_ms=delta, three_component_delta_ms=total, external_event_delta_ms=measured,
                residual_ms=measured-total, profiled_event_delta_ms=profiled,
                same_replay_residual_ms=profiled-total, largest_abs_measured_component=max(PARTS[:3],key=lambda k:abs(delta[k])),
                external_round_deltas_ms=[r["ms_per_step"][a]-r["ms_per_step"][b] for r in block["rounds"]])
        block["profiled"] = True
    except (RuntimeError, AssertionError) as exc:
        block["profiler_error"] = str(exc)
        log("B1_profiler_failure",condition=condition,reason=str(exc))
    return block


def _b2(cell, model, method, opts, mib, mon, log):
    count=mib*(1<<20)//4
    if count:
        buf = torch.rand(count,device="cuda",dtype=torch.float32,
                         generator=torch.Generator(device="cuda").manual_seed(42))
        sums = torch.empty(count//4096, device="cuda")
        def after(i):
            _stream[(sums.numel(),)](buf,sums,4096)
    else:
        def after(i):
            pass
    graphs={k:capture(cell,partial(stack,cell,method,*choice,after)) for k,choice in opts.items()}
    block=_group(graphs,cell,mon,log,f"B2_{mib}MiB",1)
    block["read_bytes_per_layer"]=4*count
    block["paired_delta_ms"]={f"{a} minus {b}":block["ms_per_step"][a]-block["ms_per_step"][b]
                              for a,b in _contrasts(model,method)}
    return block


@torch.inference_mode()
def timed(cell, model, method, row, mon, log, save):
    cell.prepare_tune(method)
    opts=choices(model,method)
    row.update(table=method, n_layers=len(cell.layers[method]), kernels=opts,
               context=cell.length, batch=cell.b,active_len=cell.active_len.item(), seed=42)
    b1=row.setdefault("B1",{})
    for cond in ("clean","gemm"):
        if cond not in b1:
            b1[cond]=_b1(cell,model,method,opts,cond,mon,log)
            log("B1_condition",condition=cond,profiled=b1[cond]["profiled"])
            save()
    b2=row.setdefault("B2",{})
    if method==S or model=="qwen3":
        for mib in STREAM_MIB:
            if str(mib) not in b2:
                b2[str(mib)]=_b2(cell,model,method,opts,mib,mon,log)
                log("B2_size",MiB=mib,passed=b2[str(mib)]["passed"])
                save()
        pairs=_contrasts(model,method)
        changes={}
        for a,b in pairs:
            key=f"{a} minus {b}"
            changes[key]=[[lo,hi] for lo,hi in zip(STREAM_MIB,STREAM_MIB[1:])
                          if b2[str(lo)]["paired_delta_ms"][key]*b2[str(hi)]["paired_delta_ms"][key]<0]
        row["sign_change_intervals_MiB"]=changes
    row["passed"]=all(b["passed"] and b["profiled"] for b in b1.values()) and all(b["passed"] for b in b2.values())
    save()


def ncu(model, bundle_path, manifest_path, cap_bytes, row, log, save):
    from exp_20_ncu import profile
    return profile(model,bundle_path,manifest_path,cap_bytes,row,log,save)


def _timed_suffix(events, stage, layers, warm, repeats):
    """A clean graph contains exactly one read and one merge per layer, in order."""
    cuda = sorted((e for e in events if e.device_type == torch.autograd.DeviceType.CUDA),
                  key=lambda e:e.time_range.start)
    nodes = [(e, "stage1_read_ms" if stage in e.name else "merge_ms") for e in cuda
             if stage in e.name or "_merge" in e.name]
    pairs = ("stage1_read_ms","merge_ms")
    if (len(nodes) != 2*layers*(warm+repeats) or
            any(part != pairs[i%2] for i,(_,part) in enumerate(nodes))):
        raise RuntimeError(f"Unmatched CUPTI clean-graph sequence {len(nodes)=}, {layers=}, {warm=}, {repeats=}")
    kept = nodes[2*layers*warm:]
    start, stop = kept[0][0].time_range.start, kept[-1][0].time_range.end
    durations = dict.fromkeys(PARTS,0.)
    for e, part in kept:
        durations[part] += e.time_range.elapsed_us() / (1000*repeats)
    other = Counter()
    for e in cuda:
        if start <= e.time_range.start and e.time_range.end <= stop and stage not in e.name and "_merge" not in e.name:
            durations["other_ms"] += e.time_range.elapsed_us() / (1000*repeats)
            other[e.name] += 1
    envelope = (stop-start)/(1000*repeats)
    return dict(**durations,trace_envelope_ms=envelope, trace_interkernel_gap_ms=envelope-sum(durations.values()),
                captured_attention_nodes=len(nodes), retained_attention_nodes=len(kept),
                other_event_counts=dict(other))


def _clean_visit(graph, stage, layers, profiled, mon):
    # Enter the actual profiler before warming. Timed GPU events surround only the
    # 32 retained graph replays. No host synchronization is introduced inside them.
    reps = 32
    pre, post = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    context = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                      torch.profiler.ProfilerActivity.CUDA]) if profiled else nullcontext()
    rec = dict(cooling_s=mon.cool(69,64),replays=reps)
    with context as profiler:
        torch.cuda.synchronize()
        # Materialize event handles before the measured interval.
        pre.record()
        post.record()
        post.synchronize()
        warm = 0
        began = perf_counter()
        while perf_counter()-began < 0.35:
            for _ in range(4):
                graph.replay()
            torch.cuda.synchronize()
            warm += 4
        rec.update(warm_replays=warm, warm_s=perf_counter()-began)
        with meter.window(mon,rec):
            pre.record()
            for _ in range(reps):
                graph.replay()
            post.record()
            post.synchronize()
        rec["event_ms"] = pre.elapsed_time(post)/reps
    if profiled:
        rec.update(_timed_suffix(profiler.events(),stage,layers,warm,reps))
    return rec


def _repeat_contrasts(rounds):
    out = {}
    for a,b in _contrasts("qwen3",U):
        def delta(mode, metric):
            return fmean(r["runs"][a][mode][metric]-r["runs"][b][mode][metric] for r in rounds)
        parts={p:delta("cupti",p) for p in PARTS}
        three=sum(parts[p] for p in PARTS[:3])
        same=delta("cupti","event_ms")
        external=delta("external","event_ms")
        out[f"{a} minus {b}"]=dict(delta_ms=parts, three_component_delta_ms=three,
            external_event_delta_ms=external, residual_ms=external-three, profiled_event_delta_ms=same,
            same_replay_residual_ms=same-three,
            delta_interkernel_gap_ms=delta("cupti","trace_interkernel_gap_ms"),
            delta_trace_envelope_ms=delta("cupti","trace_envelope_ms"))
    return out


@torch.inference_mode()
def recheck(cell,row,mon,log,save):
    """Fixed independent replications of qwen3 clean closure. Original B1 is retained."""
    if cell.length!=4096 or cell.b!=16 or cell.engine.g!=4 or len(cell.layers[U])!=36:
        raise ValueError("B1 clean recheck requires qwen3 4096/16 U")
    check=row.setdefault("B1_clean_recheck",dict(groups=[], repeats=4, replays_per_sample=32,
        warm_seconds=.35, cool_C=[69,64], condition="clean", stage="frozen graph with one read and one merge per layer",
        kernel_window="Full in-profiler warmup counted and removed by matching complete ordered GPU node sequences.",
        sample_order="External then CUPTI in the forward round of odd groups and reverse round of even groups."))
    cell.prepare_tune(U)
    opts=choices("qwen3",U)
    graphs={k:capture(cell,partial(stack,cell,U,*opt,lambda i:None)) for k,opt in opts.items()}
    keys=list(graphs)
    for g in range(len(check["groups"]),4):
        rounds=[]
        for j,order in enumerate((keys,keys[::-1])):
            runs={}
            for k in order:
                stage="_factored" if k.startswith("Fact/") else "_cartesian"
                modes=("external","cupti") if (g+j)%2==0 else ("cupti","external")
                runs[k]={mode:_clean_visit(graphs[k],stage,36,mode=="cupti",mon) for mode in modes}
            rounds.append(dict(order=order,runs=runs))
            log("B1_clean_recheck_round",group=g+1,round=j+1)
        freq={m:{k:fmean(v for r in rounds for v in r["runs"][k][m]["clocks_sm_MHz"])
                 for k in keys} for m in ("cupti","external")}
        gaps={m:100*(max(f.values())/min(f.values())-1) for m,f in freq.items()}
        record=dict(group=g+1,rounds=rounds,mean_sm_MHz=freq,clock_gaps_pct=gaps,
                    closure=_repeat_contrasts(rounds))
        check["groups"].append(record)
        log("B1_clean_recheck_group",group=g+1,gaps=gaps)
        save()
    all_rounds=[r for group in check["groups"] for r in group["rounds"]]
    check["closure"]=_repeat_contrasts(all_rounds)
    for label,res in check["closure"].items():
        vals=[g["closure"][label] for g in check["groups"]]
        res["observed_group_ranges_ms"]={k:[min(v[k] for v in vals),max(v[k] for v in vals)]
            for k in ("external_event_delta_ms","three_component_delta_ms","residual_ms",
                      "profiled_event_delta_ms","same_replay_residual_ms")}
        res["component_group_ranges_ms"]={k:[min(v["delta_ms"][k] for v in vals),
                                              max(v["delta_ms"][k] for v in vals)] for k in PARTS}
    check["max_clock_gap_pct"]=max(v for g in check["groups"] for v in g["clock_gaps_pct"].values())
    check["passed"]=len(check["groups"])==4 and check["max_clock_gap_pct"]<=2
    save()


def _closure_us(sample):
    parts={k.removesuffix("_ms"):1000*sample["delta_ms"][k] for k in PARTS}
    leader=max(("stage1_read","merge","gemm_interferer"),key=lambda k:abs(parts[k]))
    result=dict(delta_us=parts, largest_absolute_component=leader,
                largest_component_same_sign_as_external=parts[leader]*sample["external_event_delta_ms"]>0)
    for key in ("three_component_delta_ms","external_event_delta_ms","residual_ms",
                "profiled_event_delta_ms","same_replay_residual_ms","delta_interkernel_gap_ms"):
        if key in sample:
            result[key.removesuffix("_ms")+"_us"]=1000*sample[key]
    for key in ("observed_group_ranges_ms","component_group_ranges_ms"):
        if key in sample:
            result[key.removesuffix("_ms")+"_us"]={
                name.removesuffix("_ms"):[1000*v for v in bounds] for name,bounds in sample[key].items()}
    if "external_round_deltas_ms" in sample:
        result["external_round_deltas_us"]=[1000*v for v in sample["external_round_deltas_ms"]]
    return result


def _response_curve(blocks):
    result={}
    sizes=sorted(int(size) for size in blocks)
    for size in sizes:
        block=blocks[str(size)]
        for pair,mean in block["paired_delta_ms"].items():
            a,b=pair.split(" minus ")
            curve=result.setdefault(pair,dict(points=[],sign_change_intervals=[]))
            rounds=[1000*(r["ms_per_step"][a]-r["ms_per_step"][b]) for r in block["rounds"]]
            point=dict(MiB=size,delta_us=1000*mean,round_delta_us=rounds,
                       round_signs=[(x>0)-(x<0) for x in rounds],clock_gap_pct=block["clock_gap_pct"])
            if curve["points"]:
                prior=curve["points"][-1]
                if prior["delta_us"]*point["delta_us"]<0:
                    curve["sign_change_intervals"].append(dict(
                        MiB=[prior["MiB"],size],endpoint_delta_us=[prior["delta_us"],point["delta_us"]],
                        endpoint_round_signs=[prior["round_signs"],point["round_signs"]]))
            curve["points"].append(point)
    return result


def summarize(timed,ncu):
    """Build a read-only summary of observed differences, sign changes and counter coverage."""
    from exp_20_ncu import METRICS, _cases
    out=dict(B1={},B1_clean_recheck={},B2={},B3={})
    for label,row in timed.items():
        for condition,block in row.get("B1",{}).items():
            pairs={pair:_closure_us(v) for pair,v in block.get("closure",{}).items()}
            out["B1"].setdefault(label,{})[condition]=dict(clock_gap_pct=block["clock_gap_pct"],pairs=pairs)
        if row.get("B2"):
            out["B2"][label]=_response_curve(row["B2"])
        check=row.get("B1_clean_recheck")
        if check:
            out["B1_clean_recheck"][label]=dict(
                completed_groups=len(check["groups"]),max_clock_gap_pct=check.get("max_clock_gap_pct"),
                pairs={pair:_closure_us(v) for pair,v in check.get("closure",{}).items()})
    total=0
    for model in ("llama","qwen"):
        run=ncu.get(model,{})
        data=run.get("cases",{})
        coverage={}
        for method,condition,key,_ in _cases(model):
            name=f"{method}/{condition}/{key}"
            record=data.get(name,{})
            coverage[name]={}
            for part in ("stage1","merge"):
                values=record.get(part,{}).get("metrics",{})
                missing=[metric for metric in METRICS if values.get(metric) is None]
                coverage[name][part]=dict(present=part in record,metrics_present=len(METRICS)-len(missing),
                                           missing_metrics=missing)
                if part in record and not missing:
                    total+=1
        out["B3"][model]=dict(layer=run.get("layer_index"),measured_cases=len(data),requested_cases=len(coverage),
                              required_counters=list(METRICS),cases=coverage)
    out["counts"]=dict(b1_pair_contrasts=sum(len(b["pairs"]) for c in out["B1"].values() for b in c.values()),
                       b2_cell_sizes=sum(len(r.get("B2",{})) for r in timed.values()),
                       b3_kernel_records_with_all_required_counters=total,
                       b3_requested_kernel_records=2*sum(r["requested_cases"] for r in out["B3"].values()))
    return out
