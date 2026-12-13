"""Shared_PA Cartesian dispatch: mirrored 2×4 decode and interference probes."""
from statistics import fmean

import torch
import triton
import triton.language as tl

import exp_16_measure as meter
from exp_16_kernels import read
from exp_16_m0 import S as M0_SHARED
from exp_16_measure import PPS, S, U, WARM_SECONDS
from exp_17_measure import _warm_graph
from exp_18_matrix import build, pack_check, scan

POINTS = {"llama": (4096, 4), "qwen": (16384, 16)}
CONDITIONS = ("clean", "streaming_read", "gemm")
COOL = ((78, 73), (74, 69), (69, 64))
# read() infers PAIRED from the dispatch name. Storage and weight order
# remain Shared_PA for both dispatches.
CHOICES = {f"{tag}{p}": (method + "_Cartesian_Hoisted", p)
           for p in PPS for tag, method in (("T", S), ("F", U))}


def _ranks(times):
    return {t: sorted(PPS, key=lambda p: times[f"{t}{p}"]) for t in "TF"}


def _winners(times):
    return {t: ranking[0] for t, ranking in _ranks(times).items()}


def _isolated(cell, mon, log):
    row = scan(cell, S, CHOICES.values(), mon, log)
    times = {(r["mode"], r["PPS"]): r["median_ms"] for r in row["scan"]}
    row["best_pps"] = _winners({k: times[choice] for k, choice in CHOICES.items()})
    return row


def _mirror(schedule, warm, measure, mon, log, phase):
    rounds, gaps = [], []
    for group, thresholds in enumerate(COOL, 1):
        for order in schedule:
            wait = mon.cool(*thresholds)
            meter._warm(order, warm)
            runs = {k: measure(k) for k in order}
            rounds.append(dict(group=group, order=order, cooling_before_round_s=wait, runs=runs))
            log("factor_round", phase=phase, group=group, round=len(rounds), order=order,
                mean_sm_MHz={k: v["clock_summary"]["mean"] for k, v in runs.items()},
                ms_per_step={k: fmean(v["samples_ms"]) for k, v in runs.items()})
        means, clocks = {}, {}
        for key in schedule[0]:
            rows = [r["runs"][key] for r in rounds]
            means[key] = fmean(x for r in rows for x in r["samples_ms"])
            clocks[key] = fmean(x for r in rows for x in r["clocks_sm_MHz"])
        gap = 100 * (max(clocks.values()) / min(clocks.values()) - 1)
        gaps.append(gap)
        if gap <= 2:
            break
    return dict(rounds=rounds, ms_per_step=means, mean_sm_MHz=clocks,
                cumulative_clock_gaps_pct=gaps, clock_gap_pct=gap, passed=gap <= 2)


def _contrast(block, left, right):
    a, b = (block["ms_per_step"][k] for k in (left, right))
    deltas = [fmean(r["runs"][left]["samples_ms"]) - fmean(r["runs"][right]["samples_ms"])
              for r in block["rounds"]]
    return dict(left=left, right=right, round_delta_ms=deltas, delta_ms=fmean(deltas),
                latency_increase_pct=100*(a/b - 1), throughput_loss_pct=100*(1 - b/a))


def _paired_effect(block):
    return {str(p): _contrast(block, f"F{p}", f"T{p}") for p in PPS}


def _compare(result, m0):
    screen = result["screen"]
    iso = result["isolated"]["best_pps"]
    opt = result["best_e2e_pps"] = _winners(screen["ms_per_step"])
    clear = {("T" if r["paired"] else "F") + str(r["pps"]): r["clear_l2"]["median_ms"]
             for r in m0["scan"] if r["kernel"] == S + "_Cartesian_Hoisted"}
    win = m0["scan"][m0["selected_scan_indices"]["clear_l2"][M0_SHARED]]
    result["m0_clear_l2"] = dict(ms=clear, best_pps=_winners(clear),
                                 shared_winner_kernel=win["kernel"], shared_winner_pps=win["pps"])
    effects = result["paired_false_minus_true"] = _paired_effect(screen)
    base = effects[str(opt["T"])]["delta_ms"]
    result["interaction"] = dict(reference_pps=opt["T"], difference_in_differences_ms={
        p: v["delta_ms"]-base for p, v in effects.items()})
    result["isolated_selection_loss"] = {
        t: _contrast(screen, f"{t}{iso[t]}", f"{t}{opt[t]}") for t in "TF"}
    pairs = {f"paired_at_{p}": (f"F{p}", f"T{p}") for p in (opt["T"], iso["F"])}
    for t in "FT":
        if iso[t] != opt[t]:
            pairs[f"iso_vs_e2e_{t}"] = f"{t}{iso[t]}", f"{t}{opt[t]}"
    return pairs


def _decode(cell, result, m0, mon, log, save):
    variants = {}
    for key, choice in CHOICES.items():
        cell.capture(S, *choice)
        variants[key] = cell.graphs[S], cell.queries[S]

    def load(key):
        cell.choices[S] = CHOICES[key]
        cell.graphs[S], cell.queries[S] = variants[key]

    def warm(key):
        load(key)
        cell.warmup(S, seconds=WARM_SECONDS)

    def measure(key):
        load(key)
        return meter._decode(cell, S, mon)

    if "screen" not in result:
        order = list(CHOICES)
        screen = _mirror([order, order[::-1]], warm, measure, mon, log, "screen")
        job = meter._Replay(cell, S)
        result.update(pack_max_abs_err=pack_check(job), replay_max_abs_err=job.check(),
                      checked_dispatch=order[0], screen=screen)
        save()
    pairs = _compare(result, m0)
    confirmed = result.setdefault("confirmation", {})
    for name, (a, b) in pairs.items():
        if name in confirmed:
            continue
        mon.cool(74, 69)
        ab = [a, b]
        row = _mirror([ab, ab[::-1], ab[::-1], ab], warm, measure, mon, log, name)
        row.update(A=a, B=b, contrast=_contrast(row, a, b))
        confirmed[name] = row
        save()
    p, q = result["best_e2e_pps"]["T"], result["isolated"]["best_pps"]["F"]
    if p != q:
        result["interaction"]["confirmation_pps"] = q
        result["interaction"]["confirmed_difference_in_differences_ms"] = (
            confirmed[f"paired_at_{q}"]["contrast"]["delta_ms"] -
            confirmed[f"paired_at_{p}"]["contrast"]["delta_ms"])
    cell.graphs.clear()
    cell.choices.clear()


@triton.jit
def _stream(X, SUM, TILE: tl.constexpr):
    i = tl.program_id(0)
    values = tl.load(X + i * TILE + tl.arange(0, TILE))
    tl.store(SUM + i, tl.sum(values, axis=0))


def _interferer(cell, condition):
    if condition == "clean":
        return lambda i: None, {}
    if condition == "streaming_read":
        buf = torch.rand(128 * 2**20 // 4, device="cuda", dtype=torch.float32,
                         generator=torch.Generator(device="cuda").manual_seed(42))
        checksum = torch.empty(buf.numel() // 4096, device="cuda", dtype=torch.float32)
        return (lambda i: _stream[(checksum.numel(),)](buf, checksum, 4096),
                dict(read_bytes_per_layer=buf.numel()*4, checksum_bytes_per_layer=checksum.numel()*4))
    weights = []
    for layer in cell.engine.model.model.layers:
        a, m = layer.self_attn, layer.mlp
        weights.append([x.weight.T for x in (a.q_proj, a.k_proj, a.v_proj, a.o_proj,
                                             m.gate_proj, m.up_proj, m.down_proj)])
    inputs = {n: torch.ones((cell.b, n), device="cuda", dtype=torch.bfloat16)
              for n in {w.shape[0] for w in weights[0]}}
    outputs = {n: torch.empty((cell.b, n), device="cuda", dtype=torch.bfloat16)
               for n in {w.shape[1] for w in weights[0]}}

    def gemm(i):
        for w in weights[i]:
            torch.mm(inputs[w.shape[0]], w, out=outputs[w.shape[1]])

    return gemm, dict(mm_shapes_MKN=[[cell.b, *w.shape] for w in weights[0]])


def _probe(cell, condition, mon, log):
    after, info = _interferer(cell, condition)

    def stack(choice):
        for i, (q, layer) in enumerate(zip(cell.queries[S], cell.layers[S])):
            read(q, layer, cell.ids[False, 0], cell.active_len, cell.ws,
                 *choice, *cell.engine.options)
            after(i)

    graphs = {}
    for key, choice in CHOICES.items():
        stack(choice)
        graphs[key] = cell._graph(lambda: stack(choice), temporary=True)

    def measure(key):
        rec = {}
        with meter.window(mon, rec):
            cell.events[0].record()
            for i in range(32):
                graphs[key].replay()
                cell.events[i+1].record()
            cell.events[32].synchronize()
        rec["samples_ms"] = [cell.events[i].elapsed_time(cell.events[i+1]) for i in range(32)]
        return rec

    order = list(CHOICES)
    row = _mirror([order, order[::-1], order[::-1], order],
                  lambda k: _warm_graph(graphs[k]), measure, mon, log, condition)
    row.update(interferer=info, rank_pps=_ranks(row["ms_per_step"]),
               paired_false_minus_true=_paired_effect(row))
    return row


def _probe_summary(result):
    probes = result["interference"]
    clean = probes["clean"]
    first_reversal = dict(T=None, F=None)
    first_amplification = dict.fromkeys(map(str, PPS))
    for name in CONDITIONS:
        row = probes[name]
        hits = {t: row["rank_pps"][t][0] == result["best_e2e_pps"][t] for t in "TF"}
        row.update(e2e_optimum_hit=hits, hit_fraction=fmean(hits.values()))
        for t in "TF":
            if first_reversal[t] is None and row["rank_pps"][t] != clean["rank_pps"][t]:
                first_reversal[t] = name
        for p, effect in row["paired_false_minus_true"].items():
            base = clean["paired_false_minus_true"][p]["delta_ms"]
            effect["signed_amplification_vs_clean"] = effect["delta_ms"]/base if base else None
            if first_amplification[p] is None and abs(effect["delta_ms"]) > abs(base):
                first_amplification[p] = name
    result["first_pps_rank_reversal_vs_clean"] = first_reversal
    result["first_abs_paired_delta_increase_vs_clean"] = first_amplification


@torch.inference_mode()
def run(engine, books, model, m0_row, result, mon, log, save):
    n, b = POINTS[model]
    result.update(table=S, kernel="Cartesian_Hoisted", context=n, batch=b,
                  paired={"T": True, "F": False}, PPS=list(PPS))
    mon.reset_peak()
    cell = build(engine, books[:b], n, b, "S", mon)
    if "isolated" not in result:
        result["isolated"] = _isolated(cell, mon, log)
        save()
    _decode(cell, result, m0_row, mon, log, save)
    if model == "llama":
        probes = result.setdefault("interference", {})
        cell.prepare_tune(S)
        for name in CONDITIONS:
            if name not in probes:
                probes[name] = _probe(cell, name, mon, log)
                save()
        _probe_summary(result)
    blocks = [result["isolated"], result["screen"], *result["confirmation"].values(),
              *result.get("interference", {}).values()]
    result["passed"] = all(row["passed"] for row in blocks)
    log("factor_complete", model=model, passed=result["passed"])
    save()
