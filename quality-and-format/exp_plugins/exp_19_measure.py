"""EXP-19 blind scans and mirrored E2E measurements on one resident U table."""
from functools import partial
from random import Random
from statistics import fmean, median
from time import perf_counter

import torch

import exp_16_measure as meter
from exp_16_kernels import read
from exp_16_measure import PPS, U, WARM_SECONDS
from exp_17_measure import _warm_graph, _warm_tune
from exp_18_factor import _interferer


FAMILIES = ("Cartesian_Hoisted", "Factored_Hoisted", "Split")
CANDIDATES = {f"{family}/{p}": (f"{U}_{family}", p) for family in FAMILIES for p in PPS}


def _rank(times):
    return sorted((key for key in CANDIDATES if key in times), key=times.__getitem__)


def _isolated(cell, mon, log):
    # Match the EXP-17 pre-shuffle enumeration (outer PPS, inner kernel).
    order = [f"{family}/{p}" for p in PPS for family in FAMILIES]
    Random(42).shuffle(order)
    groups = []
    for threshold, target in ((78, 73), (69, 64)):
        wait = mon.cool(threshold, target)
        cell.prepare_tune(U)
        _warm_tune(cell, U)
        results = {}
        for key in order:
            rec = results[key] = {}
            samples = cell.tune(U, *CANDIDATES[key], measure=meter.window(mon, rec))
            rec.update(samples_ms=samples, median_ms=median(samples))
        half = len(order)//2
        early = max(results[k]["clock_summary"]["max"] for k in order[:half])
        late = min(results[k]["clock_summary"]["min"] for k in order[half:])
        drop = 100*(1 - late/early)
        group = dict(group=len(groups)+1, order=order, cooling_s=wait, cooling_C=[threshold, target],
                     runs=results, ms_per_step={k: r["median_ms"] for k, r in results.items()},
                     passed=drop <= 2, late_drop_pct=drop)
        log("isolated_scan", group=group["group"], late_drop_pct=drop, ms_per_step=group["ms_per_step"],
            clocks_sm_MHz={k:r["clock_summary"] for k,r in results.items()})
        groups.append(group)
        if group["passed"]:
            break
    return dict(groups[-1], rejected_groups=groups[:-1])


def _mirror(schedule, warm, measure, mon, log, phase, thresholds, gate):
    groups = []
    for i in range(3):
        low = thresholds if i == 0 else (69, 64)
        rounds = []
        for order in schedule:
            wait = mon.cool(*low)
            warm(order[0])
            runs = {key: measure(key) for key in order}
            means = {key:fmean(r["samples_ms"]) for key,r in runs.items()}
            rounds.append(dict(order=order, runs=runs, ms_per_step=means, cooling_s=wait))
            log("round", phase=phase, group=i+1, round=len(rounds), order=order, ms_per_step=means,
                clocks_sm_MHz={k:r["clock_summary"] for k,r in runs.items()},
                mean_power_W={k:fmean(r["power_W"]) for k,r in runs.items()},
                throttle_masks={k:sorted(set(r["clocks_throttle_reasons"])) for k,r in runs.items()})
        clocks, times = {}, {}
        for key in schedule[0]:
            clocks[key] = fmean(v for r in rounds for v in r["runs"][key]["clocks_sm_MHz"])
            times[key] = fmean(r["ms_per_step"][key] for r in rounds)
        gap = 100*(max(clocks.values())/min(clocks.values())-1)
        group = dict(group=i+1, rounds=rounds, ms_per_step=times, mean_sm_MHz=clocks,
                     clock_gap_pct=gap, passed=gap <= gate, gate_pct=gate, cooling_C=list(low))
        groups.append(group)
        log("group", phase=phase, group=i+1, clock_gap_pct=gap, passed=group["passed"])
        if group["passed"]:
            break
    return dict(groups[-1], rejected_groups=groups[:-1])


def _probe(cell, mon, log):
    # Always construct the same first-step Q on both a fresh run and a resumed scan.
    cell.prepare_tune(U)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    mon.reset_peak()
    base_bytes = mon.peak
    base_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    after, info = _interferer(cell, "gemm")

    def stack(choice):
        for i, (q, layer) in enumerate(zip(cell.queries[U], cell.layers[U], strict=True)):
            read(q, layer, cell.ids[False, 0], cell.active_len, cell.ws, *choice, *cell.engine.options)
            after(i)

    graphs = {}
    for key, choice in CANDIDATES.items():
        stack(choice)
        graphs[key] = cell._graph(partial(stack, choice), temporary=True)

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

    order = list(CANDIDATES)
    block = _mirror([order, order[::-1]], lambda key: _warm_graph(graphs[key]), measure,
                    mon, log, "gemm", (74, 69), 2.0)
    torch.cuda.synchronize()
    mon.point()
    block.update(interferer=info, probe_base_device_bytes=base_bytes,
                 probe_extra_vram_bytes=mon.peak-base_bytes,
                 probe_extra_allocated_bytes=torch.cuda.max_memory_allocated()-base_alloc)
    graphs.clear()
    return block


def _check_packed(cell):
    # The final seg1 active row aliases the original seg0 recent row. Verify seg1
    # first and then restore the saved recent row, just as in EXP-18 pack_check.
    second = cell._verify(U, 1)
    for layer, previous in zip(cell.layers[U], cell.recent[U], strict=True):
        layer.dense[cell.b:2*cell.b].copy_(previous, non_blocking=True)
    first = cell._verify(U, 0)
    if first != 0.0 or second != 0.0:
        raise ValueError(f"Kill: U pack errors for both seals {first}, {second}")
    return max(first, second)


def _all_seals(block):
    return [v["seal_count"] for group in [*block["rejected_groups"], block]
            for r in group["rounds"] for v in r["runs"].values()]


def _e2e(cell, row, mon, log, save):
    union = list(dict.fromkeys([*(f"Cartesian_Hoisted/{p}" for p in PPS),
                                *row["Iso_Top2"], *row["Probe_Top2"]]))
    start = perf_counter()
    graphs = {}
    for key in union:
        cell.capture(U, *CANDIDATES[key])
        graphs[key] = cell.graphs[U]

    def select(key):
        cell.graphs[U], cell.choices[U] = graphs[key], CANDIDATES[key]

    def warm(key):
        select(key)
        cell.warmup(U, seconds=WARM_SECONDS)

    def measure(key):
        select(key)
        rec = {}
        rec.update(cell.run(U, measure=meter.window(mon, rec)))
        if rec["seal_count"] != 2:
            raise ValueError(f"Kill: {key} seal_count={rec['seal_count']}")
        return rec

    if "screen" not in row:
        cooling = (69, 64) if cell.b == 16 else (74, 69)
        screen = _mirror([union, union[::-1]], warm, measure, mon, log, "e2e_screen", cooling, 0.5)
        row.update(e2e_union_wall_s=perf_counter()-start, union=union, screen=screen,
                   Oracle_Best=_rank(screen["ms_per_step"])[0],
                   pack_max_abs_err=_check_packed(cell))
        save()
    iso, probe, oracle = row["Iso_Best"], row["Probe_Best"], row["Oracle_Best"]
    blocks = row.setdefault("confirmation", [])
    checked = {frozenset((rec["A"],rec["B"])) for rec in blocks}
    for a,b in ((iso, probe), (probe, oracle), (iso, oracle)):
        key = frozenset((a,b))
        if a == b or key in checked:
            continue
        pair = [a,b]
        block = _mirror([pair,pair[::-1],pair[::-1],pair], warm, measure, mon, log,
                        f"confirm {a} vs {b}", (74,69), 0.5)
        block.update(A=a, B=b, pack_max_abs_err=_check_packed(cell))
        blocks.append(block)
        checked.add(key)
        save()
    row["seal_counts"] = [n for block in [row["screen"], *blocks] for n in _all_seals(block)]
    if set(row["seal_counts"]) != {2}:
        raise ValueError("Kill: unexpected E2E seal counts")
    row["seal_count"] = 2
    cell.graphs.clear()
    cell.choices.clear()
    graphs.clear()


@torch.inference_mode()
def run(cell, row, mon, log, save):
    if "isolated" not in row:
        start = perf_counter()
        block = _isolated(cell, mon, log)
        rank = _rank(block["ms_per_step"])
        row.update(isolated=block, isolated_wall_s=perf_counter()-start, Iso_Best=rank[0], Iso_Top2=rank[:2])
        save()
    if "probe" not in row:
        start = perf_counter()
        block = _probe(cell, mon, log)
        torch.cuda.empty_cache()
        rank = _rank(block["ms_per_step"])
        row.update(probe=block, probe_wall_s=perf_counter()-start, Probe_Best=rank[0], Probe_Top2=rank[:2],
                   probe_extra_vram_bytes=block["probe_extra_vram_bytes"])
        save()
    log("blind_selections", Iso_Top2=row["Iso_Top2"], Probe_Top2=row["Probe_Top2"])
    _e2e(cell, row, mon, log, save)
