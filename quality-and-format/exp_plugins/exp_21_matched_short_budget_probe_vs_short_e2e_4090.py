"""EXP-21. Run on one allocated RTX 4090, with a fresh output and Triton cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


EXP21 = "EXP-21_matched_short_budget_probe_vs_short_e2e_4090"
FROZEN21 = {
    "exp_16_kernels.py": "275149c5d0d59c98dcbd9258845ccedd0b69d54e812d2a9e78485a7d6ef5bb00",
    "exp15_bundle.json": "99ec015cd1e76ed40fedeb0856fadf430811340290b62502f27f6e3f04785d53",
    "exp_18_factor.py": "c1376a2ef11fb5a9f96c5aceca886132f038acd0ea8b0debb222ff0b79b1400b",
    "exp_19_measure.py": "19a6e86b029a9c3c4d0333fcf871776ad3e45dedf6ed93a240c297f8f3abbb20",
}
HISTORY21 = {
    "exp19": "0efd687031335e133ebc730e4936f023d06bd64786c1836d0354565f91cf4fca",
    "exp20": "537e5f0f15ba6763b6ae4d91b80f22bb8efc2bf139a456816c1fb973031d1423",
}
TIME_LIMIT21 = 1500


def _sha21(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _freeze21(args):
    frozen = {name: _sha21(args.bundle if name == "exp15_bundle.json" else args.plugins / name)
              for name in FROZEN21}
    history = {name: _sha21(getattr(args, name)) for name in HISTORY21}
    if frozen != FROZEN21 or history != HISTORY21:
        raise ValueError(f"Frozen input mismatch: {frozen}, {history}")
    return frozen, history


def _read21(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write21(path, content):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def _save_json21(path, obj):
    _write21(path, json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


def _hardware21():
    import torch
    import transformers
    import triton
    import exp_16_run as base

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one allocated GPU")
    prop = torch.cuda.get_device_properties(0)
    if (prop.name, prop.major, prop.minor) != ("NVIDIA GeForce RTX 4090", 8, 9):
        raise RuntimeError(f"Expected RTX 4090, received {prop.name}")
    uuid = "GPU-" + str(prop.uuid).removeprefix("GPU-")
    driver = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    cap = int(23.5 * 2**30)
    torch.cuda.set_per_process_memory_fraction((cap - 640 * 2**20) / prop.total_memory)
    return dict(uuid=uuid, name=prop.name, sm=89, memory_bytes=prop.total_memory, cap_bytes=cap,
                driver=driver, cuda=torch.version.cuda, torch=str(torch.__version__),
                triton=triton.__version__, transformers=transformers.__version__,
                python=platform.python_version(), os=platform.platform(), cudnn=torch.backends.cudnn.version(),
                slurm_job=os.environ.get("SLURM_JOB_ID"), host=platform.node(), **base.bandwidth())


def _worker21(args):
    import yaml
    import exp_16_measure as meter
    import exp_16_run as base
    import exp_18_run as portable
    from exp_19_gemm_probe_heldout_validation_4090 import Log
    from exp_20_rebuttal_closure_short_e2e_microarch_and_cross_arch import Monitor

    config_path = args.out / "config.yaml"
    metric_path = args.out / "metrics.json"
    cfg = yaml.safe_load(config_path.read_text())
    hw = _hardware21()
    if "hardware" in cfg and cfg["hardware"] != hw:
        raise RuntimeError("Device or software changed between workers")
    cfg["hardware"] = hw
    bundle = _read21(args.bundle)
    data = _read21(metric_path)
    history_cells = _read21(args.exp19)["cells"]
    meter.window = portable.window
    log = Log(args.out / "diag.log")
    mon = Monitor(hw, log, cloud=False)
    try:
        loader = None
        if args.worker == "real":
            manifest = _read21(args.manifest)
            paths = {model: entry["path"] for model, entry in manifest.items()}
            def loader(model):
                return base.engine_for(model, paths, bundle, hw["cap_bytes"])
        def save():
            _save_json21(metric_path, data)
        stats = run21_phase(args.worker, bundle, history_cells, data["cells"], mon, log, save,
                            load_model=loader, confirmations=data["outside_union_confirmation"])
        cfg["phases"][args.worker] = stats
        save()
        _write21(config_path, yaml.safe_dump(cfg, sort_keys=False))
    except Exception as exc:
        log("failure", phase=args.worker, error=repr(exc))
        raise
    finally:
        mon.stop()
        log.file.close()


def _supplement21(args, start):
    import yaml
    import exp_16_measure as meter
    import exp_18_run as portable
    from exp_19_gemm_probe_heldout_validation_4090 import Log
    from exp_20_rebuttal_closure_short_e2e_microarch_and_cross_arch import Monitor

    config_path = args.out / "config.yaml"
    metric_path = args.out / "metrics.json"
    cfg = yaml.safe_load(config_path.read_text())
    if "warm_16k_k4" in cfg["phases"]:
        raise RuntimeError("The two supplemental warm rechecks are already recorded")
    remaining = TIME_LIMIT21 - cfg["total_wall_s"]
    if remaining <= 0:
        raise TimeoutError("No GPU wall budget remains for the supplemental rechecks")
    import signal
    signal.setitimer(signal.ITIMER_REAL, remaining)
    hw = _hardware21()
    if any(hw[key] != cfg["hardware"][key] for key in ("uuid", "name", "driver", "torch", "triton", "cuda")):
        raise RuntimeError("The supplemental worker requires the same GPU and software as the main job")
    data = _read21(metric_path)
    log = Log(args.out / "diag.log")
    meter.window = portable.window
    mon = Monitor(hw, log, cloud=False)
    try:
        def save():
            _save_json21(metric_path, data)
        stats = run_extra21(_read21(args.bundle), _read21(args.exp19)["cells"], data["cells"], mon, log, save)
        if stats["worker_pid"] in {phase["worker_pid"] for phase in cfg["phases"].values()}:
            raise RuntimeError("Supplemental worker process identity is ambiguous")
        stats.update(process_wall_s=time.monotonic() - start, hardware=hw,
                     plugin_sha256=_sha21(Path(__file__)))
        cfg["phases"]["warm_16k_k4"] = stats
        cfg["main_wall_s"] = cfg["total_wall_s"]
        cfg["total_wall_s"] += stats["process_wall_s"]
        cfg["supplemental_warm_jit_recheck"] = dict(K=4, cells=["qwen/16384/4", "mistral/16384/4"],
                                                   cache="reuse main job cache in a new weight-free worker")
        _write21(config_path, yaml.safe_dump(cfg, sort_keys=False))
    finally:
        mon.stop()
        log.file.close()


def main21():
    here = Path(__file__).resolve().parent
    repo = here.parent
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plugins", type=Path, default=here)
    cli.add_argument("--bundle", type=Path, default=repo / "exp15_bundle.json")
    cli.add_argument("--exp19", type=Path, default=repo / "runs/EXP-19_gemm_probe_heldout_validation_4090/metrics.json")
    cli.add_argument("--exp20", type=Path, default=repo / "runs/EXP-20_rebuttal_closure_short_e2e_microarch_and_cross_arch/part_1_4090_short_e2e_and_synth/metrics.json")
    cli.add_argument("--manifest", type=Path, default=Path("manifest.json"))
    cli.add_argument("--out", type=Path, default=repo / "runs" / EXP21)
    cli.add_argument("--summarize-only", action="store_true",
                     help="Verify and summarize an existing pair of completed GPU phases on CPU")
    cli.add_argument("--supplement-k4-warm", action="store_true",
                     help="Run the authorized #5/#6 K=4 hot rechecks on the same GPU and cache")
    cli.add_argument("--worker", choices=["synth", "real"], help=argparse.SUPPRESS)
    args = cli.parse_args()
    start = time.monotonic()
    frozen, history = _freeze21(args)
    sys.path.insert(0, str(args.plugins.resolve()))
    if args.worker:
        _worker21(args)
        return
    if args.supplement_k4_warm:
        _supplement21(args, start)
        _freeze21(args)
        _finalize21(args, frozen, _read21(args.exp19)["cells"])
        return

    import yaml
    bundle = _read21(args.bundle)
    dataset = _read21(args.exp19)["cells"]
    labels = ["qwen/4096/4", "mistral/4096/4", "qwen3/4096/16", "llama/4096/16",
              "qwen/16384/4", "mistral/16384/4"]
    if set(labels) != set(dataset) or bundle["test_split_touched"] or bundle["budget"] != "3.000":
        raise ValueError("Unexpected frozen data")
    if args.summarize_only:
        _finalize21(args, frozen, dataset)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    config_path = args.out / "config.yaml"
    metric_path = args.out / "metrics.json"
    cfg = dict(experiment=EXP21, frozen_sha256=frozen, history_sha256=history,
               plugin_sha256=_sha21(Path(__file__)), seed=42, allocation="Unconstrained",
               budget_bpe="3.000", PAIRED=False, W=1, L_page=128, dtype="bfloat16",
               allow_bf16_reduced_precision_reduction=True, split=bundle["split"],
               models={model: bundle["models"][model] for model in ("qwen", "mistral", "qwen3", "llama")},
               lut_source=bundle["lut_source"], test_split_touched=False, book0_rerun=False,
               cloud_rented=False, K=[4, 16], skip=1, rounds=["forward", "reverse"],
               warm_seconds=0.35, pre_arm_max_C=69, within_arm_cooling_C=[74, 69],
               nvml_poll_ms=10, clock_gate_pct=2.0, max_groups=3, hard_limit_s=TIME_LIMIT21,
               families=["Cartesian_Hoisted", "Factored_Hoisted", "Split"], PPS=[1, 2, 4, 8],
               arm_order={key: (["short_e2e", "real_probe"] if i % 2 else ["real_probe", "short_e2e"])
                          for i, key in enumerate(labels)}, warm_jit_recheck=labels[:2],
               confirmation=dict(steps=256, seals=2, rounds=["AB", "BA", "BA", "AB"], clock_gate_pct=0.5,
                                 groups=1, pack_max_abs_err=0.0),
               first_round="zero incremental GPU work", historical_K32="timed steps matched only",
               phases={}, decision="Incomplete")
    _write21(config_path, yaml.safe_dump(cfg, sort_keys=False))
    _save_json21(metric_path, {"cells": {}, "outside_union_confirmation": {}})
    for phase in ("synth", "real"):
        phase_start = time.monotonic()
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:], "--worker", phase],
                       check=True, timeout=TIME_LIMIT21 - (phase_start - start))
        cfg = yaml.safe_load(config_path.read_text())
        cfg["phases"][phase]["process_wall_s"] = time.monotonic() - phase_start
        _write21(config_path, yaml.safe_dump(cfg, sort_keys=False))
    cfg["total_wall_s"] = time.monotonic() - start
    _write21(config_path, yaml.safe_dump(cfg, sort_keys=False))
    _freeze21(args)
    _finalize21(args, frozen, dataset)


def _accounted_wall21(cfg):
    """Record completed Slurm allocations, including the gap between the two jobs."""
    from datetime import datetime
    from shutil import which
    jobs = [cfg["hardware"].get("slurm_job")]
    if "warm_16k_k4" in cfg["phases"]:
        jobs.append(cfg["phases"]["warm_16k_k4"]["hardware"].get("slurm_job"))
    if not all(jobs) or not which("sacct"):
        return
    result = subprocess.run(["sacct", "-nXP", "-j", ",".join(jobs), "-o",
                             "JobIDRaw,State,Start,End,ElapsedRaw,ExitCode"],
                            text=True, capture_output=True, timeout=10)
    completed = {}
    for line in result.stdout.splitlines():
        job, state, start, end, seconds, exit_code = line.split("|")
        if job in jobs and state == "COMPLETED" and exit_code == "0:0":
            completed[job] = dict(start=start, end=end, elapsed_s=int(seconds), exit_code=exit_code)
    if set(completed) == set(jobs):
        span = (max(datetime.fromisoformat(r["end"]) for r in completed.values())
                - min(datetime.fromisoformat(r["start"]) for r in completed.values())).total_seconds()
        if span > TIME_LIMIT21:
            raise TimeoutError("First job start to last job exit exceeded the EXP-21 hard limit")
        cfg["slurm_accounting"] = dict(jobs=completed, allocated_wall_s=sum(r["elapsed_s"] for r in completed.values()),
                                       first_start_to_last_end_s=span)


def _finalize21(args, frozen, dataset):
    import yaml
    config_path = args.out / "config.yaml"
    metric_path = args.out / "metrics.json"
    cfg = yaml.safe_load(config_path.read_text())
    data = _read21(metric_path)
    if cfg["total_wall_s"] > TIME_LIMIT21:
        raise TimeoutError("EXP-21 total GPU wall limit exceeded")
    synth, real = (cfg["phases"][name] for name in ("synth", "real"))
    if (synth["worker_pid"] == real["worker_pid"] or synth["prefill_count"] != 0
            or synth["real_weights_loaded"] or real["prefill_count"] != 6 or not real["real_weights_loaded"]):
        raise ValueError("Phase isolation or prefill count failed")
    result = build_exp21_summary(data["cells"], {"cells": dataset}, _read21(args.exp20),
                                 data["outside_union_confirmation"], frozen == FROZEN21)
    data.update(result)
    reconcile_jit21(data)
    if "warm_16k_k4" in cfg["phases"]:
        extra = cfg["phases"]["warm_16k_k4"]
        if (extra["real_weights_loaded"] or extra["prefill_count"] or
                extra["hardware"]["uuid"] != cfg["hardware"]["uuid"] or
                len({phase["worker_pid"] for phase in cfg["phases"].values()}) != 3 or
                any(table["paired_synth_warm_vs_short_incl"]["eligible_cells"] != 6
                    for key, table in data["matched_budget_summary"].items() if key != "K32_matched")):
            raise ValueError("Supplemental isolation, GPU identity, or hot-JIT coverage failed")
        data["self_checks"]["hot_jit_coverage"] = True
    data["self_checks"].update(phase_isolation=True, six_shared_prefills=True, within_wall_limit=True)
    _accounted_wall21(cfg)
    cfg.update(self_checks=data["self_checks"], preregistration=data["preregistration"],
               decision=data["preregistration"]["decision"],
               summary_plugin_sha256=_sha21(Path(__file__)),
               measurement_plugin_sha256=cfg["plugin_sha256"],
               preregistered_thresholds=dict(min_hits=5, max_cell_regret_pct=0.10, k16_min_joint_wins=5,
                       k16_min_median_speedup_per_scope=1.15, k16_synth_min_wins=6,
                       k4_hot_synth_max_seconds=4.5, k4_min_median_speedup_incl=2.0,
                       k4_min_real_wins_excl=5, pivot_real_excl_wins_below=4),
               effective_defaults=dict(unmirrored="first chronological forward round",
                   median_speedup="median of per-cell Short-E2E/Probe wall-time ratios",
                   nvml_counts="window endpoints plus periodic samples; periodic counts also reported",
                   hot_jit="zero new Triton cubins in a per-job cache; use same-process rechecks where available",
                   device="one locally scheduled RTX 4090; actual UUID recorded"))
    _save_json21(metric_path, data)
    _write21(config_path, yaml.safe_dump(cfg, sort_keys=False))


def _probe_state21(resident, method):
    """Derive frozen first-token queries on private BF16 pages without resetting the resident cell."""
    from copy import copy
    import torch

    probe = copy(resident)
    layers = []
    for source in resident.layers[method]:
        layer = copy(source)
        layer.dense = source.dense.clone()
        layers.append(layer)
    probe.layers = {method: layers}
    probe.token = resident.tail[method][0, :, None].contiguous().clone()
    probe.pos = torch.full_like(resident.pos, resident.length - 256)
    probe.active_len = torch.ones_like(resident.active_len)
    probe.out = torch.empty_like(resident.out)
    queries = []
    probe._step(method, method + "_Cartesian_Hoisted", 1, 0, queries)
    probe.queries = {method: queries}
    return probe


def _measure_arm21(arm, k, model, length, batch, bundle, ref19, mon, log, resident, prefill):
    from collections import defaultdict
    from functools import partial
    from statistics import fmean
    from time import perf_counter
    import torch
    from exp_16_kernels import read
    from exp_16_measure import U
    from exp_17_measure import _warm_graph
    from exp_18_factor import _interferer
    from exp_18_run import window
    from exp_19_measure import CANDIDATES
    from exp_20_short import _Synthetic, _time_call

    synthetic = arm in ("synth", "synth_warm_jit")
    short = arm == "short_e2e"
    if k not in (4, 16) or not (synthetic or short or arm == "real_probe"):
        raise ValueError((arm, k))
    if (resident is None) != synthetic or (synthetic and prefill != 0):
        raise ValueError("Invalid resident state for this arm")
    if synthetic:
        import gc
        if any(any(c.__name__ == "PreTrainedModel" and c.__module__.startswith("transformers")
                   for c in type(obj).__mro__) for obj in gc.get_objects()):
            raise RuntimeError("Real pretrained model present in synthetic phase")

    # Sample fresh temperatures at both sides of entry. Only this forced
    # cooldown is excluded. Any cooldown after graph preparation is charged.
    torch.cuda.synchronize()
    before = mon.point()[1]
    cool_start = perf_counter()
    entry = before
    while entry > 69:
        mon.cool(69, 69)
        entry = mon.point()[1]
    pre_cool = perf_counter() - cool_start
    mon.reset_peak()
    log("arm_entry", arm=arm, K=k, temperature_before_cooldown_C=before,
        temperature_start_C=entry, pre_arm_cooldown_s=pre_cool)
    start = perf_counter()
    costs = defaultdict(float)
    metadata = {}
    if synthetic:
        cell = _time_call(costs, "initial_state_s", _Synthetic, bundle, model, length, batch, U)
    elif short:
        cell = resident

        def prepare_short():
            cell.pool = torch.cuda.graph_pool_handle()
            cell._reset(U)

        _time_call(costs, "initial_state_s", prepare_short)
    else:
        cell = _time_call(costs, "initial_state_s", _probe_state21, resident, U)

    if short:
        def dispatch(choice):
            cell._step(U, *choice, 0)
        after = None
    else:
        after, interferer = _time_call(costs, "interferer_init_s", _interferer, cell, "gemm")
        reference_shapes = ref19["probe"]["interferer"]["mm_shapes_MKN"]
        if interferer["mm_shapes_MKN"] != reference_shapes:
            raise ValueError("Seven projection shapes differ from frozen EXP-19")
        queries = cell.queries if synthetic else cell.queries[U]
        layers = cell.layers if synthetic else cell.layers[U]
        ids = cell.ids if synthetic else cell.ids[False, 0]
        active = cell.active if synthetic else cell.active_len
        options = () if synthetic else cell.engine.options

        def dispatch(choice):
            for i, (query, layer) in enumerate(zip(queries, layers, strict=True)):
                read(query, layer, ids, active, cell.ws, *choice, *options)
                after(i)

        metadata.update(interferer=interferer, real_projection_shapes_verified=True,
                        real_weights_loaded=not synthetic, prefill=not synthetic,
                        candidate_kv_writebacks=0, candidate_resets=0)

    graphs = {}
    capture_start = perf_counter()
    for key, choice in CANDIDATES.items():
        dispatch(choice)
        graphs[key] = cell._graph(partial(dispatch, choice), temporary=not short)
    torch.cuda.synchronize()
    costs["graph_capture_s"] = perf_counter() - capture_start

    def replay(key, index):
        if short:
            cell.pos.fill_(length - 256 + index)
            cell.active_len.fill_(index + 1)
            cell.token.copy_(cell.tail[U][index, :, None])
        graphs[key].replay()

    def warm(key):
        if short:
            cell._reset(U)
        _warm_graph(graphs[key])

    def visit(key):
        if short:
            _time_call(costs, "reset_s", cell._reset, U)
        events = cell.events
        begin = perf_counter()
        events[0].record()
        # Short's prefix reset already installed step-zero position, active
        # length, and token. This is the same first replay as EXP-20.
        graphs[key].replay()
        events[1].record()
        events[1].synchronize()
        skip_wall = perf_counter() - begin
        skip_ms = events[0].elapsed_time(events[1])
        costs["skip_step_s"] += skip_wall
        rec = dict(skip_steps=1, skip_step_ms=skip_ms, skip_step_wall_s=skip_wall, seal_count=0)
        begin = perf_counter()
        with window(mon, rec):
            events[0].record()
            for i in range(1, k + 1):
                replay(key, i)
                events[i].record()
            events[k].synchronize()
        visit_wall = perf_counter() - begin
        costs["candidate_visits_wall_s"] += visit_wall
        samples = [events[i].elapsed_time(events[i + 1]) for i in range(k)]
        rec.update(samples_ms=samples, measured_wall_s=visit_wall,
                   nvml_sample_count=len(rec["clocks_sm_MHz"]),
                   nvml_poll_sample_count=len(rec["clocks_sm_MHz"]) - 2,
                   skip_step_minus_measured_mean_us=1000 * (skip_ms - fmean(samples)))
        return rec

    order = list(CANDIDATES)
    groups = []
    first_wall = None
    for group_index in range(1, 4):
        rounds = []
        for round_index, keys in enumerate((order, order[::-1]), 1):
            before_round = mon.point()[1]
            wait = mon.cool(74, 69)
            costs["cooling_s"] += wait
            round_entry = mon.point()[1]
            _time_call(costs, "warmup_s", warm, keys[0])
            runs = {key: visit(key) for key in keys}
            if first_wall is None:
                first_wall = perf_counter() - start
            means = {key: fmean(r["samples_ms"]) for key, r in runs.items()}
            sm = {key: r["clock_summary"]["mean"] for key, r in runs.items()}
            counts = {key: r["nvml_sample_count"] for key, r in runs.items()}
            poll_counts = {key: r["nvml_poll_sample_count"] for key, r in runs.items()}
            round_gap = 100 * (max(sm.values()) / min(sm.values()) - 1)
            temps = [round_entry, mon.point()[1]]
            rounds.append(dict(order=keys, runs=runs, ms_per_step=means, cooling_s=wait,
                               mean_sm_MHz=sm, clock_gap_pct=round_gap, temperature_start_end_C=temps))
            log("round", arm=arm, K=k, group=group_index, round=round_index, order=keys,
                temperature_before_cooldown_C=before_round, temperature_start_end_C=temps,
                cooling_s=wait, pre_arm_cooldown_s=pre_cool, mean_sm_MHz=sm, clock_gap_pct=round_gap,
                nvml_sample_counts_by_candidate=counts, nvml_poll_counts_by_candidate=poll_counts,
                peak_bytes=mon.peak)
        sm = {key: fmean(v for r in rounds for v in r["runs"][key]["clocks_sm_MHz"]) for key in order}
        times = {key: fmean(r["ms_per_step"][key] for r in rounds) for key in order}
        counts = {key: sum(r["runs"][key]["nvml_sample_count"] for r in rounds) for key in order}
        poll_counts = {key: sum(r["runs"][key]["nvml_poll_sample_count"] for r in rounds) for key in order}
        gap = 100 * (max(sm.values()) / min(sm.values()) - 1)
        group = dict(group=group_index, rounds=rounds, ms_per_step=times, mean_sm_MHz=sm,
                     clock_gap_pct=gap, gate_pct=2.0, passed=gap <= 2.0, cooling_C=[74, 69],
                     nvml_sample_counts_by_candidate=counts, nvml_poll_counts_by_candidate=poll_counts)
        groups.append(group)
        log("group", arm=arm, K=k, group=group_index, clock_gap_pct=gap, passed=group["passed"],
            retry=not group["passed"] and group_index < 3, peak_bytes=mon.peak,
            nvml_sample_counts_by_candidate=counts)
        if group["passed"]:
            break

    # Match EXP-20's first chronological scan and include all paid attempts
    # in the wall breakdown even when a gate rejected the first group.
    first = groups[0]["rounds"][0]
    delta = {key: fmean(r["runs"][key]["skip_step_minus_measured_mean_us"] for r in group["rounds"])
             for key in order}
    cuda_by_key = {key: .001 * sum(sum(r["runs"][key]["samples_ms"]) for g in groups for r in g["rounds"])
                   for key in order}
    ranks = sorted(order, key=times.__getitem__)
    # Some closures keep the synthetic projections alive independently of cell.
    graphs.clear()
    if not short:
        del queries, layers, ids, active, after
    del cell
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    end_temp = mon.point()[1]
    total = perf_counter() - start
    components = ("initial_state_s", "interferer_init_s", "graph_capture_s", "warmup_s", "skip_step_s",
                  "reset_s", "cooling_s", "candidate_visits_wall_s")
    wall = {name: costs[name] for name in components}
    wall["other_wall_s"] = total - sum(wall.values())
    block = dict(group, **metadata, **wall)
    block.update(K=k, skip=1, seal_count=0, peak_bytes=mon.peak,
                 prefill_wall_s=prefill, pre_arm_cooldown_s=pre_cool, temperature_start_end_C=[entry, end_temp],
                 one_time_prep_s=wall["initial_state_s"] + wall["interferer_init_s"],
                 per_candidate_cuda_s=dict(by_candidate=cuda_by_key, mean=fmean(cuda_by_key.values()),
                                           total=sum(cuda_by_key.values())),
                 total_wall_excl_prefill_s=total, total_wall_incl_prefill_s=total + prefill,
                 first_round_wall_excl_prefill_s=first_wall, first_round_wall_incl_prefill_s=first_wall + prefill,
                 best=ranks[0], top2=ranks[:2], first_round_best=min(first["ms_per_step"], key=first["ms_per_step"].get),
                 first_round_ms_per_step=first["ms_per_step"], first_round_group=1,
                 first_round_clock_gap_pct=first["clock_gap_pct"], rejected_groups=groups[:-1],
                 skip_step_minus_measured_mean_us=delta, skip_step_minus_measured_mean_us_all=fmean(delta.values()))
    log("arm_done", arm=arm, K=k, passed=block["passed"], clock_gap_pct=gap,
        rejected_group_count=len(groups) - 1, temperature_start_end_C=block["temperature_start_end_C"],
        peak_bytes=mon.peak, best=ranks[0], total_wall_excl_prefill_s=total)
    return block


def measure_arm21(*, arm, k, model, length, batch, bundle, ref19, mon, log, cell=None, prefill_wall_s=0.0):
    import torch
    with torch.inference_mode():
        return _measure_arm21(arm, k, model, length, batch, bundle, ref19, mon, log, cell, prefill_wall_s)


def _verify_phase21_inputs(bundle, history_cells):
    from exp_20_short import CELLS, INTERMEDIATE, _matrix_shapes

    if (bundle["test_split_touched"] or not bundle["tokenizer_match"]
            or bundle["split"] != "EXP-11 Dev_Val PG-19" or bundle["budget"] != "3.000"):
        raise ValueError("Frozen PG-19 inputs do not match EXP-19")
    for label in CELLS:
        model, length, batch = label.split("/")
        length, batch = int(length), int(batch)
        ref, geom = history_cells[label], bundle["models"][model]
        heads, groups, dim = geom["shape"][2], geom["GQA"], geom["head_dim"]
        matrices = _matrix_shapes(heads * groups * dim, heads * dim, INTERMEDIATE[model])
        book_ids = [book["id"] for book in bundle["books"][model][:batch]]
        if (dim != 128 or groups != (7 if model == "qwen" else 4)
                or (ref["model"], ref["length"], ref["batch"]) != (model, length, batch)
                or ref["weight_revision"] != geom["revision"] or ref["book_ids"] != book_ids
                or ref["probe"]["interferer"]["mm_shapes_MKN"] != [[batch, k, n] for k, n in matrices]):
            raise ValueError(f"EXP-19 geometry, books or revision differ for {label}")


def _verify_real_layers21(engine, geom, archived_shapes):
    import torch

    blocks = engine.model.model.layers
    if ((len(blocks), engine.h, engine.g) != (geom["shape"][0], geom["shape"][2], geom["GQA"])):
        raise ValueError("Loaded attention geometry differs from the frozen bundle")
    for block in blocks:
        attn, mlp = block.self_attn, block.mlp
        projections = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj,
                       mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        for projection, (_, k, n) in zip(projections, archived_shapes, strict=True):
            if tuple(projection.weight.shape) != (n, k) or projection.weight.dtype != torch.bfloat16:
                raise ValueError("Loaded projection differs from the EXP-19 BF16 matrix")


def _check_weight_free21():
    import gc

    if any(any(c.__name__ == "PreTrainedModel" and c.__module__.startswith("transformers")
               for c in type(obj).__mro__) for obj in gc.get_objects()):
        raise ValueError("A pretrained model is resident in the synthetic subprocess")


def _confirm_once21(cell, winner, oracle, mon, log):
    """The only fresh oracle measurement allowed for a new candidate."""
    from statistics import fmean
    import torch
    import exp_16_measure as meter
    import exp_19_measure as heldout

    method = meter.U
    pair = [winner, oracle]
    if winner == oracle:
        raise ValueError("Confirmation requires two distinct candidates")
    graphs = {}
    rounds = []
    mon.reset_peak()
    mon.point()
    mon.cool(69, 69)
    entry_temperature = mon.point()[1]
    if entry_temperature > 69:
        raise RuntimeError("Confirmation pre-arm thermal gate failed")
    cell.pool = torch.cuda.graph_pool_handle()
    try:
        for key in pair:
            cell.capture(method, *heldout.CANDIDATES[key])
            graphs[key] = cell.graphs[method]

        for index, order in enumerate((pair, pair[::-1], pair[::-1], pair), start=1):
            mon.point()
            wait = mon.cool(74, 69)
            start_temperature = mon.point()[1]
            cell.graphs[method] = graphs[order[0]]
            cell.choices[method] = heldout.CANDIDATES[order[0]]
            cell.warmup(method, seconds=.35)
            runs = {}
            for key in order:
                cell.graphs[method] = graphs[key]
                cell.choices[method] = heldout.CANDIDATES[key]
                rec = {}
                rec.update(cell.run(method, measure=meter.window(mon, rec)))
                if rec["seal_count"] != 2 or len(rec["samples_ms"]) != 256:
                    raise ValueError("Unexpected full E2E confirmation step or seal count")
                runs[key] = rec
            round_means = {key: fmean(rec["samples_ms"]) for key, rec in runs.items()}
            clocks = {key: fmean(rec["clocks_sm_MHz"]) for key, rec in runs.items()}
            counts = {key: len(rec["clocks_sm_MHz"]) for key, rec in runs.items()}
            temperatures = [start_temperature, mon.point()[1]]
            gap = 100 * (max(clocks.values()) / min(clocks.values()) - 1)
            rounds.append(dict(order=order, runs=runs, ms_per_step=round_means, cooling_s=wait,
                               temperature_start_end_C=temperatures))
            log("confirm_round", group=1, round=index, order=order, winner=winner, oracle=oracle,
                cooling_s=wait, temperature_start_end_C=temperatures, mean_sm_MHz=clocks,
                clock_gap_pct=gap, nvml_sample_counts_by_candidate=counts, peak_bytes=mon.peak)
        clocks = {key: fmean(v for r in rounds for v in r["runs"][key]["clocks_sm_MHz"]) for key in pair}
        times = {key: fmean(r["ms_per_step"][key] for r in rounds) for key in pair}
        gap = 100 * (max(clocks.values()) / min(clocks.values()) - 1)
        err = heldout._check_packed(cell)
        counts = {key: sum(len(r["runs"][key]["clocks_sm_MHz"]) for r in rounds) for key in pair}
        result = dict(A=winner, B=oracle, group=1, rounds=rounds, rejected_groups=[],
                      ms_per_step=times, mean_sm_MHz=clocks, clock_gap_pct=gap, gate_pct=.5,
                      nvml_sample_counts_by_candidate=counts, seal_count=2, pack_max_abs_err=err,
                      passed=gap <= .5 and err == 0, peak_bytes=mon.peak)
        log("confirm_group", winner=winner, oracle=oracle, clock_gap_pct=gap, passed=result["passed"],
            pack_max_abs_err=err, seal_count=2, temperature_start_C=entry_temperature,
            nvml_sample_counts_by_candidate=counts, peak_bytes=mon.peak)
        return result
    finally:
        cell.graphs.clear()
        cell.choices.clear()
        graphs.clear()


def run21_phase(phase, bundle, history_cells, cells, mon, log, save, load_model=None, confirmations=None):
    """Run inside one fresh worker per phase, with the parent enforcing the common wall limit."""
    from functools import partial
    from pathlib import Path
    from time import perf_counter
    import os
    import random
    import torch
    from exp_16_run import clear
    from exp_18_matrix import build
    from exp_20_short import CELLS

    if phase not in ("synth", "real"):
        raise ValueError(f"Unsupported EXP-21 phase: {phase}")
    if phase == "real" and (load_model is None or confirmations is None):
        raise ValueError("Missing resident-model loader or confirmation output")
    if phase == "synth" and load_model is not None:
        raise ValueError("Synthetic worker must not receive a model loader")
    start = perf_counter()
    _verify_phase21_inputs(bundle, history_cells)
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    pid = os.getpid()
    log("phase_start", phase=phase, pid=pid)
    if phase == "synth":
        _check_weight_free21()
        cache_setting = os.environ.get("TRITON_CACHE_DIR")
        if not cache_setting:
            raise ValueError("Synthetic JIT diagnostics require a dedicated TRITON_CACHE_DIR")
        cache_dir = Path(cache_setting)
        def cached_binaries():
            return {str(p.relative_to(cache_dir)) for p in cache_dir.rglob("*.cubin")}
    jobs = list(enumerate(CELLS, 1))
    if phase == "synth":
        jobs += jobs[:2]
    prefill_count = 0
    with torch.inference_mode():
        for visit, (number, label) in enumerate(jobs):
            model, length, batch = label.split("/")
            length, batch = int(length), int(batch)
            ref = history_cells[label]
            row = cells.setdefault(label, {})
            log_cell = partial(log, phase=phase, cell=label, cell_number=number)
            recheck = visit >= len(CELLS)
            log_cell("cell_start", warm_jit_recheck=recheck, gqa=bundle["models"][model]["GQA"])
            cell = engine = None
            prefill = 0.0
            if phase == "synth":
                arms = ("synth_warm_jit" if recheck else "synth",)
            else:
                arms = ("real_probe", "short_e2e") if number % 2 else ("short_e2e", "real_probe")
                if any("synth" not in row.get(str(k), {}) or
                       (number <= 2 and "synth_warm_jit" not in row[str(k)]) for k in (4, 16)):
                    raise ValueError(f"Synthetic phase is incomplete for {label}")
                engine = load_model(model)
                _verify_real_layers21(engine, bundle["models"][model], ref["probe"]["interferer"]["mm_shapes_MKN"])
                torch.cuda.synchronize()
                before = perf_counter()
                cell = build(engine, bundle["books"][model], length, batch, "U", mon)
                torch.cuda.synchronize()
                prefill = perf_counter() - before
                prefill_count += 1
                log_cell("shared_prefill", prefill_wall_s=prefill, arm_order=list(arms),
                         book_ids=ref["book_ids"], revision=ref["weight_revision"], peak_bytes=mon.peak)
            for k in (4, 16):
                budget_row = row.setdefault(str(k), {})
                for arm in arms:
                    if arm in budget_row:
                        raise RuntimeError(f"Refusing to repeat a recorded arm: {label}, K={k}, {arm}")
                    if phase == "synth":
                        binaries_before = cached_binaries()
                    block = measure_arm21(arm=arm, k=k, model=model, length=length, batch=batch,
                                          bundle=bundle, ref19=ref, mon=mon, log=log_cell,
                                          cell=cell, prefill_wall_s=prefill)
                    if phase == "synth":
                        binaries_after = cached_binaries()
                        added = sorted(binaries_after - binaries_before)
                        cache_observation = dict(cubin_count_before=len(binaries_before),
                                                 cubin_count_after=len(binaries_after),
                                                 new_cubin_count=len(added), new_cubin_paths=added)
                        block["triton_cache"] = cache_observation
                        log_cell("triton_cache_delta", arm=arm, K=k, **cache_observation)
                        if block["interferer"]["mm_shapes_MKN"] != ref["probe"]["interferer"]["mm_shapes_MKN"]:
                            raise ValueError(f"Measured synthetic matrix shapes differ for {label}")
                        block.update(real_projection_shapes_verified=True, real_weights_loaded=False, prefill=False,
                                     worker_pid=pid, warm_jit_recheck=recheck)
                    else:
                        block.update(real_projection_shapes_verified=True, real_weights_loaded=True, worker_pid=pid)
                    budget_row[arm] = block
                    save()
            if phase == "real":
                outside = exp21_outside_winners(row, ref)
                fresh = confirmations.setdefault(label, {})
                for winner in sorted(outside):
                    if winner not in fresh:
                        fresh[winner] = _confirm_once21(cell, winner, ref["Oracle_Best"], mon, log_cell)
                        save()
            del cell, engine
            clear()
            log_cell("cell_done", warm_jit_recheck=recheck, peak_bytes=mon.maximum)
    if phase == "synth":
        _check_weight_free21()
    result = dict(elapsed_s=perf_counter() - start, peak_bytes=mon.maximum, worker_pid=pid,
                  real_weights_loaded=phase == "real", prefill_count=prefill_count,
                  warm_jit_recheck_cells=list(CELLS[:2]) if phase == "synth" else [])
    log("phase_done", phase=phase, **result)
    return result


from itertools import groupby
from math import isclose, isfinite
from statistics import correlation, fmean, median


EXP21_HELDOUT = ("qwen/4096/4", "mistral/4096/4", "qwen3/4096/16", "llama/4096/16",
                 "qwen/16384/4", "mistral/16384/4")
EXP21_ARMS = ("real_probe", "synth", "short_e2e")
EXP21_CANDIDATES = tuple(f"{family}/{p}" for family in ("Cartesian_Hoisted", "Factored_Hoisted", "Split")
                         for p in (1, 2, 4, 8))


def _exp21_first(block):
    first_group = (block["rejected_groups"] or [block])[0]
    return first_group["rounds"][0]["ms_per_step"]


def exp21_outside_winners(cell_budget_blocks, frozen19cell):
    winners = set()
    for arms in cell_budget_blocks.values():
        for block in arms.values():
            winners.add(min(block["ms_per_step"], key=block["ms_per_step"].get))
            first = _exp21_first(block)
            winners.add(min(first, key=first.get))
    return sorted(winners - set(frozen19cell["union"]))


def _exp21_rho(left, right):
    keys = sorted(left.keys() & right.keys())
    if len(keys) < 2:
        return None

    def ranks(times):
        out = {}
        for _, members in groupby(sorted(keys, key=times.get), times.get):
            tied = list(members)
            out.update(dict.fromkeys(tied, len(out) + (len(tied)-1)/2))
        return [out[key] for key in keys]

    a, b = ranks(left), ranks(right)
    return correlation(a, b) if len(set(a)) > 1 and len(set(b)) > 1 else None


def _exp21_score(times, ref, confirmations):
    ranking = sorted(EXP21_CANDIDATES, key=times.__getitem__)
    best, oracle = ranking[0], ref["Oracle_Best"]
    union_ms = ref["screen"]["ms_per_step"]
    if best in union_ms:
        source, judges = "exp19_union", union_ms
    else:
        source, judges = "outside_union_confirmation", confirmations[best]["ms_per_step"]
    diff = judges[best] - judges[oracle]
    return dict(best=best, top2=ranking[:2], hit=best == oracle, oracle=oracle,
                e2e_regret_us=1000 * diff, e2e_regret_pct=100 * diff / judges[oracle],
                e2e_source=source, rho_oracle_union=_exp21_rho(times, union_ms),
                rho_exp19_real_probe_12=_exp21_rho(times, ref["probe"]["ms_per_step"]))


def _exp21_compact(block, ref, pairs, wall_excl, prefill):
    first = _exp21_score(_exp21_first(block), ref, pairs)
    mirrored = _exp21_score(block["ms_per_step"], ref, pairs)
    return dict(mirrored=mirrored, unmirrored=first, prefill_wall_s=prefill,
                total_wall_excl_prefill_s=wall_excl, total_wall_incl_prefill_s=wall_excl+prefill,
                first_round_wall_excl_prefill_s=block.get("first_round_wall_excl_prefill_s"),
                first_round_wall_incl_prefill_s=block.get("first_round_wall_incl_prefill_s"),
                clock_gap_pct=block["clock_gap_pct"], passed=block["passed"])


def _exp21_check_arm(block, arm, k):
    candidates = set(EXP21_CANDIDATES)
    groups = [*block["rejected_groups"], block]
    ordered = list(EXP21_CANDIDATES)
    if not 1 <= len(groups) <= 3:
        raise ValueError("EXP-21 requires 1 to 3 measurement groups")
    for group in groups:
        rounds = group["rounds"]
        if len(rounds) != 2 or rounds[0]["order"] != ordered or rounds[1]["order"] != ordered[::-1]:
            raise ValueError("Incorrect mirror order")
        for r in rounds:
            if set(r["runs"]) != candidates:
                raise ValueError("Incorrect candidate coverage")
            for key, rec in r["runs"].items():
                samples = rec["samples_ms"]
                if (len(samples) != k or rec["skip_steps"] != 1 or rec["skip_step_ms"] <= 0
                        or any(not isfinite(x) or x <= 0 for x in [*samples, rec["skip_step_ms"]])
                        or not isclose(r["ms_per_step"][key], fmean(samples))
                        or (arm == "short_e2e" and rec["seal_count"] != 0)):
                    raise ValueError("Incorrect short-budget samples, skip or seal count")
        for key in candidates:
            if not isclose(group["ms_per_step"][key], fmean(r["ms_per_step"][key] for r in rounds)):
                raise ValueError("A candidate score differs from its raw two-round mean")
        if group["passed"] != (group["clock_gap_pct"] <= 2.0):
            raise ValueError("Inconsistent clock gate")
    if (any(g["passed"] for g in groups[:-1])
            or (not block["passed"] and len(groups) != 3)):
        raise ValueError("Incorrect clock-gate retry accounting")
    wall_components = ["one_time_prep_s", "graph_capture_s", "warmup_s", "skip_step_s", "reset_s",
                       "cooling_s", "candidate_visits_wall_s", "other_wall_s"]
    if (block["peak_bytes"] <= 0 or block["total_wall_excl_prefill_s"] <= 0
            or block["temperature_start_end_C"][0] > 69 or block["pre_arm_cooldown_s"] < 0
            or not isclose(block["total_wall_excl_prefill_s"], sum(block[key] for key in wall_components))
            or not isclose(block["total_wall_incl_prefill_s"],
                           block["total_wall_excl_prefill_s"] + block["prefill_wall_s"])
            or not isclose(block["first_round_wall_incl_prefill_s"],
                           block["first_round_wall_excl_prefill_s"] + block["prefill_wall_s"])
            or not isclose(block["one_time_prep_s"], block["initial_state_s"] + block["interferer_init_s"])
            or (arm != "short_e2e" and block["reset_s"] != 0)):
        raise ValueError("Inconsistent timing or memory accounting")
    if any(block["nvml_sample_counts_by_candidate"][key] != sum(len(r["runs"][key]["clocks_sm_MHz"])
                                                               for r in block["rounds"]) for key in candidates):
        raise ValueError("NVML sample count differs from the raw traces")
    if arm.startswith("synth") and (block["real_weights_loaded"] is not False or block["prefill"] is not False
                                    or block["real_projection_shapes_verified"] is not True
                                    or block["prefill_wall_s"] != 0):
        raise ValueError("Synthetic isolation/shape failure")


def _exp21_check_pairs(pairs, needed, oracle):
    if set(pairs) != set(needed):
        raise ValueError("Missing or unnecessary outside-union confirmations")
    for candidate, pair in pairs.items():
        if {pair["A"], pair["B"]} != {candidate, oracle} or pair["pack_max_abs_err"] != 0:
            raise ValueError("Confirmation candidate or packed-state mismatch")
        for group in [*pair["rejected_groups"], pair]:
            schedule = [[pair["A"], pair["B"]], [pair["B"], pair["A"]]]
            if [r["order"] for r in group["rounds"]] != [*schedule, *reversed(schedule)]:
                raise ValueError("Incorrect confirmation crossover order")
            for r in group["rounds"]:
                for rec in r["runs"].values():
                    if rec["seal_count"] != 2 or len(rec["samples_ms"]) != 256:
                        raise ValueError("Incorrect confirmation seals or sample count")


def _exp21_aggregate(rows):
    result = {}
    for arm in EXP21_ARMS:
        blocks = [r[arm] for r in rows.values()]
        result[arm] = dict(
            median_wall_excl_prefill_s=median(b["total_wall_excl_prefill_s"] for b in blocks),
            median_wall_incl_prefill_s=median(b["total_wall_incl_prefill_s"] for b in blocks),
            **{mode: dict(hits=sum(b[mode]["hit"] for b in blocks), n=len(blocks),
                          max_regret_pct=max(b[mode]["e2e_regret_pct"] for b in blocks),
                          max_regret_us=max(b[mode]["e2e_regret_us"] for b in blocks))
               for mode in ("mirrored", "unmirrored")})
    return result


def _exp21_paired(rows, arm, scope, warm=False):
    totals = f"total_wall_{scope}_prefill_s"
    baseline = [r["short_e2e"][totals] for r in rows.values()]
    chosen = [r["synth_warm_jit"] if warm and "synth_warm_jit" in r else r[arm] for r in rows.values()]
    speedups = [e / b[totals] for b, e in zip(chosen, baseline)]
    return dict(faster_cells=sum(x > 1.0 for x in speedups), median_speedup_x=median(speedups),
                median_wall_reduction_pct=median((1-1/x)*100 for x in speedups),
                speedup_x_by_cell=dict(zip(rows, speedups)))


def build_exp21_summary(cells, ref19, ref20, confirmations, frozen_hashes_passed):
    """Attach comparisons to the raw arms, then return JSON-ready tables and decision."""
    if not frozen_hashes_passed or set(cells) != set(EXP21_HELDOUT):
        raise ValueError("Incomplete cells or frozen hash mismatch")
    tables = {}
    for k in (4, 16, 32):
        historical = k == 32
        rows = {}
        for index, cell in enumerate(EXP21_HELDOUT):
            ref = ref19["cells"][cell]
            if set(ref["screen"]["ms_per_step"]) != set(ref["union"]):
                raise ValueError("Invalid frozen E2E union")
            if historical:
                old = ref20["A"][cell]
                pairs = old["outside_union_confirmation"]
                real, synth, short = ref["probe"], old["synth"], old["short_e2e"]["32"]
                inputs = {"real_probe": (real, ref["probe_wall_s"], ref["prefill_wall_s"]),
                          "short_e2e": (short, short["total_wall_excl_prefill_s"], short["prefill_wall_s"]),
                          "synth": (synth, synth["total_wall_excl_prefill_s"], 0.0)}
            else:
                blocks = cells[cell][str(k)]
                required = set(EXP21_ARMS) | ({"synth_warm_jit"} if index < 2 else set())
                allowed = required | ({"synth_warm_jit"} if k == 4 and index in (4, 5) else set())
                if not required <= set(blocks) <= allowed:
                    raise ValueError(f"Incomplete {cell} K={k} arms")
                pairs = confirmations.get(cell, {})
                if k == 4:
                    _exp21_check_pairs(pairs, exp21_outside_winners(cells[cell], ref), ref["Oracle_Best"])
                inputs = {arm: (b, b["total_wall_excl_prefill_s"], b["prefill_wall_s"]) for arm, b in blocks.items()}
                if (inputs["short_e2e"][2] != inputs["real_probe"][2] or inputs["short_e2e"][2] <= 0
                        or inputs["short_e2e"][2] != cells[cell]["4"]["short_e2e"]["prefill_wall_s"]):
                    raise ValueError("Real arms/budgets do not share the same prefill")
            row = rows[cell] = {}
            for arm, (b, wall, prefill) in inputs.items():
                if not historical:
                    _exp21_check_arm(b, arm, k)
                row[arm] = _exp21_compact(b, ref, pairs, wall, prefill)
                if not historical:
                    b.update(mirrored=row[arm]["mirrored"], unmirrored=row[arm]["unmirrored"])
        arm_skip = {"real_probe": 0 if historical else 1, "synth": 0 if historical else 1, "short_e2e": 1}
        table = tables[f"K{k}_matched"] = dict(
            effective_steps_per_candidate=2*k, rounds=2, skip_per_round=arm_skip,
            executed_steps_per_candidate={a: 2*(k+s) for a, s in arm_skip.items()},
            source="EXP-19 real probe; EXP-20 A synth and Short-E2E" if historical else "EXP-21",
            common_skip_and_entry_protocol=not historical, cells=rows, aggregate=_exp21_aggregate(rows))
        if historical:
            table["comparability"] = ("Matched timed steps only. Historical probes timed step zero; "
                                      "no uniform pre-arm cooldown or two-cell warm-JIT recheck was recorded.")
        else:
            table["paired_real_vs_short"] = {scope: _exp21_paired(rows,"real_probe",scope) for scope in ("excl","incl")}
            table["paired_synth_warm_vs_short_incl"] = _exp21_paired(rows,"synth","incl",warm=True)
    t4, t16 = tables["K4_matched"], tables["K16_matched"]
    accuracies = {f"K{k}_{arm}": table["aggregate"][arm]["mirrored"]
                  for k, table in ((4, t4), (16, t16)) for arm in ("real_probe", "synth")}
    accuracy_ok = all(v["hits"] >= 5 and v["max_regret_pct"] <= .10 for v in accuracies.values())
    comparison = t16["paired_real_vs_short"]
    joint_wins = sum(all(c["speedup_x_by_cell"][cell] > 1 for c in comparison.values()) for cell in EXP21_HELDOUT)
    hottest_wall = max(r.get("synth_warm_jit", r["synth"])["total_wall_excl_prefill_s"] for r in t4["cells"].values())
    pairs_ok = all(p["passed"] and p["clock_gap_pct"] <= .5 for pairs in confirmations.values() for p in pairs.values())
    gates = {k: all(b["passed"] for arms in table["cells"].values() for b in arms.values())
             for k, table in (("4", t4), ("16", t16))}
    checks = dict(frozen_hashes=bool(frozen_hashes_passed), coverage=True, isolation_shapes=True,
                  raw_steps_selection_and_timing=True, clock_gates=all(gates.values()), confirmation_gate=pairs_ok)
    criteria = dict(accuracy=accuracy_ok, k16_turnaround=(joint_wins >= 5
                    and all(c["median_speedup_x"] >= 1.15 for c in comparison.values())
                    and t16["paired_synth_warm_vs_short_incl"]["faster_cells"] == 6),
                    k4_fast=(hottest_wall <= 4.5 and t4["paired_synth_warm_vs_short_incl"]["median_speedup_x"] >= 2
                             and t4["paired_real_vs_short"]["excl"]["faster_cells"] >= 5),
                    clean_gate=all(checks.values()))
    k4_bad = any(b["mirrored"]["e2e_regret_pct"] > .10 for row in t4["cells"].values() for b in row.values())
    pivot = dict(k4_mirrored_regret_gt_0_1_pct=k4_bad, k4_clock_gate_failed=not gates["4"],
                 real_excl_wins_below_four_by_budget={f"K{k}": t["paired_real_vs_short"]["excl"]["faster_cells"] < 4
                                                      for k,t in ((4,t4), (16,t16))})
    decision = dict(decision="Go" if all(criteria.values()) and not k4_bad else "Pivot", go_criteria=criteria,
                    pivot_triggers=pivot, real_k16_joint_wins=joint_wins, max_synth_k4_warm_wall_s=hottest_wall,
                    k16_recommended_by_k4_trigger=k4_bad or not gates["4"])
    return dict(matched_budget_summary=tables, self_checks=checks, preregistration=decision)


def reconcile_jit21(data):
    """Reconcile the matched tables with the actual compiled binaries per arm."""
    from statistics import median

    def tri_and(values):
        values = list(values)
        return False if False in values else None if None in values else True

    def all_six(verdicts):
        return tri_and([*verdicts, True if len(verdicts) == 6 else None])

    tables = data["matched_budget_summary"]
    observed = {}
    for k in ("4", "16"):
        table = tables[f"K{k}_matched"]
        rows = table["cells"]
        if len(rows) != 6:
            raise ValueError("Warm-JIT reconciliation requires all six cell records")
        walls, ratios = {}, {}
        for cell, row in rows.items():
            arms = data["cells"][cell][k]
            tried = [a for a in ("synth_warm_jit", "synth") if a in arms]
            deltas = {a: arms[a].get("triton_cache", {}).get("new_cubin_count") for a in tried}
            source = next((a for a in tried if type(deltas[a]) is int and deltas[a] == 0), None)
            if source is not None:
                walls[cell] = arms[source]["total_wall_excl_prefill_s"]
                ratios[cell] = arms["short_e2e"]["total_wall_incl_prefill_s"] / walls[cell]
            row["verified_synth_warm"] = dict(
                source_arm=source, new_cubin_counts=deltas,
                total_wall_excl_prefill_s=walls.get(cell), short_incl_over_synth_warm_x=ratios.get(cell),
                raw_synth_wall_excl_prefill_s={a: arms[a]["total_wall_excl_prefill_s"] for a in tried},
                status="no_new_cubin" if source else (
                    "new_cubin" if all(type(v) is int and v > 0 for v in deltas.values()) else "missing_cache_evidence"))

        n = len(walls)
        med = median(ratios.values()) if n else None
        reductions = [(1 - 1/r)*100 for r in ratios.values()]
        reduction = median(reductions) if n else None
        wins = sum(r > 1 for r in ratios.values())
        matched = dict(
            eligible_cells=n, total_cells=6, missing_cells=[c for c in rows if c not in walls],
            eligible_faster_cells=wins, faster_cells=wins if n == 6 else None,
            median_speedup_x_observed=med, median_speedup_x=med if n == 6 else None,
            median_wall_reduction_pct_observed=reduction, median_wall_reduction_pct=reduction if n == 6 else None,
            speedup_x_by_cell={c: ratios.get(c) for c in rows},
            warm_wall_s_by_cell={c: walls.get(c) for c in rows},
            max_warm_wall_s_observed=max(walls.values(), default=None),
            max_warm_wall_s=max(walls.values()) if n == 6 else None,
            faster_all_six=all_six([r > 1 for r in ratios.values()]))
        table["paired_synth_warm_vs_short_incl"] = matched
        observed[k] = (walls, ratios)

    pre = data["preregistration"]
    go = pre["go_criteria"]
    t4, t16 = tables["K4_matched"], tables["K16_matched"]
    walls, ratios = observed["4"]
    if len(ratios) == 6:
        median_ok = median(ratios.values()) >= 2.0
    else:
        # The largest possible six-cell median uses unbounded speedups for every missing cell.
        max_median = median([*ratios.values(), *([float("inf")] * (6 - len(ratios)))])
        median_ok = False if max_median < 2.0 else None
    k4 = dict(synth_warm_all_six_within_4p5_s=all_six([w <= 4.5 for w in walls.values()]),
              synth_warm_six_cell_median_speedup_at_least_2x=median_ok,
              real_faster_excl_at_least_five=t4["paired_real_vs_short"]["excl"]["faster_cells"] >= 5)
    k16 = dict(real_joint_wins_at_least_five=pre["real_k16_joint_wins"] >= 5,
               real_median_speedup_excl_at_least_1p15x=t16["paired_real_vs_short"]["excl"]["median_speedup_x"] >= 1.15,
               real_median_speedup_incl_at_least_1p15x=t16["paired_real_vs_short"]["incl"]["median_speedup_x"] >= 1.15,
               synth_warm_faster_all_six=t16["paired_synth_warm_vs_short_incl"]["faster_all_six"])
    go.update(k4_fast=tri_and(k4.values()), k16_turnaround=tri_and(k16.values()))
    pre["go_subcriteria"] = dict(k4=k4, k16=k16)
    pre["max_synth_k4_warm_wall_s"] = t4["paired_synth_warm_vs_short_incl"]["max_warm_wall_s"]
    pre["max_synth_k4_warm_wall_s_observed"] = max(walls.values(), default=None)
    triggers = pre["pivot_triggers"]
    pivoted = (triggers["k4_mirrored_regret_gt_0_1_pct"] or triggers["k4_clock_gate_failed"]
               or any(triggers["real_excl_wins_below_four_by_budget"].values()))
    conjunction = tri_and(go.values())
    pre["decision"] = "Pivot" if pivoted or conjunction is False else "Go" if conjunction is True else "Undetermined"
    return data


def run_extra21(bundle, history_cells, cells, mon, log, save):
    """Two supplemental K=4 visits in a dedicated synthetic worker."""
    from functools import partial
    import os
    from pathlib import Path
    import random
    from time import perf_counter
    import torch
    from exp_16_kernels import read
    from exp_16_measure import U
    from exp_16_run import clear
    from exp_18_factor import _interferer
    from exp_19_measure import CANDIDATES
    from exp_20_short import _Synthetic

    started = perf_counter()
    phase = "synth_k4_16384_warm_jit"
    pid = os.getpid()
    targets = ("qwen/16384/4", "mistral/16384/4")
    _verify_phase21_inputs(bundle, history_cells)
    _check_weight_free21()
    torch.manual_seed(42)
    random.seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    cache = Path(os.environ["TRITON_CACHE_DIR"])

    def binaries():
        return {str(path.relative_to(cache)) for path in cache.rglob("*.cubin")}

    def cache_delta(before, after):
        added = sorted(after - before)
        return dict(cubin_count_before=len(before), cubin_count_after=len(after),
                    new_cubin_count=len(added), new_cubin_paths=added)

    for label in targets:
        existing = cells[label]["4"]
        if "synth_warm_jit" in existing or not existing["synth"]["triton_cache"]["new_cubin_count"]:
            raise ValueError(f"Unexpected existing hot-JIT coverage for {label}")
    log("phase_start", phase=phase, pid=pid, cells=list(targets), K=4)
    preparation = {}
    with torch.inference_mode():
        for number, label in enumerate(targets, start=5):
            model, length, batch = label.split("/")
            length, batch = int(length), int(batch)
            ref = history_cells[label]
            log_cell = partial(log, phase=phase, cell=label, cell_number=number)
            log_cell("cell_start", K=4, warm_jit_recheck=True, worker_pid=pid)
            before = binaries()
            mon.reset_peak()
            torch.cuda.synchronize()
            setup_start = perf_counter()
            cell = _Synthetic(bundle, model, length, batch, U)
            gemm, info = _interferer(cell, "gemm")
            if info["mm_shapes_MKN"] != ref["probe"]["interferer"]["mm_shapes_MKN"]:
                raise ValueError(f"Warm-cache primer geometry mismatch for {label}")
            # Load every frozen read specialization and the seven GEMMs into this
            # process once. No graphs, event samples, or rankings are produced.
            for i, (q, layer) in enumerate(zip(cell.queries, cell.layers, strict=True)):
                for choice in CANDIDATES.values():
                    read(q, layer, cell.ids, cell.active, cell.ws, *choice)
                gemm(i)
            torch.cuda.synchronize()
            mon.point()
            del cell, gemm, q, layer
            clear()
            torch.cuda.synchronize()
            setup_wall = perf_counter() - setup_start
            prepared = binaries()
            setup = preparation[label] = dict(wall_s=setup_wall, triton_cache=cache_delta(before, prepared),
                                              peak_bytes=mon.peak, candidate_scores_recorded=False,
                                              real_weights_loaded=False, prefill=False)
            log_cell("warm_cache_preparation", K=4, **setup)
            block = measure_arm21(arm="synth_warm_jit", k=4, model=model, length=length, batch=batch,
                                  bundle=bundle, ref19=ref, mon=mon, log=log_cell)
            observed = cache_delta(prepared, binaries())
            log_cell("triton_cache_delta", K=4, arm="synth_warm_jit", **observed)
            if not prepared or observed["new_cubin_count"] != 0:
                raise RuntimeError(f"Missing warm-cache evidence for {label}: {observed}")
            if block["interferer"]["mm_shapes_MKN"] != info["mm_shapes_MKN"]:
                raise ValueError(f"Supplemental synthetic projection shape mismatch for {label}")
            _check_weight_free21()
            _exp21_check_arm(block, "synth_warm_jit", 4)
            block.update(triton_cache=observed, worker_pid=pid, warm_jit_recheck=True,
                         warm_cache_preparation=setup, supplemental=True)
            cells[label]["4"]["synth_warm_jit"] = block
            save()
            log_cell("cell_done", K=4, peak_bytes=block["peak_bytes"], worker_pid=pid)
    result = dict(elapsed_s=perf_counter()-started, peak_bytes=mon.maximum, worker_pid=pid,
                  real_weights_loaded=False, prefill_count=0, preparation=preparation,
                  warm_jit_recheck_cells=list(targets), K=4)
    log("phase_done", phase=phase, **result)
    return result


if __name__ == "__main__":
    main21()
