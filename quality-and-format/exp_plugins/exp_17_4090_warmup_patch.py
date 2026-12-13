"""Directed EXP-17 patch. Run with --model-paths paths.json on the frozen 4090."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time

import exp_16_run as base
from exp_16_run import torch, transformers, triton, yaml
import exp_17_measure as meter
from exp_17_results import POLICIES, finalize, record, scan_clock, winners

NAME = "EXP-17_4090_warmup_patch"
UUID = "GPU-a8874449-9b48-cff8-b5fb-0c32c5a81afb"
LIMIT, CAP = 3600, int(23.5 * 2**30)
BASELINE = Path("runs") / base.NAME / "metrics.json"
BUNDLE = Path("exp15_bundle.json")
OUT = Path("runs") / NAME
CODE = Path(__file__).parent
FROZEN = {
    BASELINE.as_posix(): "135d0a2a1ff1ddfdbdfe0eae7ef19f1a01650bf6fbb275bfedb92f66ed37b211",
    "exp15_bundle.json": "99ec015cd1e76ed40fedeb0856fadf430811340290b62502f27f6e3f04785d53",
    "exp_16_kernels.py": "275149c5d0d59c98dcbd9258845ccedd0b69d54e812d2a9e78485a7d6ef5bb00",
}


def hashes():
    files = {BASELINE.as_posix(): BASELINE, BUNDLE.name: BUNDLE}
    files.update({p.name: p for pattern in ("exp_16_*.py", "exp_17_*.py") for p in CODE.glob(pattern)})
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()}


def log(event, **kw):
    with (OUT / "diag.log").open("a") as f:
        print(json.dumps(dict(utc=base.utc(), event=event, **kw), separators=(",", ":")), file=f)


class Monitor(base.Monitor):
    tighten = False

    def cool(self, threshold=78, target=73):
        if self.tighten and threshold <= 78:
            threshold, target = 69, 64
        return super().cool(threshold, target)


def scan_info(tuning):
    summary = {}
    for m, t in tuning.items():
        scan = t["scan"]
        clk = [r["clock_summary"] for r in scan]
        mid = len(clk) // 2
        late_drop = 100 * (1 - min(r["min"] for r in clk[mid:]) / max(r["max"] for r in clk[:mid]))
        temps = [x for r in scan for x in r["temperature_start_end_C"]]
        summary[m] = dict(**scan_clock({m: t}), late_drop_pct=late_drop,
                          temperature_range_C=[min(temps), max(temps)])
    return summary


def measure(cell, books, label, old, cfg, mon):
    rescan = label in cfg["rule1"]
    row = {} if rescan else {"tuning": old["tuning"]}
    for m in cell.methods:
        mon.cool()
        meter.setup(cell, m, books, row, old["tuning"][m]["heuristic_PPS"], mon)
    before, after = winners(old["tuning"]), winners(row["tuning"])
    changed = before != after
    rerun = changed or label in cfg["rule2"]
    scan = scan_info(row["tuning"]) if rescan else {}
    bad_scan = any(r["min"] <= 2520 or r["late_drop_pct"] > 2 for r in scan.values())
    log("decision", cell=label, tightened=mon.tighten, old=before, new=after, scan_MHz=scan,
        changed=changed, e2e=changed and not bad_scan, attention=rerun and not bad_scan)
    fill = {}
    if bad_scan:
        return row, fill, "scan"
    if not rescan:
        del row["tuning"]
    def rounds(event, **kw):
        log(event, cell=label, **kw)
    if changed:
        meter.e2e(cell, row, mon, rounds)
        if row["clocks_sm_mean_difference_pct"] > 2:
            return row, fill, "e2e"
    elif rerun:
        # Keep the sealed KV state only. No timing window or E2E statistics.
        for m in cell.methods:
            fill[m] = cell.run(m)["seal_count"]
    if rerun:
        seq = meter.TRIPLE if meter.D in cell.methods else meter.DUAL
        a = row["attention"] = meter.attention(cell, mon, seq, cfg["hardware"]["peak_GB_s"], rounds)
        if any(a[p]["clocks_sm_mean_difference_pct"] > 2 for p in POLICIES):
            return row, fill, "attention"
    return row, fill, None


def run(args):
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    conf, met = OUT / "config.yaml", OUT / "metrics.json"
    cfg = yaml.safe_load(conf.read_text()) if conf.exists() else {}
    if cfg.get("completed") or cfg.get("decision") == "Kill":
        raise RuntimeError("Frozen run")
    prior = max(cfg.get("seconds", 0), args.prior_seconds)
    if prior >= LIMIT:
        raise TimeoutError("Experiment budget exhausted")
    signal.setitimer(signal.ITIMER_REAL, LIMIT - prior)
    sha = hashes()
    if not FROZEN.items() <= sha.items():
        raise RuntimeError("KILL: frozen input mismatch")
    bundle = json.loads(BUNDLE.read_text())
    paths = json.loads(args.model_paths.read_text())
    if bundle["test_split_touched"] or not bundle["tokenizer_match"]:
        raise ValueError("Unexpected input bundle")
    matrix = json.loads(BASELINE.read_text())[base.B3]
    baseline = {m+"/"+k: r for m in base.MAIN for k, r in matrix[m].items()}
    r1 = [k for k,v in baseline.items() if scan_clock(v["tuning"])["min"] <= 2520]
    r2 = [k for k,v in baseline.items() if max(v["attention"][p]["clocks_sm_mean_difference_pct"]
                                               for p in POLICIES) > .5]
    scope = set(r1+r2)
    if (len(baseline), len(r1), len(r2), len(scope)) != (21, 9, 16, 19):
        raise ValueError("Unexpected baseline")
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    prop = torch.cuda.get_device_properties(0)
    uuid = "GPU-" + str(prop.uuid).removeprefix("GPU-")
    if torch.cuda.device_count()!=1 or uuid!=UUID or "RTX 4090" not in prop.name:
        raise RuntimeError("Unexpected GPU")
    hw = dict(uuid=uuid, name=prop.name, sm=prop.major*10+prop.minor, memory_bytes=prop.total_memory,
              cap_bytes=CAP, torch=str(torch.__version__), transformers=transformers.__version__,
              triton=triton.__version__, cuda=torch.version.cuda, **base.bandwidth())
    torch.cuda.set_per_process_memory_fraction((CAP-640*2**20)/prop.total_memory)
    if not cfg:
        cfg = dict(experiment=NAME, baseline=BASELINE.as_posix(), sha256=sha, hardware=hw,
                   seed=42, dtype="torch.bfloat16", weights_frozen=True, L_page=128, W=1, g=128,
                   allow_bf16_reduced_precision_reduction=True, format="BF16_32b SoA", K="channel", V="token",
                   budget=bundle["budget"], lut_source=bundle["lut_source"], split=bundle["split"],
                   test_split_touched=False, enable_thinking=False, stage_a_rerun=False, book0_rerun=False,
                   models={m:bundle["models"][m] for m in base.MAIN},
                   model_paths={m:paths[m] for m in base.MAIN}, rule1=r1, rule2=r2,
                   PPS=list(meter.PPS), modes={m:list(v) for m,v in meter.MODES.items()},
                   dense_num_stages=2, dense_num_warps=4, decode_steps=256,
                   protocol=dict(triple=list(meter.TRIPLE), dual=list(meter.DUAL),
                       warm_order="round + reverse(round)", warm_seconds=meter.WARM_SECONDS,
                       warm_replays_per_sync=4, scan="Cartesian_Hoisted or BF16_Dense PPS=1 warmup, Random(42), median of 5",
                       fill="1 real decode per resident method if attention only, discard timings",
                       seal_counts=dict(U=2,S=2,D=0), attention=list(POLICIES),
                       clock_gap="100 * (pooled U MHz / pooled S MHz - 1), NVML 10 ms and endpoints",
                       max_abs_gap_pct=2, target_abs_gap_pct=.5, max_groups=3,
                       cool_C=[78,73], repeat_cool_C=[74,69], pivot_cool_C=[69,64],
                       reversal_removed="qwen/16384/1 hot U/S >= 1"),
                   safety_limit_s=LIMIT, completed=False, jobs=[], device_peak_bytes=0, start_utc=base.utc())
    if cfg["hardware"] != hw or cfg["sha256"] != sha:
        raise ValueError("Cannot resume changed hardware or code")
    data = json.loads(met.read_text()) if met.exists() else dict(rule1_tuning_patch={},rule2_attention_patch={})
    done = set(data["rule1_tuning_patch"]) | set(data["rule2_attention_patch"])
    cfg["jobs"].append(os.environ.get("SLURM_JOB_ID"))
    mon = Monitor(UUID, CAP)
    log("start", uuid=UUID)
    def save():
        base.dump(met, json.dumps(data, allow_nan=False, separators=(",",":"))+"\n")
        cfg["seconds"] = prior + time.monotonic() - start
        cfg["device_peak_bytes"] = max(cfg["device_peak_bytes"], mon.peak)
        base.dump(conf, yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=110))
    try:
        save()
        for m in base.MAIN:
            todo = [k for k in baseline if k.startswith(m+"/") and k in scope-done]
            if not todo:
                continue
            engine = base.engine_for(m, paths, bundle, CAP)
            for label in sorted(todo, key=lambda k: tuple(map(int,k.split("/")[1:]))):
                old = baseline[label]
                n,b = map(int, label.split("/")[1:])
                books = bundle["books"][m][:b]
                if [v["id"] for v in books] != old["ids"]:
                    raise ValueError("Book order mismatch")
                order = "USD" if meter.D in old["tuning"] else "US"
                while True:
                    mon.tighten = label in data.get("pivot_attempts", {})
                    print("begin", label, flush=True)
                    cell = base.build(engine, books, n, b, order, mon)
                    row, fill, reason = measure(cell, books, label, old, cfg, mon)
                    del cell
                    base.clear()
                    if not reason:
                        record(data, label, old, row, fill)
                        save()
                        print("done", label, round(cfg["seconds"], 1), flush=True)
                        break
                    data.setdefault("pivot_attempts", {}).setdefault(label, []).append(
                        dict(phase=reason, measurement=row, fill_seal_count=fill))
                    save()
                    if mon.tighten:
                        raise RuntimeError("Pivot unresolved: "+label+" "+reason)
            del engine
            base.clear()
        cfg["checks"], cfg["decision"] = finalize(data,baseline,r1,r2,hashes()==sha)
        cfg["completed"] = True
        log("self_checks", **cfg["checks"])
    except RuntimeError as exc:
        if "KILL" in str(exc):
            cfg.update(decision="Kill", failure=str(exc))
        raise
    finally:
        mon.stop()
        cfg["end_utc"] = base.utc()
        save()
        log("end", uuid=UUID, device_peak_bytes=cfg["device_peak_bytes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-paths", type=Path, required=True)
    parser.add_argument("--prior-seconds", type=float, default=0, help="Total elapsed job seconds before restart")
    run(parser.parse_args())
