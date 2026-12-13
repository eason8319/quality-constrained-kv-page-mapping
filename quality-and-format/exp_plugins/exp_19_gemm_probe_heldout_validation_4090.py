"""Fixed six-cell EXP-19 protocol. Run once in its own directory on the pinned 4090."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import threading
import time

import torch
import yaml

import exp_16_measure as meter
import exp_16_run as base
import exp_18_run as prev
from exp_18_matrix import build
import exp_19_measure as measure
import exp_19_results as results


NAME = "EXP-19_gemm_probe_heldout_validation_4090"
CELLS = (("qwen", 4096, 4), ("mistral", 4096, 4), ("qwen3", 4096, 16),
         ("llama", 4096, 16), ("qwen", 16384, 4), ("mistral", 16384, 4))
FROZEN = dict(prev.FROZEN, **{"exp_18_factor.py":
              "c1376a2ef11fb5a9f96c5aceca886132f038acd0ea8b0debb222ff0b79b1400b"})
ROOT = Path(__file__).resolve().parent
LIMIT = 4500


class Log:
    def __init__(self, path):
        self.file = path.open("a", buffering=1)
        self.lock = threading.Lock()

    def __call__(self, event, **fields):
        line = json.dumps(dict(utc=base.utc(), event=event, **fields),
                          allow_nan=False, separators=(",", ":"))
        with self.lock:
            self.file.write(line+"\n")


class Monitor(prev.Monitor):
    def __init__(self, hw, log):
        self.log = log
        self.poll_finished = threading.Event()
        super().__init__(hw["uuid"], hw["cap_bytes"], shared=True)

    def poll(self):
        batch = []
        try:
            while not self.done.wait(.01):
                point = self.point()
                self.samples.append(point)
                batch.append((time.time_ns(), *point))
                if len(batch) == 100:
                    self.log("nvml_samples", samples=batch)
                    batch.clear()
        except Exception as exc:
            self.log("nvml_error", error=str(exc))
            os._exit(74)
        finally:
            if batch:
                self.log("nvml_samples", samples=batch)
            self.poll_finished.set()

    def stop(self):
        super().stop()
        self.poll_finished.wait(2)


def atomic_json(path, obj):
    base.dump(path, json.dumps(obj, allow_nan=False, separators=(",", ":"))+"\n")


def snapshot(bundle):
    paths = [bundle, *ROOT.glob("exp_19_*.py"), *ROOT.glob("exp_18_*.py"),
             *ROOT.glob("exp_16_*.py"), ROOT/"exp_17_measure.py"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def run(args):
    start = time.time()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    lock = (out.parent/("."+out.name+".lock")).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    conf, metrics = out/"config.yaml", out/"metrics.json"
    log = Log(out/"diag.log")
    existing = yaml.safe_load(conf.read_text()) if conf.exists() else {}
    data = json.loads(metrics.read_text()) if metrics.exists() else {"cells":{}}
    start = existing.get("start_epoch",start)
    limit_left = start+LIMIT-time.time()
    if limit_left<=0:
        raise TimeoutError("EXP-19 total wall budget exhausted")
    signal.alarm(max(1, math.floor(limit_left)))
    sha = snapshot(args.bundle)
    ok_hash = all(sha.get(k)==v for k,v in FROZEN.items())
    cfg = existing or dict(experiment=NAME, start_epoch=start, start_utc=base.utc(),
        sha256=sha, frozen_expected=FROZEN, seed=42, dtype="torch.bfloat16", L_page=128, W=1, g=128,
        format="BF16_32b SoA", K="channel", V="token", budget="3.000", method="Unconstrained",
        paired=False, layout="NLGN_Unverified", enable_thinking=False, book0_rerun=False,
        test_split_touched=False, allow_bf16_reduced_precision_reduction=True,
        steps=256, seals=2, hard_timeout_s=LIMIT, max_vram_GiB=23.5, nvml_interval_ms=10,
        telemetry_columns=["unix_ns","sm_MHz","temperature_C","power_W","clocks_throttle_reasons"],
        cell_order=["%s/%d/%d"%c for c in CELLS],
        families=["Cartesian_Hoisted","Factored_Hoisted","Split"], PPS=[1,2,4,8],
        isolated=dict(scan_order_seed=42, repeats=5, statistic="median", cooldown_C=[[78,73],[69,64]],
                      warm_s=.35, max_late_drop_pct=2),
        probe=dict(interferer="exp_18_factor._interferer(gemm)", projections_per_layer=7,
                   replays_per_candidate_per_round=32, schedule=["forward","reverse"], warm_s=.35,
                   max_clock_gap_pct=2, cooldown_C=[[74,69],[69,64]], max_groups=3),
        screen=dict(schedule=["forward","reverse"], warm_s=.35, cooldown_B4_C=[74,69],
                    cooldown_B16_and_retry_C=[69,64], max_clock_gap_pct=.5, max_groups=3,
                    candidates="Cartesian/1,2,4,8 + isolated top 2 + probe top 2, deduplicated"),
        confirmation=dict(schedule=["AB","BA","BA","AB"], warm_s=.35, max_clock_gap_pct=.5,
                          cooldown_C=[[74,69],[69,64]],max_groups=3),
        wall_scope="Separate prefill. Tuning wall excludes model load and prefill. Exhaustive 12 estimated from E2E union.",
        decision="Pending")
    monitor = None

    def save():
        cfg["elapsed_s"] = time.time()-start
        if monitor:
            cfg["peak_bytes"] = max(cfg.get("peak_bytes",0),monitor.maximum)
        atomic_json(metrics,data)
        base.dump(conf,yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True,default_flow_style=None))

    try:
        if not ok_hash:
            raise ValueError("Kill: frozen file hash mismatch")
        if sha!=cfg["sha256"]:
            raise RuntimeError("Checkpoint code or input SHA-256 changed")
        bundle=json.loads(args.bundle.read_text())
        if bundle["test_split_touched"] or cfg["test_split_touched"]:
            raise ValueError("Kill: Test split touched")
        if bundle["split"]!="EXP-11 Dev_Val PG-19" or not bundle["tokenizer_match"] or bundle["budget"]!="3.000":
            raise ValueError("Unexpected frozen input metadata")
        paths={m:v["path"] for m,v in json.loads(args.manifest.read_text()).items()}
        if any(not Path(paths[m]).is_dir() for m,_,_ in CELLS):
            raise FileNotFoundError("Missing held-out model weights")
        random.seed(42)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
        hw=prev.hardware(True)
        if hw.get("name")!="NVIDIA GeForce RTX 4090" or cfg.get("hardware",hw)!=hw:
            raise RuntimeError("Hardware mismatch")
        cfg.update(hardware=hw, split=bundle["split"],lut_source=bundle["lut_source"],
                   models={m:dict(bundle["models"][m],path=paths[m]) for m,_,_ in CELLS})
        meter.window=prev.window
        monitor=Monitor(hw,log)
        log("start",uuid=hw["uuid"],slurm_job=os.environ.get("SLURM_JOB_ID"))
        save()
        for model,length,batch in CELLS:
            key=f"{model}/{length}/{batch}"
            row=data["cells"].setdefault(key,{})
            if row.get("completed"):
                continue
            def cell_log(event, **fields):
                log(event,cell=key,**fields)
            cell_log("cell_start")
            monitor.reset_peak()
            engine=base.engine_for(model,paths,bundle,hw["cap_bytes"])
            torch.cuda.synchronize()
            before=time.monotonic()
            cell=build(engine,bundle["books"][model],length,batch,"U",monitor)
            torch.cuda.synchronize()
            prefill=time.monotonic()-before
            row.setdefault("prefill_wall_s",prefill)
            row.update(model=model,length=length,batch=batch,weight_revision=bundle["models"][model]["revision"],
                       book_ids=[b["id"] for b in bundle["books"][model][:batch]],
                       residency=cell.residency)
            cell_log("prefill",seconds=prefill)
            measure.run(cell,row,monitor,cell_log,save)
            results.summarize_cell(row)
            del cell,engine
            base.clear()
            row.update(completed=True,peak_bytes=monitor.peak)
            save()
            cell_log("cell_complete",peak_bytes=row["peak_bytes"])
        if snapshot(args.bundle)!=sha:
            raise ValueError("Kill: frozen state changed during experiment")
        outcome=results.finalize(data["cells"],ok_hash,cfg["test_split_touched"])
        data.update(outcome)
        cfg.update(checks=outcome["checks"],decision=outcome["decision"])
        log("finished",decision=cfg["decision"],checks=cfg["checks"])
        save()
    except Exception as exc:
        kill=str(exc).casefold().startswith("kill:")
        cfg["decision"]="Kill" if kill else "Incomplete"
        cfg["last_error"]=str(exc)
        log("failure",kill=kill,error=str(exc))
        save()
        raise
    finally:
        if monitor:
            monitor.stop()
        log.file.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle",type=Path,default=Path("exp15_bundle.json"))
    cli.add_argument("--manifest",type=Path,default=Path("manifest.json"))
    cli.add_argument("--out",type=Path,default=Path("out"))
    run(cli.parse_args())
