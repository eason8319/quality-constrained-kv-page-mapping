"""EXP-18. Run with --part a, then --part b in a dedicated experiment directory."""
import argparse
import ctypes as ct
import fcntl
import hashlib
import json
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import transformers
import triton
import yaml

import exp_16_run as base
import exp_16_measure as meter
import exp_17_measure
import exp_18_factor as factorial
import exp_18_matrix as matrix
import exp_18_m0 as m0
import exp_18_models as models
import exp_18_fetch as fetch

NAME = "EXP-18_cross_gpu_e2e_pps_factorial_and_a800_closure"
GPU_A = "GPU-a8874449-9b48-cff8-b5fb-0c32c5a81afb"
FROZEN = {"exp_16_kernels.py": "275149c5d0d59c98dcbd9258845ccedd0b69d54e812d2a9e78485a7d6ef5bb00",
          "exp15_bundle.json": "99ec015cd1e76ed40fedeb0856fadf430811340290b62502f27f6e3f04785d53"}
BUNDLE = Path("exp15_bundle.json")
ROOT = Path(__file__).resolve().parent
OUT = Path("out")
GiB = 2**30


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    paths = [BUNDLE, Path("manifest.json"), ROOT/"exp_17_measure.py",
             *sorted(ROOT.glob("exp_16_*.py")), *sorted(ROOT.glob("exp_18_*.py"))]
    return {p.name: digest(p) for p in paths}


def resources():
    available = int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines()
                         if x.startswith("MemAvailable:"))) * 1024
    row = dict(disk_free_bytes=shutil.disk_usage(".").free, host_available_bytes=available,
               ram_bytes=available)
    for folder, limit, used in (("/sys/fs/cgroup", "memory.max", "memory.current"),
                                ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes")):
        root = Path(folder)
        if (root/limit).exists():
            value = (root/limit).read_text().strip()
            row["cgroup_limit_bytes"] = int(value) if value != "max" else None
            row["cgroup_used_bytes"] = int((root/used).read_text())
            stats = dict(x.split() for x in (root/"memory.stat").read_text().splitlines())
            reclaimable = int(stats.get("inactive_file", 0))
            if value != "max":
                row["ram_bytes"] = min(available, int(value)-row["cgroup_used_bytes"]+reclaimable)
            break
    return row


class Monitor(base.Monitor):
    def __init__(self, uuid, cap, shared):
        self.shared = shared
        self.samples = []
        self.maximum = 0
        self.ram_bytes = resources()["ram_bytes"]
        super().__init__(uuid, cap)

    def watch(self):
        if self.shared:
            super().watch()
        else:
            # Container and host PIDs differ. The dedicated card also hosts solo children.
            for _ in self.procs.stdout:
                pass

    def point(self):
        sm, temp = super().sample()
        power, reasons = ct.c_uint(), ct.c_ulonglong()
        if (self.nv.nvmlDeviceGetPowerUsage(self.dev, ct.byref(power)) or
                self.nv.nvmlDeviceGetCurrentClocksThrottleReasons(self.dev, ct.byref(reasons))):
            raise RuntimeError("NVML power/throttle sample failed")
        self.maximum = max(self.maximum, self.peak)
        return sm, temp, power.value/1000, reasons.value

    def sample(self):
        rec = self.point()
        self.samples.append(rec)
        return rec[:2]

    def reset_peak(self):
        self.peak = 0
        self.point()


@contextmanager
def window(mon, row):
    mon.samples.clear()
    first = mon.point()
    yield
    points = [first, *mon.samples, mon.point()]
    for key, values in zip(("clocks_sm_MHz", "temperatures_C", "power_W", "clocks_throttle_reasons"),
                           zip(*points)):
        row.setdefault(key, []).extend(values)
    row["temperature_start_end_C"] = [row["temperatures_C"][0], points[-1][1]]
    row["clock_summary"] = meter.clocks(row["clocks_sm_MHz"])


def hardware(a):
    p = torch.cuda.get_device_properties(0)
    uuid = "GPU-"+str(p.uuid).removeprefix("GPU-")
    sm = p.major*10+p.minor
    cap = int((23.5 if a else 76)*GiB)
    if torch.cuda.device_count() != 1 or p.total_memory <= cap or uuid != os.environ["CUDA_VISIBLE_DEVICES"]:
        raise RuntimeError("Expected exactly one UUID-pinned GPU")
    if (a and (uuid != GPU_A or sm != 89)) or (not a and (sm != 80 or "A800-SXM4-80GB" not in p.name)):
        raise RuntimeError("Unexpected GPU")
    l2 = ct.c_int()
    if ct.CDLL("libcuda.so.1").cuDeviceGetAttribute(ct.byref(l2), 38, 0):
        raise RuntimeError("CUDA L2 query failed")
    driver = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    bw = base.bandwidth()
    torch.cuda.set_per_process_memory_fraction((cap-640*2**20)/p.total_memory)
    return dict(uuid=uuid, name=p.name, sm=sm, memory_bytes=p.total_memory, cap_bytes=cap, L2_bytes=l2.value,
                theoretical_GB_s=bw["peak_GB_s"] if a else 2039, **bw, driver=driver, cuda=torch.version.cuda,
                torch=str(torch.__version__), transformers=transformers.__version__, triton=triton.__version__,
                python=platform.python_version(), os=platform.platform(), cudnn=torch.backends.cudnn.version())


class Experiment:
    resources = staticmethod(resources)

    def __init__(self, args):
        self.start = time.monotonic()
        self.a = args.part == "a"
        self.bundle = json.loads(BUNDLE.read_text())
        self.manifest = json.loads(Path("manifest.json").read_text())
        hw = hardware(self.a)
        self.peak_gbs = hw["theoretical_GB_s"]
        self.mon = Monitor(hw["uuid"], hw["cap_bytes"], self.a)
        self.config, self.metrics = OUT/"config.yaml", OUT/"metrics.json"
        self.cfg = yaml.safe_load(self.config.read_text()) if self.config.exists() else dict(
            experiment=NAME, part=args.part, hardware=hw, sha256=hashes(), start_utc=base.utc(),
            models=self.bundle["models"], weight_shards={k:v["files"] for k,v in self.manifest.items()},
            seed=42, dtype="torch.bfloat16", allow_bf16_reduced_precision_reduction=True, enable_thinking=False,
            L_page=128, W=1, g=128, format="BF16_32b SoA", K="channel", V="token", budget="3.000",
            split=self.bundle["split"], lut_source=self.bundle["lut_source"], test_split_touched=False,
            book0_rerun=False, decode_steps=256, quantized_seals=2, PPS=list(meter.PPS),
            candidates={k:list(v) for k,v in meter.MODES.items()}, protocol=meter.protocol_gate(),
            factorial_schedule="T1 F1 T2 F2 T4 F4 T8 F8 and reverse", confirmation=["AB","BA","BA","AB"],
            scan="Random(42), median of five, cooldown 78/73, 74/69, 69/64 C, 0.35 s warmup",
            probe="First-step Q/KV, 32 stack replays per visit, seven BF16 projections or 128 MiB read",
            clock_gate_pct=2, late_drop_gate_pct=2, max_groups=3, nvml_period_s=0.01,
            m0_segments=m0.SEGMENTS, whole_stack_control="qwen/16384/16",
            dense_options=[2,4], attention_warm_seconds=.35, resources=resources(),
            hard_limit_s=2700 if self.a else 18000, optional_limit_s=9000, reserve_14b_s=1800,
            checks=dict(frozen_hashes=False, correctness=False, factorial_and_interference=False,
                        matrix_and_clocks=False), decision="Pending")
        if hw != self.cfg["hardware"]:
            raise RuntimeError("Hardware changed on resume")
        self.prior = self.cfg.get("elapsed_s", 0)
        self.data = (json.loads(self.metrics.read_text()) if self.metrics.exists() and not args.solo
                     else dict(step0={}, factorial={}, matrix={}))
        meter.window = window
        exp_17_measure._Replay.warm = lambda job: m0.replay_warm(job, self.cfg["attention_warm_seconds"])

    def elapsed(self):
        return self.prior + time.monotonic()-self.start

    def log(self, event, **kw):
        sm, temp, power, reasons = self.mon.point()
        rec = dict(utc=base.utc(), event=event, sm_MHz=sm, temperature_C=temp, power_W=power,
                   clocks_throttle_reasons=reasons, peak_bytes=self.mon.peak,
                   disk_free_bytes=shutil.disk_usage(".").free)
        rec.update(kw)
        with (OUT/"diag.log").open("a") as f:
            print(json.dumps(rec, allow_nan=False, separators=(",",":")), file=f)

    def save(self):
        base.dump(self.metrics, json.dumps(self.data, allow_nan=False, separators=(",",":"))+"\n")
        self.cfg.update(elapsed_s=self.elapsed(), peak_bytes=max(self.mon.maximum,self.cfg.get("peak_bytes",0)))
        base.dump(self.config, yaml.safe_dump(self.cfg, sort_keys=False, default_flow_style=None))

    def freeze_check(self):
        actual = hashes()
        if any(actual[k]!=v for k,v in FROZEN.items()) or self.bundle["test_split_touched"]:
            raise ValueError("Kill: frozen asset or split")
        if actual != self.cfg["sha256"] or (not self.a and actual != self.part_a["sha256"]):
            raise RuntimeError("Experiment code or model manifest differs from checkpoint")
        self.cfg["checks"]["frozen_hashes"] = True

    def engine(self, model, path):
        base.DENSE_OPTS = tuple(self.cfg["dense_options"])
        return base.engine_for(model, {model:str(path)}, self.bundle, self.mon.cap)

    def solo(self, model, path, n, b, method):
        target = Path("solo.json")
        target.unlink(missing_ok=True)
        proc = subprocess.run([sys.executable, "-B", __file__, "--part", "b", "--solo",
                               model,str(path),str(n),str(b),method])
        if proc.returncode == 72:
            raise ValueError("Kill: solo correctness")
        proc.check_returncode()
        return json.loads(target.read_text())

    def factor(self, engine, model):
        row = self.data["factorial"].setdefault(model,{})
        if "passed" in row:
            return
        n, b = factorial.POINTS[model]
        key = f"{model}/{n}/{b}"
        self.log("factor_begin", cell=key)
        factorial.run(engine,self.bundle["books"][model],model,self.roof[key],row,self.mon,
                      lambda event, **kw: self.log(event,cell=key,**kw),self.save)
        base.clear()

    @torch.inference_mode()
    def correctness(self, result):
        if result.get("numerics_passed"):
            return
        errors = result["alignment"] = {}
        for g in (4,5,7):
            base.m0._alignment(g, errors.setdefault(str(g), {}))
        result["max_abs_err"] = max(max(e.values()) for e in errors.values())
        base.m0._seals(result)
        result["replay_max_abs_err"] = meter.replay_gate(self.bundle)
        result["numerics_passed"] = True
        self.log("numerics", max_abs_err=result["max_abs_err"])
        self.save()
        base.clear()

    def run(self, args):
        if not self.a:
            self.part_a = yaml.safe_load(Path("part_a.yaml").read_text())
            if not self.part_a.get("frozen"):
                raise RuntimeError("Part A incomplete")
        self.freeze_check()
        if args.solo:
            model,path,n,b,method = args.solo
            row = matrix.solo(self.engine(model,path),self.bundle["books"][model],int(n),int(b),
                              method,self.mon,self.log)
            base.dump(Path("solo.json"),json.dumps(row,allow_nan=False))
            return
        if self.cfg["decision"] == "Kill":
            raise ValueError("Kill: previous correctness failure")
        signal.alarm(max(1,int(self.cfg["hard_limit_s"]-self.elapsed())))
        self.log("start", part=args.part, resources=resources())
        self.save()
        step = self.data["step0"]
        if self.a:
            ref = Path(args.baseline)
            self.cfg["m0_baseline_sha256"] = digest(ref)
            if digest(ref) != "135d0a2a1ff1ddfdbdfe0eae7ef19f1a01650bf6fbb275bfedb92f66ed37b211":
                raise RuntimeError("Unexpected EXP-16 reference")
            self.roof = json.loads(ref.read_text())[base.GATES]["roofline"]
            self.correctness(step)
            for model in ("llama","qwen"):
                self.cfg.setdefault("lifecycle",{})[model] = dict(path=self.manifest[model]["path"],**resources())
                engine = self.engine(model,self.manifest[model]["path"])
                self.factor(engine,model)
                if model=="qwen" and "dry" not in self.data:
                    self.data["dry"] = matrix.dry(engine,self.bundle["books"][model], self.mon,self.log)
                del engine
                base.clear()
        else:
            if "speed_test" not in step:
                step["speed_test"] = fetch.speed_test()
                self.log("speed_test", result=step["speed_test"])
                self.save()
            self.correctness(step)
            if "passed" not in step:
                m0.run(self.bundle,BUNDLE,step,self.mon,self.peak_gbs,self.log,self.save)
            self.cfg.update(dense_options=step["dense_options"],attention_warm_seconds=step["warm_seconds"])
            if step["dense_options"] != [2,4]:
                base.m0.OPTIONS = dict(zip(("num_stages","num_warps"),step["dense_options"]))
                self.correctness(step.setdefault("locked_dense_check",{}))
            self.save()
            if not step["passed"]:
                self.cfg["decision"] = "Pivot"
                self.log("step0_clock_gate_failed")
                self.save()
                return
            self.roof = step["m0"]
            base.clear()
            models.run(self)
        self.finish()

    def finish(self):
        self.freeze_check()
        checks = self.cfg["checks"]
        factors = self.data["factorial"]
        cells = self.data["matrix"]
        step = self.data["step0"]
        checks["correctness"] = (step["numerics_passed"] and all(
            x["pack_max_abs_err"]==x["replay_max_abs_err"]==0 for x in factors.values())
            and (self.data["dry"]["passed"] if self.a else all(
                x["attention"]["max_abs_err"]==max(x["pack_max_abs_err"].values())==0
                and (not k.endswith("/32") or x["slots"]["passed"]) for k,x in cells.items())))
        checks["factorial_and_interference"] = (set(factors)==set(factorial.POINTS)
                                                 and all(x["passed"] for x in factors.values()))
        if self.a:
            self.cfg.update(frozen=True,decision="Pending Part B")
        else:
            checks["matrix_and_clocks"] = (models.REQUIRED <= cells.keys() and len(cells)<=34
                                           and all(x.get("passed") for x in cells.values()))
            for key in ("correctness","factorial_and_interference"):
                checks[key] &= self.part_a["checks"][key]
            self.cfg["decision"] = "Go" if all(checks.values()) and not step["dense_pivot"] else "Pivot"
        self.log("finished",checks=checks,decision=self.cfg["decision"])
        self.save()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--part", choices=["a","b"], required=True)
    cli.add_argument("--baseline")
    cli.add_argument("--solo", nargs=5)
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.solo:
        lock = Path("run.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    ctx = Experiment(args)
    try:
        ctx.run(args)
    except Exception as exc:
        kill = str(exc).lower().startswith("kill:")
        ctx.log("failure", error=str(exc), kill=kill)
        if not args.solo:
            ctx.cfg["decision"] = "Kill" if kill else "Incomplete"
            ctx.save()
        if kill:
            raise SystemExit(72) from exc
        raise
    finally:
        ctx.mon.stop()


if __name__ == "__main__":
    main()
