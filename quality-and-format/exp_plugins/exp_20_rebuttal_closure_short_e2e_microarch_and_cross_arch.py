"""EXP-20 phase runner. Synthetic phases run in their own weight-free process."""
import argparse
import ctypes
import fcntl
from functools import partial
import json
import os
from pathlib import Path
import random
import signal
import time

import torch
import yaml

import exp_16_measure as meter
import exp_16_run as base
import exp_18_run as portable
import exp_19_gemm_probe_heldout_validation_4090 as prior
from exp_18_matrix import build
from exp_20_digest import FROZEN, digest, frozen


NAME = "EXP-20_rebuttal_closure_short_e2e_microarch_and_cross_arch"
MODULE = {"synth":"A","short":"A","timed":"B","ncu":"B","closure":"B","bilateral":"C1",
          "cloud_synth":"C2","cloud_blind":"C2"}
LIMIT = {"A":2700,"B":3600,"C1":1800,"C2":5400}
PARTS = {"A":"part_1_4090_short_e2e_and_synth","B":"part_2_4090_microarch_and_bilateral",
         "C1":"part_2_4090_microarch_and_bilateral","C2":"part_3_a800_blind_probe"}


class Monitor(prior.Monitor):
    def __init__(self,hw,log,cloud):
        self.cloud=cloud
        super().__init__(hw,log)

    def watch(self):
        if self.cloud:
            for _ in self.procs.stdout: pass
        else:
            super().watch()

    def cool(self,threshold=78,target=73):
        return 0.0 if self.cloud else super().cool(threshold,target)

    def poll(self):
        samples=[]
        deadline=time.monotonic()
        try:
            while not self.done.is_set():
                point=self.point()
                self.samples.append(point)
                samples.append((time.time_ns(),*point))
                if len(samples)==100:
                    self.log("nvml_samples",samples=samples)
                    samples.clear()
                deadline+=.01
                if deadline < time.monotonic():
                    deadline=time.monotonic()
                self.done.wait(max(0,deadline-time.monotonic()))
        except Exception as exc:
            self.log("nvml_error",error=str(exc))
            os._exit(74)
        finally:
            if samples: self.log("nvml_samples",samples=samples)
            self.poll_finished.set()


class Phase:
    def __init__(self,args):
        self.phase=args.phase
        self.mod=MODULE[args.phase]
        self.cloud=self.mod=="C2"
        self.out=args.output_root/PARTS[self.mod]
        self.out.mkdir(parents=True,exist_ok=True)
        self.lock=(self.out.parent/("."+self.out.name+".lock")).open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.log=prior.Log(self.out/"diag.log")
        conf=self.out/"config.yaml"
        met=self.out/"metrics.json"
        self.cfg=yaml.safe_load(conf.read_text()) if conf.exists() else dict(
            experiment=NAME,frozen_expected=FROZEN,seed=42,dtype="torch.bfloat16",L_page=128,W=1,g=128,
            format="BF16_32b SoA",K="channel",V="token",budget="3.000",test_split_touched=False,
            book0_rerun=False,enable_thinking=False,allow_bf16_reduced_precision_reduction=True,
            PPS=[1,2,4,8],unconstrained=["Cartesian_Hoisted","Factored_Hoisted","Split"],
            shared_pa=["Cartesian_Hoisted","Factored_Hoisted","2bucket"],
            isolated_cool_C=[[78,73],[69,64]], mirror_cool_C=[[74,69],[69,64]],
            initial_B16_probe_short_cool_C=[69,64],attention_warm_seconds=.2 if self.cloud else .35,
            probe_steps=32,short_skip=1,short_steps=[16,32],decode_steps=256,decode_seals=2,
            isolated_late_drop_limit_pct=2,probe_short_clock_limit_pct=2,B2_clock_limit_pct=1,
            confirmation_clock_limit_pct=.5,max_groups=3,nvml_interval_ms=10,
            nvml_columns=["unix_ns","sm_MHz","temperature_C","power_W","clocks_throttle_reasons"],
            modules={},code_sha256={})
        self.data=json.loads(met.read_text()) if met.exists() else {}
        self.rows=self.data.setdefault(self.mod,{})
        self.state=self.cfg["modules"].setdefault(self.mod,dict(hard_limit_s=LIMIT[self.mod],
            elapsed_s=0,decision="Incomplete",checks=dict(frozen_hashes=False,correctness=False,
                                                        clocks_and_telemetry=False,coverage=False)))
        self.mon=None
        self.start=time.monotonic()
        self.prior=self.state["elapsed_s"]
        self.args=args

    def save(self):
        self.state["elapsed_s"]=self.prior+time.monotonic()-self.start
        if self.mon:
            self.state["peak_bytes"]=max(self.state.get("peak_bytes",0),self.mon.maximum)
        prior.atomic_json(self.out/"metrics.json",self.data)
        base.dump(self.out/"config.yaml",yaml.safe_dump(self.cfg,sort_keys=False,default_flow_style=None))

    def load_model(self,m):
        path=Path("weights/llama") if self.cloud else Path(self.manifest[m]["path"])
        return base.engine_for(m,{m:str(path)},self.bundle,self.mon.cap)

    def run(self):
        if self.state["decision"]=="Kill":
            raise ValueError("Kill: prior module red line")
        if frozen()!=FROZEN:
            raise ValueError("Kill: frozen input mismatch at startup")
        self.state["checks"]["frozen_hashes"]=True
        self.bundle=json.loads(Path("exp15_bundle.json").read_text())
        if self.bundle["test_split_touched"] or self.bundle["split"]!="EXP-11 Dev_Val PG-19":
            raise ValueError("Kill: split")
        self.cfg.update(split=self.bundle["split"],models=self.bundle["models"],lut_source=self.bundle["lut_source"])
        if self.phase not in ("synth","cloud_synth"):
            self.manifest=json.loads(Path("manifest.json").read_text())
        torch.manual_seed(42)
        random.seed(42)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
        hw=portable.hardware(not self.cloud)
        if self.cfg.get("hardware",hw)!=hw: raise RuntimeError("Hardware changed on resume")
        self.cfg["hardware"]=hw
        self.cfg["code_sha256"][self.phase]={p.name:digest(p) for p in Path(__file__).parent.glob("exp_*.py")}
        self.mon=Monitor(hw,self.log,self.cloud)
        meter.window=portable.window
        self.log("start",module=self.mod,phase=self.phase,job=os.environ.get("SLURM_JOB_ID"),hardware=hw)
        self.save()
        remaining=int(LIMIT[self.mod]-(self.prior+time.monotonic()-self.start))
        if remaining<=0: raise TimeoutError("Module hard time limit")
        def timeout(*_): raise TimeoutError("Module hard time limit")
        signal.signal(signal.SIGALRM,timeout)
        signal.alarm(remaining)
        if self.mod=="B":
            self.micro()
        else:
            self.cells()
        if frozen()!=FROZEN: raise ValueError("Kill: frozen input mismatch at end")
        self.state.setdefault("finished_phases",[]).append(self.phase)
        self.log("phase_done",phase=self.phase,decision=self.state["decision"])
        self.save()

    def cells(self):
        from exp_20_short import synth,short,summarize
        model_cells=list(prior.CELLS)
        if self.mod=="C1": model_cells=model_cells[:4]
        if self.cloud: model_cells=[("llama",n,b) for n,b in ((4096,1),(4096,4),(16384,4),(16384,16))]
        if self.phase in ("bilateral","short"):
            history=json.loads(self.args.exp19.read_text())["cells"]
            self.cfg["exp19_metrics_sha256"]=digest(self.args.exp19)
            if self.phase=="bilateral":
                exp17=json.loads(self.args.exp17.read_text())["merged_21cells_4090"]["cells"]
                self.cfg["exp17_metrics_sha256"]=digest(self.args.exp17)
        if self.cloud or self.mod=="C1":
            import exp_20_cross as cross
        for model,n,b in model_cells:
            key=f"{model}/{n}/{b}"
            for m in ((meter.U,meter.S) if self.cloud and (n,b)==(4096,1) else (meter.U,)):
                label=key+"/"+m if self.cloud else key
                row=self.rows.setdefault(label,{})
                log=partial(self.log,cell=label)
                synthetic=self.phase in ("synth","cloud_synth")
                if (synthetic and "synth" in row) or (not synthetic and row.get("completed")): continue
                log("cell_start",phase=self.phase)
                self.mon.reset_peak()
                if synthetic:
                    row["synth"]=synth(self.bundle,model,n,b,m,self.mon,log,self.cfg["attention_warm_seconds"])
                else:
                    eng=self.load_model(model)
                    books=self.bundle["books"][model]
                    if self.phase=="short":
                        torch.cuda.synchronize()
                        t=time.monotonic()
                        cell=build(eng,books,n,b,"U",self.mon)
                        torch.cuda.synchronize()
                        short(cell,history[key],row["synth"],time.monotonic()-t,row,self.mon,log,self.save)
                        del cell
                    elif self.phase=="bilateral":
                        cross.c1_cell(eng,books,n,b,history[key],exp17[key],row,self.mon,log,self.save)
                    else:
                        cross.c2_cell(eng,books,n,b,m,row["synth"],row,self.mon,log,self.save)
                    del eng
                    row["completed"]=True
                base.clear()
                log("cell_done",phase=self.phase,peak_bytes=self.mon.peak)
                self.save()
        if self.phase in ("synth","cloud_synth"): return
        summary=summarize(self.rows) if self.mod=="A" else (
            cross.summary_c1(self.rows) if self.mod=="C1" else cross.summary_c2(self.rows))
        self.data[self.mod+"_summary"]=summary
        self.state.update(decision=summary["decision"],checks=dict(frozen_hashes=True,
            correctness=summary.get("correctness",all(r["completed"] for r in self.rows.values())),
            clocks_and_telemetry=summary["clocks_and_telemetry"],coverage=summary["coverage"]))

    def micro(self):
        import exp_20_micro as micro
        if self.phase=="timed":
            for model,b,m in (("llama",4,meter.S),("llama",4,meter.U),("qwen3",16,meter.U)):
                key=f"{model}/4096/{b}/{m}"
                row=self.rows.setdefault("timed",{}).setdefault(key,{})
                if row.get("passed"): continue
                eng=self.load_model(model)
                cell=build(eng,self.bundle["books"][model],4096,b,"S" if m==meter.S else "U",self.mon)
                with torch.inference_mode():
                    micro.timed(cell,model,m,row,self.mon,partial(self.log,cell=key),self.save)
                del cell,eng
                base.clear()
        elif self.phase=="closure":
            model="qwen3"
            key="qwen3/4096/16/"+meter.U
            eng=self.load_model(model)
            cell=build(eng,self.bundle["books"][model],4096,16,"U",self.mon)
            with torch.inference_mode():
                micro.recheck(cell,self.rows["timed"][key],self.mon,partial(self.log,cell=key),self.save)
            del cell,eng
            base.clear()
        else:
            for m in ("llama","qwen"):
                row=self.rows.setdefault("ncu",{}).setdefault(m,{})
                if not row.get("passed"):
                    micro.ncu(m,Path("exp15_bundle.json").resolve(),Path("manifest.json").resolve(),
                              self.mon.cap,row,partial(self.log,model=m),self.save)
        timed=self.rows.get("timed",{})
        prof=self.rows.get("ncu",{})
        if self.phase=="closure":
            self.data["B_summary"]=micro.summarize(timed,prof)
        closure=len(timed)==3 and all(b["profiled"] for r in timed.values() for b in r["B1"].values())
        clocks=len(timed)==3 and all(b["passed"] for r in timed.values()
                for b in [*r["B1"].values(),*r["B2"].values()])
        if self.phase=="closure":
            clocks=clocks and timed[key]["B1_clean_recheck"]["passed"]
        full=closure and sum(len(r["B2"]) for r in timed.values())==18 and (
            len(prof)==2 and all(r.get("passed") for r in prof.values()))
        self.state.update(checks=dict(frozen_hashes=True,correctness=closure,clocks_and_telemetry=clocks,
                                      coverage=full),decision="Review closure" if full and clocks else "Incomplete")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase",choices=MODULE,required=True)
    cli.add_argument("--output-root",type=Path,default=Path("."))
    cli.add_argument("--exp19",type=Path,default=Path("../EXP-19/out/metrics.json"))
    cli.add_argument("--exp17",type=Path)
    ctx=Phase(cli.parse_args())
    try:
        ctx.run()
    except Exception as exc:
        kill=str(exc).lower().startswith("kill:")
        ctx.state.update(decision="Kill" if kill else "Incomplete",error=str(exc))
        ctx.log("error",phase=ctx.phase,kill=kill,exception=str(exc))
        ctx.save()
        raise
    finally:
        signal.alarm(0)
        if ctx.mon: ctx.mon.stop()
        ctx.log.file.close()
