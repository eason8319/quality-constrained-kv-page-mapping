"""EXP-12 cluster entry point for Dev, the one-time Test run, and final archival."""
import argparse
import contextlib
import gc
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

from exp_12_part_a import NAME, OLD, ROOT, MODELS

PRIOR = ROOT / OLD
sys.path.append(str(PRIOR))
import exp_11_equal_byte_tradeoff_selective_calib_and_shared_order_triton as prior
from exp_12_dev import SCALE_MODELS, run_b1, run_b2


def inputs():
    cfg11 = prior.read(PRIOR / "out/config.yaml")
    cfg10 = prior.read(Path(cfg11["archives"]["EXP-10"]) / "config.yaml")
    cfg07, cfg08 = (prior.read(Path(cfg10["archives"][e]) / "config.yaml") for e in ("EXP-07","EXP-08"))
    cfg02 = prior.read(cfg07["input_paths"]["exp02_config"])
    models = dict(cfg11["models"])
    for arch, spec in SCALE_MODELS.items():
        hub = Path.home() / "hf-cache/hub" / ("models--" + spec["name"].replace("/", "--"))
        models[arch] = dict(spec, path=str(hub / "snapshots" / spec["revision"]))
    return cfg02, cfg07, cfg08, cfg10, cfg11, models


def prepare_ids(work, configs):
    from exp_12_test import prospective_hotpot_ids, prospective_wiki_ids
    _, cfg07, cfg08, _, _, _ = configs
    private = work / "private"
    hotpot = prospective_hotpot_ids(cfg07, cfg08)
    wiki = prospective_wiki_ids(cfg08)
    origins = {}
    for task, record in (("hotpotqa", hotpot), ("2wikimqa", wiki)):
        path = private / f"{task}-exp12-D_test.txt"
        contents = "\n".join(record["remaining_ids"]) + "\n"
        if path.exists() and path.read_text() != contents:
            raise RuntimeError(f"The selected {task} held-out pool changed")
        if not path.exists():
            path.write_text(contents)
        origins[task] = dict(origin="EXP-12 prospective holdout, user authorized",
                             data_revision=cfg08["module_c"]["data_revision"], original_D_test=False, **record)
    prior.write(private / "longbench-id-origin.json", origins)


def record(work, event, **fields):
    row = dict(event=event, time_unix=time.time(), slurm_job=os.environ.get("SLURM_JOB_ID"), **fields)
    with (work / "private/diag-part-b.log").open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(row), flush=True)


def guard_b(work):
    import torch
    import transformers
    import triton
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Part B requires exactly one allocated GPU")
    p = torch.cuda.get_device_properties(0)
    if "RTX 6000 Ada" not in p.name or p.total_memory < 46.5 * 2**30:
        raise RuntimeError(f"Unexpected Part B GPU: {p.name}")
    device = dict(device=p.name, gpu_uuid=str(p.uuid).lower().removeprefix("gpu-"),
                  total_device_bytes=p.total_memory, torch=str(torch.__version__),
                  transformers=transformers.__version__, triton=triton.__version__, cuda=torch.version.cuda)
    dest = work / "private/part-b-gpu.json"
    if dest.exists() and device != prior.read(dest):
        raise RuntimeError("Part B physical device or software changed")
    if not dest.exists():
        prior.write(dest, device)
    free, total = torch.cuda.mem_get_info()
    external = max(0, total-free-torch.cuda.memory_reserved())
    limit = int(46.5*2**30) - external - 512*2**20
    if limit <= 0:
        raise RuntimeError("No free device memory below the 46.5 GiB ceiling")
    torch.cuda.set_per_process_memory_fraction(min(1.,limit/total))
    device = dict(device, initial_nonallocator_bytes=external, allocator_limit_bytes=limit)
    job = os.environ["SLURM_JOB_ID"]
    jobfile = work / "private/part-b-jobs.json"
    jobs = set(prior.read(jobfile)) if jobfile.exists() else set()
    jobs.add(job)
    prior.write(jobfile, sorted(jobs))
    elapsed = prior.slurm_records(work,jobs,"JobIDRaw,ElapsedRaw")
    used = sum(int(x.split("|")[1]) for x in elapsed if x.split("|")[0] in jobs)
    remaining = 10800 - used - 10
    if remaining <= 0:
        raise RuntimeError("Part B cumulative GPU budget exhausted")
    def timeout(*_):
        raise TimeoutError("Part B cumulative GPU budget reached")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(remaining)
    return device


def load_model(arch, spec, rope=None):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from exp_11_quality import _baseline
    cfg = AutoConfig.from_pretrained(spec["path"], local_files_only=True)
    if rope is not None:
        cfg.rope_parameters = dict(rope, rope_theta=cfg.rope_parameters["rope_theta"])
        cfg.max_position_embeddings = 65536
    if ([cfg.num_hidden_layers,2,cfg.num_key_value_heads] != spec["shape"]
            or cfg.num_attention_heads != cfg.num_key_value_heads*spec["GQA"]
            or getattr(cfg,"head_dim",cfg.hidden_size // cfg.num_attention_heads) != spec["head_dim"]):
        raise ValueError(f"Checkpoint shape differs from the frozen model: {arch}")
    model = AutoModelForCausalLM.from_pretrained(spec["path"], config=cfg, dtype=torch.bfloat16,
                attn_implementation="sdpa", local_files_only=True).eval().requires_grad_(False).to("cuda")
    eos = model.generation_config.eos_token_id
    _baseline().e09.frozen.EOS = set(eos if isinstance(eos,list) else [eos])
    return model


def tokenizer(spec):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(spec["path"], local_files_only=True)


def pg_exclusions(cfg02, cfg10):
    cal = {r["id"] for rows in cfg10["D_cal"].values() for r in rows}
    cal.update(i for part in cfg02["splits"].values() for i in part["Dev/Cal"])
    test = {i for part in cfg02["splits"].values() for i in part["Test"]}
    if cal & test:
        raise ValueError("Calibration IDs overlap PG-19 Test")
    return cal | test


def prepare_dev(work):
    from exp_12_dev import prepare_b1_books
    cfg02,cfg07,cfg08,cfg10,cfg11,models = inputs()
    excluded = pg_exclusions(cfg02,cfg10)
    for arch in MODELS:
        rows = prepare_b1_books(arch,tokenizer(models[arch]),cfg07,cfg08,cfg11,excluded,
                                work/"private"/f"B1-{arch}-progress")
        print(arch,len(rows),min(r[0]["book_native_tokens"] for r in rows),flush=True)


def run_b(work, stages, only):
    import torch
    from exp_12_test import freeze_test, run_test
    cfg02, cfg07, cfg08, cfg10, cfg11, models = inputs()
    metrics11 = prior.read(PRIOR / "out/metrics.json")
    old_scores = {a:metrics11["module2_selective_calib"][a]["proxy_scores"]["NLGN_Unverified"] for a in MODELS}
    private = work / "private"
    excluded = pg_exclusions(cfg02,cfg10)
    device = guard_b(work)
    def log(event, **fields):
        record(work, event, **fields)
    for stage in stages:
        arches = MODELS if stage == "B1" else tuple(SCALE_MODELS) if stage == "B2" else ("all",)
        for arch in arches:
            if only and arch not in only:
                continue
            target = private / f"{stage}-{arch}.json"
            if target.exists():
                continue
            random.seed(42)
            torch.manual_seed(42)
            torch.cuda.reset_peak_memory_stats()
            log("start",stage=stage,model=arch,**device)
            try:
                progress = private / f"{stage}-{arch}-progress"
                if stage == "B1":
                    @contextlib.contextmanager
                    def resident(rope):
                        model = load_model(arch, models[arch], rope)
                        try:
                            yield model
                        finally:
                            del model
                    m,c = run_b1(arch,resident,tokenizer(models[arch]),cfg07,cfg08,cfg11,
                        old_scores[arch],excluded,log=log,checkpoint=progress)
                    result = dict(metrics=m,config=c)
                elif stage == "B2":
                    model = load_model(arch,models[arch])
                    m,c,tables = run_b2(model,tokenizer(models[arch]),arch,cfg07,cfg08,cfg10,
                                         excluded,checkpoint=progress)
                    del model
                    result = dict(metrics=m,config=c,luts=tables)
                else:
                    origin = prior.read(private/"longbench-id-origin.json")
                    scores = dict(old_scores, qwen25_14b=prior.read(private/"B2-qwen25_14b.json")[
                                  "metrics"]["calibration"]["slot_scores"])
                    dev = {b["id"] for a in MODELS for b in prior.read(private/f"B1-{a}.json")["config"]["books"]}
                    dev.update(i for a in SCALE_MODELS for i in prior.read(private/f"B2-{a}.json")["config"]["dev_ids"])
                    freeze_test(work,cfg02,cfg07,cfg08,cfg10,cfg11,models,scores,prior.read(PRIOR/"out/luts.json"),
                        dev_ids=dev,longbench_test_manifests={t:private/f"{t}-exp12-D_test.txt" for t in origin},
                        historical_longbench_ids={t:r["historical_read_ids"] for t,r in origin.items()})
                    result = run_test(work,lambda a,s:(load_model(a,s),tokenizer(s)),log)
                prior.write(target, result)
            finally:
                gc.collect()
                torch.cuda.synchronize()
                log("end",stage=stage,model=arch,completed=target.exists(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                torch.cuda.empty_cache()


def archive(work, snapshot=False):
    from exp_12_ports import port_report
    _,_,_,_,cfg11,models = inputs()
    private, out = work/"private", work/"out"
    a_private = private / "reference-4090" / "private"
    part_a = {a:prior.read(a_private/f"part-a-{a}.json") for a in MODELS}
    for arch, result in part_a.items():
        diagnostic = a_private / f"part-a-{arch}-A2-diagnostic.json"
        if diagnostic.is_file():
            result["offline_permutation_diagnostic"] = prior.read(diagnostic)
    def results(stage, expected):
        return {a:prior.read(private/f"{stage}-{a}.json") for a in expected
                if not snapshot or (private/f"{stage}-{a}.json").is_file()}
    b1, b2 = results("B1",MODELS), results("B2",SCALE_MODELS)
    b3 = results("B3",("all",)).get("all")
    complete = len(b1)==len(MODELS) and len(b2)==len(SCALE_MODELS) and b3 is not None
    lut = {a:r["luts"] for a,r in b2.items()}
    scale_metrics = {a:r["metrics"] for a,r in b2.items()}
    ports = port_report(cfg11,prior.read(PRIOR/"out/luts.json"),prior.read(PRIOR/"out/metrics.json"),lut,scale_metrics)
    gpu_b = private/"part-b-gpu.json"
    hardware = dict(a=prior.read(a_private/"part-a-gpu.json"), b=prior.read(gpu_b) if gpu_b.is_file() else None)
    test = b3["config"] if b3 else dict(test_split_touched=(private/"b3-final/test-started.json").is_file(),
                                       status="awaiting_final_measurements")
    checks = dict(triton_same_uuid_and_alignment=all(len(r["triton"]["cells"])==18 and
        r["triton"]["device"]["gpu_uuid"]==hardware["a"]["gpu_uuid"] and
        max(r["triton"]["numerical_alignment"].values())<=5e-3 for r in part_a.values()),
        offline_KLD_equivalence=all(r["offline_permutation"]["passed"] for r in part_a.values()),
        BF16_PPL_gate_enforced=all(("65536" in r["metrics"]["pg19_nested"])==r["metrics"]["gate_passed"] for r in b1.values()) if len(b1)==len(MODELS) else None,
        split_and_stage1=(not any(test["split_proof"]["pairwise_overlap"].values()) and test["question_in_stage1_count"]==0) if b3 else None)
    if not snapshot and (not all(checks[k] for k in ("triton_same_uuid_and_alignment","BF16_PPL_gate_enforced","split_and_stage1")) or set(b3["metrics"]) != {*MODELS,"qwen25_14b"}):
        raise ValueError(f"Incomplete EXP-12 self-checks: {checks}")
    status = dict(collection_complete=complete, part_A_models=list(part_a), B1_models=list(b1),
                  B2_models=list(b2), B3_complete=bool(b3), B4_models=list(ports["models"]))
    config = dict(experiment=NAME, status=status, seed=42, dtype="torch.bfloat16", attention="sdpa",
        weights_frozen=True, models=models, hardware=hardware, page_tokens=128, group_size=128,
        format="BF16_32b SoA", axes={"K":"channel","V":"token"}, D_cal=cfg11["D_cal"],
        Part_A=dict(ref_uuid=cfg11["hardware"]["gpu_uuid"], triton_protocol=part_a["qwen"]["triton"]["protocol"],
            A2_KLD_threshold=1e-4, A2_continuation="preregistered failures retained; same O-order control for four models",
            test_split_touched=False),
        B1={a:r["config"] for a,r in b1.items()}, B2={a:r["config"] for a,r in b2.items()},
        B3=test, longbench_provenance=prior.read(private/"longbench-id-origin.json"),
        effective_defaults=dict(B1="same eight books and common 256-token suffix at all lengths",
            B4=ports["rigid_model"], B3_W4="largest feasible integer k; report physical bytes and residual"))
    b_jobs = set(prior.read(private/"part-b-jobs.json")) if (private/"part-b-jobs.json").exists() else set()
    accounting = prior.slurm_records(work,b_jobs,"JobIDRaw,ElapsedRaw,State") if b_jobs else []
    config["part_b_gpu_seconds"] = sum(int(row.split("|")[1]) for row in accounting if row.split("|")[0] in b_jobs)
    if config["part_b_gpu_seconds"] > 10800:
        raise RuntimeError("Part B time budget exceeded")
    events = [json.loads(line) for path in (a_private/"diag-part-a.log",private/"diag-part-b.log")
              if path.is_file() for line in path.read_text().splitlines() if line]
    a_jobs = {p.stem.rsplit("-",1)[-1] for p in private.glob("slurm-A*.log")
              if p.stem.rsplit("-",1)[-1].isdigit()}
    if a_jobs:
        a_account = prior.slurm_records(work,a_jobs,"JobIDRaw,ElapsedRaw,State")
        config["part_a_gpu_jobs"] = {j:int(s) for row in a_account for j,s in [row.split("|")[:2]] if j in a_jobs}
        config["part_a_gpu_seconds"] = sum(config["part_a_gpu_jobs"].values())
    b_peaks = [e for e in events if e.get("stage") in ("B1","B2","B3") and e["event"]=="end"]
    config["part_b_memory"] = dict(limit_GiB=46.5,
        peak_pytorch_allocated_bytes=max((e["peak_allocated_bytes"] for e in b_peaks),default=None),
        peak_pytorch_reserved_bytes=max((e["peak_reserved_bytes"] for e in b_peaks),default=None))
    config["prepared_64k_books"] = {a:[row[0] for row in prior.read(p)["value"]] for a in MODELS
            for p in [private/f"B1-{a}-progress/nested-books.json"] if p.is_file()}
    pilot = private/"part-a-qwen-A2.json"
    if pilot.is_file():
        config["preliminary_A2"] = dict(device=prior.read(private/"part-a-gpu.json"),
            model="qwen",reason="fallback allocation before EXP-11's original GPU became available",
            reading=prior.read(pilot))
    out.mkdir(exist_ok=True)
    prior.write(out/"config.yaml",config)
    prior.write(out/"metrics.json",dict(partA_4090_triton_and_e2e=part_a,
        partB_64k_iso_byte={a:r["metrics"] for a,r in b1.items()},partB_scale_and_gqa=scale_metrics,
        partB_final_test=b3["metrics"] if b3 else {},partB_port_imbalance_model=ports,self_checks=checks,status=status,
        self_checks_passed=all(checks.values())))
    prior.write(out/"luts.json",dict(encoding={"0":"2g128","3":"4g128"},slot_order=cfg11["slot_order"],
               models=lut, awaiting_calibration=[a for a in SCALE_MODELS if a not in lut]))
    (out/"diag.log").write_text("".join(json.dumps(e)+"\n" for e in sorted(events,key=lambda x:x["time_unix"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True,choices=("ids","prepare-dev","A","B1","B2","B3","B","snapshot","archive"))
    parser.add_argument("--work",type=Path,default=ROOT/NAME)
    parser.add_argument("--model",nargs="+",choices=(*MODELS,*SCALE_MODELS))
    args = parser.parse_args()
    if args.model and args.stage not in ("B1","B2"):
        parser.error("--model applies only to B1 and B2")
    (args.work/"private").mkdir(parents=True,exist_ok=True)
    if args.stage == "ids":
        prepare_ids(args.work,inputs())
    elif args.stage == "prepare-dev":
        prepare_dev(args.work)
    elif args.stage in ("snapshot","archive"):
        archive(args.work,snapshot=args.stage=="snapshot")
    elif args.stage == "A":
        a_work = args.work / "private/reference-4090"
        folder = Path(__file__).resolve().parent
        command = [sys.executable,"-u",str(folder/"exp_12_part_a.py"),"--work",str(a_work)]
        subprocess.run([*command,"--stage","A1"],check=True)
        subprocess.run([sys.executable,"-u",str(folder/"exp_12_part_a_diagnose.py"),
                        "--work",str(a_work),"--model","all"],check=True)
        subprocess.run([*command,"--stage","A3"],check=True)
    else:
        run_b(args.work, ("B1","B2","B3") if args.stage=="B" else (args.stage,),args.model)


if __name__ == "__main__":
    main()
