"""EXP-11 driver. All intermediate data and model weights stay on the cluster."""
import argparse
import concurrent.futures
import gc
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path.home() / "workspace"
NAME = "EXP-11_equal_byte_tradeoff_selective_calib_and_shared_order_triton"
BASELINE = ROOT / "EXP-10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze"
sys.path.append(str(BASELINE))
MODELS = ("qwen", "llama", "mistral", "qwen3")
BUDGETS = ("2.375", "2.500", "2.625", "3.000")
QWEN3_REV = "b968826d9c46dd6066d109eabc6255188de91218"
QWEN3_PATH = Path.home() / "hf-cache/hub/models--Qwen--Qwen3-8B/snapshots" / QWEN3_REV


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def fetch(work):
    # Resolve all requested ranges against the same immutable HF commit.
    base = "https://hf-mirror.com"
    repo = "Qwen/Qwen3-8B"
    curl = ["curl", "-4", "-fLsS", "--retry", "3", "--connect-timeout", "15",
            "--speed-time", "45", "--speed-limit", "25000"]
    info = json.loads(subprocess.check_output(curl + [f"{base}/api/models/{repo}/revision/{QWEN3_REV}?blobs=true"]))
    if info["sha"] != QWEN3_REV:
        raise ValueError("Qwen3 snapshot differs from the pinned commit")
    QWEN3_PATH.mkdir(parents=True, exist_ok=True)
    parts = work / "private" / ("download-" + QWEN3_REV)
    parts.mkdir(parents=True, exist_ok=True)
    todo = []
    wanted = []
    for item in info["siblings"]:
        name = item["rfilename"]
        if "/" in name or not name.endswith((".json", ".txt", ".safetensors")):
            continue
        size = item["size"]
        dst = QWEN3_PATH / name
        if dst.exists() and dst.stat().st_size == size:
            continue
        chunks = []
        for start in range(0, size, 64 << 20):
            end = min(size, start + (64 << 20)) - 1
            part = parts / f"{name}.{start}"
            chunks.append(part)
            if not part.exists() or part.stat().st_size != end-start+1:
                todo.append((name, start, end, part))
        wanted.append((dst, chunks, size))

    def download(row):
        name, start, end, part = row
        url = f"{base}/{repo}/resolve/{QWEN3_REV}/{name}?exp11={start}-{end}"
        subprocess.run(curl + ["--max-time", "600", "-r", f"{start}-{end}", "-o", str(part), url], check=True)
        if part.stat().st_size != end-start+1:
            raise IOError(f"Incomplete HTTP range for {name} at {start}")

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for idx, _ in enumerate(pool.map(download, todo), 1):
            if idx % 16 == 0:
                print(f"{idx}/{len(todo)} ranges", flush=True)
    import shutil
    for dst, chunks, size in wanted:
        tmp = dst.with_suffix(dst.suffix + ".exp11-partial")
        with tmp.open("wb") as out:
            for part in chunks:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, out, 4 << 20)
        if tmp.stat().st_size != size:
            raise IOError(dst)
        tmp.replace(dst)
        for part in chunks:
            part.unlink()


def baseline_config():
    return read(BASELINE / "out/config.yaml")


def initial_config(work):
    import transformers
    import torch
    import triton
    old = baseline_config()
    models = {arch: dict(old["models"][arch]) for arch in MODELS[:-1]}
    models["qwen"]["revision"] = read(ROOT / "EXP-01_gate0/out/config.yaml")["revision"]
    for arch in ("llama", "mistral"):
        models[arch]["revision"] = Path(models[arch]["path"]).name
    models["qwen3"] = dict(name="Qwen/Qwen3-8B", path=str(QWEN3_PATH), revision=QWEN3_REV,
                           shape=[36,2,8], GQA=4, head_dim=128, enable_thinking=False)
    config = dict(experiment=NAME, archives={"EXP-10":str(BASELINE / "out"), **old["archives"]},
                  models=models, seed=42, dtype="torch.bfloat16", attention="sdpa", weights_frozen=True,
                  test_split_touched=False, D_cal={a:old["D_cal"].get(a,old["D_cal"]["qwen"]) for a in MODELS},
                  budgets=list(BUDGETS), format="BF16_32b SoA", group_size=128, page_tokens=128,
                  slot_order=["layer","K_then_V","logical_kv_head"], slot_page_bytes={"BF16":32768,"2":4608,"4":8704},
                  quantizer=old["formats"]["affine"], axes={"K":"channel","V":"token"},
                  r4="first four D_cal books; EXP-10 4K native coordinates, 3840 prefix, 255 suffix inputs",
                  validation=dict(full_pg19=16, nested_pg19=8, suffix=256, curve_books=8,
                                  longbench_tasks=["hotpotqa","2wikimqa"], longbench_each=32,
                                  mistral_threshold=.80, decode="greedy, EXP-10 stopping and caps"),
                  selective_calibration=dict(anchors=12, early_stop_m=4, max_fraction=.10,
                                             curve=[0,4,8,12,16,24,32,48], MRR="(uniform-method)/(uniform-gold)",
                                             risk="R8 rank; two R4 standard errors and D_cal median-scaled L1 residual with shallow-layer weight"),
                  resources=dict(target_gpu_seconds=10800, peak_GiB=23.5),
                  environment=dict(torch=str(torch.__version__), transformers=transformers.__version__,
                                   triton=triton.__version__, cuda=torch.version.cuda))
    path = work / "out/config.yaml"
    if not path.exists():
        write(path, config)
    return read(path)


def do_prepare(work, arch, cfg, tok):
    import exp_11_quality as quality
    import exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze as e10
    old = baseline_config()
    cfg07, cfg08 = (read(Path(old["archives"][key])/"config.yaml") for key in ("EXP-07", "EXP-08"))
    prepared = quality.prepare(arch, tok, cfg07, cfg08, old, old["longbench_dev_row_index"])
    cal_tokens = e10.cal_books10("llama" if arch=="qwen3" else arch, tok, cfg["D_cal"][arch][:4],
                                 Path(old["D_cal_protocol"]["corpus"]))
    write(work / "private" / f"data-{arch}.json", dict(val=prepared, cal=cal_tokens))


def table_shape(values, layers, heads):
    if len(values) != layers*2*heads:
        raise ValueError("Incomplete flattened layer/KV/head LUT")
    return [[values[(2*l+a)*heads:(2*l+a+1)*heads] for a in (0,1)] for l in range(layers)]


def execute_stage(stage, arch, work, cfg, log):
    import torch
    import transformers
    import exp_11_calib as calib
    import exp_11_quality as quality
    import exp_11_triton as bench
    import exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze as e10
    details = cfg["models"][arch]
    layers, _, heads = details["shape"]
    private = work / "private"
    datafile = private / f"data-{arch}.json"
    if stage == "prepare" or (not datafile.is_file() and stage in ("cal","quality")):
        if not datafile.is_file():
            tok = transformers.AutoTokenizer.from_pretrained(details["path"], local_files_only=True)
            do_prepare(work, arch, cfg, tok)
        if stage == "prepare":
            return
    dest = private / f"{stage}-{arch}.json"
    if dest.is_file():
        return
    if stage == "triton":
        # Only use independently frozen per-model calibration; no model weights resident.
        plan = read(private / f"cal-{arch}.json")["plan"]
        tables = {}
        for b in BUDGETS:
            k = plan["k_by_budget"][b]
            layouts = quality.physical_maps(plan["by_k"][str(k)], layers, heads, k)
            tables[b] = dict(Budget_Verify=table_shape(plan["luts"][b]["Budget_Verify"], layers, heads),
                             Shared_PA=table_shape(layouts["Shared_PA"], layers, heads))
        previous = [read(p)["device"]["gpu_uuid"] for p in private.glob("triton-*.json")]
        if previous and set(previous) != {bench.require_4090()["gpu_uuid"]}:
            raise RuntimeError("Partial latency table belongs to another physical GPU")
        result = bench.run_triton_model(arch, tables, details["GQA"],
            log=lambda s:log("triton_check",reading=s),checkpoint_dir=private/"triton-progress")
    else:
        data = read(datafile)
        tok = transformers.AutoTokenizer.from_pretrained(details["path"], local_files_only=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(details["path"], dtype=torch.bfloat16,
                    attn_implementation="sdpa", local_files_only=True).eval().requires_grad_(False).to("cuda")
        c = model.config
        actual = [c.num_hidden_layers, 2, c.num_key_value_heads]
        if (actual != details["shape"] or c.num_attention_heads != heads*details["GQA"] or
                getattr(c, "head_dim", c.hidden_size//c.num_attention_heads) != 128 or
                c._attn_implementation != "sdpa" or any(p.requires_grad or p.dtype!=torch.bfloat16 for p in model.parameters())):
            raise RuntimeError(f"Loaded model configuration mismatch: {arch}")
        eos = model.generation_config.eos_token_id
        e10.e09.frozen.EOS = set(eos if isinstance(eos, list) else [eos])
        if stage == "cal":
            previous = read(BASELINE / "out/metrics.json")["module_a_clean_gold_and_hybrid"]
            historical = previous.get(arch, {}).get("delta_KLD_BF16_to_2g128")
            report, plan = calib.calibrate(model, data["cal"], log,
                            quality.extra_ks(data["val"], layers, heads), historical_bf16=historical)
            result = dict(report=report, plan=plan)
        else:
            saved = read(private / f"cal-{arch}.json")
            m1, m3a, pg, config, shared = quality.run_quality(
                arch, model, tok, data["val"], data["cal"], saved["plan"], log,
                checkpoint=private/f"quality-progress-{arch}")
            result = dict(m1=m1, m3a=m3a, m2=calib.finish_pg(saved["report"], saved["plan"], pg),
                          config=config, shared=shared)
    write(dest, result)


def quality_differences(q):
    rows = {}
    for dataset, cells in {**q["pg19"], **q["downstream"]}.items():
        if not cells:
            continue
        for key, row in cells.items():
            if not key.endswith("/Shared_PA"):
                continue
            other = cells[key.rsplit("/", 1)[0]+"/Unconstrained"]
            if dataset.isdigit():
                a, b = row["mean"], other["mean"]
                comparison = dict(KLD_delta=a-b, relative_KLD_delta=a/b-1 if b>0 else None)
            else:
                comparison = dict(score_delta_pt=row["score_pt"]-other["score_pt"], metric=row["metric"])
            rows[dataset+"/"+key.removesuffix("/Shared_PA")] = comparison
    return rows


def shared_order_passes(shared, timing):
    if any(row["hetero_pairs"] for row in shared.values()):
        return False
    for cell in timing["cells"].values():
        expected = shared[cell["budget"]]["physical_to_logical"]
        for mode in ("Shared_PA_FusedLUT","Shared_PA_2bucket"):
            layers = cell["layouts"][mode]["per_layer"]
            if [r["physical_to_logical"] for r in layers] != expected:
                return False
            if any(k != v for r in layers for k,v in r["pairs"]):
                return False
    return True


def slurm_records(work, ids, fields):
    cmd = ["sacct","-X","-n","-P","-j",",".join(sorted(ids)),"-o",fields]
    env = os.environ.copy()
    path = work/"private/slurm-accounting.conf"
    if path.exists():
        env["SLURM_CONF"] = str(path)
    run = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if run.returncode == 0:
        return run.stdout.splitlines()
    if "localhost:6819" not in run.stderr:
        raise RuntimeError(run.stderr)
    # On this cluster compute nodes inherit the head node's localhost setting.
    config = subprocess.check_output(["scontrol","show","config"],text=True)
    props = dict(line.split(" = ",1) for line in config.splitlines() if " = " in line)
    props = {key.strip():value.strip() for key,value in props.items()}
    src = Path(props["SLURM_CONF"]).read_text()
    lines = [line for line in src.splitlines() if not line.strip().lower().startswith("accountingstoragehost=")]
    path.write_text("\n".join(lines+["AccountingStorageHost="+props["SlurmctldHost[0]"]])+"\n")
    env["SLURM_CONF"] = str(path)
    return subprocess.check_output(cmd,env=env,text=True).splitlines()


def account_jobs(work, cfg, extra_jobs):
    log = work/"out/diag.log"
    events = [json.loads(line) for line in log.read_text().splitlines() if line]
    stages = {"cal","quality","triton"}
    ids = {str(r["slurm_job"]) for r in events if r.get("stage") in stages and r.get("slurm_job")}
    ids.update(extra_jobs)
    ids.update(j["id"] for j in cfg["resources"].get("slurm_gpu_jobs",[]))
    if not ids:
        return
    lines = slurm_records(work,ids,"JobIDRaw,JobName,State,ElapsedRaw,NodeList,AllocTRES")
    jobs = []
    for line in lines:
        job, name, state, seconds, node, alloc = line.split("|")[:6]
        if job in ids and ("gres/gpu=1" in alloc or "gpu=1" in alloc):
            jobs.append(dict(id=job, name=name, state=state, gpu_seconds=int(seconds), node=node))
    cfg["resources"]["slurm_gpu_jobs"] = jobs
    cfg["resources"]["total_gpu_seconds"] = sum(r["gpu_seconds"] for r in jobs)
    cfg["resources"]["peak_allocated_bytes"] = max((r.get("peak_allocated_bytes") or 0 for r in events),default=0)
    cfg["resources"]["first_gpu_stage_to_last_end_seconds"] = (
        max(r["time_unix"] for r in events if r.get("stage") in stages) -
        min(r["time_unix"] for r in events if r.get("stage") in stages))


def snapshot(work, cfg, extra_jobs):
    """Assemble available measurements after interruption without filling unmeasured cells."""
    import exp_11_quality as quality
    private, out = work/"private", work/"out"
    labels = ("module1_iso_byte", "module2_selective_calib", "module3_shared_order_and_triton")
    metrics = {name:{} for name in labels}
    metrics["status"] = {"complete":False,"stages_by_model":{}}
    luts = dict(encoding={"0":"2g128","3":"4g128"}, slot_order=cfg["slot_order"], models={})
    for arch in MODELS:
        layers, _, heads = cfg["models"][arch]["shape"]
        nslots = layers*heads*2
        files = {s:private/f"{s}-{arch}.json" for s in ("data","cal","quality","triton")}
        state = {s:p.exists() for s,p in files.items()}
        metrics["status"]["stages_by_model"][arch] = state
        if state["data"]:
            val = read(files["data"])["val"]
            details = dict(split=val["split"], aligned_32k=[{k:v for k,v in r.items() if k!="ids"} for r in val["paired"]])
            for field, suffix_tokens in (("nominal_iso_byte",0),("pg_iso_byte",256)):
                details[field] = {str(n):{f"{b}/W{w}":quality.iso_byte(nslots,(n-suffix_tokens)//128,b,w)
                    for b in quality.ANCHORS for w in quality.WINDOWS} for n in quality.LENGTHS}
            cfg.setdefault("effective",{})[arch] = details
            metrics[labels[0]][arch] = dict(iso_byte=details["pg_iso_byte"])
        if state["cal"]:
            cal = read(files["cal"])
            metrics[labels[1]][arch] = cal["report"]
            metrics[labels[0]][arch]["calibration_prediction"] = quality._predict(
                cal["plan"],nslots,quality.LENGTHS,None)
            tables = luts["models"][arch] = cal["plan"]["luts"]
            geometry = {}
            for b, row in tables.items():
                k = cal["plan"]["k_by_budget"][b]
                layouts = quality.physical_maps(cal["plan"]["by_k"][str(k)],layers,heads,k)
                geometry[b] = {name:quality.geometry(lut,layers,heads) for name,lut in layouts.items()}
                row["Shared_PA"] = layouts["Shared_PA"]
                for name,layout in (("Shared_PA","Shared_PA"),("Budget_Verify","Unconstrained")):
                    row[name+"_physical_to_logical"] = geometry[b][layout]["physical_to_logical"]
            metrics[labels[2]][arch] = dict(geometry=geometry)
        if state["quality"]:
            q = read(files["quality"])
            cfg["effective"][arch] = q["config"]
            metrics[labels[0]][arch], metrics[labels[1]][arch] = q["m1"], q["m2"]
            metrics[labels[2]][arch]["quality"] = q["m3a"]
        else:
            completed = sorted((private/f"quality-progress-{arch}").glob("*.json"))
            if completed:
                metrics.setdefault("partial_quality_samples",{})[arch] = {p.stem:read(p) for p in completed}
        if state["triton"]:
            metrics[labels[2]][arch]["triton"] = read(files["triton"])
        else:
            completed = sorted((private/"triton-progress"/arch).glob("*/*.json"))
            if completed:
                metrics[labels[2]][arch]["partial_triton_cells_by_GPU"] = {
                    str(p.relative_to(private/"triton-progress"/arch)):read(p)["cell"] for p in completed}
    account_jobs(work,cfg,extra_jobs)
    queue = subprocess.check_output(["squeue","-h","-u",os.environ["USER"],"-n",
        "EXP11-cal,EXP11-quality-triton,EXP11-archive","-o","%i|%j|%T|%R|%E|%V"],text=True)
    columns = ("id","name","state","reason","dependency","submitted_cluster_local")
    cfg["resources"]["queue_at_snapshot"] = dict(time_unix=time.time(),
        jobs=[dict(zip(columns,line.split("|"))) for line in queue.splitlines() if line.strip()])
    write(out/"config.yaml",cfg)
    write(out/"metrics.json",metrics)
    write(out/"luts.json",luts)


def archive(work, cfg, extra_jobs=()):
    dst, private = work / "out", work / "private"
    cfg["resources"].pop("queue_at_snapshot",None)
    cfg["effective_defaults"] = dict(pg_context="Includes 256 target tokens; B_total uses resident prefix pages",
        stage1_downstream="Whole pages preceding the question; prompt length capped at 16384",
        decode_batches="Unique identical policies coalesced; 1 to 8 independent policies per forward by available memory",
        PG19_MRR="Equal-book mean KLD, identical books for uniform and gold; nonpositive denominator is undefined",
        FP32="Full-prefix SDPA; stream FP32 blocks and hold inactive BF16 blocks on CPU when required",
        physical_order="Sort each layer by (K width, V width, logical index); both tensors use that order",
        Qwen3_UUID="Inherited Qwen2.5 tier; native Qwen3 template with enable_thinking=False",
        triton="4090, W=1, sink=1, seeded randomized page addresses and legal payloads, same split-KV and reduction kernel")
    modules = ["module1_iso_byte","module2_selective_calib","module3_shared_order_and_triton"]
    metrics = {key:{} for key in modules}
    luts = dict(encoding={"0":"2g128","3":"4g128"}, slot_order=cfg["slot_order"], models={})
    checks = {}
    uuids = set()
    for arch in MODELS:
        q = read(private / f"quality-{arch}.json")
        t = read(private / f"triton-{arch}.json")
        c = read(private / f"cal-{arch}.json")
        cfg.setdefault("effective", {})[arch] = q["config"]
        metrics[modules[0]][arch] = q["m1"]
        metrics[modules[1]][arch] = q["m2"]
        q["m3a"]["Shared_PA_minus_Unconstrained"] = quality_differences(q["m3a"])
        for cell in t["cells"].values():
            rows = cell["layouts"]
            shared = rows[cell["faster_Shared_PA"]]["full_model"]["median_us"]
            cell["heterogeneous_minus_faster_Shared_PA_us"] = {
                name:rows[name]["full_model"]["median_us"]-shared
                for name in ("Unconstrained_FusedLUT","Unconstrained_Split")}
        metrics[modules[2]][arch] = dict(quality=q["m3a"], triton=t)
        tables = luts["models"][arch] = c["plan"]["luts"]
        for b, row in tables.items():
            row["Shared_PA"] = q["shared"][b]["logical_lut"]
            row["Shared_PA_physical_to_logical"] = q["shared"][b]["physical_to_logical"]
            _, _, heads = cfg["models"][arch]["shape"]
            g = __import__("exp_11_quality").geometry(row["Budget_Verify"], len(row["Budget_Verify"])//(2*heads), heads)
            row["Budget_Verify_physical_to_logical"] = g["physical_to_logical"]
        split = q["config"]["split"]
        checks[arch] = dict(split=(not split["D_cal_overlap"] and not split["forbidden_overlap"] and
                                   not split["test_split_touched"] and split["question_in_stage1_count"] == 0),
                            shared=shared_order_passes(q["shared"],t),
                            precision=q["m2"]["fp32_anchor"]["passed"],
                            triton=all(math.isfinite(v) and v <= .005 for v in t["numerical_alignment"].values())
                                   and t["roofline"]["go"])
        uuids.add(t["device"]["gpu_uuid"])
    if len(uuids)!=1:
        raise ValueError("Latency table uses more than one physical GPU")
    all_audits = [metrics[modules[1]][a]["budget_audit"][b] for a in MODELS for b in BUDGETS]
    metrics[modules[1]]["cross_model_budget_summary"] = {}
    for method in ("Local_MSE","1st_Order_Taylor","NLGN_Unverified","NLGN_Fixed_H16","Budget_Verify"):
        mrr = [r[method]["pg19_16k"]["mrr"] for r in all_audits]
        finite = [v for v in mrr if v is not None]
        n = sum(r[method]["missed_count"]>0 for r in all_audits)
        metrics[modules[1]]["cross_model_budget_summary"][method] = dict(cells=len(all_audits),
            cells_with_boundary_misses=n, boundary_error_frequency=n/len(all_audits),
            defined_MRR_cells=len(finite), mean_MRR=statistics.fmean(finite) if finite else None)
    missing = [a+"/UUID_16K" for a in MODELS if cfg["effective"][a]["needle_count"] is None]
    metrics["status"] = dict(complete=not missing, all_stages_finished=True, unavailable=missing,
        stages_by_model={a:dict(data=True,cal=True,quality=True,triton=True) for a in MODELS})
    metrics["self_checks"] = checks
    account_jobs(work,cfg,extra_jobs)
    write(dst / "metrics.json", metrics)
    write(dst / "luts.json", luts)
    write(dst / "config.yaml", cfg)


def run(args):
    import torch
    work = args.work
    cfg = initial_config(work)
    if args.stage=="snapshot":
        snapshot(work,cfg,args.account_jobs)
        return
    if args.stage=="archive":
        archive(work, cfg,args.account_jobs)
        return
    gpu = args.stage!="prepare"
    if gpu:
        from exp_11_triton import require_4090
        if args.account_jobs:
            # Include failed GPU attempts and the pilot, as in the EXP-10 accounting.
            job_ids = set(args.account_jobs) | {os.environ["SLURM_JOB_ID"]}
            job_ids.update(j["id"] for j in cfg["resources"].get("slurm_gpu_jobs",[]))
            lines = slurm_records(work,job_ids,"JobIDRaw,ElapsedRaw")
            prior = sum(int(line.split("|")[1]) for line in lines
                        if line.split("|")[0] in job_ids)
            remaining = 10800-prior-10
            if remaining <= 0:
                raise RuntimeError("EXP-11 GPU time exhausted")
            def deadline(signum, frame):
                raise TimeoutError("EXP-11 cumulative GPU limit reached; private checkpoints retained")
            signal.signal(signal.SIGALRM,deadline)
            signal.alarm(remaining)
        if torch.cuda.device_count()!=1:
            raise RuntimeError("Expected a single visible RTX 4090")
        info = require_4090()
        free, total = torch.cuda.mem_get_info()
        outside_allocator = max(0,total-free-torch.cuda.memory_reserved())
        limit = int(23.5*2**30) - outside_allocator - 384*2**20
        torch.cuda.set_per_process_memory_fraction(min(1,limit/total))
        info["allocator_limit_bytes"] = limit
        info["initial_non_allocator_bytes"] = outside_allocator
        cfg["hardware"] = info
        write(work/"out/config.yaml", cfg)
    for stage in (("cal","quality","triton") if args.stage=="all" else (args.stage,)):
        for arch in args.arch:
            random.seed(42)
            torch.manual_seed(42)
            def log(event, **fields):
                row = dict(event=event, time_unix=time.time(), stage=stage, model=arch,
                           slurm_job=os.environ.get("SLURM_JOB_ID"), **fields)
                with (work/"out/diag.log").open("a",encoding="utf-8") as out:
                    out.write(json.dumps(row, allow_nan=False)+"\n")
                print(json.dumps(row), flush=True)
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            log("start")
            start = time.monotonic()
            status = "complete"
            try:
                execute_stage(stage, arch, work, cfg, log)
            except Exception as error:
                status = type(error).__name__
                raise
            finally:
                peak = reserved = None
                if gpu:
                    gc.collect()
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated()
                    reserved = torch.cuda.max_memory_reserved()
                    torch.cuda.empty_cache()
                log("end", status=status, seconds=time.monotonic()-start, peak_allocated_bytes=peak,
                    peak_reserved_bytes=reserved)
            if stage=="prepare":
                data = read(work/"private"/f"data-{arch}.json")["val"]
                log("32k_alignment", books=[{k:v for k,v in r.items() if k!="ids"} for r in data["paired"]])
    if args.stage=="all":
        archive(work,cfg,args.account_jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fetch", "prepare", "cal", "quality", "triton", "archive", "snapshot", "all"), default="all")
    parser.add_argument("--work", type=Path, default=ROOT / NAME)
    parser.add_argument("--arch", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--account-jobs", nargs="*", default=(), help="additional EXP-11 GPU pilot job IDs")
    args = parser.parse_args()
    if args.stage == "fetch":
        fetch(args.work)
    else:
        run(args)


if __name__ == "__main__":
    main()
