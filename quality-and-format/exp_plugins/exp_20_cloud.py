"""EXP-20 C2. Launch from the experiment directory with the A800 UUID visible."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import yaml

from exp_20_digest import FROZEN, digest, frozen


ROOT = Path(__file__).resolve().parent
DRIVER = ROOT / "exp_20_rebuttal_closure_short_e2e_microarch_and_cross_arch.py"
PART = "part_3_a800_blind_probe"
MODEL = "llama"
LIMIT = 5400
MANIFEST_SHA = "1bb7b5dbd44617cbb39d54bfce348442991c88448a3bb11959da8778fc7cb59e"
CASES = {f"llama/{n}/{b}/Unconstrained" for n,b in ((4096,1),(4096,4),(16384,4),(16384,16))}
CASES.add("llama/4096/1/Shared_PA")
WORKERS = 16
BLOCK = 8 << 20
SCRATCH = ".exp20_c2_scratch"
RETRY = 75


def event(out, name, **fields):
    record = dict(utc=datetime.now(timezone.utc).isoformat(), event=name, **fields)
    with (out/"diag.log").open("a") as stream:
        print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)


def origin(out):
    diag = out/"diag.log"
    if diag.exists():
        with diag.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("event") == "cloud_job_start":
                    return row["start_epoch"]
                if row.get("event") == "start" and row.get("module") == "C2":
                    return datetime.fromisoformat(row["utc"]).timestamp()
    return time.time()


def metrics(out):
    p = out/"metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


def scratch_dir(root, start, create=True):
    work = root / SCRATCH
    tag = work / ".owner.json"
    identity = dict(experiment="EXP-20", module="C2", root=str(root.resolve()), start_epoch=start,
                    manifest_sha256=MANIFEST_SHA, range_bytes=BLOCK)
    if not work.exists() and not work.is_symlink():
        if not create:
            return None
        work.mkdir(mode=0o700)
        with tag.open("x") as stream:
            json.dump(identity, stream)
    if (work.is_symlink() or not work.is_dir() or tag.is_symlink() or not tag.is_file()
            or work.stat().st_uid != os.getuid() or json.loads(tag.read_text()) != identity):
        raise ValueError(f"Cannot verify scratch ownership: {work}")
    return work


class DownloadRetry(RuntimeError):
    pass


def copy_range(source, target, start, end):
    with source.open("rb") as inp, target.open("r+b") as dest:
        inp.seek(start)
        dest.seek(start)
        while start < end:
            data = inp.read(min(1 << 20, end-start))
            if not data:
                raise OSError("Short local weight shard")
            dest.write(data)
            start += len(data)


def resumable_shard(fetch, target, info, urls, local, out):
    size = int(info["size"])
    sha = info["sha256"]
    if target.exists():
        if target.stat().st_size != size or not fetch._verify(target, sha):
            raise ValueError(f"Verified shard changed: {target.name}")
        return
    part, bitmap = target.with_suffix(".part"), target.with_suffix(".ranges")
    count = (size + BLOCK - 1)//BLOCK
    if not (part.exists() and part.stat().st_size == size and bitmap.is_file() and bitmap.stat().st_size == count):
        with part.open("wb") as stream:
            stream.truncate(size)
        bitmap.write_bytes(bytes(count))
    done = bitmap.read_bytes()
    use_local = local is not None and local.is_file() and local.stat().st_size == size
    pending = [n for n in range(count) if done[n] != ord("1")]
    event(out,"shard_resume",shard=target.name,blocks_done=count-len(pending),blocks_total=count,
          source="mounted" if use_local else "network")
    def transfer(n):
        start, end = n*BLOCK, min((n+1)*BLOCK, size)
        if use_local:
            copy_range(local, part, start, end)
        else:
            fetch._transfer(urls[n % len(urls)], part, size, start, end)
    failed = []
    with ThreadPoolExecutor(WORKERS) as pool, bitmap.open("r+b", buffering=0) as status:
        jobs = {pool.submit(transfer,n):n for n in pending}
        for task in as_completed(jobs):
            n = jobs[task]
            try:
                task.result()
            except (OSError, RuntimeError) as exc:
                failed.append(n)
                if len(failed) <= 4:
                    event(out,"range_failed",shard=target.name,block=n,error_type=type(exc).__name__)
                continue
            status.seek(n)
            status.write(b"1")
    if failed:
        raise DownloadRetry(f"{target.name}: {len(failed)} of {count} blocks still pending")
    if not fetch._verify(part, sha):
        bitmap.unlink()
        raise ValueError(f"{target.name}: SHA-256 differs from frozen manifest")
    part.replace(target)
    bitmap.unlink()
    event(out,"shard_verified",shard=target.name,sha256=sha,size_bytes=size)


def fetch_model(out, source=None, mirrors=(), attempt=1):
    """Only the controller's foreground download subprocess calls this function."""
    import exp_18_fetch as fetch
    manifest = Path("manifest.json")
    if digest(manifest) != MANIFEST_SHA:
        raise ValueError("Frozen EXP-18 model manifest mismatch")
    info = json.loads(manifest.read_text())[MODEL]
    spec = json.loads(Path("exp15_bundle.json").read_text())["models"][MODEL]
    target = Path("weights")/MODEL
    required = sum(shard["size"] for shard in info["files"].values())
    target.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(".").free
    reserved = sum(p.stat().st_blocks*512 for p in target.iterdir() if p.is_file())
    event(out, "before_llama_download", free_bytes=free, weight_bytes=required,
          revision=spec["revision"], manifest_sha256=MANIFEST_SHA, workers=WORKERS, block_bytes=BLOCK)
    if free + reserved < max(20_000_000_000, required + (1 << 30)):
        raise OSError("Insufficient free disk for Llama shards")
    mirrors = list(mirrors) or [
        f"https://modelscope.cn/api/v1/models/{fetch.LLAMA}/repo?Revision=master&FilePath={{file}}",
        f"{fetch.BASE}/{fetch.LLAMA}/resolve/master/{{file}}"]
    shift = (attempt-1) % len(mirrors)
    mirrors = mirrors[shift:] + mirrors[:shift]
    for name in (*info["files"], *info["metadata"]):
        if Path(name).name != name or name in ("", ".."):
            raise ValueError("Invalid manifest filename")
    for name, shard in info["files"].items():
        resumable_shard(fetch,target/name,shard,[s.replace("{file}", name) for s in mirrors],
                        source/name if source is not None else None,out)
    for name, content in info["metadata"].items():
        (target/name).write_text(content,encoding="utf8")
    event(out, "after_llama_download", free_bytes=shutil.disk_usage(".").free, sha256_verified=True)


def foreground(args, cwd, env, deadline):
    seconds = deadline - time.time()
    if seconds <= 0:
        raise TimeoutError("C2 reached its 5400 s wall limit")
    child = subprocess.Popen(args, cwd=cwd, env=env, start_new_session=True)
    try:
        code = child.wait(timeout=seconds)
        if code:
            raise subprocess.CalledProcessError(code, args)
    finally:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def checkpoint(out, lifecycle, error):
    path = out/"config.yaml"
    cfg = yaml.safe_load(path.read_text()) if path.exists() else {}
    if "code_sha256" not in cfg:
        cfg["controller_only"] = True
    cfg.setdefault("experiment", "EXP-20_rebuttal_closure_short_e2e_microarch_and_cross_arch")
    cfg["cloud_lifecycle"] = lifecycle
    state = cfg.setdefault("modules", {}).setdefault("C2", {})
    state["hard_limit_s"] = LIMIT
    if error is not None:
        if str(error).lower().startswith("kill:") or state.get("decision")=="Kill":
            state["decision"] = "Kill"
        else:
            state["decision"] = "Incomplete"
        state["controller_error"] = str(error)
    else:
        state.pop("controller_error", None)
    state.update(phase_elapsed_s=state.get("elapsed_s", 0), elapsed_s=lifecycle["total_wall_s"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(cfg,default_flow_style=None,sort_keys=False,allow_unicode=True))
    tmp.replace(path)
    if not (out/"metrics.json").exists():
        (out/"metrics.tmp").write_text('{"C2":{}}\n')
        (out/"metrics.tmp").replace(out/"metrics.json")


def run(output_root, source=None, mirrors=(), cleanup=False):
    out = output_root / PART
    out.mkdir(parents=True,exist_ok=True)
    with (output_root/".exp20_c2_controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = origin(out)
        if cleanup:
            work = scratch_dir(output_root, start, create=False)
            if work is not None:
                shutil.rmtree(work)
                event(out,"scratch_cleanup",reason="explicit",free_bytes=shutil.disk_usage(output_root).free)
                conf = out/"config.yaml"
                if conf.exists():
                    cfg = yaml.safe_load(conf.read_text())
                    cfg.setdefault("cloud_lifecycle",{}).update(scratch_retained=False,cleanup_reason="explicit")
                    tmp = conf.with_suffix(".tmp")
                    tmp.write_text(yaml.safe_dump(cfg,sort_keys=False))
                    tmp.replace(conf)
            return
        conf = out/"config.yaml"
        cfg = yaml.safe_load(conf.read_text()) if conf.exists() else {}
        if cfg.get("cloud_lifecycle",{}).get("completed"):
            if frozen()!=FROZEN:
                raise ValueError("Kill: frozen input mismatch before completed archive check")
            return
        if cfg.get("modules",{}).get("C2",{}).get("decision")=="Kill":
            raise ValueError("Kill: prior C2 red line")

        deadline = start + LIMIT
        life = dict(start_epoch=start,deadline_epoch=deadline,limit_s=LIMIT,model=MODEL,
                    mirror="ModelScope",manifest_sha256=MANIFEST_SHA,download_workers=WORKERS,
                    download_block_bytes=BLOCK,download_overlaps_gpu_timing=False,completed=False)
        event(out,"cloud_job_start",start_epoch=start,deadline_epoch=deadline,free_bytes=shutil.disk_usage(".").free)
        err = None
        work = None
        try:
            life["start_sha256"] = frozen()
            if life["start_sha256"] != FROZEN:
                raise ValueError("Kill: frozen inputs changed at startup")
            manifest = Path("manifest.json").resolve()
            if digest(manifest)!=MANIFEST_SHA:
                raise ValueError("Frozen EXP-18 model manifest mismatch")
            bundle_file = Path("exp15_bundle.json").resolve()
            bundle = json.loads(bundle_file.read_text())
            if bundle["test_split_touched"] or bundle["split"]!="EXP-11 Dev_Val PG-19":
                raise ValueError("Kill: split")
            life["model_revision"] = bundle["models"][MODEL]["revision"]
            life["weight_shards"] = json.loads(manifest.read_text())[MODEL]["files"]
            if cfg.get("controller_only") and "code_sha256" not in cfg:
                event(out, "previous_controller_checkpoint", checkpoint=cfg)
                conf.unlink()
            rows = metrics(out).get("C2",{})
            work = scratch_dir(output_root, start)
            for asset in (bundle_file, manifest):
                link = work/asset.name
                if not link.is_symlink() and not link.exists():
                    link.symlink_to(asset)
                if not link.is_symlink() or link.resolve()!=asset:
                    raise ValueError(f"Unexpected input in owned scratch: {link}")
            env = dict(os.environ, HF_HOME=str(work/"hf"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONDONTWRITEBYTECODE="1")
            def phase(name):
                event(out,"controller_phase",phase=name,remaining_s=deadline-time.time())
                foreground([sys.executable,"-Bu",str(DRIVER),"--phase",name,"--output-root",str(output_root)],
                           work,env,deadline)
            if any("synth" not in rows.get(k,{}) for k in CASES):
                phase("cloud_synth")
                rows = metrics(out)["C2"]
            if not all(rows[k]["synth"]["real_weights_loaded"] is False for k in CASES):
                raise ValueError("Kill: real weights in synthetic probe")
            if any(not rows[k].get("completed") for k in CASES):
                life["disk_free_before_download_bytes"] = shutil.disk_usage(work).free
                command = [sys.executable,"-Bu",str(Path(__file__).resolve()),"--download-worker",
                           "--output-root",str(output_root)]
                if source:
                    command += ["--weights-source",str(source.resolve())]
                    life["alternate_weights_dir"] = str(source.resolve())
                for url in mirrors:
                    command += ["--mirror-url",url]
                attempt = 0
                while True:
                    attempt += 1
                    try:
                        foreground(command+["--attempt",str(attempt)],work,env,deadline)
                        break
                    except subprocess.CalledProcessError as exc:
                        if exc.returncode != RETRY:
                            raise
                        remaining = deadline-time.time()
                        event(out,"download_retry",attempt=attempt,remaining_s=remaining)
                        time.sleep(min(3,max(0,remaining)))
                life["disk_free_after_download_bytes"] = shutil.disk_usage(work).free
                life["download_verified"] = True
            phase("cloud_blind")
            data = metrics(out)
            if not data["C2_summary"]["coverage"]:
                raise RuntimeError("C2 coverage incomplete")
            life["completed"] = True
        except BaseException as exc:
            err = exc
            raise
        finally:
            end_error = None
            try:
                life["end_sha256"] = frozen()
                if life["end_sha256"] != FROZEN:
                    end_error = ValueError("Kill: frozen inputs changed at end")
            except OSError as exc:
                end_error = exc
            if end_error is not None:
                life["completed"] = False
            reason = ("completed" if life["completed"] else "deadline" if time.time() >= deadline else
                      "kill" if str(end_error or err).lower().startswith("kill:") else None)
            if work is not None and reason is not None:
                shutil.rmtree(scratch_dir(output_root,start,create=False))
            life["scratch_retained"] = (output_root/SCRATCH).exists()
            life["cleanup_reason"] = reason
            if life["scratch_retained"]:
                life["scratch_path"] = str(output_root/SCRATCH)
            event(out,"scratch_retained" if life["scratch_retained"] else "scratch_cleanup",
                  reason=reason,remaining_s=deadline-time.time())
            life["total_wall_s"] = time.time()-start
            life["disk_free_after_cleanup_bytes"] = shutil.disk_usage(output_root).free
            event(out,"controller_end",elapsed_s=life["total_wall_s"],completed=life["completed"],
                  disk_free_bytes=life["disk_free_after_cleanup_bytes"],
                  error=None if err is None and end_error is None else str(end_error or err))
            checkpoint(out,life,end_error or err)
            if end_error is not None:
                raise end_error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",type=Path,default=Path("."))
    parser.add_argument("--weights-source",type=Path,help="Read matching Llama shards from this directory")
    parser.add_argument("--mirror-url",action="append",default=[],help="Alternate HTTPS URL template containing {file}")
    parser.add_argument("--cleanup-scratch",action="store_true",help="Discard this run's owned weight and download cache")
    parser.add_argument("--download-worker",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--attempt",type=int,default=1,help=argparse.SUPPRESS)
    args = parser.parse_args()
    dst = args.output_root.resolve()
    if args.download_worker:
        try:
            fetch_model(dst/PART,args.weights_source,args.mirror_url,args.attempt)
        except DownloadRetry as exc:
            event(dst/PART,"download_incomplete",error=str(exc))
            sys.exit(RETRY)
    else:
        def stop(signum, frame):
            raise InterruptedError(f"C2 controller interrupted by signal {signum}")
        signal.signal(signal.SIGTERM,stop)
        run(dst,args.weights_source,args.mirror_url,args.cleanup_scratch)
