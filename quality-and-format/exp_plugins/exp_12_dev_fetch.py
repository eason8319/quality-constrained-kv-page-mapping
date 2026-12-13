"""Stage the two fixed public Qwen2.5 snapshots on the cluster using CPU only."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import argparse
import time

from exp_12_dev import SCALE_MODELS


def fetch(arch, spec, stage_metadata=False):
    repo, revision = spec["name"], spec["revision"]
    snapshot = Path.home()/"hf-cache"/"hub"/("models--"+repo.replace("/", "--"))/"snapshots"/revision
    work = Path(__file__).resolve().parent/"private"/("download-"+revision)
    work.mkdir(parents=True, exist_ok=True)
    snapshot.mkdir(parents=True, exist_ok=True)
    args = ["curl", "-4", "-fLsS", "--connect-timeout", "8", "--speed-time", "45",
            "--speed-limit", "25000", "--retry", "3"]
    metadata = None
    for base in ("https://hf-mirror.com", "https://huggingface.co"):
        manifest = work/(base.split("//")[1]+".json")
        if manifest.is_file():
            metadata = json.loads(manifest.read_bytes())
        else:
            probe = subprocess.run(args+["--max-time", "60",
                                         f"{base}/api/models/{repo}/revision/{revision}?blobs=true"],
                                   stdout=subprocess.PIPE)
            if probe.returncode == 0:
                metadata = json.loads(probe.stdout)
                if metadata.get("sha") == revision:
                    manifest.write_bytes(probe.stdout)
        if metadata and metadata.get("sha") == revision:
            break
    if not metadata or metadata.get("sha") != revision:
        raise RuntimeError(f"Could not resolve fixed {repo} revision {revision} on this node")
    files = []
    for item in metadata["siblings"]:
        filename = item["rfilename"]
        if "/" in filename or not filename.endswith((".json", ".safetensors", ".txt")):
            continue
        final, size = snapshot/filename, item["size"]
        if final.is_file() and final.stat().st_size == size:
            continue
        if stage_metadata:
            if filename.endswith(".safetensors"):
                continue
            final = work/(filename+".partial")
        files.append((filename, final, size))

    def download(task):
        name, final, size = task
        part = work/(name+(".metadata-tmp" if stage_metadata else ".partial"))
        for attempt in range(6):
            offset = part.stat().st_size if part.is_file() else 0
            if offset == size:
                part.replace(final)
                return
            url = f"{base}/{repo}/resolve/{revision}/{name}"
            if name.endswith(".safetensors"):
                url += f"?exp12_start={offset}"
            result = subprocess.run([
                "curl", "-4", "-fLsS", "--connect-timeout", "15", "--max-time", "1200",
                "--speed-time", "75", "--speed-limit", "4096", "-C", "-", "-o", str(part),
                "-w", "%{http_code}", url],
                stdout=subprocess.PIPE, text=True)
            if result.returncode == 0 and part.is_file() and part.stat().st_size == size:
                part.replace(final)
                # These are private partial ranges from the superseded 64 MiB transport.
                for chunk in work.glob(name+".[0-9]*"):
                    if chunk.suffix[1:].isdigit():
                        chunk.unlink()
                print(f"{arch} ready {name}", flush=True)
                return
            delay = min(60 * 2**attempt, 600) if result.stdout == "429" else min(15 * 2**attempt, 180)
            print(f"{arch} {name} HTTP {result.stdout}, retry in {delay}s", flush=True)
            time.sleep(delay)
        raise OSError(f"Incomplete model file {name}")

    # One resumable transfer per HF shard keeps the mirror's request rate low.
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(download, files))
    print(f"{arch} {'metadata staged' if stage_metadata else 'ready'} {snapshot}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-metadata", action="store_true")
    options = parser.parse_args()
    for arch, model in SCALE_MODELS.items():
        fetch(arch, model, options.stage_metadata)
