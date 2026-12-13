"""ModelScope range downloads with frozen per-shard SHA-256 verification."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
from time import monotonic, sleep

import requests


WORKERS = 8
BLOCK = 128 << 20
CHUNK = 1 << 20
BASE = "https://modelscope.cn/models"
LLAMA = "LLM-Research/Meta-Llama-3.1-8B-Instruct"


def _request(url, start, end, timeout):
    return requests.get(url, stream=True, timeout=timeout, headers={
        "Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity"})


def _check(response, start, end, size=None):
    expected = f"bytes {start}-{end-1}/"
    actual = response.headers.get("Content-Range", "")
    if response.status_code != 206 or not actual.startswith(expected):
        raise requests.RequestException(f"HTTP {response.status_code}, invalid Content-Range {actual}")
    if size is not None and actual != expected + str(size):
        raise ValueError(f"Mirror shard size differs from manifest: {actual}, expected {size}")


def speed_test():
    url = f"{BASE}/Qwen/Qwen2.5-7B-Instruct/resolve/master/model-00001-of-00004.safetensors"
    seconds = 30
    deadline = monotonic() + seconds

    def probe(worker):
        received = errors = 0
        start = worker*BLOCK
        while monotonic() < deadline:
            try:
                with _request(url, start, start+BLOCK, timeout=4) as r:
                    _check(r, start, start+BLOCK)
                    for chunk in r.iter_content(64 << 10):
                        if monotonic() >= deadline:
                            break
                        received += len(chunk)
                start = (start + WORKERS*BLOCK) % (24*BLOCK)
            except requests.RequestException:
                errors += 1
                sleep(0.5)
        return received, errors

    with ThreadPoolExecutor(WORKERS) as pool:
        counts, failures = zip(*pool.map(probe, range(WORKERS)))
    if not sum(counts):
        raise RuntimeError("ModelScope 30 s speed test received no bytes")
    return dict(url=url, seconds=seconds, workers=WORKERS, bytes_received=sum(counts),
                MB_s=sum(counts)/(seconds*1e6), request_errors=sum(failures))


def _transfer(url, path, size, start, end):
    """Workers use disjoint regions and independent file offsets."""
    with path.open("r+b") as f:
        f.seek(start)
        for attempt in range(6):
            try:
                with _request(url, start, end, timeout=(10, 20)) as r:
                    _check(r, start, end, size)
                    for chunk in r.iter_content(CHUNK):
                        if start+len(chunk) > end:
                            raise ValueError("Response exceeds requested range")
                        f.write(chunk)
                        start += len(chunk)
                        if start == end:
                            return
                raise requests.RequestException("Short response")
            except requests.RequestException as exc:
                if attempt == 5:
                    # Avoid logging redirected URLs containing short-lived credentials.
                    raise RuntimeError(f"{path.name}: range {start}-{end-1} failed ({type(exc).__name__})") from None
                sleep(min(2**attempt, 8))


def _verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8*CHUNK), b""):
            digest.update(data)
    return digest.hexdigest() == expected


def _shard(url, target, info):
    size, sha = int(info["size"]), info["sha256"].lower()
    if target.exists():
        if target.stat().st_size != size or not _verify(target, sha):
            raise ValueError(f"{target.name}: existing file differs from manifest")
        return 0
    part = target.with_suffix(".part")
    bitmap = target.with_suffix(".ranges")
    blocks = (size+BLOCK-1)//BLOCK
    if not part.exists() or part.stat().st_size != size or not bitmap.exists():
        bitmap.write_bytes(bytes(blocks))
        with part.open("wb") as f:
            f.truncate(size)
    done = bitmap.read_bytes()
    received = 0
    with bitmap.open("r+b") as status, ThreadPoolExecutor(WORKERS) as pool:
        pending = {}
        for i in range(blocks):
            if done[i:i+1] == b"1":
                continue
            start, end = i*BLOCK, min(size, (i+1)*BLOCK)
            pending[pool.submit(_transfer, url, part, size, start, end)] = (i, end-start)
        for task in as_completed(pending):
            task.result()
            i, count = pending[task]
            status.seek(i)
            status.write(b"1")
            status.flush()
            received += count
    if not _verify(part, sha):
        bitmap.unlink()
        raise ValueError(f"{target.name}: sha256 differs from frozen manifest")
    part.replace(target)
    bitmap.unlink()
    return received


def download(model, spec, manifest, dest, log):
    repo = LLAMA if model == "llama" else spec["repo_id"]
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    for name in (*manifest["files"], *manifest["metadata"]):
        if Path(name).name != name or name in ("", ".."):
            raise ValueError(f"Invalid manifest filename: {name}")
    for name, info in manifest["files"].items():
        started = monotonic()
        received = _shard(f"{BASE}/{repo}/resolve/master/{name}", dest/name, info)
        log("shard_verified", model=model, repo=repo, shard=name, sha256=info["sha256"],
            downloaded_bytes=received, seconds=monotonic()-started)
    for name, contents in manifest["metadata"].items():
        (dest/name).write_text(contents, encoding="utf-8")
