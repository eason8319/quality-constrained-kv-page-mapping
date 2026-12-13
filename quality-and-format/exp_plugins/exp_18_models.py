"""Part B model order, per-cell budget gate and weight lifecycle."""
from pathlib import Path
import shutil

import exp_16_run as base
import exp_18_matrix as matrix
from exp_18_fetch import download

MAIN = ("llama", "qwen", "qwen3", "mistral")
LARGE = "qwen25_14b"
MODELS = (*MAIN, LARGE)
REGULAR = [(n, b, "USD") for n in (4096, 16384) for b in (1, 4, 16)]
MANDATORY = {m: list(REGULAR) for m in MAIN}
MANDATORY["qwen3"].append((16384, 32, "US"))
MANDATORY[LARGE] = [(16384, 8, "USD")]
EXTRA = {
    "llama": [(16384, 32, "US")],
    "qwen": [(16384, 32, "USD")],
    "qwen3": [],
    "mistral": [(16384, 32, "US")],
    LARGE: [(16384, 16, "US"), (4096, 16, "USD"), (16384, 4, "USD"),
            (4096, 32, "USD"), (4096, 4, "USD")],
}
REQUIRED = {f"{m}/{n}/{b}" for m, cells in MANDATORY.items() for n, b, _ in cells}
OPTIONAL = {f"{m}/{n}/{b}" for m, cells in EXTRA.items() for n, b, _ in cells}
WEIGHTS = Path("weights")
CACHE = Path("hf_exp18")


def _admit(ctx, model, length, batch, order):
    # Include independent solo processes and a reload for dual cells.
    cost = 360 if order == "US" else 250 if length*batch >= 131072 else 160
    reserve = 1800 if model != LARGE else 0
    now = ctx.elapsed()
    return dict(elapsed_s=now, estimated_cell_s=cost, reserved_14b_s=reserve,
                admitted=now+cost+reserve <= 9000)


def _load(ctx, model, dest, life):
    if any(p.name != model for p in WEIGHTS.iterdir()):
        raise RuntimeError("Another model occupies the experiment weights directory")
    if "before_download" not in life:
        if dest.exists():
            raise RuntimeError(f"Untracked weights directory: {dest}")
        check = ctx.resources()
        minimum = (35 if model == LARGE else 20)*10**9
        ctx.log("before_download", model=model, minimum_free_bytes=minimum, resources=check)
        if check["disk_free_bytes"] < minimum:
            raise OSError(f"Insufficient disk before {model}: {check['disk_free_bytes']} < {minimum}")
        life["before_download"] = check
        ctx.save()
    if "after_download" not in life:
        download(model, ctx.bundle["models"][model], ctx.manifest[model], dest, ctx.log)
        life["after_download"] = ctx.resources()
        ctx.log("after_download", model=model, resources=life["after_download"])
        ctx.save()
    life["before_load"] = ctx.resources()
    ctx.mon.ram_bytes = life["before_load"]["ram_bytes"]
    life["host_below_96_GiB"] = ctx.mon.ram_bytes < 96*2**30
    ctx.log("host_ram_gate", model=model, resources=life["before_load"],
            current_batch_prefixes_only=True, one_book_threshold_fraction=0.65)


def _cells(ctx, model, dest, life):
    rows = ctx.data["matrix"]
    books = ctx.bundle["books"][model]
    engine = None
    if model in ("llama", "qwen") and "passed" not in ctx.data["factorial"].get(model, {}):
        engine = ctx.engine(model, dest)
        ctx.factor(engine, model)
    for n, b, order in MANDATORY[model] + EXTRA[model]:
        key = f"{model}/{n}/{b}"
        if "passed" in rows.get(key, {}):
            continue
        if key in OPTIONAL:
            gates = life.setdefault("optional", {})
            if key not in rows:
                gates[key] = _admit(ctx, model, n, b, order)
                ctx.log("optional_gate", cell=key, **gates[key])
                if not gates[key]["admitted"]:
                    continue
        row = rows.setdefault(key, dict(order=order, optional=key in OPTIONAL))
        ctx.log("matrix_start", cell=key, order=order)
        if order == "US":
            singles = row.setdefault("solo", {})
            for method in (matrix.D, matrix.U):
                if method in singles:
                    continue
                if engine is not None:
                    del engine
                    engine = None
                    base.clear()
                singles[method] = ctx.solo(model, dest, n, b, method)
                ctx.save()
        if engine is None:
            engine = ctx.engine(model, dest)
        def log(event, **kw):
            ctx.log(event, cell=key, **kw)
        matrix.run(engine, books, n, b, order, row, ctx.mon, ctx.peak_gbs, log, ctx.save)
        base.clear()
    del engine
    base.clear()


def run(ctx):
    lifecycle = ctx.cfg.setdefault("lifecycle", {})
    WEIGHTS.mkdir(exist_ok=True)
    for model in MODELS:
        life = lifecycle.setdefault(model, {})
        if "after_cleanup" in life:
            continue
        dest = WEIGHTS / model
        if WEIGHTS.is_symlink() or dest.is_symlink() or CACHE.is_symlink():
            raise ValueError("Experiment weight and cache roots must be local directories")
        if not life.get("modules_complete"):
            _load(ctx, model, dest, life)
            _cells(ctx, model, dest, life)
            life["modules_complete"] = True
            life["before_cleanup"] = ctx.resources()
            ctx.save()
        for folder in (dest, CACHE):
            if folder.exists():
                shutil.rmtree(folder)
        life["after_cleanup"] = ctx.resources()
        ctx.log("weights_cleanup", model=model, resources=life["after_cleanup"])
        ctx.save()
