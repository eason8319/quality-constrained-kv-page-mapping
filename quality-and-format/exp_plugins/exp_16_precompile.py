"""EXP-16 Triton 3.1 read-kernel cache for the selected CUDA device."""
import argparse
import multiprocessing
import subprocess
import sys
from functools import partial

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import exp_16_kernels as kernels


def jobs():
    shapes = ((8, 4), (8, 5), (4, 7))
    for pps in (8, 4, 2, 1):
        for h, g in shapes:
            shape = dict(H=h, G=g, PPS=pps)
            for paired in (False, True):
                for name in ("_cartesian", "_factored"):
                    yield name, dict(shape, PAIRED=paired), {}
            for kb, vb in ((0, 0), (2, 2), (2, 4), (4, 2), (4, 4)):
                for paired in ((False, True) if kb == 0 else (False,)):
                    yield "_split", dict(shape, KB=kb, VB=vb, PAIRED=paired), {}
            for stages in (1, 2):
                yield "_dense_split", shape, dict(num_stages=stages)
    for h in (4, 8):
        yield "_pack_page", dict(H=h), {}
    for _, g in shapes:
        for pad in (4, 8, 16, 32, 64, 128):
            yield "_merge", dict(G=g, PAD=pad), {}


def compile_one(job, sm):
    name, constants, options = job
    fn = getattr(kernels, name)
    types = dict(Q="*bf16", CODE="*u8", META="*bf16", DENSE="*bf16", KV="*bf16",
                 IDS="*i32", DESC="*i32", ACTIVE="*i32", LAST="*i32", PART="*fp32",
                 LSE="*fp32", OUT="*bf16", start="i32", pages="i32", stride="i32", n="i32")
    signature = {p: types[p] for p in fn.arg_names if p not in constants}
    # All tensor pointers are aligned. Dynamic integer arguments opt out of specialization.
    attrs = fn._get_config(*(constants.get(p, 0) for p in fn.arg_names))
    source = ASTSource(fn, signature, constants=constants, attrs=attrs)
    triton.compile(source, target=GPUTarget("cuda", sm, 32),
                   options=dict(num_warps=4, debug=fn.debug, **options))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--sm", type=lambda x: int(x.removeprefix("sm_")),
                     help="Optional explicit CUDA arch (e.g. sm_80); default: visible device 0")
    args = cli.parse_args()
    if args.sm is None:
        # Keep the parent CUDA context uninitialized before forking CPU workers.
        args.sm = int(subprocess.check_output(
            [sys.executable, "-c", "import torch; a,b=torch.cuda.get_device_capability(0); print(a*10+b)"]))
    ctx = multiprocessing.get_context("fork" if sys.platform == "linux" else "spawn")
    work = list(jobs())
    with ctx.Pool(args.workers) as pool:
        pool.map(partial(compile_one, sm=args.sm), work, chunksize=1)
    print(f"sm_{args.sm}: {len(work)} specializations", flush=True)
