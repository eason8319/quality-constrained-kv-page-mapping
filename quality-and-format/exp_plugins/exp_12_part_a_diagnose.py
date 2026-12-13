"""Disentangle wire reconstruction, QKV permutation and O-projection reduction on A2 Dev books."""
import argparse
import contextlib
import gc
import importlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

from exp_12_part_a import (NAME, OLD, ROOT, MODELS, _apply_physical_cache, _bucket_ranges,
    _kld, _load_model, _offline, _outputs, _tail, read, write)


def _indices(model, permutations):
    import torch
    cfg = model.config
    width = (cfg.num_attention_heads//cfg.num_key_value_heads)*getattr(
        cfg,"head_dim",cfg.hidden_size//cfg.num_attention_heads)
    offsets = torch.arange(width,device=model.device)
    kv = [torch.tensor(row,device=model.device) for row in permutations]
    q = [(p[:,None]*width+offsets).flatten() for p in kv]
    return kv,q


def _clone_physical_prefix(cache,kv):
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer
    clone = DynamicCache()
    for layer,index in zip(cache.layers,kv,strict=True):
        dest = [x[:,:,:3840].index_select(1,index) for x in (layer.keys,layer.values)]
        copy = DynamicLayer()
        copy.lazy_initialization(*dest)
        copy.keys,copy.values = dest
        clone.layers.append(copy)
    return clone


def _wire_diff(logical,physical,kv):
    rows = []
    for l,(left,right,index) in enumerate(zip(logical.layers,physical.layers,kv,strict=True)):
        row = dict(layer=l)
        for name in ("keys","values"):
            a = getattr(left,name).index_select(1,index)
            b = getattr(right,name)
            row[name] = (a.float()-b.float()).abs().amax().item()
        rows.append(row)
    return rows


@contextlib.contextmanager
def _probe_linear(model,q_indices,rows):
    import torch
    import torch.nn.functional as F
    handles = []
    def probe(layer,idx):
        def hook(proj,inputs,out):
            x = inputs[0]
            w = proj.weight.index_select(1,idx)
            p = F.linear(x.index_select(-1,idx),w,proj.bias)
            d = (out.float()-p.float()).abs()
            # Match the true prefix GEMM shape above. Also evaluate a small
            # FP32 slice with TF32 explicitly off, using precisely these BF16
            # inputs/weights converted to FP32.
            tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                x32 = x[:,::256].contiguous().float()
                bias = proj.bias.float() if proj.bias is not None else None
                a = F.linear(x32,proj.weight.float(),bias)
                b = F.linear(x32.index_select(-1,idx),w.float(),bias)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = tf32
            rows.append(dict(layer=layer,prefix_rows=x.shape[1],BF16_max_abs=d.max().item(),
                BF16_different_fraction=d.ne(0).float().mean().item(),
                FP32_sampled_rows=x32.shape[1],FP32_max_abs=(a-b).abs().max().item()))
        return hook
    try:
        for l,(block,index) in enumerate(zip(model.model.layers,q_indices,strict=True)):
            handles.append(block.self_attn.o_proj.register_forward_hook(probe(l,index)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextlib.contextmanager
def _original_o(model,q_indices):
    """Causal diagnostic only: physical QKV + inverse-index O input + original O weights."""
    handles = []
    def physical_to_logical(inverse):
        def hook(proj,inputs):
            return (inputs[0].index_select(-1,inverse),)
        return hook
    try:
        for layer,index in zip(model.model.layers,q_indices,strict=True):
            proj = layer.self_attn.o_proj
            inverse = index.argsort()
            proj.weight.copy_(proj.weight.index_select(1,inverse))
            handles.append(proj.register_forward_pre_hook(physical_to_logical(inverse)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _prefix_error(model,logical,physical):
    import torch
    err = torch.zeros((),device=model.device)
    for start in range(0,physical.shape[1],32):
        a = model.lm_head(logical[:,start:start+32].to(model.device))
        b = model.lm_head(physical[:,start:start+32])
        err = torch.maximum(err,(a.float()-b.float()).abs().max())
    return err.item()


def _path(model,book,ranges,record):
    prefix0,native0,quant0,logical_kl = record
    cache,prefix,tail = _outputs(model,book)
    prefix_delta = _prefix_error(model,prefix0,prefix)
    native = _tail(model,cache,tail)
    del cache,prefix
    # Use a new 3840-token cache so the native suffix can never leak into
    # either the quantization window or the subsequent quantized forward.
    cache,prefix,tail = _outputs(model,book)
    quant = _tail(model,_apply_physical_cache(cache,ranges),tail)
    ref = native0.to(model.device)
    common = _kld(ref,quant)
    tail_delta = (quant.float()-quant0.to(model.device).float()).abs().max().item()
    return dict(id=book["id"],logical_KLD=logical_kl,
                common_original_teacher_KLD=common,own_native_teacher_KLD=_kld(native,quant),
                common_teacher_signed_delta=common-logical_kl,
                native_tail_max_abs=(native.float()-ref.float()).abs().max().item(),
                native_tail_KLD_from_original=_kld(ref,native),prefix_logits_max_abs=prefix_delta,
                quantized_tail_logits_max_abs=tail_delta,max_abs_logits=max(prefix_delta,tail_delta))


def diagnose(model,books,frozen):
    import torch
    from exp_11_quality import _WireBank
    lut = frozen["Budget_Verify"]
    perm = frozen["Budget_Verify_physical_to_logical"]
    ranges = _bucket_ranges(lut,perm)
    kv,q = _indices(model,perm)
    wire,probes,records = {},[],{}
    for i,book in enumerate(books):
        probe = _probe_linear(model,q,probes) if i == 0 else contextlib.nullcontext()
        with probe:
            cache,prefix,tail = _outputs(model,book)
        native = _tail(model,cache,tail)
        # Keep the exact same pre-quant BF16 values on both sides of this control.
        direct = _apply_physical_cache(_clone_physical_prefix(cache,kv),ranges)
        bank = _WireBank(cache,3840)
        logical = bank.restore(lut,1)
        wire[book["id"]] = _wire_diff(logical,direct,kv)
        del direct,bank,cache
        quant = _tail(model,logical,tail)
        records[book["id"]] = (prefix.cpu(),native.cpu(),quant.cpu(),_kld(native,quant))
        del logical,quant,native,prefix
    _offline(model,perm)
    paths = dict(static_offline=[_path(model,b,ranges,records[b["id"]]) for b in books])
    with _original_o(model,q):
        paths["physical_QKV_original_O_with_inverse_gather"] = [
            _path(model,b,ranges,records[b["id"]]) for b in books]
    means = {}
    for name,rows in paths.items():
        l = statistics.fmean(r["logical_KLD"] for r in rows)
        p = statistics.fmean(r["common_original_teacher_KLD"] for r in rows)
        means[name] = dict(logical_KLD=l,common_original_teacher_KLD=p,absolute_KLD_delta=abs(p-l),
                          own_native_teacher_KLD=statistics.fmean(r["own_native_teacher_KLD"] for r in rows),
                          max_abs_logits=max(r["max_abs_logits"] for r in rows))
    return dict(books=[b["id"] for b in books],wire_max_abs_by_layer=wire,
        wire_max_abs=max(max(row["keys"],row["values"]) for rows in wire.values() for row in rows),
        matched_input_O_projection_first_book=probes,paths=paths,means=means,
        default_BF16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        native_reference="all common-original-teacher comparisons use the same original frozen BF16 logits",
        gather_control="diagnostic only; this runtime gather is not the EXP-12 static layout")


def _standard_a2(report):
    measured = report["paths"]["static_offline"]
    mean = report["means"]["static_offline"]
    delta = mean["absolute_KLD_delta"]
    rows = [dict(id=r["id"],max_abs_logits=r["max_abs_logits"],
                 tail_max_abs_logits=r["quantized_tail_logits_max_abs"],KLD_logical=r["logical_KLD"],
                 KLD_offline=r["common_original_teacher_KLD"],
                 abs_KLD_difference=abs(r["common_teacher_signed_delta"])) for r in measured]
    return dict(layout="Unconstrained/Budget_Verify",budget="3.000",W=1,n=len(rows),context=4096,
                suffix_targets=256,compared_input_positions_per_book=4095,max_abs_logits=mean["max_abs_logits"],
                per_book=rows,KLD_logical=mean["logical_KLD"],KLD_offline=mean["common_original_teacher_KLD"],
                abs_KLD_difference=delta,max_per_book_abs_KLD_difference=max(x["abs_KLD_difference"] for x in rows),
                passed=math.isfinite(delta) and delta <= 1e-4)


def _requested_fields(official,diagnostic):
    # The original Qwen failing run remains the authoritative pure-offline measurement.
    control = diagnostic["means"]["physical_QKV_original_O_with_inverse_gather"]
    return dict(kv_recon_max_err=diagnostic["wire_max_abs"],
                pure_offline_kld_diff=official["abs_KLD_difference"],
                o_order_restored_kld_diff=control["absolute_KLD_delta"],
                o_order_restored_logits_max_err=control["max_abs_logits"],
                logical_kld=official["KLD_logical"],pure_offline_kld=official["KLD_offline"],
                o_order_restored_kld=control["common_original_teacher_KLD"],
                o_order_restored_logical_kld=control["logical_KLD"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=ROOT/NAME)
    parser.add_argument("--exp11",type=Path,default=ROOT/OLD)
    parser.add_argument("--model",choices=(*MODELS,"all"),default="qwen")
    args = parser.parse_args()
    sys.path.append(str(args.exp11))
    importlib.import_module("exp_11_equal_byte_tradeoff_selective_calib_and_shared_order_triton")
    import torch
    from exp_12_part_a_triton import locked_device
    private = args.work/"private"
    gpu = locked_device(read(private/"part-a-gpu.json")["gpu_uuid"])
    old = args.exp11/"out"
    configs = read(old/"config.yaml")["models"]
    tables = read(old/"luts.json")["models"]
    torch.manual_seed(42)
    def log(event,stage,arch,**values):
        row = dict(event=event,time_unix=time.time(),stage=stage,model=arch,**values)
        with (private/"diag-part-a.log").open("a",encoding="utf-8") as out:
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        print(json.dumps(row),flush=True)
    for arch in (MODELS if args.model == "all" else (args.model,)):
        output = private/f"part-a-{arch}-A2-diagnostic.json"
        official_path = private/f"part-a-{arch}-A2.json"
        reuse = output.exists()
        stage = "A2-diagnostic-collate" if reuse else "A2-diagnostic"
        log("start",stage,arch,gpu_uuid=gpu["gpu_uuid"],device=gpu["device"])
        start = time.perf_counter()
        if not reuse:
            torch.cuda.reset_peak_memory_stats()
        try:
            if reuse:
                report = read(output)
            else:
                books = read(args.exp11/"private"/f"data-{arch}.json")["val"]["dense"][:4]
                if len(books) != 4:
                    raise ValueError(f"Missing frozen Dev_Val books for {arch}")
                with torch.inference_mode():
                    model = _load_model(configs[arch])
                    report = diagnose(model,books,tables[arch]["3.000"])
                del model
                gc.collect()
                torch.cuda.empty_cache()
            official = read(official_path) if official_path.exists() else _standard_a2(report)
            fields = _requested_fields(official,report)
            official.update(fields)
            report.update(fields)
            report.update(device=gpu,model=arch,baseline_A2={k:official[k] for k in (
                "max_abs_logits","abs_KLD_difference","KLD_logical","KLD_offline","passed")})
            write(output,report)
            write(official_path,official)
            log("offline_equivalence",stage,arch,measurement_source="preserved" if reuse else "measured",
                passed=official["passed"],max_abs_logits=official["max_abs_logits"],**fields)
        finally:
            # A saved result only incurs CPU collation. Never invent a GPU peak
            # or a measurement interval for the previously completed diagnostic.
            if not reuse:
                torch.cuda.synchronize()
            log("end",stage,arch,seconds=time.perf_counter()-start,completed=sys.exc_info()[0] is None,
                peak_allocated_bytes=None if reuse else torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=None if reuse else torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    main()
