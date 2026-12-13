"""EXP-12 Part A CLI. Run inside one RTX 4090 allocation on the EXP-11 GPU stack."""
import argparse
import contextlib
import gc
import importlib
import itertools
import json
import math
import statistics
import sys
import time
from pathlib import Path


NAME = "EXP-12_triton_hoist_profiling_64k_scale_and_test_freeze"
OLD = "EXP-11_equal_byte_tradeoff_selective_calib_and_shared_order_triton"
ROOT = Path.home() / "workspace"
MODELS = ("qwen","llama","mistral","qwen3")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def _load_model(details):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(details["path"],dtype=torch.bfloat16,
        attn_implementation="sdpa",local_files_only=True).eval().requires_grad_(False).to("cuda")
    cfg = model.config
    if ([cfg.num_hidden_layers,2,cfg.num_key_value_heads] != details["shape"]
            or cfg.num_attention_heads != details["GQA"]*cfg.num_key_value_heads
            or cfg._attn_implementation != "sdpa"
            or any(p.requires_grad or p.dtype != torch.bfloat16 for p in model.parameters())):
        raise ValueError(f"Unexpected model or precision for {details['name']}")
    return model


def _offline(model, permutations):
    """Apply the same KV permutation to Q row groups and to O input columns."""
    import torch
    heads = model.config.num_key_value_heads
    group = model.config.num_attention_heads // heads
    dim = getattr(model.config,"head_dim",model.config.hidden_size//model.config.num_attention_heads)
    offsets = torch.arange(dim,device=model.device)
    q_offsets = torch.arange(group*dim,device=model.device)
    for block, perm in zip(model.model.layers,permutations,strict=True):
        order = torch.tensor(perm,device=model.device)
        kd = (dim*order[:,None]+offsets).flatten()
        qd = (group*dim*order[:,None]+q_offsets).flatten()
        a = block.self_attn
        for projection, indices in ((a.q_proj,qd),(a.k_proj,kd),(a.v_proj,kd)):
            projection.weight.copy_(projection.weight.index_select(0,indices))
            if projection.bias is not None:
                projection.bias.copy_(projection.bias.index_select(0,indices))
        a.o_proj.weight.copy_(a.o_proj.weight.index_select(1,qd))


def _bucket_ranges(table,perms):
    rows = []
    for l,perm in enumerate(perms):
        h = len(perm)
        states = [(table[(2*l)*h+i],table[(2*l+1)*h+i]) for i in perm]
        if sorted(perm) != list(range(h)) or states != sorted(states) or any(
                x not in (0,3) for pair in states for x in pair):
            raise ValueError("Invalid archived four-bucket permutation")
        row, start = [],0
        for pair,heads in itertools.groupby(states):
            end = start + sum(1 for _ in heads)
            row.append((start,end,tuple(4 if x == 3 else 2 for x in pair)))
            start = end
        rows.append(row)
    return rows


def _apply_physical_cache(cache,ranges):
    from exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze import format_pages10
    for layer,groups in zip(cache.layers,ranges,strict=True):
        for lo,hi,pair in groups:
            for tensor,width,axis in zip((layer.keys,layer.values),pair,("channel","token")):
                old = tensor[:,lo:hi,128:-128].unflatten(2,(-1,128))
                old.copy_(format_pages10(old,width,128,axis,"BF16_32b"))
    return cache


def _outputs(model,book):
    import torch
    tokens = book["ids"][-4096:]
    if len(tokens) != 4096:
        raise ValueError(f"Missing frozen 4K window for {book['id']}")
    prefix = torch.tensor([tokens[:-256]],device=model.device)
    suffix = torch.tensor([tokens[-256:-1]],device=model.device)
    out = model.model(input_ids=prefix,use_cache=True)
    return out.past_key_values,out.last_hidden_state,suffix


def _tail(model,cache,suffix):
    hidden = model.model(input_ids=suffix,past_key_values=cache,use_cache=True).last_hidden_state
    return model.lm_head(hidden)[0]


def _kld(reference,candidate):
    import torch
    ref = reference.float().log_softmax(-1)
    q = candidate.float().log_softmax(-1)
    total = torch.zeros((),dtype=torch.float32,device=q.device)
    for i in range(0,255,32):
        r = ref[i:i+32]
        total += (r.exp()*(r-q[i:i+32])).sum()
    return total.item()/256


def equivalence(model, books, frozen):
    import torch
    from exp_11_quality import _WireBank
    state,perm = frozen["Budget_Verify"],frozen["Budget_Verify_physical_to_logical"]
    ranges = _bucket_ranges(state,perm)
    if len(books) != 4:
        raise ValueError("A2 requires the first four frozen Dev_Val books")
    original = {}
    for book in books:
        cache,prefix,suffix = _outputs(model,book)
        reference = _tail(model,cache,suffix)
        # Match EXP-11. Native DynamicCache now contains the suffix too;
        # WireBank consumes only the first 3840 positions.
        bank = _WireBank(cache,3840)
        logits = _tail(model,bank.restore(state,1),suffix)
        original[book["id"]] = (prefix.cpu(),reference.cpu(),logits.cpu(),_kld(reference,logits))
        del cache,bank,prefix,reference,logits
    _offline(model,perm)
    rows = []
    for book in books:
        cache,prefix,suffix = _outputs(model,book)
        logical_prefix,ref,logical_tail,logical_kl = original.pop(book["id"])
        logits = _tail(model,_apply_physical_cache(cache,ranges),suffix)
        offline_kl = _kld(ref.to(model.device),logits)
        tail_error = (logits.float()-logical_tail.to(model.device).float()).abs().amax().item()
        # Compare every model output used in the 4K causal pass. Keep prefix
        # activations on CPU and project small tiles with the unchanged lm_head.
        peak = torch.zeros((),device=model.device)
        for i in range(0,prefix.shape[1],32):
            p = model.lm_head(prefix[:,i:i+32])
            q = model.lm_head(logical_prefix[:,i:i+32].to(model.device))
            peak = torch.maximum(peak,(p.float()-q.float()).abs().amax())
        rows.append(dict(id=book["id"],max_abs_logits=max(peak.item(),tail_error),
                         tail_max_abs_logits=tail_error,KLD_logical=logical_kl,KLD_offline=offline_kl,
                         abs_KLD_difference=abs(logical_kl-offline_kl)))
        del cache,prefix,logits
    logical = statistics.fmean(row["KLD_logical"] for row in rows)
    physical = statistics.fmean(row["KLD_offline"] for row in rows)
    delta = abs(logical-physical)
    return dict(layout="Unconstrained/Budget_Verify",budget="3.000",W=1,n=4,context=4096,
                suffix_targets=256,compared_input_positions_per_book=4095,
                max_abs_logits=max(r["max_abs_logits"] for r in rows),
                per_book=rows,KLD_logical=logical,KLD_offline=physical,abs_KLD_difference=delta,
                max_per_book_abs_KLD_difference=max(r["abs_KLD_difference"] for r in rows),
                passed=math.isfinite(delta) and delta <= 1e-4)


def nonattention(model):
    import torch
    import exp_11_triton as base
    decoder = model.model
    rope = importlib.import_module(type(decoder.layers[0].self_attn).__module__).apply_rotary_pos_emb
    evict = torch.empty(128*2**20,device=model.device,dtype=torch.uint8)
    measured = {}
    for batch in (1,4,16):
        token = torch.zeros((batch,1),device=model.device,dtype=torch.long)
        initial = decoder.embed_tokens(token)
        pos = torch.full_like(token,16383)
        heads, kv_heads = model.config.num_attention_heads,model.config.num_key_value_heads
        d = getattr(model.config,"head_dim",model.config.hidden_size//heads)
        # A1 supplies each layer's attention time. This fixed buffer has the
        # exact native context layout at O_proj's input; no attention is timed here.
        context = initial.new_zeros((batch,1,heads*d))
        def run():
            x = initial
            cos,sin = decoder.rotary_emb(x,pos)
            for layer in decoder.layers:
                a = layer.self_attn
                n = layer.input_layernorm(x)
                q = a.q_proj(n).view(batch,1,heads,d)
                k = a.k_proj(n).view(batch,1,kv_heads,d)
                v = a.v_proj(n).view(batch,1,kv_heads,d)
                if hasattr(a,"q_norm"):
                    q,k = a.q_norm(q),a.k_norm(k)
                q,k = rope(q.transpose(1,2),k.transpose(1,2),cos,sin)
                x = x + a.o_proj(context)
                x = x + layer.mlp(layer.post_attention_layernorm(x))
            return model.lm_head(decoder.norm(x))
        samples = base._measure(run,evict)
        summary = base._summary(samples,0)
        measured[str(batch)] = {k:summary[k] for k in ("median_us","p90_us","samples_us")}
    return measured


def combined(attention,timings):
    cells = {}
    for key,cell in attention["cells"].items():
        non = timings[str(cell["batch"])]["median_us"]
        med = {k:r["full_model"]["median_us"] for k,r in cell["layouts"].items()}
        total = {k:non+t for k,t in med.items()}
        refs = ("BF16_Dense","Uniform_4g128",cell["fastest_Shared_PA"])
        cells[key] = {k:dict(attention_us=t,nonattention_us=non,decode_us=total[k],
                             attention_fraction=t/total[k],speedup={b:total[b]/total[k] for b in refs})
                      for k,t in med.items()}
    return dict(nonattention=timings,cells=cells,
                method="sum of full-model attention and non-attention CUDA Graph medians",
                nonattention_includes="RMSNorm, QKV and Q/K normalization if present, RoPE, O_proj, residuals, MLP, final RMSNorm, lm_head")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=ROOT/NAME)
    parser.add_argument("--exp11",type=Path,default=ROOT/OLD)
    parser.add_argument("--model",choices=(*MODELS,"all"),default="all")
    parser.add_argument("--stage",choices=("A1","A2","A3","all"),default="all")
    parser.add_argument("--expected-uuid",default="cb129fa3-b9f9-f464-65ed-2a494f4e6d77",
                        help="Lock the original UUID (default), a replacement UUID, or 'allocated' in Slurm")
    args = parser.parse_args()
    sys.path.append(str(args.exp11))
    import exp_11_equal_byte_tradeoff_selective_calib_and_shared_order_triton
    import torch
    from exp_12_part_a_triton import locked_device, run_attention, uuid_string
    device = locked_device(args.expected_uuid)
    torch.manual_seed(42)
    private = args.work/"private"
    private.mkdir(parents=True,exist_ok=True)
    lock = private/"part-a-gpu.json"
    try:
        with lock.open("x",encoding="utf-8") as stream:
            json.dump(device,stream)
    except FileExistsError:
        if uuid_string(read(lock)["gpu_uuid"]) != uuid_string(device["gpu_uuid"]):
            raise RuntimeError("Part A private run already belongs to another physical GPU")
    def log(event,**fields):
        row = dict(event=event,time_unix=time.time(),**fields)
        with (private/"diag-part-a.log").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,separators=(",",":"))+"\n")
        print(json.dumps(row),flush=True)
    @contextlib.contextmanager
    def timed(stage,arch):
        log("start",stage=stage,model=arch,gpu_uuid=device["gpu_uuid"],device=device["device"])
        torch.cuda.reset_peak_memory_stats()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            log("end",stage=stage,model=arch,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed=sys.exc_info()[0] is None)
    old = args.exp11/"out"
    cfg,luts = read(old/"config.yaml"),read(old/"luts.json")["models"]
    timing = read(old/"metrics.json")["module3_shared_order_and_triton"] if args.stage in ("all","A1") else None
    for arch in (MODELS if args.model == "all" else (args.model,)):
        paths = {s:private/f"part-a-{arch}-{s}.json" for s in ("A1","A2","A3")}
        stages = tuple(paths) if args.stage == "all" else (args.stage,)
        details = cfg["models"][arch]
        model = None
        with torch.inference_mode():
            for stage in stages:
                if not paths[stage].is_file():
                    torch.cuda.empty_cache()
                    with timed(stage,arch):
                        if stage == "A1":
                            result = run_attention(arch,details,luts[arch],timing[arch]["triton"],device,log,
                                                   private/f"part-a-{arch}-cells")
                        else:
                            if model is None:
                                model = _load_model(details)
                            if stage == "A2":
                                books = read(args.exp11/"private"/f"data-{arch}.json")["val"]["dense"][:4]
                                result = equivalence(model,books,luts[arch]["3.000"])
                                log("offline_equivalence",model=arch,max_abs_logits=result["max_abs_logits"],
                                    abs_KLD_difference=result["abs_KLD_difference"],passed=result["passed"])
                                # A3 always starts from the same unpermuted frozen snapshot,
                                # whether invoked directly or after a successful A2.
                                del model
                                model = None
                            else:
                                result = nonattention(model)
                        write(paths[stage],result)
                        del result
                if stage == "A2" and not read(paths["A2"])["passed"]:
                    raise RuntimeError(f"{arch}: offline permutation failed the 1e-4 KLD gate")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        if all(p.is_file() for p in paths.values()):
            attention = read(paths["A1"])
            write(private/f"part-a-{arch}.json",dict(triton=attention,offline_permutation=read(paths["A2"]),
                                                       e2e=combined(attention,read(paths["A3"]))))


if __name__ == "__main__":
    main()
