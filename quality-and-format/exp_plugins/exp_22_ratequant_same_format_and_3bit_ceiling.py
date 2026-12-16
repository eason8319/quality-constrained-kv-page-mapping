"""EXP-22. Single-GPU runner. --prepare builds only calibration inputs, --run resumes a frozen pass."""
from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import json
import math
import os
import platform
import random
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

START22 = time.monotonic()
HOME22 = Path.home()
ROOT22 = HOME22 / "workspace"
NAME22 = "EXP-22_ratequant_same_format_and_3bit_ceiling"
PRIOR22 = {11: ROOT22 / "EXP-11_equal_byte_tradeoff_selective_calib_and_shared_order_triton",
           12: ROOT22 / "EXP-12_triton_hoist_profiling_64k_scale_and_test_freeze"}
WORK22 = ROOT22 / NAME22
TMP22 = WORK22 / "private"
OUT22 = WORK22 / "out"
PG22 = ROOT22 / "EXP-01_gate0/books"
WREV22 = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI22 = (HOME22 / "hf-cache/hub/datasets--Salesforce--wikitext/snapshots" / WREV22 /
          "wikitext-2-raw-v1/train-00000-of-00001.parquet")
STEPS22 = {"qwen": (224, 84, 168), "llama": (512, 192, 384), "mistral": (512, 192, 384),
           "qwen3": (576, 216, 432), "qwen25_14b": (768, 288, 576)}
ASSETS22 = {
    "11/metrics.json": "c8ca872b699d76b65017136dedc4f483ee942a8d917ab6171f821464ee247389",
    "12/config.yaml": "147c3265f3ec4698e4fde556a04c601c4e50cdcebec438bc7926806c8185fa61",
    "12/metrics.json": "0ac9eb1a4d85ae838b55f61749afd309aafea7ac6ec251294fd053d3cb322fa7",
    "12/luts.json": "0fe108244f87679dc346c6bc25f9f28f78c317eb68f9e8c64aa014b69d7346d8"}
sys.dont_write_bytecode = True
sys.path.extend(map(str, PRIOR22.values()))
sys.path.append(str(ROOT22 / "EXP-10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze"))
import exp_12_triton_hoist_profiling_64k_scale_and_test_freeze as upstream22
import exp_11_quality as q11
import exp_12_test as b3
import torch


def read22(path):
    return json.loads(path.read_bytes())


def encode22(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def write22(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_bytes(encode22(obj) + b"\n")
    tmp.replace(path)


def sha22(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest22(obj):
    return hashlib.sha256(encode22(obj)).hexdigest()


def assets22():
    paths = {key: PRIOR22[int(key[:2])] / "out" / key[3:] for key in ASSETS22}
    for key, path in paths.items():
        if sha22(path) != ASSETS22[key]:
            raise ValueError(f"Changed EXP-{key}")
    return paths


def prepare22(cfg):
    import pyarrow.parquet as pq
    import exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze as fmt
    text = "\n\n".join(pq.read_table(WIKI22, columns=["text"])["text"].to_pylist())
    for arch in STEPS22:
        coord = cfg["B3"]["d_cal_coordinates"][arch]
        if coord != cfg["D_cal"].get(arch, cfg["D_cal"]["qwen"])[:4]:
            raise ValueError(f"{arch} D_cal")
        tok = upstream22.tokenizer(cfg["models"][arch])
        key = {"qwen3": "llama", "qwen25_14b": "qwen"}.get(arch, arch)
        pg = fmt.cal_books10(key, tok, coord, PG22)
        tokens = tok.encode(text, add_special_tokens=False)
        rng, starts = random.Random(42), []
        while len(starts) < 16:
            start = rng.randrange(len(tokens)-512+1)
            if all(abs(start-prev) >= 512 for prev in starts):
                starts.append(start)
        wiki = [tokens[i:i+512] for i in starts]
        meta = dict(pg19=dict(source=str(PG22), coordinates=coord, tokenization=key,
                             source_sha256={x["id"]:sha22(PG22 / Path(x["id"]).name) for x in coord},
                             token_ids_sha256=digest22(pg)),
                    wiki=dict(source=str(WIKI22), dataset="Salesforce/wikitext", split="train",
                              config="wikitext-2-raw-v1", revision=WREV22, source_sha256=sha22(WIKI22),
                              join="\n\n", add_special_tokens=False, starts=starts, length=512,
                              sampling="random.Random(42).randrange inclusive valid starts, reject overlaps",
                              token_count=len(tokens), token_ids_sha256=digest22(wiki)))
        write22(TMP22 / f"inputs-{arch}.json", dict(pg=pg, wiki=wiki, meta=meta))
        print(arch, digest22(pg), digest22(wiki), flush=True)
        del tokens, tok


def log22(event, **kw):
    row = dict(time=datetime.now(timezone.utc).isoformat(), job=os.environ.get("SLURM_JOB_ID"),
               event=event, **kw)
    with (OUT22 / "diag.log").open("ab") as fp:
        fp.write(encode22(row)+b"\n")
    print(row["time"], event, kw.get("arch", ""), kw.get("stage", ""), kw.get("task", ""), flush=True)


# Stage 1 uses only native WikiText and PG-19 calibration tokens.


def _wiki_grad22(model, row):
    """Differentiate the shifted full-sequence CE at each K/V projection output."""
    from contextlib import ExitStack
    import torch
    import torch.nn.functional as F

    projections = {}

    def save(index):
        def hook(module, args, output):
            # Start autograd at the first block. Keep all deeper projections attached.
            if not output.requires_grad:
                output.requires_grad_(True)
            projections[index] = output
        return hook

    layers = model.model.layers
    with ExitStack() as hooks:
        for i, block in enumerate(layers):
            attn = block.self_attn
            for kv, proj in enumerate((attn.k_proj, attn.v_proj)):
                hooks.enter_context(proj.register_forward_hook(save(2*i+kv)))
        out = model.model(input_ids=row, use_cache=True)
    ce = F.cross_entropy(model.lm_head(out.last_hidden_state[:, :-1])[0].float(), row[0, 1:])
    grads = torch.autograd.grad(ce, [projections[i] for i in range(2*len(layers))])
    # Distort the actual cached tensors (post-RoPE K), including all four pages.
    raw = [x[0].detach() for layer in out.past_key_values.layers for x in (layer.keys, layer.values)]
    return raw, [g[0].unflatten(-1, (-1, 128)).transpose(0, 1) for g in grads]


def _matched_grad22(model, row):
    import torch
    import torch.nn.functional as F
    from transformers import DynamicCache

    with torch.no_grad():
        pre = model.model(input_ids=row[:, :3840], use_cache=True).past_key_values
    pairs = [(layer.keys.detach().requires_grad_(), layer.values.detach().requires_grad_())
             for layer in pre.layers]
    leaves = [x for pair in pairs for x in pair]
    hidden = model.model(input_ids=row[:, 3840:-1], past_key_values=DynamicCache(pairs),
                         use_cache=True).last_hidden_state
    ce = F.cross_entropy(model.lm_head(hidden)[0].float(), row[0, 3841:])
    grads = torch.autograd.grad(ce, leaves)
    return ([x[0, :, 128:3712].detach() for x in leaves],
            [g[0, :, 128:3712] for g in grads])


def _rq22(model, rows, grad_fn, e10, real_pages):
    import torch

    shape = (len(model.model.layers), 2, model.config.num_key_value_heads)
    w = torch.zeros(shape, device=model.device, dtype=torch.float32)
    mse = w.new_zeros((5, *shape))
    for n, ids in enumerate(rows):
        raw, grads = grad_fn(model, torch.tensor([ids], device=model.device))
        if real_pages is not None and n == 0:
            for kv in range(2):
                real_pages.append(torch.cat([raw[2*l+kv][:, :128] for l in (0, shape[0]//2, shape[0]-1)]))
        # Bound distortion intermediates to about one 4K layer at a time.
        chunk = 7 if len(ids) == 512 else 1
        for kv, axis in enumerate(("channel", "token")):
            for l in range(0, shape[0], chunk):
                section = slice(2*l+kv, 2*(l+chunk), 2)
                grad = torch.stack(grads[section]).float()
                w[l:l+chunk, kv] += grad.square().sum(-1).mean(-1)
                pages = torch.stack(raw[section]).unflatten(-2, (-1, 128))
                ref = pages.float()
                for bit in range(2, 7):
                    rec = e10._fake_pages10(pages, bit, 128, axis, "BF16_32b")
                    mse[bit-2, l:l+chunk, kv] += (rec.float()-ref).square().mean((-3, -2, -1))
        del raw, grads, grad, pages, ref, rec
    return dict(w=w.div_(len(rows)).flatten().tolist(),
                mse={str(b): x.flatten().tolist() for b, x in enumerate(mse.div_(len(rows)), 2)})


def _local_energy22(capture, gradients, attention, e10):
    """EXP-11 _local at W=1. Reuse queries, probabilities and probes for all widths."""
    import torch

    if hasattr(attention, "q_norm"):
        raw = capture["q"]
        capture["q"] = attention.q_norm(raw.unflatten(-1, (-1, 128))).reshape_as(raw)
    query = e10.e09._query09(capture)
    heads, groups, nt, dim = query.shape
    q = query.flatten(1, 2).float()
    key, value = capture["k"], capture["v"]
    logits = torch.bmm(q, key.transpose(1, 2).float()).reshape(heads, groups, nt, -1)
    logits.mul_(dim ** -0.5)
    future = torch.ones((nt, nt), device=q.device, dtype=torch.bool).triu(1)
    logits[..., 3840:].masked_fill_(future, -float("inf"))
    prob = logits.softmax(-1)
    weight = attention.o_proj.weight.reshape(-1, heads, groups*dim).permute(1, 2, 0).float()
    adjoints = torch.stack(gradients).float().permute(1, 2, 0)
    energies = []
    for bit in (2, 3, 4):
        # Preserve EXP-11's 29-page GEMM shape. Only the first 28 pages are replaced.
        kq, vq = (e10._fake_pages10(t[:, 128:3840].reshape(heads, -1, 128, 128),
                                   bit, 128, axis, "BF16_32b").reshape(heads, -1, dim).float()
                  for t, axis in ((key, "channel"), (value, "token")))
        changed = torch.bmm(q, kq.transpose(1, 2)) * (dim ** -0.5)
        mixed = logits.clone()
        mixed[..., 128:3712] = changed.reshape(heads, groups, nt, -1)[..., :-128]
        del changed
        dk = torch.bmm((mixed.softmax(-1)-prob).flatten(1, 2), value.float())
        del mixed
        dv = torch.bmm(prob[..., 128:3712].reshape(heads, groups*nt, -1),
                       (vq-value[:, 128:3840].float())[:, :-128])
        inputs = torch.stack((dk, dv)).reshape(2, heads, groups, nt, dim)
        inputs = inputs.transpose(2, 3).reshape(2, heads, nt, groups*dim)
        dx = torch.stack([torch.bmm(tensor, weight) for tensor in inputs])
        projected = torch.bmm(dx.flatten(0, 1).transpose(0, 1), adjoints)
        energies.append(projected.sum(0).square().reshape(2, heads, 8) / (2*nt))
        del dx, inputs, projected
    return torch.stack(energies)


def _nlgn22(model, rows, e10):
    import torch

    layers = model.model.layers
    rng = torch.Generator(device=model.device).manual_seed(42)
    probes = torch.zeros((3, len(layers), 2, model.config.num_key_value_heads, 8),
                         device=model.device, dtype=torch.float64)
    for ids in rows:
        row = torch.tensor([ids], device=model.device)
        caps, logits, _ = e10.e09._capture_suffix09(model, row[:, :3840], row[:, 3840:-1], True, False)
        gradients, _ = e10.e09._suffix_grads09(logits, caps, rng, False)
        del logits
        with torch.no_grad():
            for i, layer in enumerate(layers):
                probes[:, i] += _local_energy22(caps[i], gradients[i], layer.self_attn, e10)
        del gradients, caps
    energy = probes.div_(len(rows)).mean(-1)
    return dict(energy={str(b): x.flatten().tolist() for b, x in enumerate(energy, 2)})


def _pack22(real_pages, e10):
    import torch

    device = real_pages[0].device
    rng = torch.Generator(device=device).manual_seed(42)
    random_pages = torch.randn((8, 128, 128), device=device, generator=rng)
    random_pages[0].fill_(0.123456)
    cases = {}
    for kv, axis in enumerate(("channel", "token")):
        for source, pages in (("random", random_pages), ("PG19", real_pages[kv])):
            case = cases[source+"/"+axis] = dict(head_pages=len(pages), max_abs_err={})
            for bit in (2, 3, 4):
                stream, meta = e10._pack_pages10(pages, bit, 128, axis, "BF16_32b", None)
                restored = e10._unpack_pages10(stream, meta, bit, 128, axis, "BF16_32b")
                ref = e10._fake_pages10(pages, bit, 128, axis, "BF16_32b")
                case["max_abs_err"][str(bit)] = (restored.float()-ref.float()).abs().amax().item()
                if bit == 3:
                    values = (pages.transpose(-1, -2) if kv == 0 else pages).float()
                    lo = values.amin(-1)
                    scale = ((values.amax(-1)-lo)/7).clamp_min(1e-8).bfloat16()
                    lo = lo.bfloat16()
                    expected = torch.stack((scale, lo), -1).contiguous().view(torch.uint8).flatten(-2)
                    case["bf16_scale_lo_3bit"] = torch.equal(meta, expected)
                    codes = e10._unpack_codes10(stream, bit)
                    case["code_range_3bit"] = [codes.amin().item(), codes.amax().item()]
                    target = ((values-lo.float()[..., None])/scale.float()[..., None]).round().clamp(0, 7)
                    case["codes_3bit_exact"] = torch.equal(codes.transpose(-1, -2) if kv == 0 else codes,
                                                         target.to(torch.uint8))
    passed = all(all(x == 0. for x in c["max_abs_err"].values()) and c["bf16_scale_lo_3bit"]
                 and c["codes_3bit_exact"] and 0 <= min(c["code_range_3bit"]) <= max(c["code_range_3bit"]) <= 7
                 for c in cases.values())
    return dict(passed=passed, cases=cases, max_abs_err=max(max(c["max_abs_err"].values()) for c in cases.values()))


def calibrate22(model, wiki_rows, pg_rows):
    import time
    import torch
    import exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze as e10

    if ([len(row) for row in wiki_rows] != [512]*16 or
            [len(row) for row in pg_rows] != [4096]*4):
        raise ValueError("EXP-22 requires 16×512 WikiText-2 and 4×4096 frozen PG-19 calibration rows")
    result, real_pages = {}, []
    with torch.inference_mode(False), torch.enable_grad():
        for key, fn, args in (("orig", _rq22, (wiki_rows, _wiki_grad22, e10, None)),
                              ("matched", _rq22, (pg_rows, _matched_grad22, e10, real_pages)),
                              ("nlgn", _nlgn22, (pg_rows, e10)), ("pack", _pack22, (e10,))):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            start = time.perf_counter()
            result[key] = fn(real_pages if key == "pack" else model, *args)
            torch.cuda.synchronize()
            result[key]["seconds"] = time.perf_counter()-start
    return result


# CPU allocation, diagnostics and paired reporting.
AUDIT_BUDGETS = ("2.625", "3.000")
RQ24 = ("RQ_Orig_24", "RQ_Matched_24", "RQ_Matched_PH_24")
THREE_STATE = ("RQ_Orig_234", "RQ_Matched_PH_234", "NLGN_234")


def _steps22(n, budget):
    r = (float(budget) - 2.25) * n
    if r != int(r) or int(r) % 2:
        raise ValueError(f"unrepresentable EXP-22 budget: {n}, {budget}")
    return int(r)


def _order22(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def _top22(scores, r):
    top = set(_order22(scores)[:r // 2])
    return [4 if i in top else 2 for i in range(len(scores))]


def get_frozen(arch, cfg12, luts12):
    """EXP-12 B3 used physical_maps(Unconstrained) on the archived score vector."""
    scores = cfg12["B3"]["NLGN_Unverified_scores"][arch]
    n = math.prod(cfg12["models"][arch]["shape"])
    if len(scores) != n or not all(map(math.isfinite, scores)):
        raise ValueError(f"{arch}: invalid frozen B3 scores")
    frozen = {}
    for b in AUDIT_BUDGETS:
        r = _steps22(n, b)
        bits = _top22(scores, r)
        if arch in luts12["models"]:
            encoded = luts12["models"][arch][b]["NLGN_Unverified"]
            if [3 if x == 4 else 0 for x in bits] != encoded:
                raise ValueError(f"{arch}@{b}: archived LUT disagrees with B3")
        if cfg12["B3"]["byte_tables"][arch]["30"][b]["W1"]["k"] != r // 2:
            raise ValueError(f"{arch}@{b}: frozen B3 budget mismatch")
        frozen[b] = bits
    return frozen


def _fit22(mse, indices):
    # Centered least squares, x=2..6, sum (x-4)^2 = 10.
    measured = {str(b): fmean(mse[str(b)][i] for i in indices) for b in range(2, 7)}
    y = [math.log(d) for d in measured.values()]
    ybar = fmean(y)
    slope = math.fsum((j-2)*(v-ybar) for j, v in enumerate(y)) / 10
    intercept = ybar-4*slope
    sse = math.fsum((v-ybar-(j-2)*slope)**2 for j, v in enumerate(y))
    sst = math.fsum((v-ybar)**2 for v in y)
    fitted = {k: math.exp(intercept + int(k)*slope) for k in measured}
    errors = {k: fitted[k]-d for k, d in measured.items()}
    return dict(alpha=math.exp(intercept), beta=math.exp(-slope),
                R2=1-sse/sst if sst else None, R2_space="ln MSE",
                measured=measured, fitted=fitted, fitted_minus_measured=errors,
                relative_error={k: e/measured[k] for k, e in errors.items()})


def _greedy22(first, second, jump, r):
    """One live move per slot. Heap tie-break is the flattened slot index."""
    bits = [2]*len(first)
    heap = [(-(0.5*(a+b) if j else a), i) for i, (a, b, j) in enumerate(zip(first, second, jump))]
    heapq.heapify(heap)
    while r:
        if r == 1 and any(jump):
            # A two-bit jump may be split only for the final single bit.
            i = max((i for i, bit in enumerate(bits) if bit < 4),
                    key=lambda i: first[i] if bits[i] == 2 else second[i])
            bits[i] += 1
            break
        _, i = heapq.heappop(heap)
        step = 2 if jump[i] else 1
        bits[i] += step
        r -= step
        if bits[i] == 3:
            heapq.heappush(heap, (-second[i], i))
    return bits


def _traffic22(bits, heads, three):
    values = (2, 3, 4) if three else (2, 4)
    hist = {f"{k},{v}": 0 for k in values for v in values}
    permutations = []
    k4 = v4 = asym = kg = lockstep = pooled = kb = vb = 0
    for off in range(0, len(bits), 2*heads):
        pairs = [(bits[off+h], bits[off+heads+h]) for h in range(heads)]
        order = sorted(range(heads), key=lambda h: (*pairs[h], h))
        permutations.append(order)
        lk = lv = 0
        for h in order:
            k, v = pairs[h]
            hist[f"{k},{v}"] += 1
            k4 += k == 4
            v4 += v == 4
            asym += k != v
            kg += k > v
            # One controlled 128 x 128 plane, including 128 BF16 scale/min pairs.
            x, y = 2048*k+512, 2048*v+512
            lk += x
            lv += y
            lockstep += 2*max(x, y)
        kb += lk
        vb += lv
        pooled += 2*max(lk, lv)

    def port(capacity):
        return dict(K_bytes=kb, V_bytes=vb, useful_bytes=kb+vb, rigid_capacity_bytes=capacity,
                    idle_lane_bytes=capacity-kb-vb, rigid_stall_fraction=1-(kb+vb)/capacity)

    n = len(bits)//2
    return dict(physical_to_logical=permutations, pair_counts=hist,
                pair_fractions={key: c/n for key, c in hist.items()},
                K_4bit_heads=k4, V_4bit_heads=v4, K_4bit_fraction=k4/n, V_4bit_fraction=v4/n,
                K_share_among_4bit=k4/(k4+v4) if k4+v4 else None,
                V_share_among_4bit=v4/(k4+v4) if k4+v4 else None,
                pair_42_fraction=hist["4,2"]/n, asymmetric_fraction=asym/n, K_gt_V_fraction=kg/n,
                three_bit_slot_fraction=bits.count(3)/len(bits), controlled_page_bytes=kb+vb,
                per_head_rigid=port(lockstep), within_layer_pool_rigid=port(pooled))


def _rho22(x, y):
    def ranks(z):
        order = _order22(z)
        centered = [0.0]*len(z)
        j = 0
        while j < len(z):
            k = j+1
            while k < len(z) and z[order[k]] == z[order[j]]:
                k += 1
            for p in order[j:k]:
                centered[p] = (j+k-len(z))/2
            j = k
        return centered
    a, b = ranks(x), ranks(y)
    norm = math.sqrt(math.fsum(v*v for v in a)*math.fsum(v*v for v in b))
    return math.fsum(v*w for v, w in zip(a, b))/norm if norm else None


def _gold22(gold, scores, axes):
    report = dict(Gold_MRR_definition="sum(single-slot gold over selected k) / sum(top k gold), "
                  "additive uniform-to-oracle recovery on D_cal only", methods={})
    gold_order = _order22(gold)
    frozen = _order22(scores["NLGN_24"])
    for name in (*RQ24, "NLGN_24"):
        s = scores[name]
        rho = {k: _rho22([s[i] for i in ix], [gold[i] for i in ix])
               for k, ix in dict(all=range(len(gold)), **axes).items()}
        row = report["methods"][name] = dict(spearman=rho, budgets={})
        for b in AUDIT_BUDGETS:
            k = _steps22(len(s), b)//2
            selected = set(_order22(s)[:k])
            target, ref = set(gold_order[:k]), set(frozen[:k])
            value = math.fsum(gold[i] for i in selected)
            oracle = math.fsum(gold[i] for i in target)
            row["budgets"][b] = dict(k=k, Jaccard_gold=len(selected & target)/len(selected | target),
                Jaccard_NLGN_24=len(selected & ref)/len(selected | ref),
                selected_gold_sum=value, oracle_gold_sum=oracle, Gold_MRR=value/oracle if oracle > 0 else None)
    return report


def audit_model(arch, raw, cfg12, luts12, metrics11):
    layers, _, heads = cfg12["models"][arch]["shape"]
    n = layers*2*heads
    axes = {a: [i for i in range(n) if i//heads % 2 == j] for j, a in enumerate("KV")}
    frozen = get_frozen(arch, cfg12, luts12)
    frozen_scores = cfg12["B3"]["NLGN_Unverified_scores"][arch]
    scores = {"NLGN_24": frozen_scores}
    tables = {f"NLGN_24@{b}": state for b, state in frozen.items()}
    fits, fit_s, methods = {}, {}, {}
    for domain in ("orig", "matched", "nlgn"):
        data = raw[domain]
        vectors = ([data["energy"][str(b)] for b in range(2, 5)] if domain == "nlgn"
                   else [data["w"]] + [data["mse"][str(b)] for b in range(2, 7)])
        if any(len(v) != n or any(not math.isfinite(x) or x < 0 for x in v) for v in vectors):
            raise ValueError(f"{arch}/{domain}: invalid per-slot values")
        if domain != "nlgn":
            t0 = time.perf_counter()
            fits[domain] = {a: _fit22(data["mse"], ix) for a, ix in axes.items()}
            fit_s[domain] = time.perf_counter()-t0

    for name in (*RQ24, *THREE_STATE):
        start = time.perf_counter()
        domain = "nlgn" if name == "NLGN_234" else ("orig" if "Orig" in name else "matched")
        data = raw[domain]
        use_fit = domain != "nlgn" and "_PH_" not in name
        first, second, total, jump = [], [], [], []
        violations = nonpositive = 0
        for i in range(n):
            if use_fit:
                curve = fits[domain]["KV"[i//heads % 2]]["fitted"]
                d2, d3, d4 = (curve[b] for b in ("2", "3", "4"))
            else:
                curve = data["energy" if domain == "nlgn" else "mse"]
                d2, d3, d4 = (curve[b][i] for b in ("2", "3", "4"))
            a, b = d2-d3, d3-d4
            violations += a < b
            nonpositive += min(a, b) <= 0
            if domain == "nlgn":
                gain3, gain4 = max(0.0, a), max(0.0, d2-d4)
                a, b = gain3, gain4-gain3
                direct = a < b
            else:
                w = data["w"][i]
                gain3, gain4 = w*a, w*(d2-d4)
                direct = not use_fit and not (a >= b > 0)
                b *= w
            first.append(gain3)
            second.append(b)
            total.append(gain4)
            jump.append(direct)
        three = name in THREE_STATE
        scores[name] = [t/2 if j else a for t, a, j in zip(total, first, jump)] if three else total
        for budget in AUDIT_BUDGETS:
            r = _steps22(n, budget)
            tables[f"{name}@{budget}"] = (_greedy22(first, second, jump, r) if three else _top22(total, r))
        cpu_seconds = time.perf_counter()-start
        shared_s = data["seconds"] + (fit_s[domain] if use_fit else 0.0)
        methods[name] = dict(domain=domain, fit=domain if use_fit else None,
            shared_seconds=shared_s, allocation_seconds=cpu_seconds, seconds=shared_s+cpu_seconds,
            convexity_violations=violations, nonpositive_marginal_count=nonpositive,
            envelope_jump_candidates=sum(jump) if three else None,
            rank_basis="initial marginal gain per bit" if three else "2->4 gain", scores=scores[name])

    hardware, budget_check = {}, {}
    for policy, bits in tables.items():
        name, b = policy.split("@")
        r = _steps22(n, b)
        hardware[policy] = hw = _traffic22(bits, heads, name in THREE_STATE)
        bpe = hw["controlled_page_bytes"]*8/(n*128*128)
        used = sum(x-2 for x in bits)
        exact = len(bits) == n and used == r and abs(bpe-float(b)) == 0.0
        budget_check[policy] = dict(S=n, R=r, used=used, actual_bpe=bpe, target_bpe=float(b), passed=exact)
    outliers = {}
    for layer in (0, 2):
        i = layer*2*heads
        outliers[f"L{layer}.K.H0"] = dict(slot=i, methods={
            m: dict(rank_1based=_order22(s).index(i)+1, score=s[i],
                    bits={b: tables[f"{m}@{b}"][i] for b in AUDIT_BUDGETS}) for m, s in scores.items()})
    if arch == "qwen25_14b":
        gold = dict(status="unavailable", reason="No EXP-11 single-slot gold for 14B")
    else:
        truth = metrics11["module2_selective_calib"][arch]["gold_scores"]
        if len(truth) != n or not all(map(math.isfinite, truth)):
            raise ValueError(f"{arch}: invalid EXP-11 gold")
        gold = _gold22(truth, scores, axes)
        rank = _order22(truth)
        for slot in outliers.values():
            slot.update(gold_rank_1based=rank.index(slot["slot"])+1, gold_score=truth[slot["slot"]])
    e2 = raw["nlgn"]["energy"]["2"]
    comparison = dict(max_abs_E2_minus_frozen=max(abs(a-b) for a, b in zip(e2, frozen_scores)),
                      spearman_E2_vs_frozen=_rho22(e2, frozen_scores))
    return dict(luts={p: t for p, t in tables.items() if not p.startswith("NLGN_24@")},
                calibration=dict(raw=raw, fits=fits, fit_seconds=fit_s, methods=methods,
                    frozen_NLGN_24=comparison, time_basis="Shared calibration and fits charged once per "
                    "dependent method. Sum of per-method times includes shared work multiple times."),
                gold_audit=gold, hardware_asymmetry=hardware, outliers=outliers,
                bit_budget_exact=dict(passed=all(v["passed"] for v in budget_check.values()), details=budget_check))


def _compare22(results, candidate, comparator):
    # A pair is a model-task cell. Missing Mistral UUID is excluded symmetrically.
    pg, ds = {}, {}
    for arch, tasks in results.items():
        for task, entries in tasks.items():
            if arch == "mistral" and task == "uuid":
                continue
            key = f"{arch}/{task}"
            a, b = (entries[m]["mean"] for m in (candidate, comparator))
            if task.startswith("pg19"):
                pg[key] = dict(KLD_delta=a["KLD"]-b["KLD"], relative_KLD_change=a["KLD"]/b["KLD"]-1,
                               PPL_delta=a["PPL"]-b["PPL"])
            else:
                metric = "Exact_Match" if task == "uuid" else "token_F1"
                ds[key] = 100*(a[metric]-b[metric])
    def pg_mean(cells):
        return dict(n=len(cells), **{k: fmean(c[k] for c in cells) for k in cells[0]})

    return dict(candidate=candidate, comparator=comparator, pg19_cells=pg,
                pg19_mean=pg_mean(list(pg.values())),
                pg19_by_length={t: pg_mean([c for k, c in pg.items() if k.endswith(t)])
                                for t in ("4096", "16384")},
                downstream_delta_pt=ds, downstream_mean_delta_pt=fmean(ds.values()),
                downstream_n=len(ds), QA_mean_delta_pt=fmean(v for k, v in ds.items() if not k.endswith("/uuid")))


def merge_test(test_results, metrics12):
    """Join frozen EXP-12 B3 observations by ordered cohort, never rerun a baseline."""
    baseline = {m: m for m in ("BF16", "Uniform_2g128", "Uniform_4g128", "KIVI_2g32_sink", "QuaRot_2g32")}
    for b in AUDIT_BUDGETS:
        for m in ("Unconstrained", "Shared_PA", "Layer_b"):
            alias = "NLGN_24" if m == "Unconstrained" else m
            baseline[alias+"@"+b] = m+"@"+b
    fresh = [f"{m}@{b}" for b in AUDIT_BUDGETS for m in (*RQ24, *THREE_STATE)]
    table = {}
    tasks = ("pg19_4096", "pg19_16384", "uuid", "hotpotqa", "2wikimqa")
    for task in tasks:
        groups = []
        for arch, results in test_results.items():
            entries = results[task]
            if task == "uuid" and arch == "mistral":
                if entries.get("status") != "unavailable":
                    raise ValueError("Mistral UUID must be unavailable")
                continue
            old = metrics12["partB_final_test"][arch][task]
            expected = [(r["id"], r["prefix_pages"]) for r in old["raw"]]
            for policy in fresh:
                row = entries[policy]
                if row["n"] != old["n"] or [(r["id"], r["prefix_pages"]) for r in row["raw"]] != expected:
                    raise ValueError(f"{arch}/{task}/{policy}: cohort drift")
            for name, key in baseline.items():
                raw = [dict(id=r["id"], prefix_pages=r["prefix_pages"], **r["values"][key]) for r in old["raw"]]
                mu = {k: old["means"][key][k] for k in old["raw"][0]["values"][key]}
                entries[name] = dict(source="EXP-12/partB_final_test", source_policy=key,
                                     n=old["n"], raw=raw, mean=mu)
            groups.append(entries)
        table[task] = {}
        for name in (*fresh, *baseline):
            means = [g[name]["mean"] for g in groups]
            if means:
                table[task][name] = dict(n_models=len(means), n_samples=sum(g[name]["n"] for g in groups),
                    **{k: fmean(row[k] for row in means) for k in means[0]})
    comparisons = {}
    for title, names in (("allocator_verdict", RQ24), ("bitspace_verdict", THREE_STATE)):
        comparisons[title] = {
            b: {name: _compare22(test_results, f"NLGN_24@{b}", f"{name}@{b}") for name in names}
            for b in AUDIT_BUDGETS}
    return dict(models=list(test_results), table=table, historical_aliases=baseline,
                aggregation="Equal weight per available model within task. Paired means give each model-task "
                "cell one vote. UUID EM and QA F1 use fractions, downstream differences use percentage points.",
                differences="NLGN_24 minus comparator. Relative KLD change = NLGN_24 / comparator - 1. "
                "The matched NL-GN bitspace contrast uses NLGN_234.",
                historical_notes="EXP-12 did not measure UUID answer_KLD. Layer_b retains EXP-12 rounding.",
                **comparisons)


# EXP-12 B3 anchor and read-only evaluation of the twelve new LUTs.
def check_split22(cfg12):
    """Check just the frozen manifests, without opening the Test examples."""
    protocol = cfg12["B3"]
    proof = protocol["split_proof"]
    cal, dev, test = (set(proof[name]) for name in ("D_cal", "Dev_Val", "D_test"))
    overlaps = dict(cal_dev=sorted(cal & dev), cal_test=sorted(cal & test), dev_test=sorted(dev & test))
    if any(overlaps.values()) or overlaps != proof["pairwise_overlap"]:
        raise ValueError("EXP-12 Cal/Dev/Test overlap")
    if any(row["id"] not in cal for group in protocol["d_cal_coordinates"].values() for row in group):
        raise ValueError("Calibration book outside EXP-12 D_cal")
    seen = set()
    for task, n in (("pg19", 16), ("uuid", 16), ("hotpotqa", 32), ("2wikimqa", 32)):
        ids = protocol["selected_ids"][task]
        if (len(ids) != n or len(set(ids)) != n or set(ids) & seen or not set(ids) <= test or
                not set(ids) <= set(proof["ordered_candidates"][task])):
            raise ValueError(f"{task}: invalid EXP-12 cohort")
        seen.update(ids)
        if task in ("pg19", "uuid") and ids != [row["id"] for row in protocol["windows"][task]]:
            raise ValueError(f"{task}: inconsistent EXP-12 windows")
    return dict(pairwise_overlap=overlaps, selected_unique_ids=len(seen),
                selected_counts={t:len(v) for t,v in protocol["selected_ids"].items()})


def _resume22(path, context, compute):
    if path.is_file():
        row = q11._read(path)
        if row["context"] != context:
            raise RuntimeError(f"Incompatible EXP-22 checkpoint {path}")
        return row["values"]
    values = compute()
    b3._write(path, dict(context=context, values=values))
    return values


def anchor22(arch, model, tok, cfg12, luts12, metrics12, pg_roots, checkpoint):
    """The single pre-freeze exception opens only the 16 PG-19 anchor windows."""
    import torch
    check_split22(cfg12)
    widths = get_frozen(arch, cfg12, luts12)["3.000"]
    state = [{2:0, 4:3}[v] for v in widths]
    policies = {"BF16":dict(state=None), "Unconstrained@3.000":dict(
        state=state, w=1, fmt="BF16_32b", sink=True, k_axis="channel", rotation=None)}
    old = metrics12["partB_final_test"][arch]["pg19_4096"]
    if [r["id"] for r in old["raw"]] != cfg12["B3"]["selected_ids"]["pg19"]:
        raise ValueError("Anchor ID order differs from EXP-12")
    dest = Path(checkpoint) / f"anchor-{arch}"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode():
        for idx, coordinate in enumerate(cfg12["B3"]["windows"]["pg19"]):
            text = q11._text(coordinate, [Path(p) for p in pg_roots])
            ids = q11._dev_tokens(tok, arch, coordinate, text, 16384)[-4096:]
            context = dict(id=coordinate["id"], tokens_sha256=digest22(ids), lut_sha256=digest22(state))
            values = _resume22(dest / f"{idx}.json", context,
                               lambda: b3._pg(model, {"ids":ids}, 4096, policies))
            rows.append(dict(**context, values=values))
    errors = {}
    for name in policies:
        actual = fmean(r["values"][name]["KLD"] for r in rows)
        expected = old["means"][name]["KLD"]
        absolute = abs(actual-expected)
        relative = absolute/abs(expected) if expected else None
        errors[name] = dict(expected_KLD=expected, measured_KLD=actual, abs_error=absolute,
                            rel_error=relative, passed=absolute <= 1e-6 or
                            (relative is not None and relative <= 1e-4))
    return dict(passed=all(e["passed"] for e in errors.values()), errors=errors, n=len(rows), raw=rows)


class _Wire22:
    """Store the three GPU planes once. Cache their BF16 decode for small PG windows."""

    @staticmethod
    def _unpack(planes, axis):
        unpack = q11._baseline()._unpack_pages10
        return torch.cat([unpack(*planes[b], b, 128, axis, "BF16_32b")
                          for b in (2,3,4)], 0).flatten(2,3)

    def __init__(self, cache, length, reuse=False):
        e10 = q11._baseline()
        self.n = length
        self.layers = []
        if length % 128 or length < 384:
            raise ValueError("Invalid sealed prefix")
        for layer in cache.layers:
            pair = []
            for attr, axis in (("keys", "channel"), ("values", "token")):
                x = getattr(layer, attr)
                if x.size(2) != length or not x.is_cuda:
                    raise ValueError("Expected native GPU KV prefix")
                controlled = x[:, :, 128:-128].unflatten(2, (-1,128))
                planes = {b:e10._pack_pages10(controlled, b, 128, axis, "BF16_32b", None)
                          for b in (2,3,4)}
                if reuse:
                    planes = self._unpack(planes, axis)
                pair.append((x[:, :, :128].clone(), x[:, :, -128:].clone(), planes, axis))
                setattr(layer, attr, None)
                del x, controlled
            self.layers.append(pair)

    def restore(self, states):
        import torch
        from transformers import DynamicCache
        from transformers.cache_utils import DynamicLayer
        live = DynamicCache()
        sink = self.layers[0][0][0]
        heads = sink.size(1)
        # All planes retain logical head numbers. One gather selects each
        # requested width and writes directly into the final native cache.
        select = torch.tensor(states, device=sink.device, dtype=torch.long).view(
            len(states), len(self.layers), 2, heads) - 2
        for l, pair in enumerate(self.layers):
            dest = []
            for kv, (sink, recent, planes, axis) in enumerate(pair):
                x = sink.new_empty((len(states), heads, self.n, 128))
                x[:, :, :128].copy_(sink)
                x[:, :, -128:].copy_(recent)
                middle = x[:, :, 128:-128]
                decoded = planes if torch.is_tensor(planes) else self._unpack(planes, axis)
                indices = select[:, l, kv, :, None, None].expand_as(middle)
                torch.gather(decoded, 0, indices, out=middle)
                del decoded, middle
                dest.append(x)
            layer = DynamicLayer()
            layer.lazy_initialization(*dest)
            layer.keys, layer.values = dest
            live.layers.append(layer)
        return live


def _pg22(model, sample, n, luts):
    import torch
    e08 = q11._baseline().e08
    tokens = sample["ids"][-n:]
    cache, last = q11._prefill(model, tokens[:-256])
    suffix = tokens[-256:]
    first = model.lm_head(last[:, -1]).float()
    ref = e08.e07._m2_lprobs(model, e08.cache_pairs(cache), first, [], suffix, model.device)
    prob = ref.exp()
    targets = torch.tensor(suffix, device=model.device)[:, None]
    inputs = targets[:-1].T.contiguous()
    bank = _Wire22(cache, n-256, reuse=(n==4096))
    results = {}
    for name, state in luts.items():
        live = bank.restore([state])
        hidden = model.model(input_ids=inputs, past_key_values=live, use_cache=True).last_hidden_state
        del live
        logp = torch.cat((first, model.lm_head(hidden)[0].float())).log_softmax(-1)
        results[name] = dict(KLD=(prob * (ref-logp)).sum(-1).mean().item(),
                             PPL=math.exp(-logp.gather(1, targets).mean().item()))
        del hidden, logp
    return results


def _answer22(model, live, first, teacher):
    """EXP-08 teacher-forced UUID answer KL. Undo the append before greedy decoding."""
    import torch
    n = live.get_seq_length()
    if teacher.size(1) == 0:
        return first.float().log_softmax(-1)
    h = model.model(input_ids=teacher.expand(first.size(0), -1), past_key_values=live,
                    use_cache=True).last_hidden_state
    logp = torch.cat((first, model.lm_head(h)), dim=1).float().log_softmax(-1)
    live.crop(n)
    if live.get_seq_length() != n:
        raise RuntimeError("UUID teacher tokens retained in greedy cache")
    return logp


def _decode22(model, tok, sample, task, luts, cap, log):
    import torch
    e08 = q11._baseline().e08
    end = sample["meta"]["stage1_end"]
    cache, _ = q11._prefill(model, sample["ids"][:end])
    tail = torch.tensor([sample["ids"][end:]], device=model.device)
    def query(live, count):
        h = model.model(input_ids=tail.expand(count, -1), past_key_values=live,
                        use_cache=True).last_hidden_state
        return model.lm_head(h[:, -1:])
    uuid = task == "uuid"
    if uuid:
        tokens = tok.encode(sample["expected"], add_special_tokens=False)
        teacher = torch.tensor([tokens[:-1]], dtype=torch.long, device=model.device)
        ref = _answer22(model, cache, query(cache, 1), teacher)
        cache.crop(end)
    bank = _Wire22(cache, end)
    def score(names):
        live = bank.restore([luts[name] for name in names])
        first = query(live, len(names))
        if uuid:
            logp = _answer22(model, live, first, teacher)
            divergences = (ref.exp() * (ref-logp)).sum(-1).mean(-1).tolist()
            del logp
        texts = e08.greedy08(model, tok, live, first, cap, uuid)
        if uuid:
            return [dict(answer_KLD=kl, **e08._b_score08(text, sample["expected"]))
                    for kl,text in zip(divergences, texts)]
        return [dict(token_F1=e08.e07._ds_score("hotpotqa", text, sample["answers"])) for text in texts]
    # Bound peak allocations before attempting a batch, including SDPA workspace.
    cfg = model.config
    row_bytes = (cfg.num_hidden_layers+2)*cfg.num_key_value_heads*2*128*2*(len(sample["ids"])+cap)
    total = torch.cuda.get_device_properties(model.device).total_memory
    available = (44.5 if total >= 40*2**30 else 22.0)*2**30 - torch.cuda.memory_allocated(model.device)
    width = max(1, min(8, int(available // row_bytes)))
    names = list(luts)
    out = {}
    while len(out) < len(names):
        batch = names[len(out):len(out)+width]
        try:
            values = score(batch)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        else:
            out.update(zip(batch, values, strict=True))
            continue
        width = max(1, len(batch)//2)
        log("decode_batch_retry", task=task, id=sample["meta"]["id"], width=width)
        gc.collect()
        torch.cuda.empty_cache()
    return out


def evaluate22(arch, model, tok, cfg12, luts, checkpoint, log, *, cohort_path):
    """Run after LUT freeze. Read the original B3 native tokens; do not resample."""
    import torch
    detail = check_split22(cfg12)
    protocol = cfg12["B3"]
    cohort = q11._read(cohort_path)
    if cohort["ids"] != protocol["selected_ids"] or cohort["windows"] != protocol["windows"]:
        raise ValueError("Different EXP-12 Test cohort")
    data = cohort["data"][arch]
    del cohort
    for task, group in data.items():
        order = [] if arch=="mistral" and task=="uuid" else protocol["selected_ids"][task]
        if [s["meta"]["id"] for s in group] != order:
            raise ValueError(f"{arch} {task}: Test ID order changed")
    for idx, sample in enumerate(data["pg19"]):
        row = q11._read(Path(checkpoint) / f"anchor-{arch}" / f"{idx}.json")["context"]
        if (len(sample["ids"]) != 16384 or row["id"] != sample["meta"]["id"] or
                row["tokens_sha256"] != digest22(sample["ids"][-4096:])):
            raise ValueError("PG-19 anchor and frozen B3 token windows differ")
    leak = 0
    for task in ("uuid", "hotpotqa", "2wikimqa"):
        for s in data[task]:
            q, end = s["meta"]["question_start_token"], s["meta"]["stage1_end"]
            leak += int(q < end)
            if not (0 <= q < len(s["ids"]) and q//128*128 == end):
                raise ValueError("Invalid B3 two-stage seal boundary")
    detail.update(question_in_stage1_count=leak, anchor_tokens_match=True, passed=leak==0)
    if leak:
        raise ValueError("Question entered the sealed prefix")
    dest = Path(checkpoint) / f"test-{arch}"
    dest.mkdir(parents=True, exist_ok=True)
    fingerprint = digest22(luts)
    results = {}
    with torch.inference_mode():
        for task in ("pg19_4096", "pg19_16384", "uuid", "hotpotqa", "2wikimqa"):
            if task=="uuid" and arch=="mistral":
                results[task] = dict(status="unavailable", reason="EXP-12 Mistral UUID exclusion")
                continue
            n = int(task.split("_")[1]) if task.startswith("pg19") else None
            samples = data["pg19" if n else task]
            cells = {name:[] for name in luts}
            for idx, sample in enumerate(samples):
                pages = (n-256)//128 if n else sample["meta"]["stage1_end"]//128
                context = dict(id=sample["meta"]["id"], lut_sha256=fingerprint, sample_sha256=digest22(sample))
                def compute():
                    if n:
                        return _pg22(model, sample, n, luts)
                    return _decode22(model, tok, sample, task, luts, protocol["greedy_caps"][task], log)
                values = _resume22(dest / f"{task}-{idx}.json", context, compute)
                for name in cells:
                    cells[name].append(dict(id=context["id"], prefix_pages=pages, **values[name]))
            results[task] = {name:dict(n=len(rows), raw=rows, mean={
                key:fmean(r[key] for r in rows) for key in rows[0] if key not in ("id", "prefix_pages")})
                for name, rows in cells.items()}
            log("task_done", model=arch, task=task, n=len(samples), policies=len(luts))
    return results, detail


def setup22():
    import numpy as np
    import transformers
    import triton
    import scipy
    import pyarrow
    import subprocess

    if torch.cuda.device_count() != 1:
        raise RuntimeError("EXP-22 needs exactly one allocated GPU")
    prop = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    big = free >= 40*2**30
    if not big and "4090" not in prop.name:
        raise RuntimeError(f"Unexpected GPU {prop.name}, free={free}")
    limit = int((46.5 if big else 23.5)*2**30)
    timeout = 7200 if big else 5400
    allocation = min(total, limit-(total-free)-512*2**20)
    torch.cuda.set_per_process_memory_fraction(allocation/total)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    models = list(STEPS22) if big else list(STEPS22)[:4]
    uuid = str(prop.uuid).lower().removeprefix("gpu-")
    driver = subprocess.check_output(["nvidia-smi", "-i", "GPU-"+uuid, "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    hw = dict(name=prop.name, uuid=uuid, device_total_bytes=total, free_bytes_at_entry=free,
              allocator_limit_bytes=allocation, vram_cap_bytes=limit, runtime_cap_seconds=timeout,
              host=platform.node(), gpu_count=1, cpu_offload=False, sample_period_s=.05)
    stack = dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                 triton=triton.__version__, transformers=transformers.__version__, numpy=np.__version__,
                 scipy=scipy.__version__, pyarrow=pyarrow.__version__, driver=driver,
                 allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"),
                 allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                 allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    return models, hw, stack


def fit_ok22(result):
    fits = result["calibration"]["fits"]
    return all(all(math.isfinite(f[k]) for k in ("alpha", "beta", "R2"))
               and len(f["measured"]) == len(f["fitted"]) == len(f["relative_error"]) == 5
               for d in ("orig", "matched") for m in "KV" for f in (fits[d][m],))


def run22():
    import fcntl
    import warnings
    lock = (TMP22 / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    warnings.showwarning = lambda message, category, filename, lineno, *args, **kw: log22(
        "warning", message=str(message), category=category.__name__, source=Path(filename).name, line=lineno)
    paths = assets22()
    cfg = read22(paths["12/config.yaml"])
    lu12 = read22(paths["12/luts.json"])
    gold = read22(paths["11/metrics.json"])
    split = check_split22(cfg)
    models, hw, stack = setup22()
    program = sha22(Path(__file__))
    footprint = dict(plugin_sha256=program, upstream_sha256=ASSETS22, models=models,
                     gpu_uuid=hw["uuid"], software=stack)
    session = TMP22 / "session.json"
    if session.exists() and read22(session) != footprint:
        raise RuntimeError("Resume requires the same GPU, software, inputs and plugin")
    write22(session, footprint)
    clockfile = TMP22 / "elapsed.json"
    prep = read22(TMP22 / "preparation.json")
    prior = read22(clockfile)["seconds"] if clockfile.exists() else prep["seconds"]
    def elapsed():
        return prior + time.monotonic()-START22
    def expire(*_):
        raise TimeoutError("EXP-22 runtime cap")
    remaining = hw["runtime_cap_seconds"]-elapsed()-2
    if remaining <= 0:
        expire()
    signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    def tick():
        write22(clockfile, dict(seconds=elapsed()))
    log22("start", models=models, hardware=hw, software=stack, seconds_before_resume=prior,
          plugin_sha256=program)
    data = {a:read22(TMP22 / f"inputs-{a}.json") for a in models}
    for arch, row in data.items():
        m = row["meta"]
        if (cfg["B3"]["d_cal_coordinates"][arch] != m["pg19"]["coordinates"] or
            digest22(row["pg"]) != m["pg19"]["token_ids_sha256"] or
            digest22(row["wiki"]) != m["wiki"]["token_ids_sha256"]):
            raise ValueError("Calibration mismatch")
    skipped = {} if len(models)==5 else {"qwen25_14b":"unavailable: <40 GiB free, no CPU offload"}
    if skipped:
        log22("skip", models=skipped)
    settings = dict(experiment=NAME22, seed=42, hardware=hw, software=stack, plugin_sha256=program,
        upstream_sha256=ASSETS22, models={a:cfg["models"][a] for a in models}, skipped=skipped,
        preparation=prep, runtime_basis="input preparation plus running time, excluding scheduler queue",
        dtype="torch.bfloat16", attention="sdpa", weights_frozen=True, enable_thinking=False,
        L_page=128, g=128, W=1, sink_pages=1, keep_residual="BF16", format="BF16_32b SoA",
        axes=dict(K="asymmetric per channel", V="asymmetric per token"),
        scale_lo="BF16 round before coding, scale floor 1e-8, nearest clamped unsigned codes",
        overhead_bpe=0.25, physical_bpe={"2":2.25,"3":3.25,"4":4.25}, alignment_padding_bytes=0,
        targets_bpe=[2.625,3.0], payload_means=[2.375,2.75],
        exact_steps={k:dict(S=s,R={"2.625":lo,"3.000":hi}) for k,(s,lo,hi) in STEPS22.items()},
        calibration_sources={a:r["meta"] for a,r in data.items()},
        calibration=dict(reference="https://arxiv.org/abs/2605.06675v2", gradient_accumulator="float32",
            orig="k_proj/v_proj outputs, 511 shifted CE targets, 512 positions, cached post-RoPE K MSE",
            matched="detached prefix [0,3840), cache [128,3712), inputs [3840,4095), labels [3841,4096)",
            distortion_bits=[2,3,4,5,6], fit="ln D = ln alpha - b ln beta, unweighted OLS per K/V",
            probes=8, probe_type="EXP-11 Rademacher KL GN, seed 42", tie_break="ascending slot index",
            allocations=dict(RQ_Orig_24="global fit top k",RQ_Matched_24="global fit top k",
                             RQ_Matched_PH_24="measured per slot top k",RQ_Orig_234="greedy unit steps",
                             RQ_Matched_PH_234="per-slot measured MSE envelope",NLGN_234="clipped KL gain envelope"),
            tail_step="largest legal one-bit increment", NLGN_24="EXP-12 B3.NLGN_Unverified_scores top k"),
        test={k:cfg["B3"][k] for k in ("d_cal_coordinates","split_proof","selected_ids","windows","templates",
              "greedy_caps","sampling","window","uuid_needle_pages","min_joint_longbench_tokens")},
        test_protocol=dict(pg19="last 4096 and full 16384, 256 targets including unchanged first prediction",
            uuid="one queried key, frozen B3 distractors, teacher-forced answer KL vs BF16",
            QA="B3 two-stage seal, greedy token F1", max_decode_batch=8, pg_batch=1,
            anchor=dict(task="pg19_4096", n=16, methods=["BF16","Unconstrained@3.000"], rtol=1e-4,atol=1e-6)))
    write22(OUT22 / "config.yaml", settings)
    roots = [PRIOR22[12]/"private/b3-final/books", PG22,
             ROOT22/"EXP-07_2state_extrapolation_and_layer_baseline/reruns/exp07.TO1dNu/data/pg19"]
    cohort_path = PRIOR22[12]/"private/b3-final/cohort.json"
    lutfile = OUT22 / "luts.json"
    peaks = {}
    def stage(arch, phase, fn):
        path = TMP22 / f"{phase}-{arch}-done.json"
        if path.exists():
            saved = read22(path)
            peaks[phase+"/"+arch] = saved["peak"]
            return saved["result"]
        if lutfile.exists() and phase != "stage2":
            raise RuntimeError("Cannot rerun allocation or anchors after freeze")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        log22("model_start", stage=phase, arch=arch)
        stop = threading.Event()
        used = []
        def watch():
            while not stop.is_set():
                free, total = torch.cuda.mem_get_info()
                used.append(total-free)
                stop.wait(0.05)
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            spec = cfg["models"][arch]
            model = upstream22.load_model(arch, spec)
            if any(p.device.type!="cuda" or p.dtype!=torch.bfloat16 for p in model.parameters()):
                raise RuntimeError("Model precision or residency mismatch")
            tok = upstream22.tokenizer(spec)
            value = fn(model, tok)
            torch.cuda.synchronize()
            del model, tok
        finally:
            stop.set()
            watcher.join()
            peak = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                        device=max(used), seconds=time.monotonic()-t0)
            peaks[phase+"/"+arch] = peak
            log22("model_end", stage=phase, arch=arch, peak=peak, elapsed_s=elapsed(), completed=sys.exc_info()[0] is None)
            tick()
        if max(peak[k] for k in ("allocated","reserved","device")) >= hw["vram_cap_bytes"]:
            raise RuntimeError("Device cap exceeded")
        write22(path, dict(result=value, peak=peak))
        return value

    audits = {}
    for a in models:
        def calibrate(model, tok):
            raw = calibrate22(model, data[a]["wiki"], data[a]["pg"])
            result = audit_model(a, raw, cfg, lu12, gold)
            log22("calibration", arch=a, fits=result["calibration"]["fits"],
                  outliers=result["outliers"], E2=result["calibration"]["frozen_NLGN_24"],
                  seconds={k:v["seconds"] for k,v in raw.items()}, pack=raw["pack"])
            return result
        audits[a] = stage(a, "stage1", calibrate)
    budgets = {a:r["bit_budget_exact"] for a,r in audits.items()}
    packing = {a:r["calibration"]["raw"]["pack"] for a,r in audits.items()}
    fits = {a:fit_ok22(r) for a,r in audits.items()}
    checks = dict(bit_budget_exact=all(r["passed"] for r in budgets.values()),
                  pack_unpack_bit_exact=all(r["passed"] for r in packing.values()),
                  distortion_fit_logged=all(fits.values()))
    if not all(checks.values()):
        raise RuntimeError(f"Pre-anchor checks {checks}")
    candidates = {a:r["luts"] for a,r in audits.items()}
    seal = digest22(candidates)
    log22("pre_anchor", checks=checks, allocations_sha256=seal,
          test_split_touched=any(TMP22.glob("anchor-*")))
    history = read22(paths["12/metrics.json"])
    anchors = {}
    for a in reversed(models):
        anchors[a] = stage(a, "anchor", lambda model,tok: anchor22(a, model, tok, cfg, lu12, history, roots, TMP22))
        log22("anchor_error", arch=a, errors=anchors[a]["errors"], passed=anchors[a]["passed"])
    checks["exp12_anchor_match"] = all(r["passed"] for r in anchors.values())
    metrics = {k:{a:v[k] for a,v in audits.items()} for k in ("calibration","gold_audit","hardware_asymmetry")}
    details = dict(bit_budget_exact=budgets, pack_unpack_bit_exact=packing, distortion_fit_logged=fits,
                   exp12_anchor_match=anchors, split_isolation_and_zero_stage1_leak=split)
    metrics.update(test_split_touched=True, skipped=skipped, self_checks=checks, self_check_details=details)
    if not checks["exp12_anchor_match"]:
        metrics.update(status="stopped_at_anchor", test_results={}, cross_model_summary=None)
        write22(OUT22/"metrics.json", metrics)
        raise RuntimeError("EXP-12 KLD anchor mismatch. Stage 2 disabled.")
    if digest22(candidates) != seal:
        raise RuntimeError("Allocation changed during anchor replay")
    frozen = dict(experiment=NAME22, slot_order="(layer, K then V, logical KV head), C order, zero-based",
                  encoding={"2":"2g128 / 0..3","3":"3g128 / 0..7, zero padding bytes","4":"4g128 / 0..15"},
                  metadata="BF16_32b scale and lo", shape={a:cfg["models"][a]["shape"] for a in models},
                  allocations_sha256=seal, models=candidates)
    if not lutfile.exists():
        write22(lutfile, frozen)
        lutfile.chmod(0o444)
    if read22(lutfile) != frozen:
        raise RuntimeError("Frozen tables differ from the sealed calibration")
    lut_sha = sha22(lutfile)
    log22("luts_frozen", sha256=lut_sha, allocations_sha256=seal)
    settings.update(luts_sha256=lut_sha, frozen_B3_cohort_sha256=sha22(cohort_path))
    write22(OUT22/"config.yaml", settings)
    test_results = {}
    split["by_model"] = {}
    for a in models:
        if sha22(lutfile) != lut_sha:
            raise ValueError("Frozen LUT changed")
        luts = read22(lutfile)["models"][a]
        test_results[a], split["by_model"][a] = stage(a, "stage2", lambda model,tok:
            evaluate22(a, model, tok, cfg, luts, TMP22, log22, cohort_path=cohort_path))
    summary = merge_test(test_results, history)
    metrics.update(test_results=test_results, cross_model_summary=summary, luts_sha256=lut_sha)
    split["question_in_stage1_count"] = sum(x["question_in_stage1_count"] for x in split["by_model"].values())
    checks["split_isolation_and_zero_stage1_leak"] = all(x["passed"] for x in split["by_model"].values())
    assets22()
    if sha22(lutfile) != lut_sha or settings["frozen_B3_cohort_sha256"] != sha22(cohort_path):
        raise ValueError("Frozen inputs changed")
    high = {k:max(v[k] for v in peaks.values()) for k in ("allocated","reserved","device")}
    details["runtime_and_vram_within_cap"] = dict(peak_bytes=high, stages=peaks, seconds=elapsed(),
        runtime_cap_seconds=hw["runtime_cap_seconds"], vram_cap_bytes=hw["vram_cap_bytes"])
    checks["runtime_and_vram_within_cap"] = (elapsed() <= hw["runtime_cap_seconds"] and
                                            max(high.values()) < hw["vram_cap_bytes"])
    metrics["status"] = "complete" if all(checks.values()) else "failed"
    write22(OUT22/"metrics.json", metrics)
    tick()
    log22("finished", checks=checks, elapsed_s=elapsed(), peak_bytes=high)
    if not all(checks.values()):
        raise RuntimeError("EXP-22 checks failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--prepare", action="store_true")
    flags.add_argument("--run", action="store_true")
    args = parser.parse_args()
    TMP22.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare22(read22(assets22()["12/config.yaml"]))
        write22(TMP22 / "preparation.json", dict(seconds=time.monotonic()-START22,
                slurm_job=os.getenv("SLURM_JOB_ID")))
    else:
        OUT22.mkdir(exist_ok=True)
        try:
            run22()
        except Exception as exc:
            log22("error", error=repr(exc))
            raise

