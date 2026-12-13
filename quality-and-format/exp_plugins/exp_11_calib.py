"""EXP-11 D_cal estimators, selective verification and paired Dev/Val MRR."""
import math
import statistics
import time
from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import DynamicCache

import exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze as e10


BUDGETS = ("2.375", "2.500", "2.625", "3.000")
CURVE = (0, 4, 8, 12, 16, 24, 32, 48)
GOLD = "Clean_Gold_Unbiased"
VERIFY = "Budget_Verify"
UNIFORM = "Uniform_2g128"


def _order(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def lut(scores, k):
    selected = set(_order(scores)[:k])
    return [3 if i in selected else 0 for i in range(len(scores))]


def _sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def _quant_ctrl(raw, kv, end=3712):
    ctrl = raw[:, 128:end]
    pages = ctrl.reshape(raw.shape[0], -1, 128, 128)
    axis = ("channel", "token")[kv]
    return e10.format_pages10(pages, 2, 128, axis, "BF16_32b", dtype=raw.dtype).reshape_as(ctrl)


@torch.no_grad()
def _local(capture, gradients, attention):
    # EXP-10 grouped-query geometry. Qwen3 normalizes each query before RoPE.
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
    logits[..., 3840:].masked_fill_(future, -math.inf)
    prob = logits.softmax(-1)
    key2, value2 = _quant_ctrl(key, 0, 3840).float(), _quant_ctrl(value, 1, 3840).float()
    dk = key2 - key[:, 128:3840].float()
    dv = value2 - value[:, 128:3840].float()
    mse = torch.stack([delta[:, :-128].square().mean((1, 2)) for delta in (dk, dv)])
    changed = torch.bmm(q, key2.transpose(1, 2)) * (dim ** -0.5)
    changed = changed.reshape(heads, groups, nt, -1)
    weight = attention.o_proj.weight.reshape(-1, heads, groups*dim).permute(1, 2, 0).float()
    resid = capture["post_attention_residual"][0].float().square().sum(-1)
    adjoints = torch.stack(gradients).float().permute(1, 2, 0)
    recency = []
    for w in (0, 1, 2, 4, 8):
        end = 3840-128*w
        mixed = logits.clone()
        mixed[..., 128:end] = changed[..., :end-128]
        delta_k = torch.bmm((mixed.softmax(-1)-prob).flatten(1, 2), value.float())
        del mixed
        delta_v = torch.bmm(prob[..., 128:end].reshape(heads, groups*nt, -1), dv[:, :end-128])
        inputs = torch.stack((delta_k, delta_v)).reshape(2, heads, groups, nt, dim)
        inputs = inputs.transpose(2, 3).reshape(2, heads, nt, groups*dim)
        dx = torch.stack([torch.bmm(tensor, weight) for tensor in inputs])
        projected = torch.bmm(dx.flatten(0, 1).transpose(0, 1), adjoints)
        energies = projected.sum(0).square().reshape(2, heads, 8) / (2*nt)
        recency.append(energies[..., :4].mean(-1).sum())
        if w == 1:
            l1 = (dx.square().sum(-1) / resid.clamp_min(1e-30)).mean(-1)
            probe = energies
    return l1, mse, probe, torch.stack(recency)


@torch.inference_mode(False)
def _proxies(model, tokens):
    layers = model.model.layers
    shape = (len(layers), 2, model.config.num_key_value_heads)
    l1, mse, taylor = torch.zeros((3, *shape), dtype=torch.float64, device=model.device)
    probes = torch.zeros((*shape, 8), dtype=torch.float64, device=model.device)
    recency = torch.zeros(5, dtype=torch.float64, device=model.device)
    rng = torch.Generator(device=model.device).manual_seed(42)
    for ids in tokens:
        row = torch.tensor([ids], device=model.device)
        caps, logits, _ = e10.e09._capture_suffix09(model, row[:, :3840], row[:, 3840:-1], True, False)
        gradients, _ = e10.e09._suffix_grads09(logits, caps, rng, False)
        del logits
        for i, layer in enumerate(layers):
            a, b, c, curve = _local(caps[i], gradients[i], layer.self_attn)
            l1[i] += a
            mse[i] += b
            probes[i] += c
            recency += curve
        del gradients, caps
        with torch.no_grad():
            cache = model.model(input_ids=row[:, :3840], use_cache=True).past_key_values
        pairs = [(entry.keys.detach().requires_grad_(), entry.values.detach().requires_grad_())
                 for entry in cache.layers]
        del cache
        with torch.enable_grad():
            hidden = model.model(input_ids=row[:, 3840:-1], past_key_values=DynamicCache(pairs),
                                 use_cache=True).last_hidden_state
            ce = F.cross_entropy(model.lm_head(hidden)[0].float(), row[0, 3841:])
            leaves = [v for pair in pairs for v in pair]
            gradients = torch.autograd.grad(ce, leaves)
        with torch.no_grad():
            for j, (raw, grad) in enumerate(zip(leaves, gradients)):
                layer, kv = divmod(j, 2)
                delta = _quant_ctrl(raw[0], kv).float() - raw[0, :, 128:3712].float()
                taylor[layer, kv] += (delta * grad[0, :, 128:3712].float()).sum((1, 2)).abs()
        del hidden, ce, pairs, gradients, leaves, raw, grad, delta
    probes /= len(tokens)
    return dict(NLGN_Unverified=probes.mean(-1).flatten().tolist(),
                Local_MSE=(mse / len(tokens)).flatten().tolist(),
                **{"1st_Order_Taylor": (taylor / len(tokens)).flatten().tolist()}), (
        (l1 / len(tokens)).flatten().tolist(), probes[..., :4].std(-1).div(2).flatten().tolist()), (
        dict(zip(("0", "1", "2", "4", "8"), (recency/len(tokens)).tolist())))


@contextmanager
def _native_fp16(model):
    # Keep the checkpoint's exact values, including BF16 subnormals, across calibration.
    originals = [(p, p.detach().cpu()) for p in model.parameters() if p.dtype != torch.float16]
    try:
        with torch.no_grad():
            for parameter, _ in originals:
                parameter.data = parameter.data.to(torch.float16)
        yield
    finally:
        with torch.no_grad():
            for parameter, saved in originals:
                parameter.data = saved.to(parameter.device)


@contextmanager
def _stream_fp32(model):
    # Only one block has FP32 weights resident at a time. Hooks also cover native
    # prefix prefill, including overflow fallback, embedding, rotary, norm and logits.
    backbone = model.model
    device = model.device
    blocks = [backbone.embed_tokens, *backbone.layers, backbone.rotary_emb,
              backbone.norm, model.lm_head]
    with ExitStack() as hooks:
        # FP32 SDPA may materialize a full [1, n_q, 3840, 3840] attention
        # matrix. Store early layers' inactive BF16 weights on the host to
        # retain the identical full-prefix FP32 operation and mask geometry.
        if model.config.num_key_value_heads >= 8:
            spilled = []
            def restore():
                for parameter in spilled:
                    parameter.data = parameter.data.to(device)
            hooks.callback(restore)
            for block in backbone.layers[:len(backbone.layers)//3]:
                for parameter in block.parameters():
                    parameter.data = parameter.data.cpu()
                    spilled.append(parameter)
            torch.cuda.empty_cache()
        for block in blocks:
            saved = []

            def enter(module, args, saved=saved):
                for tensor in module.parameters():
                    if tensor.is_floating_point() and (tensor.dtype != torch.float32 or tensor.device != device):
                        saved.append((tensor, tensor.data))
                        tensor.data = tensor.data.to(device=device, dtype=torch.float32)

            def leave(module, args, result, saved=saved):
                while saved:
                    tensor, original = saved.pop()
                    tensor.data = original

            hooks.enter_context(block.register_forward_pre_hook(enter))
            hooks.enter_context(block.register_forward_hook(leave, always_call=True))
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old


@torch.inference_mode()
def _book(model, ids):
    x = torch.tensor([ids], device=model.device)
    pre = model.model(input_ids=x[:, :3840], use_cache=True).past_key_values
    pairs = [(entry.keys, entry.values) for entry in pre.layers]
    inputs = []

    def save(module, args, kwargs):
        inputs.append((args[0], {k: v for k, v in kwargs.items() if k != "past_key_values"}))

    with ExitStack() as hooks:
        for layer in model.model.layers:
            hooks.enter_context(layer.register_forward_pre_hook(save, with_kwargs=True))
        hidden = model.model(input_ids=x[:, 3840:-1], past_key_values=DynamicCache(pairs),
                             use_cache=True).last_hidden_state
    # One FP32 reference per book. The probability is rematerialized in vocabulary chunks.
    ref = model.lm_head(hidden)[0].float().log_softmax(-1)
    if not ref.isfinite().all().item():
        raise FloatingPointError("nonfinite native calibration reference")
    return pairs, inputs, ref


@torch.inference_mode()
def _one(model, book, layer, kv=None, head=None):
    pairs, inputs, ref = book
    clean, ctrl = None, None
    if kv is not None:
        raw = pairs[layer][kv][0, head:head+1]
        ctrl = raw[:, 128:3712]
        clean = ctrl.clone()
        ctrl.copy_(_quant_ctrl(raw, kv))
    try:
        cache = DynamicCache(pairs)
        hidden = inputs[layer][0]
        for i in range(layer, len(inputs)):
            hidden = model.model.layers[i](hidden, past_key_values=cache, **inputs[i][1])
        logp = model.lm_head(model.model.norm(hidden))[0].float().log_softmax(-1)
        # Stable small-d Taylor evaluation preserves KL below the FP16 ULP floor.
        diff = logp.sub_(ref)
        term = torch.where(diff.abs() < 1e-3, diff.square()*(.5+diff*(1/6+diff/24)),
                           diff.expm1()-diff)
        result = float((term*ref.exp()).sum(-1).mean())
        if not math.isfinite(result):
            raise FloatingPointError(f"nonfinite calibration KL at layer={layer} kv={kv} head={head}")
        return result
    finally:
        if clean is not None:
            ctrl.copy_(clean)


def _anchors(gold, layers, heads):
    # One top, one budget-boundary, one bottom slot in each layer quartile.
    rank = {slot: r for r, slot in enumerate(_order(gold))}
    chosen = []
    for q in range(4):
        group = [i for i in rank if layers*q//4 <= i//(2*heads) < layers*(q+1)//4]
        k = round((float(BUDGETS[q])-2.25)*len(gold)/2)
        for r in (0, k-1, len(gold)-1):
            chosen.append(min((i for i in group if i not in chosen), key=lambda i: (abs(rank[i]-r), i)))
    return chosen


def _select(scores, l1, se, k, heads, read, scan):
    n = len(scores)
    cap = math.ceil(.10*n)
    current = list(scores)
    chosen = set(_order(current)[:k])
    initial = set(chosen)
    curves = {"0": lut(current, k)}
    l1_scale = statistics.median(l1)
    mid_score = statistics.median(scores)
    # Convert squared relative residuals to KLD units by their median ratio.
    # The empirical upper band uses D_cal only; no oracle labels tune it.
    risk = []
    for slot, s in enumerate(scores):
        layer = slot//(2*heads)
        residual = l1[slot]*mid_score/max(l1_scale, 1e-30)
        shallow = 1-layer/max(n//(2*heads)-1, 1)
        risk.append(2*se[slot] + max(residual - s, 0)*(1+shallow))
    seen = set()
    history = []
    stop = None
    stop_scores = None
    quiet = 0
    start = _sync_time()
    if k == 0 or k == n:
        return current, curves, dict(v_stop=0, v_max=cap, elapsed_seconds=0.,
                                     reason="all_slots_fixed", verified=[], trace=[])
    for v in range(1, max(cap, max(CURVE) if scan else 0)+1):
        theta = min(current[i] for i in chosen)
        def priority(i):
            # Unselected slots can enter, while a selected boundary slot can fall below theta.
            if i in chosen:
                return 2*se[i] - (current[i]-theta)
            return current[i]+risk[i]-theta
        candidate = max((i for i in range(n) if i not in seen), key=lambda i: (priority(i), -i))
        seen.add(candidate)
        current[candidate] = read(candidate)
        new = set(_order(current)[:k])
        swapped = len(new-chosen)
        chosen = new
        quiet = 0 if swapped else quiet+1
        theta = min(current[i] for i in chosen)
        # Orient both sides in the entry direction: reflect the lower endpoint
        # of an incumbent's band about theta so that a threatened exit is covered.
        upper = max((theta+priority(i) for i in range(n) if i not in seen), default=-math.inf)
        if scan:
            history.append(dict(v=v, slot=candidate, exact_KLD=current[candidate],
                                swaps=swapped, theta=theta, remaining_cross_boundary_upper=upper))
        if v in CURVE:
            curves[str(v)] = lut(current, k)
        if stop is None and (v == cap or (quiet >= 4 and upper < theta)):
            stop = dict(v_stop=v, v_max=cap, elapsed_seconds=_sync_time()-start,
                        reason="hard_cap" if v == cap else "four_quiet_and_upper_below_theta",
                        verified=sorted(seen), top_k_changes=len(chosen-initial))
            stop_scores = list(current)
        if stop and (not scan or v >= max(CURVE)):
            break
    stop["trace"] = history
    return stop_scores, curves, stop


def _move(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, tuple):
        return tuple(_move(v, device) for v in x)
    if isinstance(x, list):
        return [_move(v, device) for v in x]
    if isinstance(x, dict):
        return {k: _move(v, device) for k, v in x.items()}
    return x


def _session(model, tokens, baseline, l1, se, extra_ks, offload):
    heads = model.config.num_key_value_heads
    layers = len(model.model.layers)
    size = 2*layers*heads
    k_by_budget = {b: round(size*(float(b)-2.25)/2) for b in BUDGETS}
    t0 = _sync_time()
    books = []
    for ids in tokens:
        book = _book(model, ids)
        books.append(_move(book, "cpu") if offload else book)
        del book
    prep_seconds = _sync_time()-t0

    def measure(slot):
        layer, inner = divmod(slot, 2*heads)
        kv, head = divmod(inner, heads)
        return statistics.mean(_one(model, _move(b, model.device) if offload else b, layer, kv, head)
                               for b in books)

    measured = {}

    def cached(slot):
        if slot not in measured:
            measured[slot] = measure(slot)
        return measured[slot]

    fixed = list(baseline["NLGN_Unverified"])
    fixed_slots = _order(l1)[:16]
    for i in fixed_slots:
        fixed[i] = cached(i)
    scores_by_budget, by_k, curves, stops = {}, {}, {}, {}
    for b, k in k_by_budget.items():
        # Independent live measurement per primary budget. This callback never
        # receives the exhaustive oracle or another budget's labels.
        def fresh(slot):
            result = measure(slot)
            measured[slot] = result
            return result
        scores, sweep, stop = _select(baseline["NLGN_Unverified"], l1, se, k, heads, fresh, True)
        scores_by_budget[b] = {**baseline, "NLGN_Fixed_H16": fixed, VERIFY: scores}
        by_k[str(k)], curves[b], stops[b] = scores, sweep, stop
    for k in sorted(set(extra_ks)-set(k_by_budget.values())):
        by_k[str(k)], _, _ = _select(baseline["NLGN_Unverified"], l1, se, k, heads, cached, False)
    gold = [cached(slot) for slot in range(size)]
    # Identity suffix replay at each layer measures the offset common to all
    # same-layer slot interventions. Also retain the observed low tails below.
    null = [statistics.mean(_one(model, _move(b, model.device) if offload else b, layer)
                            for b in books) for layer in range(layers)]
    for scores in scores_by_budget.values():
        scores[GOLD] = gold
    return dict(scores_by_budget=scores_by_budget, by_k=by_k, curves=curves, k_by_budget=k_by_budget,
                stops=stops, gold=gold, null=null, native_prefix_preparation_seconds=prep_seconds,
                fixed_h16_slots=fixed_slots)


def _fp32_slots(model, tokens, slots):
    h = model.config.num_key_value_heads
    sums = [0.]*len(slots)
    with _stream_fp32(model):
        for ids in tokens:
            book = _book(model, ids)
            for i, slot in enumerate(slots):
                layer, inner = divmod(slot, 2*h)
                kv, head = divmod(inner, h)
                sums[i] += _one(model, book, layer, kv, head)
            del book
    return [value/len(tokens) for value in sums]


def _distribution(values):
    ordered = sorted(values)
    def quantile(p):
        r = p*(len(ordered)-1)
        lo = math.floor(r)
        return ordered[lo] + (r-lo)*(ordered[math.ceil(r)]-ordered[lo])
    return dict(n=len(ordered), minimum=ordered[0], p10=quantile(.10), median=quantile(.50),
                p90=quantile(.90), maximum=ordered[-1])


def calibrate(model, token_rows, log, extra_ks=(), historical_bf16=None):
    """Input consists only of four frozen 4K D_cal rows. Return (report, plan)."""
    if len(token_rows) != 4 or any(len(ids) != 4096 for ids in token_rows):
        raise ValueError("EXP-11 calibration requires the first four frozen 4096-token D_cal rows")
    heads, layers = model.config.num_key_value_heads, len(model.model.layers)
    origin = _sync_time()
    base, (l1, se), recency = _proxies(model, token_rows)
    if not all(math.isfinite(y) for values in [*base.values(), l1, se, recency.values()] for y in values):
        raise FloatingPointError("nonfinite BF16 proxy")
    proxy_seconds = _sync_time()-origin
    fallback = None
    try:
        with _native_fp16(model):
            run = _session(model, token_rows, base, l1, se, extra_ks, False)
    except FloatingPointError as err:
        fallback = str(err)
        log("fp16_overflow", reason=fallback, fallback="streamed_fp32")
    if fallback is not None:
        torch.cuda.empty_cache()
        with _stream_fp32(model):
            run = _session(model, token_rows, base, l1, se, extra_ks, True)
    gold = run["gold"]
    slots = _anchors(gold, layers, heads)
    anchor_truth = _fp32_slots(model, token_rows, slots)
    native_scores = [gold[i] for i in slots]
    rho = None if fallback else float(spearmanr(native_scores, anchor_truth).statistic)
    if rho is not None and not math.isfinite(rho):
        rho = None
    anchors = []
    for slot, native, exact in zip(slots, native_scores, anchor_truth):
        l, inner = divmod(slot, 2*heads)
        kv, h = divmod(inner, heads)
        anchors.append(dict(slot=slot, layer=l, kv=("K", "V")[kv], head=h, native_kld=native,
                            fp32_kld=exact, fp16_minus_fp32=None if fallback else native-exact,
                            fp16_relative_excess=None if fallback or exact == 0 else (native-exact)/exact))
    floor = []
    for l in range(layers):
        part = slice(2*heads*l, 2*heads*(l+1))
        rows = [a for a in anchors if a["layer"] == l]
        offsets = [a["fp16_minus_fp32"] for a in rows if a["fp16_minus_fp32"] is not None]
        floor.append(dict(layer=l, identity_replay_KLD=run["null"][l],
                          native_single_slot_kld=_distribution(gold[part]),
                          historical_bf16_single_slot_kld=(
                              _distribution(historical_bf16[part]) if historical_bf16 is not None else None),
                          paired_anchor_slots=[a["slot"] for a in rows],
                          mean_paired_fp16_minus_fp32=statistics.mean(offsets) if offsets else None))
    ranks, tables = {}, {}
    for b, methods in run["scores_by_budget"].items():
        k = run["k_by_budget"][b]
        target = set(_order(gold)[:k])
        tables[b] = {name: lut(methods[name], k) for name in (GOLD, VERIFY)}
        ranks[b] = {}
        for name, scores in methods.items():
            selected = set(_order(scores)[:k])
            missed = sorted(target - selected)
            ranks[b][name] = dict(k=k, top_k_jaccard=len(selected & target)/len(selected | target),
                                  missed_count=len(missed), missed_slots=missed, missed_fraction=len(missed)/k)
    floor_ok = all(x == 0 for x in run["null"])
    report = dict(reference_dtype="streamed_fp32" if fallback else "torch.float16",
                  fp16_overflow=fallback, gold_scores=gold, floor_by_layer=floor,
                  fp32_anchor=dict(slots=slots, reference_dtype_scores=native_scores, fp32_scores=anchor_truth,
                                   paired=anchors, spearman=rho, passed=rho is not None and rho >= .95,
                                   zero_identity_replay_kld=floor_ok, n_layers=layers,
                                   n_layers_with_paired_precision=sum(bool(l["paired_anchor_slots"]) for l in floor)
                                   if not fallback else 0),
                  floor_scope=dict(native_distribution="all single slots; first four calibration books, BF16_32b",
                                   historical_distribution=(
                                       "EXP-10 native BF16, 16 calibration books, FP32_fake quantizer; descriptive"
                                       if historical_bf16 is not None else None),
                                   fp32_comparison="only the 12 matched slots identify paired precision offsets",
                                   identity_replay="isolates replay-path differences, insensitive to within-forward rounding",
                                   all_layer_rounding_floor_removed=None),
                  budget_audit=ranks, adaptive_stop=run["stops"], fixed_h16_slots=run["fixed_h16_slots"],
                  proxy_seconds=proxy_seconds, native_prefix_preparation_seconds=run["native_prefix_preparation_seconds"],
                  proxy_scores=base, l1_resid_rel=l1, r4_probe_standard_errors=se,
                  recency_4k=recency, calibration_seconds=_sync_time()-origin)
    plan = {k: run[k] for k in ("scores_by_budget", "curves", "by_k", "k_by_budget")}
    plan.update(luts=tables, recency_4k=recency)
    return report, plan


def pg_policies(plan):
    """The quality evaluator deduplicates grids and returns raw, ordered per-book KLD."""
    result = {UNIFORM: ([0]*len(next(iter(plan["by_k"].values()))), 16)}
    for b, methods in plan["scores_by_budget"].items():
        k = plan["k_by_budget"][b]
        for name, scores in methods.items():
            result[f"{b}/{name}"] = (lut(scores, k), 16)
        for v, states in plan["curves"][b].items():
            result[f"{b}/v{v}"] = (states, 8)
    return result


def finish_pg(report, plan, readings):
    """EXP-11 recovery between measured uniform and budget-specific oracle KLD."""
    for b in BUDGETS:
        gold = readings[f"{b}/{GOLD}"]
        sweep = {}
        for name, (_, n) in pg_policies(plan).items():
            if not name.startswith(b+"/"):
                continue
            method = name.split("/", 1)[1]
            values = readings[name][:n]
            if len(values) != n or len(readings[UNIFORM]) != 16 or len(gold) != 16:
                raise ValueError(f"incomplete 16K PG-19 readings for {name}")
            uniform = statistics.mean(readings[UNIFORM][:n])
            oracle = statistics.mean(gold[:n])
            value = statistics.mean(values)
            row = dict(n=n, per_book_kld=list(values), kld=value, gold_kld=oracle, uniform_kld=uniform,
                       mrr=(uniform-value)/(uniform-oracle) if uniform > oracle else None)
            if method.startswith("v"):
                sweep[method[1:]] = row
            else:
                report["budget_audit"][b][method]["pg19_16k"] = row
        report.setdefault("verification_curve", {})[b] = sweep
        report["adaptive_stop"][b]["mrr"] = report["budget_audit"][b][VERIFY]["pg19_16k"]["mrr"]
    return report
