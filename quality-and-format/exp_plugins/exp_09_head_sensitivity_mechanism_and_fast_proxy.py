"""EXP-09. Freeze both native-token calibration rankings before opening validation inputs."""
import argparse
import gc
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from scipy.stats import mannwhitneyu, norm, spearmanr
from transformers import DynamicCache

ROOT09 = Path.home() / "workspace"
NAME09 = "EXP-09_head_sensitivity_mechanism_and_fast_proxy"
sys.path.append(str(ROOT09 / "EXP-08_recency_scaling_and_clean_downstream"))
import exp_08_recency_scaling_and_clean_downstream as e08
import exp_02_clean_gate0 as frozen

BUDGET09 = {"qwen": {"2.625": 42, "3.000": 84, "3.250": 112},
            "llama": {"2.625": 96, "3.000": 192, "3.250": 256}}
ARCH09 = ("qwen", "llama")
BASE_PROXIES09 = ("Proxy_L1_rel", "Proxy_L2_nlgn")
OUT_KEYS09 = ("module_a_mechanism_and_ranking", "module_b1_pg19",
              "module_b2_uuid_niah", "module_b3_llama_downstream")


def rho09(x, y):
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def tables09(scores, arch):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    result = {}
    for b, k in BUDGET09[arch].items():
        state = [0] * len(scores)
        for i in order[:k]:
            state[i] = 3
        result[b] = state
    return result


def rank09(scores, gold, arch, ref):
    heads = e08.prior.SHAPES[arch][-1]
    mask = [i // heads % 2 for i in range(len(gold))]
    correlations = {}
    for key, flag in (("K", 0), ("V", 1), ("joint", None)):
        ids = [i for i, v in enumerate(scores) if v is not None and (flag is None or mask[i] == flag)]
        full = sum(flag is None or m == flag for m in mask)
        correlations[key] = rho09([scores[i] for i in ids], [gold[i] for i in ids]) if len(ids) == full else None
    budgets = {}
    if all(v is not None for v in scores):
        for b, lut in tables09(scores, arch).items():
            chosen = {i for i, code in enumerate(lut) if code == 3}
            target = {i for i, code in enumerate(ref[b]) if code == 3}
            v = sum(mask[i] for i in chosen)
            rv = sum(mask[i] for i in target)
            budgets[b] = dict(K=len(chosen)-v, V=v, Refined_K=len(target)-rv, Refined_V=rv,
                              top_k_overlap=len(chosen & target)/len(target),
                              V_relative_error=abs(v-rv)/rv if rv else None)
    else:
        # A V-only quantity has no joint budget or K ranking. Compare the defined subset separately.
        for b, lut in ref.items():
            if b not in BUDGET09[arch]:
                continue
            target = {i for i, code in enumerate(lut) if code == 3 and mask[i] == 1}
            eligible = [i for i,v in enumerate(scores) if mask[i] == 1 and v is not None]
            picked = sorted(eligible, key=lambda i: (-scores[i], i))[:len(target)]
            budgets[b] = dict(scope="V only at Refined_b V count", V=len(picked), Refined_V=len(target),
                              V_overlap=len(set(picked) & target)/len(target) if target else None)
    return dict(spearman=correlations, budgets=budgets)


def sparse09(arch, features, selected, best):
    layers, _, heads = e08.prior.SHAPES[arch]
    groups = []
    for layer in range(layers):
        idx = range((2*layer+1)*heads, (2*layer+2)*heads)
        on = [i for i in idx if selected[i] == 3]
        off = [i for i in idx if selected[i] != 3]
        if on:
            groups.append((layer, on, off))
    result = {}
    for name in ("P_ctrl", "L0_wo_mse", "L0_v_mech", "L1_resid_rel", best, "layer_grad_norm"):
        data = features[name]
        per_layer, ratios = [], []
        u_total = variance = pairs_total = 0.
        for layer, on, off in groups:
            if not off:
                continue
            a, b = ([data[i] for i in indices] for indices in (on, off))
            u = float(mannwhitneyu(a, b, method="asymptotic").statistic)
            pairs, n = len(a)*len(b), len(a)+len(b)
            _, tie = np.unique(a+b, return_counts=True)
            variance += pairs/12 * (n+1 - sum(int(t)**3-int(t) for t in tie)/(n*(n-1)))
            u_total += u
            pairs_total += pairs
            m, c = statistics.median(a), statistics.median(b)
            ratio = m/c if c else None
            if ratio is not None:
                ratios.append(ratio)
            per_layer.append(dict(layer=layer, selected=len(a), other=len(b), selected_median=m,
                                  other_median=c, median_ratio=ratio, U=u, AUC=u/pairs))
        z = (u_total - pairs_total/2) / math.sqrt(variance) if variance else 0.
        result[name] = dict(by_layer=per_layer, median_of_layer_median_ratios=statistics.median(ratios) if ratios else None,
                            within_layer_U=u_total, within_layer_pairs=int(pairs_total),
                            within_layer_AUC=u_total/pairs_total, stratified_two_sided_p=float(2*norm.sf(abs(z))))
    return dict(selected_V_heads=sum(len(on) for _,on,_ in groups), selected_layers=len(groups), features=result)


def attribution_notes09(report):
    ranks = report["ranking"]
    matched = report["sparse_V"]
    best = report["L2_best"]
    def ratios(feature):
        cell = matched["features"][feature]
        return f'{cell["median_of_layer_median_ratios"]:.2f}x / {cell["within_layer_AUC"]:.3f}'
    return dict(
        eta_64=(f'EXP-06 eta_64 averages child/parent range ratios. Its joint rho with signed single-slot KL '
                f'is {ranks["eta_64"]["spearman"]["joint"]:.3f}; on V alone it is {ranks["eta_64"]["spearman"]["V"]:.3f}. '
                f'The range ratio omits absolute error, suffix attention and the output projection. '
                f'Maximum/median channel range gives joint rho {ranks["L0_outlier_ratio"]["spearman"]["joint"]:.3f}; '
                f'the projected attention perturbation (L1 relative) gives {ranks["L1_resid_rel"]["spearman"]["joint"]:.3f}.'),
        selected_V=(f'{matched["selected_V_heads"]} selected V heads span {matched["selected_layers"]} layers. '
                    f'Selected vs other V heads in the same layer, median ratio / Mann-Whitney AUC: '
                    f'control attention mass {ratios("P_ctrl")}, projected raw error {ratios("L0_wo_mse")}, '
                    f'control-mass-squared times projected error {ratios("L0_v_mech")}, '
                    f'relative local residual energy {ratios("L1_resid_rel")}, propagated KL score {ratios(best)}. '
                    f'The layer gradient norm is shared by all heads of a layer ({ratios("layer_grad_norm")}).'))


def calibration09(arch, model, tok, args, folder, log):
    read = e08.read_doc
    cfg06 = read(args.archive06 / "config.yaml")
    coords = cal_coordinates09(cfg06)
    gold, eta = gold09(read(args.archive06 / "metrics.json"), arch)
    ref = read(args.archive07 / "luts.json")["models"][arch]["Refined_b"]
    t0 = time.perf_counter()
    tokens = cal_tokens09(arch, tok, coords, cfg06["data_source"])
    books = [(ids[:3840], ids[3840:]) for ids in tokens]
    input_seconds = time.perf_counter() - t0
    features = {"eta_64": eta}
    diagnostics, timers = {}, {}
    for mode in ("L0", "L1", "L2", "L3"):
        path = folder / f"{arch}-{mode}.json"
        if path.exists():
            shard = read(path)
        else:
            log("calibration_start", arch=arch, mode=mode)
            vals, wall, checks = mechanism09(model, books, mode, check=(mode == "L2"))
            shard = dict(values=vals, timing=wall, checks=checks, input_seconds=input_seconds)
            e08.e05.write(path, shard)
        for key, arr in shard["values"].items():
            if mode == "L3":
                if not key.startswith("L2_nl_gn_"):
                    continue
                key = key.replace("L2_", "L3_", 1)
            features[key] = arr
        timers[mode] = dict(**shard["timing"], input_seconds=shard["input_seconds"])
        diagnostics[mode] = shard["checks"]
        log("calibration_gpu", arch=arch, mode=mode, **timers[mode])
    if len(features["layer_grad_norm"]) == e08.prior.SHAPES[arch][0]:
        factor = 2 * e08.prior.SHAPES[arch][-1]
        features["layer_grad_norm"] = [g for g in features["layer_grad_norm"] for _ in range(factor)]
    ranking = {key: rank09(values, gold, arch, ref) for key, values in features.items()}
    variants = ["L2_nl_gn_seq_R8", "L2_nl_gn_tok_R8"]
    best = max(variants, key=lambda key: ranking[key]["spearman"]["joint"])
    candidates = {"Proxy_L1_rel": "L1_resid_rel", "Proxy_L2_nlgn": best,
                  "Proxy_L3_far": best.replace("L2_", "L3_", 1), "Proxy_L2_nlgn_R4": best[:-1]+"4"}
    tables, calibration = {}, {}
    for family, feature in candidates.items():
        t0 = time.perf_counter()
        tables[family] = tables09(features[feature], arch)
        lut_seconds = time.perf_counter()-t0
        mode = feature[:2]
        m = timers[mode]
        calibration[family] = dict(**m, lut_seconds=lut_seconds,
                                   end_to_end_seconds=m["seconds"]+m["input_seconds"]+lut_seconds)
        if family == "Proxy_L2_nlgn_R4":
            calibration[family]["includes_all_eight_probes"] = True
        log("calibration_LUT", arch=arch, proxy=family, **calibration[family],
            slots={b:{k:row[k] for k in ("K","V")} for b,row in ranking[feature]["budgets"].items()})
    convergence = {form:{str(r):ranking[f"L2_nl_gn_{form}_R{r}"]["spearman"] for r in (2,4,8)}
                   for form in ("seq","tok")}
    log("R_convergence", arch=arch, rank=convergence)
    attribution = sparse09(arch, features, ref["3.000"], best)
    eta_diag = {}
    for key in ("L0_outlier_ratio", "max_excess_kurtosis", "L0_wo_mse", "P_ctrl", "L1_resid_rel", best):
        eta_diag[key] = rank09(features["eta_64"], features[key], arch, ref)["spearman"]
    report = dict(delta_KLD_true=gold, slot_scores=features, ranking=ranking, candidate_features=candidates,
                  L2_best=best, R_convergence=convergence, sparse_V=attribution, eta64_correlations=eta_diag,
                  calibration=calibration, profile_timings=timers)
    report["attribution_summary"] = attribution_notes09(report)
    return dict(report=report, tables=tables, diagnostics=diagnostics, coordinates=coords)


def execute09(args):
    stage_start = time.perf_counter()
    folder = args.work / "private"
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / "diag.log"

    def log(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False, separators=(",", ":"))
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line+"\n")
        print(line, flush=True)

    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 4090":
        raise ValueError("EXP-09 requires one visible RTX 4090")
    if args.stage in ("calibration", "all"):
        reports = {}
        for arch in ARCH09:
            path = folder / f"calibration-{arch}.json"
            if path.is_file():
                reports[arch] = e08.read_doc(path)
                continue
            model, tok = e08.e05.load_model(arch)
            assert model.config._attn_implementation == "sdpa" and not any(p.requires_grad for p in model.parameters())
            reports[arch] = calibration09(arch, model, tok, args, folder, log)
            e08.e05.write(path, reports[arch])
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
        mean_rho = {s:statistics.fmean(row["report"]["ranking"][row["report"]["candidate_features"][s]]["spearman"]["joint"]
                                      for row in reports.values()) for s in BASE_PROXIES09}
        winner = max(BASE_PROXIES09, key=mean_rho.get)
        for arch, row in reports.items():
            a = row["report"]
            families = {}
            for f, ranks in a["ranking"].items():
                if not (ranks["spearman"]["joint"] is not None and
                        (f.startswith(("L0_", "L1_")) or (f.startswith("L2_") and f.endswith("_R8"))
                         or f in ("max_excess_kurtosis","P_ctrl","P_sink","P_tail","attention_entropy","near3_ctrl_fraction"))):
                    continue
                families[f] = next((name for name in BASE_PROXIES09 if a["candidate_features"][name] == f), f)
            a["kill_families"] = families
        kill_rank = all(row["report"]["ranking"][f]["spearman"]["joint"] < .65
                        for row in reports.values() for f in row["report"]["kill_families"])
        if kill_rank:
            for arch, row in reports.items():
                for f, family in row["report"]["kill_families"].items():
                    if family not in row["tables"]:
                        row["tables"][family] = {"3.000":tables09(row["report"]["slot_scores"][f], arch)["3.000"]}
        e08.e05.write(folder/"frozen.json", dict(winner=winner, mean_rho=mean_rho, models=reports))
        log("frozen_on_Dev_Cal", winner=winner, mean_joint_rho=mean_rho, extend_B1_for_kill=kill_rank)
    if args.stage == "calibration":
        log("stage_wall_clock", stage=args.stage, seconds=time.perf_counter()-stage_start)
        return
    finish09(args, folder, log, log_path)
    log("stage_wall_clock", stage=args.stage, seconds=time.perf_counter()-stage_start)
    (args.work/"out"/"diag.log").write_bytes(log_path.read_bytes())


def arguments09():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT09/NAME09)
    parser.add_argument("--stage", choices=("all","calibration","validation"), default="all")
    parser.add_argument("--archive06", type=Path, default=ROOT09/e08.EXP06/"out")
    parser.add_argument("--archive07", type=Path, required=True)
    parser.add_argument("--archive08", type=Path, default=ROOT09/e08.NAME/"out")
    return parser.parse_args()


def gold09(metrics06, arch):
    name, n = {"qwen": ("Qwen2.5-7B-Instruct", 224),
               "llama": ("Llama-3.1-8B-Instruct", 512)}[arch]
    profile = metrics06["module_3_geometry"][name]["slot_profile"]
    gold, eta64 = profile["delta_L_4_to_2g128"], profile["eta_64"]
    if any(len(column) != n or not all(map(math.isfinite, column)) for column in (gold, eta64)):
        raise ValueError(f"Incomplete EXP-06 {arch} Round-0 calibration profile")
    return gold, eta64


def cal_coordinates09(cfg06):
    rows = cfg06["samples"]["A"]["Dev/Cal"]
    offsets = cfg06["llama_source_character_offsets"]["A"]["Dev/Cal"]
    ids = [row["id"] for row in rows]
    if len(set(ids)) != 16 or ids != cfg06["splits"]["A"]["Dev/Cal"] or set(ids) != set(offsets):
        raise ValueError("Incomplete EXP-06 frozen calibration coordinates")
    return [dict(id=row["id"], start_token=row["start_token"], source_character_start=offsets[row["id"]])
            for row in rows]


def cal_tokens09(arch, tok, coordinates, books_dir):
    # EXP-04/05/06 slice Qwen's original token stream, and retokenize Llama from
    # Qwen's matching source character. Binary reads preserve CRLF coordinates.
    if arch not in ("qwen", "llama"):
        raise ValueError(arch)
    batches = []
    for row in coordinates:
        source = (Path(books_dir) / Path(row["id"]).name).read_bytes().decode("utf-8")
        if arch == "qwen":
            start = row["start_token"]
        else:
            source = source[row["source_character_start"]:]
            start = 0
        ids = tok.encode(source, add_special_tokens=False)[start:start + 4096]
        if len(ids) != 4096:
            raise ValueError(f"{arch} incomplete calibration passage for {row['id']}")
        batches.append(ids)
    return batches


def split_disjoint09(coordinates, cfg08):
    val = {row["id"] for row in cfg08["module_a"]["samples"]}
    for arch in ("qwen", "llama"):
        for length in ("niah_4k", "niah_16k"):
            effective = cfg08["module_b"][arch]["samples"][length]["attempts"][-1]
            val.update(row["id"] for row in effective["rows"])
    for task in ("hotpotqa", "2wikimqa", "repobench-p"):
        val.update(row["id"] for row in cfg08["module_c"]["tasks"][task]["rows"])
    return val.isdisjoint(row["id"] for row in coordinates)


def _probe09(probability, sqrt_probability, generator):
    # An independent sign for every token and every vocabulary coordinate.
    noise = torch.empty_like(probability).bernoulli_(0.5, generator=generator)
    noise.mul_(2).sub_(1).mul_(sqrt_probability)
    correction = noise.sum(-1, keepdim=True)
    return noise.addcmul_(probability, correction, value=-1)


@torch.no_grad()
def _fisher_check09(probability):
    # Direct Monte Carlo covariance on the highest-mass 8x8 principal submatrix.
    # Draw the noise over the entire vocabulary, including all off-block mass.
    generator = torch.Generator(device=probability.device).manual_seed(42)
    indices = probability.topk(8).indices
    p = probability[indices].double()
    target = torch.diag(p) - p[:, None] * p
    total = torch.zeros_like(p)
    moment = torch.zeros_like(target)
    root = probability.sqrt().expand(32, -1)
    for _ in range(128):
        sample = _probe09(probability.expand_as(root), root, generator)[:, indices].double()
        total += sample.sum(0)
        moment += sample.T @ sample
    mean = total / 4096
    covariance = (moment - 4096 * mean[:, None] * mean) / 4095
    error = ((covariance - target).norm() / target.norm().clamp_min(1e-30)).item()
    if error >= 0.15:
        raise ValueError(f"Fisher probe covariance relative error {error}")
    return dict(fisher_check_draws=4096, fisher_check_top_coordinates=8,
                fisher_relative_covariance_error=error, fisher_tolerance=0.15)


def _capture_suffix09(model, prefix, suffix, need_grad, check):
    with torch.no_grad():
        pre = model.model(input_ids=prefix, use_cache=True).past_key_values
        pairs = [(entry.keys.detach(), entry.values.detach()) for entry in pre.layers]
        cache = DynamicCache(pairs)
        detached = all(not x.requires_grad and x.grad_fn is None for pair in pairs for x in pair)
        del pre, pairs
    if check and not detached:
        raise ValueError("Prefix KV is attached to the suffix graph")

    layers = model.model.layers
    captures = [dict() for _ in layers]
    hooks = []
    for index, layer in enumerate(layers):
        data = captures[index]

        def save_position(module, args, kwargs, data=data):
            cos, sin = kwargs["position_embeddings"]
            data["position"] = (cos.detach(), sin.detach())

        def save_query(module, args, output, data=data):
            data["q"] = output.detach()

        def save_residual(module, args, data=data):
            data["post_attention_residual"] = args[0].detach()

        def save_injection(module, args, output, data=data):
            # The first node has no graph upstream because every weight is frozen.
            if not output.requires_grad:
                output.requires_grad_(True)
            data["injection"] = output

        attn = layer.self_attn
        hooks.append(attn.register_forward_pre_hook(save_position, with_kwargs=True))
        hooks.append(attn.q_proj.register_forward_hook(save_query))
        hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(save_residual))
        if need_grad:
            hooks.append(attn.o_proj.register_forward_hook(save_injection))
    try:
        with torch.set_grad_enabled(need_grad):
            hidden = model.model(input_ids=suffix, past_key_values=cache,
                                 use_cache=True).last_hidden_state
            logits = model.lm_head(hidden)[0].float() if need_grad else None
    finally:
        for hook in hooks:
            hook.remove()

    for entry, data in zip(cache.layers, captures):
        data["k"] = entry.keys[0].detach()
        data["v"] = entry.values[0].detach()
    return captures, logits, detached


def _suffix_grads09(logits, captures, generator, check):
    injections = [data.pop("injection") for data in captures]
    grads = [[] for _ in captures]
    probability = logits.detach().softmax(-1)
    sqrt_probability = probability.sqrt()
    check_token = probability[0].clone() if check else None
    for probe in range(8):
        vector = _probe09(probability, sqrt_probability, generator)
        adjoints = torch.autograd.grad(logits, injections, grad_outputs=vector,
                                      retain_graph=probe < 7)
        for row, gradient in zip(grads, adjoints):
            row.append(gradient[0].detach())
        del adjoints, vector
    return grads, check_token


def _query09(capture):
    keys = capture["k"]
    heads, _, dim = keys.shape
    groups = capture["q"].shape[-1] // (heads * dim)
    query = capture["q"].reshape(-1, heads, groups, dim)
    query = query.permute(1, 2, 0, 3)
    cos, sin = capture["position"]
    cos = cos.reshape(1, 1, -1, dim)
    sin = sin.reshape_as(cos)
    left, right = query.chunk(2, dim=-1)
    return query * cos + torch.cat((-right, left), dim=-1) * sin


def _quant_ctrl09(raw, kv, lo, hi):
    values = raw[:, lo:hi]
    pages = values.reshape(raw.size(0), -1, 128, 128)
    return frozen.quantize(pages, "C0", kv).reshape_as(values)


def _geometry09(q, keys, values, lo, hi, probability, weight, quantized):
    heads, groups, length, dim = q.shape
    result = {}
    for kv, raw in enumerate((keys, values)):
        pool = raw[:, lo:hi].float()
        delta = quantized[kv].float() - pool
        centered = pool - pool.mean(1, keepdim=True)
        std2 = centered.square().mean(1)
        ranges = pool.amax(1) - pool.amin(1)
        raw_error = delta.square().sum(-1).mean(-1)
        if kv == 0:
            weighted = raw_error * q.float().square().sum(-1).mean((1, 2))
        else:
            # Identical V error is replicated to G query heads before projection.
            block = weight.reshape(-1, heads, groups, dim).float().sum(2).permute(1, 2, 0)
            gram = torch.bmm(block, block.transpose(1, 2))
            weighted = (torch.bmm(delta, gram) * delta).sum(-1).mean(-1)
        stats = dict(
            L0_raw_mse=raw_error,
            L0_outlier_ratio=ranges.amax(-1) / ranges.quantile(0.5, dim=-1).clamp_min(1e-12),
            max_excess_kurtosis=(centered.pow(4).mean(1) / std2.square().clamp_min(1e-30) - 3).amax(-1),
            L0_wo_mse=weighted,
        )
        for name, row in stats.items():
            result.setdefault(name, []).append(row)
    for name in list(result):
        result[name] = torch.stack(result[name])
    def mass(a, b):
        return probability[..., a:b].sum(-1).mean((1, 2))
    ctrl = mass(lo, hi)
    prefix = keys.size(1) - length
    routing = dict(P_ctrl=ctrl, P_sink=mass(0, lo), P_tail=mass(hi, prefix),
                   near3_ctrl_fraction=mass(prefix-512, prefix-128) / ctrl.clamp_min(1e-30),
                   attention_entropy=-(probability * probability.clamp_min(1e-38).log()).sum(-1).mean((1, 2)))
    for name, row in routing.items():
        result[name] = row.expand(2, -1)
    # The K placeholders are converted to JSON null after the finite-value check.
    v_mech = ctrl.square() * result["L0_wo_mse"][1]
    result["L0_v_mech"] = torch.stack([torch.zeros_like(v_mech), v_mech])
    return result


@torch.no_grad()
def _local09(capture, gradients, weight, mode, window, check):
    q = _query09(capture)
    keys, values = capture["k"], capture["v"]
    heads, groups, length, dim = q.shape
    full_length = keys.size(1)
    prefix = full_length - length
    lo, hi = 128, prefix - 128 * window
    if (prefix, length, dim) != (3840, 255, 128):
        raise ValueError(f"Unexpected prefix/suffix/head_dim {(prefix, length, dim)}")
    positions = torch.arange(length, device=q.device)
    future = positions[None, :] > positions[:, None]
    quantized = [_quant_ctrl09(raw, kv, lo, hi) for kv, raw in enumerate((keys, values))]
    query = q.flatten(1, 2).float()
    logits = torch.bmm(query, keys.transpose(1, 2).float()).view(heads, groups, length, -1)
    logits.mul_(dim ** -0.5)
    logits[..., prefix:].masked_fill_(future, -torch.inf)
    probability = logits.softmax(-1)
    leak = probability[0, 0, :, prefix:].masked_select(future).amax() if check else None
    if mode == "L0":
        return _geometry09(q, keys, values, lo, hi, probability, weight, quantized), leak

    # The protected keys and suffix are bit-identical in both softmaxes.
    changed = torch.bmm(query, quantized[0].float().transpose(1, 2)) * (dim ** -0.5)
    logits[..., lo:hi] = changed.reshape(heads, groups, length, hi - lo)
    del changed
    quantized_probability = logits.softmax(-1)
    if check:
        leak = torch.maximum(leak, quantized_probability[0, 0, :, prefix:].masked_select(future).amax())
    del logits
    dpk = quantized_probability.sub_(probability).flatten(1, 2)
    delta_k = torch.bmm(dpk, values.float())
    delta_v = torch.bmm(probability[..., lo:hi].reshape(heads, groups*length, hi-lo),
                        quantized[1].float() - values[:, lo:hi].float())
    del dpk, probability, quantized_probability
    # Keep the frozen W_O column order [kv_head, group member, feature].
    delta_o = torch.stack((delta_k, delta_v)).view(2, heads, groups, length, dim)
    inputs = delta_o.transpose(2, 3).reshape(2, heads, length, groups * dim)
    blocks = weight.reshape(-1, heads, groups * dim).permute(1, 2, 0).float()
    delta_x = torch.stack([torch.bmm(inputs[kv], blocks) for kv in range(2)])
    if mode == "L1":
        energy = delta_x.square().sum(-1)
        reference = capture["post_attention_residual"][0].float().square().sum(-1)
        return dict(L1_attn_out=delta_o.square().sum((2, 4)).mean(-1),
                    L1_resid_abs=energy.mean(-1),
                    L1_resid_rel=(energy / reference.clamp_min(1e-30)).mean(-1)), leak

    # t is a batch dimension; no [probes, slots, tokens, d_model] intermediate.
    g = torch.stack(gradients).float()
    u = torch.bmm(delta_x.flatten(0, 1).transpose(0, 1), g.permute(1, 2, 0))
    u = u.reshape(length, 2, heads, 8)
    result = dict(layer_grad_norm=g.square().sum(-1).mean().sqrt().expand(2, heads))
    sequence = u.sum(0).square()
    diagonal = u.square().sum(0)
    for r in (2, 4, 8):
        result[f"L2_nl_gn_seq_R{r}"] = sequence[..., :r].mean(-1) / (2 * length)
        result[f"L2_nl_gn_tok_R{r}"] = diagonal[..., :r].mean(-1) / (2 * length)
    return result, leak


@torch.inference_mode(False)
def mechanism09(model, books, mode, *, check=False):
    """Score one standalone calibration method from 16 pretokenized frozen D_cal books."""
    if mode not in ("L0", "L1", "L2", "L3") or len(books) != 16:
        raise ValueError("Expected one registered calibration mode on the 16 frozen books")
    layers = model.model.layers
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(42)
    need_grad = mode in ("L2", "L3")
    window = 4 if mode == "L3" else 1
    sums, diagnostics, check_token = {}, {}, None
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for index, (prefix_ids, suffix_ids) in enumerate(books):
        if (len(prefix_ids), len(suffix_ids)) != (3840, 256):
            raise ValueError("Calibration sample must be 3840 prefix and 256 suffix tokens")
        prefix = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        suffix = torch.tensor([suffix_ids[:-1]], dtype=torch.long, device=device)
        audit = check and index == 0
        captures, logits, detached = _capture_suffix09(model, prefix, suffix, need_grad, audit)
        if need_grad:
            grads, token = _suffix_grads09(logits, captures, generator, audit)
            if audit:
                check_token = token
            del logits
        else:
            grads = [None] * len(layers)
        for layer, (data, gradients) in enumerate(zip(captures, grads)):
            values, leak = _local09(data, gradients, layers[layer].self_attn.o_proj.weight,
                                    mode, window, audit and layer == 0)
            if leak is not None:
                diagnostics.update(prefix_kv_detached=detached, max_future_probability=float(leak))
                if diagnostics["max_future_probability"] != 0:
                    raise ValueError("Future-token attention detected in calibration")
            for name, row in values.items():
                if name not in sums:
                    sums[name] = torch.zeros((len(layers), *row.shape), dtype=torch.float64, device=device)
                sums[name][layer] += row
        del captures, grads, data, gradients, values
    means = {name: value.div_(len(books)) for name, value in sums.items()}
    if not torch.stack([value.isfinite().all() for value in means.values()]).all().item():
        raise ValueError(f"Nonfinite {mode} calibration scores")
    result = {name: value.flatten().tolist() for name, value in means.items()}
    if "L0_v_mech" in result:
        nh = model.config.num_key_value_heads
        result["L0_v_mech"] = [v if (i // nh) % 2 else None for i, v in enumerate(result["L0_v_mech"])]
    torch.cuda.synchronize(device)
    timing = dict(seconds=time.perf_counter() - started,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    if check_token is not None:
        diagnostics.update(_fisher_check09(check_token))
    return result, timing, diagnostics


B09_PROXIES = ("Proxy_L1_rel", "Proxy_L2_nlgn", "Proxy_L3_far")
B09_R4 = "Proxy_L2_nlgn_R4"
B09_BUDGETS = ("2.625", "3.000", "3.250")


def _b09_comparators(budget):
    return ("BF16", "2g32", f"Layer_b@{budget}", f"Refined_b@{budget}")


def _b09_dense_book(model, prefix, labels, states):
    """EXP-08 dense replay with the two prescribed windows, sharing one BF16 prefill."""
    dev = model.device
    pre = model.model(input_ids=torch.tensor([prefix], device=dev), use_cache=True)
    base = e08.cache_pairs(pre.past_key_values)
    prefix_logit = model.lm_head(pre.last_hidden_state[:, -1]).float()
    del pre
    ref = e08.e07._m2_lprobs(model, base, prefix_logit, [], labels, dev)
    prob = ref.exp()
    target = torch.tensor(labels, device=dev)[:, None]
    rows = {w: {"BF16": dict(KLD=0., PPL=math.exp(-ref.gather(1, target).mean().item()))}
            for w in (1, 4)}
    computed = {}
    for name, state in states.items():
        if name == "BF16":
            continue
        key = tuple(state)
        if key in computed:
            for w in rows:
                rows[w][name] = rows[w][computed[key]]
            continue
        variant = e08._a_quantized_copy(base, state)
        for w in rows:
            if w == 4:
                restored = slice(len(prefix) - 4 * 128, len(prefix) - 128)
                for source, dest in zip(base, variant):
                    for raw, fork in zip(source, dest):
                        fork[:, :, restored].copy_(raw[:, :, restored])
            logp = e08.e07._m2_lprobs(model, variant, prefix_logit, [], labels, dev)
            kld = (prob * (ref - logp)).sum(-1).mean().item()
            ppl = math.exp(-logp.gather(1, target).mean().item())
            if not math.isfinite(kld) or not math.isfinite(ppl):
                raise ValueError(f"Nonfinite PG-19 result for {name}, W={w}")
            rows[w][name] = dict(KLD=kld, PPL=ppl)
            del logp
        del variant
        computed[key] = name
    return rows


def _b09_pg19(arch, model, dense_rows, states, archived, log):
    lengths, reproduction = {}, []
    for n in (4096, 16384):
        policies = {name: state for name, state in states.items()
                    if n == 4096 or not name.startswith(B09_R4 + "@")}
        pooled = {w: {name: [] for name in policies} for w in (1, 4)}
        for _, prefix16, _, suffix, _ in dense_rows:
            if len(prefix16) != 16128 or len(suffix) != 256:
                raise ValueError("Unexpected frozen dense input length")
            measured = _b09_dense_book(model, prefix16[16384-n:], suffix, policies)
            for w, cells in measured.items():
                for name, scores in cells.items():
                    pooled[w][name].append(scores)
        windows = {str(w): {name: e08.e07._m2_summarize(scores) for name, scores in cells.items()}
                   for w, cells in pooled.items()}
        for cells in windows.values():
            for name, cell in cells.items():
                if "@" not in name:
                    continue
                budget = name.rsplit("@", 1)[1]
                layer = cells[f"Layer_b@{budget}"]["KLD"]["mean"]
                refined = cells[f"Refined_b@{budget}"]["KLD"]["mean"]
                observed = cell["KLD"]["mean"]
                cell["KLD_reduction_vs_Layer_b"] = (layer - observed) / layer if layer else None
                cell["MRR"] = (layer - observed) / (layer - refined) if layer != refined else None
        old = archived[str(n)]["windows"]["1"]
        for name in ("Layer_b@3.000", "Refined_b@3.000"):
            for metric in ("KLD", "PPL"):
                reproduction.extend(abs(val - old[name][metric][stat])
                                    for stat, val in windows["1"][name][metric].items())
        lengths[str(n)] = {"windows": windows}
        log("b1_pg19", arch=arch, length=n, n=len(dense_rows))
    return lengths, max(reproduction)


def _b09_uuid(arch, model, tok, prepared, policies, states, cfg08, metrics08, log):
    slices, coordinates = {}, {}
    for label, n in (("niah_4k", 32), ("niah_16k", 16)):
        frozen = cfg08["samples"][label]["attempts"][-1]
        tier = "reduced_28" if (arch, label) == ("qwen", "niah_16k") else "tier_1"
        expected_count = 62 if (arch, label) == ("llama", "niah_16k") else 28
        if frozen["tier"] != tier or frozen["needle_count"] != expected_count:
            raise ValueError(f"{arch}/{label}: EXP-08 effective tier mismatch")
        dataset = [e08._b_prompt08(arch, tok, raw, label, tier, {arch: tok})
                   for raw in prepared["samples"][label]]
        if len(dataset) != n or [sample["meta"] for sample in dataset] != frozen["rows"]:
            raise ValueError(f"{arch}/{label}: frozen UUID coordinates differ")
        coordinates[label] = {k: frozen[k] for k in ("tier", "needle_count", "pages", "rows")}
        rows = e08._b_eval08(model, tok, dataset, policies, states)
        old = metrics08[label]["policies"]
        controls = {name: old[name] for b in B09_BUDGETS[:2] for name in _b09_comparators(b)}
        cells = dict(controls)
        for name in policies:
            cell = e08._b_summary08(rows[name])
            cell["delta_vs"] = {}
            for control in _b09_comparators(name.rsplit("@", 1)[1]):
                baseline = controls[control]
                delta = {k + "_pt": 100 * (cell[k] - baseline[k]) for k in ("Exact_Match", "Clean_EM", "Char_Acc")}
                delta["KLD_mean"] = cell["KLD"]["mean"] - baseline["KLD"]["mean"]
                cell["delta_vs"][control] = delta
            cells[name] = cell
        slices[label] = dict(tier=tier, needle_count=expected_count, policies=cells)
        log("b2_uuid_niah", arch=arch, task=label, n=n, tier=tier, needles=expected_count)
    return slices, coordinates


def _b09_longbench(model, tok, prepared, policies, states, cfg08, log):
    results, coordinates = {}, {}
    controls = ["BF16", "Layer_b@2.625", "Refined_b@2.625", "2g32", "Layer_b@3.000", "Refined_b@3.000"]
    names = controls + list(policies)
    for task in e08.C_TASKS:
        samples = prepared[task]
        archived = cfg08["tasks"][task]["rows"]
        coords = [dict(id=row["id"], **row["llama"]) for row in archived]
        if len(samples) != 32 or [s["meta"] for s in samples] != coords:
            raise ValueError(f"llama/{task}: frozen LongBench coordinates differ")
        coordinates[task] = coords
        metric_task = "hotpotqa" if task == "2wikimqa" else task
        scores = {name: [] for name in names}
        for sample in samples:
            out, _ = e08.evaluate08(model, tok, sample["ids"], names, states, cap=64)
            for name in names:
                scores[name].append(e08.e07._ds_score(metric_task, out[name]["text"], sample["answers"]))
        metric = "Edit_Similarity" if task == "repobench-p" else "token_F1"
        cells = {}
        for name, values in scores.items():
            mean = 100 * statistics.fmean(values)
            cell = dict(metric=metric, score_pt=mean, official_score=round(mean, 2), n=len(values))
            if name in policies:
                cell["paired_vs"] = {}
                for ctrl in _b09_comparators(name.rsplit("@", 1)[1]):
                    diffs = [x - y for x, y in zip(values, scores[ctrl])]
                    cell["paired_vs"][ctrl] = dict(wins=sum(x > 0 for x in diffs), ties=diffs.count(0),
                                                  losses=sum(x < 0 for x in diffs),
                                                  mean_diff_pt=100 * statistics.fmean(diffs))
            cells[name] = cell
        results[task] = {"policies": cells}
        log("b3_llama_downstream", arch="llama", task=task, n=len(samples))
    return results, coordinates


@torch.inference_mode()
def validation09(arch, model, tok, proxy_tables, archive07, archive08, private08, log):
    """Evaluate the calibration-frozen tables. Optional additional 3-bpe families run only in B1."""
    archive07, archive08, private08 = map(Path, (archive07, archive08, private08))
    cfg = e08.read_doc(archive08 / "config.yaml")
    old = e08.read_doc(archive08 / "metrics.json")
    prior_tables = e08.read_doc(archive07 / "luts.json")["models"][arch]
    states = {"BF16": None, "2g32": e08.e05.uniform(arch, (2, 2))}
    for family in ("Layer_b", "Refined_b"):
        for b in B09_BUDGETS:
            states[f"{family}@{b}"] = prior_tables[family][b]
    for family in (*B09_PROXIES, B09_R4):
        if set(proxy_tables[family]) != set(B09_BUDGETS):
            raise ValueError(f"Incomplete frozen LUT grid: {arch}/{family}")
    for family, tables in proxy_tables.items():
        for b, lut in tables.items():
            states[f"{family}@{b}"] = lut
    downstream = [f"{family}@{b}" for family in B09_PROXIES for b in B09_BUDGETS[:2]]
    dense_path = Path(cfg["module_a"]["frozen_native_token_inputs"][arch])
    dense_rows = e08.read_doc(dense_path)["sets"]["pg19_16k"]
    cols = ("id", "source_qwen_start_token", "source_character_start")
    frozen = cfg["module_a"]["samples"]
    if (len(dense_rows) != 16 or
            [[row[0][k] for k in cols] for row in dense_rows] != [[s[k] for k in cols] for s in frozen]):
        raise ValueError(f"{arch}: PG-19 coordinates differ from EXP-08")
    b1, max_delta = _b09_pg19(arch, model, dense_rows, states, old[e08.A_KEY][arch], log)
    prepared_path = private08 / f"prepared-{arch}.json"
    prepared = e08.read_doc(prepared_path)
    b2, uuid_coordinates = _b09_uuid(arch, model, tok, prepared["b"], downstream, states,
                                     cfg["module_b"][arch], old[e08.B_KEY][arch], log)
    b3, longbench_coordinates = {}, {}
    if arch == "llama":
        b3, longbench_coordinates = _b09_longbench(model, tok, prepared["c"], downstream, states,
                                                   cfg["module_c"], log)
    config = dict(pg19=dict(native_input=str(dense_path), samples=frozen, W_tail=[1, 4],
                            prefix_ranges={str(n): cfg["module_a"]["prefix_ranges"][str(n)] for n in (4096, 16384)},
                            suffix_range=cfg["module_a"]["suffix_range"], first_logit=cfg["module_a"]["first_logit"]),
                  uuid_niah=uuid_coordinates, longbench=longbench_coordinates,
                  two_stage=cfg["two_stage"], prepared_dev_inputs=str(prepared_path),
                  decode=cfg["decode"], longbench_evaluator_revision=cfg["module_c"]["evaluator_revision"],
                  uuid_control_summaries=str(archive08 / "metrics.json"),
                  dense_reproduction_reference=str(archive08 / "metrics.json"))
    return b1, b2, b3, config, max_delta


def finish09(args, folder, log, log_path):
    frozen = e08.read_doc(folder/"frozen.json")
    cfg08 = e08.read_doc(args.archive08/"config.yaml")
    reports = frozen["models"]
    cfg = {k:cfg08[k] for k in ("seed","dtype","attention","weights_frozen","page_tokens",
                                 "models","format_codes","quantization","gpu")}
    cfg.update(experiment=NAME09, test_split_touched=False, runtime_target_seconds=5400,
        gqa_queries_per_kv_head={"qwen":7, "llama":4},
        environment=dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name(), cpu_threads=torch.get_num_threads()),
        gold=dict(source=str(args.archive06/"metrics.json"),
                  field="module_3_geometry/<model>/slot_profile/delta_L_4_to_2g128",
                  definition="mean change from clean all-4g128 anchor KL(BF16 || quantized); signed"),
        D_cal=dict(coordinates=reports["qwen"]["coordinates"], source=str(args.archive06/"config.yaml"),
                   corpus=e08.read_doc(args.archive06/"config.yaml")["data_source"],
                   qwen="native start_token", llama="frozen source_character_start then native tokenizer",
                   prefix=[0,3840], suffix_inputs=[3840,4095], suffix_labels=256,
                   control_interval="[128, 3840-128*W_cal)", W_cal={"L0":1,"L1":1,"L2":1,"L3":4}),
        estimators=dict(L0_raw_mse="E ||q2(x)-x||^2", L0_outlier_ratio="max/median channel range over control tokens",
                       max_excess_kurtosis="max over 128 channels of fourth central moment / variance^2 - 3",
                       L0_wo_mse="K: E||Q||^2 * E||dK||^2; V: tied V error across G query heads projected jointly by W_O",
                       L0_routing="mean over G query heads and 255 suffix queries; P_tail protected prefix tail only; entropy in nats",
                       L0_v_mech="P_ctrl^2 * L0_wo_mse (V only)", L1_attn_out="E||delta O||_F^2",
                       L1_resid_abs="E||delta O W_O||^2", L1_resid_rel="E(||delta O W_O||^2 / ||X_post_attn||^2)",
                       L1_exact="K: (softmax(Q Khat^T/sqrt(d))-P)V; V: P(Vhat-V); strict causal mask",
                       L2_probes="prefix KV detached; independent token/vocabulary Rademacher signs, "
                       "v=sqrt(p)*eps - p*sum(sqrt(p)*eps); suffix-only VJP at W_O output",
                       probes=[2,4,8], probe_seed=42, L2_seq="mean_r(sum_t(g_t dot dX_t)^2)/(2*255)",
                       L2_tok="mean_r(sum_t((g_t dot dX_t)^2))/(2*255)",
                       L3="same seed, R and per-model W1 best formula; shrink control pool to W_cal=4",
                       grad_norm="RMS GGN probe gradient L2 norm over token and probe, averaged over books"),
        tables=dict(reference=str(args.archive07/"luts.json"), qwen_2625_layer_policy="archived ceil",
                    encoding={"0":"2g128","3":"4g128"}, order="layer, K then V, KV head",
                    counts=BUDGET09),
        preregistration=dict(seconds_max=60, rho_joint_min=.85, rho_K_and_V_min=.80, V_relative_error_max=.15,
             go_pg19_min_reduction=.15, go_mean_MRR_min=.75, max_mean_BF16_drop_pt=3, max_single_drop_pt=5,
             hotpotqa_min_gain_vs_layer_pt=8, aggregate_min_gain_vs_layer_and_2g32_strict=0,
             pivot1_min_joint=.80, pivot1_MRR=[.40,.75], pivot2_V_error_gt=.30, pivot2_hotpot_drop_gt_pt=5,
             pivot3_min_gain_pt=3, pivot3_max_KLD_worsening_strict=.05,
             kill_all_joint_below=.65, kill_max_MRR=.20),
        defaults=dict(selection="within-model D_cal higher joint rho selects seq/tok (tie: seq); "
             "across both models larger mean joint rho between W1 L1_rel/L2 selects primary family (tie: L1); L3 ablation only",
             tie_break="descending score, ascending flat slot index", rank="Spearman with averaged ties",
             wall="resident model; frozen-book tokenization plus synchronized extraction/reduction and three LUT builds; "
             "model loading, gold lookup and one-token covariance audit excluded; R4 takes first four of the same eight probes",
             L0_v_mech="V-only; V overlap at Refined V count. Joint ranking undefined.",
             V_attribution="matched within layer; median of per-layer median ratios, pair-weighted U/AUC and two-sided stratified tie-corrected normal p",
             seven_slices="equal weight, UUID Exact_Match points; positive mean gain for overall superiority",
             far_pivot=">=3 pt on each of four UUID slices and RepoBench-P; <5% PG-19 KLD increase in each of eight cells",
             no_registered_gate="Inconclusive"), Dev_Val={})
    a = {arch:reports[arch]["report"] for arch in ARCH09}
    b1, b2, b3, reproduction = {}, {}, {}, {}
    luts = {"models":{arch:reports[arch]["tables"] for arch in ARCH09}}
    budget_ok = True
    costs = {}
    for arch in ARCH09:
        costs[arch] = {}
        for family, by_budget in luts["models"][arch].items():
            costs[arch][family] = {}
            for budget, state in by_budget.items():
                n = math.prod(e08.prior.SHAPES[arch])
                total = sum(4608 if code == 0 else 8704 for code in state)
                expected = int(float(budget)*2048*n)
                budget_ok &= (set(state) <= {0,3} and len(state)==n and state.count(3)==BUDGET09[arch][budget]
                              and total == expected and total % 512 == 0)
                costs[arch][family][budget] = total
        path = folder / f"validation-{arch}.json"
        if path.is_file():
            item = e08.read_doc(path)
        else:
            model, tok = e08.e05.load_model(arch)
            assert model.config._attn_implementation == "sdpa" and not any(p.requires_grad for p in model.parameters())
            val = validation09(arch, model, tok, luts["models"][arch], args.archive07, args.archive08,
                               args.archive08.parent/"private", log)
            item = dict(zip(("b1","b2","b3","config","reproduction"), val, strict=True))
            e08.e05.write(path, item)
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
        b1[arch], b2[arch] = item["b1"], item["b2"]
        if arch == "llama":
            b3[arch] = item["b3"]
        cfg["Dev_Val"][arch] = item["config"]
        reproduction[arch] = item["reproduction"]
    cfg["tables"]["bytes_per_control_page"] = costs
    verdict = verdict09(frozen["winner"], a, b1, b2, b3)
    verdict["mean_joint_rho_on_D_cal"] = frozen["mean_rho"]
    metrics = dict(zip(OUT_KEYS09, (a,b1,b2,b3)))
    metrics["verdict_summary"] = verdict
    probe_details = {arch:reports[arch]["diagnostics"]["L2"] for arch in ARCH09}
    checks = dict(split_dtype_attention_finite=all(split_disjoint09(r["coordinates"],cfg08) for r in reports.values())
                  and not cfg["test_split_touched"] and cfg["dtype"]=="bfloat16" and cfg["attention"]=="sdpa"
                  and bool(json.dumps(metrics,allow_nan=False)),
                  causal_detach_fisher=all(v["prefix_kv_detached"] and v["max_future_probability"]==0 and
                      v["fisher_relative_covariance_error"] < v["fisher_tolerance"] for v in probe_details.values()),
                  exact_byte_budgets=budget_ok,
                  baseline_reproduction=max(reproduction.values()) < 1e-4)
    log("self_check", passed=all(checks.values()), **checks, probe_details=probe_details,
        max_abs_baseline_error=reproduction)
    if not all(checks.values()):
        raise ValueError("EXP-09 self_check failed")
    out = args.work/"out"
    e08.e05.write(out/"config.yaml",cfg)
    e08.e05.write(out/"metrics.json",metrics)
    e08.e05.write(out/"luts.json",luts)
    (out/"diag.log").write_bytes(log_path.read_bytes())


def _v09_all(checks):
    checks = list(checks)
    if any(x is False for x in checks):
        return False
    return True if checks and all(x is True for x in checks) else None


def _v09_test(value, predicate):
    return None if value is None else bool(predicate(value))


def _v09_mean(values):
    return statistics.fmean(values) if values and all(v is not None for v in values) else None


def _v09_delta(left, right):
    return left - right if left is not None and right is not None else None


def verdict09(winner, mechanism, b1, b2, b3):
    arches = ("qwen", "llama")
    lengths, windows = ("4096", "16384"), ("1", "4")
    chosen = dict.fromkeys(arches, winner) if isinstance(winner, str) else winner
    ranking, timing = {}, {}
    for arch in arches:
        block = mechanism[arch]
        proxy = chosen[arch]
        feature = block["candidate_features"][proxy]
        item = block["ranking"][feature]
        ranking[arch] = dict(item["spearman"], V_relative_error=item["budgets"]["3.000"]["V_relative_error"])
        timing[arch] = block["calibration"][proxy]["end_to_end_seconds"]

    def dense(arch, length, window, name):
        return b1.get(arch, {}).get(length, {}).get("windows", {}).get(window, {}).get(name, {})

    reductions, mrr, far_kld_change = {}, {}, {}
    for arch in arches:
        for length in lengths:
            for window in windows:
                key = f"{arch}/{length}/W{window}"
                policy = dense(arch, length, window, f"{chosen[arch]}@3.000")
                reductions[key] = policy.get("KLD_reduction_vs_Layer_b")
                mrr[key] = policy.get("MRR")
                local, far = [dense(arch, length, window, name + "@2.625").get("KLD", {}).get("mean")
                              for name in ("Proxy_L2_nlgn", "Proxy_L3_far")]
                far_kld_change[key] = far / local - 1 if local and far is not None else None

    def score(arch, task, name):
        is_uuid = task.startswith("niah_")
        block = b2 if is_uuid else b3
        row = block.get(arch, {}).get(task, {}).get("policies", {}).get(name, {})
        if is_uuid:
            value = row.get("Exact_Match")
            return 100 * value if value is not None else None
        return row.get("score_pt")

    slices = [(a, t) for a in arches for t in ("niah_4k", "niah_16k")]
    slices += [("llama", t) for t in ("hotpotqa", "2wikimqa", "repobench-p")]
    drop, vs_layer, vs_g32, far_gain = {}, {}, {}, {}
    for arch, task in slices:
        key = f"{arch}/{task}"
        observed = score(arch, task, f"{chosen[arch]}@3.000")
        drop[key] = _v09_delta(score(arch, task, "BF16"), observed)
        vs_layer[key] = _v09_delta(observed, score(arch, task, "Layer_b@3.000"))
        vs_g32[key] = _v09_delta(observed, score(arch, task, "2g32"))
        if task.startswith("niah_") or task == "repobench-p":
            far_gain[key] = _v09_delta(score(arch, task, "Proxy_L3_far@2.625"),
                                       score(arch, task, "Proxy_L2_nlgn@2.625"))

    mean_mrr = _v09_mean(list(mrr.values()))
    mean_drop = _v09_mean(list(drop.values()))
    mean_layer = _v09_mean(list(vs_layer.values()))
    mean_g32 = _v09_mean(list(vs_g32.values()))
    separation = mechanism["llama"].get("sparse_V", {}).get("features", {})
    separation_reported = bool(separation) and any(
        row.get("within_layer_AUC") is not None and row.get("median_of_layer_median_ratios") is not None
        for row in separation.values())
    go = dict(
        calibration_wall_time=_v09_all(_v09_test(t, lambda x: x <= 60) for t in timing.values()),
        ranking_and_V_counts=_v09_all([
            *[_v09_test(row.get(metric), lambda x: x >= threshold)
              for row in ranking.values() for metric, threshold in (("joint", .85), ("K", .8), ("V", .8))],
            *[_v09_test(row.get("V_relative_error"), lambda x: abs(x) <= .15) for row in ranking.values()],
            separation_reported]),
        pg19=_v09_all([*[_v09_test(v, lambda x: x >= .15) for v in reductions.values()],
                       _v09_test(mean_mrr, lambda x: x >= .75)]),
        retrieval_and_downstream=_v09_all([_v09_test(mean_drop, lambda x: x <= 3),
            *[_v09_test(v, lambda x: x <= 5) for v in drop.values()],
            _v09_test(vs_layer["llama/hotpotqa"], lambda x: x >= 8),
            _v09_test(mean_layer, lambda x: x > 0), _v09_test(mean_g32, lambda x: x > 0)]))
    pivots = dict(
        boundary_rescan=_v09_all([*[_v09_test(row.get("joint"), lambda x: x >= .8) for row in ranking.values()],
                                  _v09_test(mean_mrr, lambda x: .40 <= x <= .75)]),
        kv_scale=_v09_all([_v09_test(ranking["llama"]["V_relative_error"], lambda x: abs(x) > .30),
                           _v09_test(drop["llama/hotpotqa"], lambda x: x > 5)]),
        W_cal_4=_v09_all([*[_v09_test(v, lambda x: x >= 3) for v in far_gain.values()],
                          *[_v09_test(v, lambda x: x < .05) for v in far_kld_change.values()]]))

    kill_rank, kill_moat, missing_kill = {}, {}, []
    for arch in arches:
        block = mechanism[arch]
        for feature in block["kill_families"]:
            kill_rank[f"{arch}/{feature}"] = block["ranking"][feature]["spearman"]["joint"]
    rank_condition = _v09_all(_v09_test(rho, lambda x: x < .65) for rho in kill_rank.values())
    if rank_condition is not False:
        for arch in arches:
            for feature, family in mechanism[arch]["kill_families"].items():
                key = f"{arch}/{feature}"
                values, gaps = [], []
                for n in lengths:
                    for w in windows:
                        candidate = dense(arch, n, w, family + "@3.000")
                        layer = dense(arch, n, w, "Layer_b@3.000")
                        values.append(candidate.get("MRR"))
                        gaps.append(_v09_delta(candidate.get("KLD", {}).get("mean"), layer.get("KLD", {}).get("mean")))
                r, gap = _v09_mean(values), _v09_mean(gaps)
                if (r is not None and r <= .20) or (gap is not None and gap > 0):
                    test = True
                elif r is None or gap is None:
                    test = None
                    missing_kill.append(key)
                else:
                    test = False
                kill_moat[key] = dict(mean_MRR=r, mean_KLD_minus_layer=gap, qualifies=test)
    kill = _v09_all([rank_condition, _v09_all(row["qualifies"] for row in kill_moat.values())])
    triggered = [name for name, ok in pivots.items() if ok is True]
    if _v09_all(go.values()) is True:
        decision = "Go"
    elif triggered:
        decision = "Pivot"
    elif kill is True:
        decision = "Kill"
    elif _v09_all(go.values()) is None or kill is None or any(v is None for v in pivots.values()):
        decision = "Not_evaluable"
    else:
        decision = "Inconclusive"
    return dict(verdict=decision, winner=winner, go_conditions=go, pivot_conditions=pivots,
                triggered_pivots=triggered, kill_condition=kill,
                calibration_seconds=timing, ranking_and_V_count_error=ranking,
                llama_within_layer_V_separation_reported=separation_reported,
                pg19_3bpe=dict(reduction_vs_Layer_b=reductions, MRR=mrr, mean_MRR=mean_mrr),
                seven_slices_3bpe=dict(BF16_minus_proxy_pt=drop, mean_drop_pt=mean_drop,
                    proxy_minus_layer_pt=vs_layer, mean_gain_vs_layer_pt=mean_layer,
                    proxy_minus_2g32_pt=vs_g32, mean_gain_vs_2g32_pt=mean_g32,
                    llama_hotpotqa_BF16_drop_pt=drop["llama/hotpotqa"],
                    llama_hotpotqa_Refined_minus_proxy_pt=_v09_delta(score("llama", "hotpotqa", "Refined_b@3.000"),
                        score("llama", "hotpotqa", chosen["llama"] + "@3.000"))),
                far_ablation_2625=dict(L3_minus_L2_score_pt=far_gain, relative_KLD_increase=far_kld_change),
                kill_evidence=dict(all_joint_rhos_below_065=rank_condition, joint_rho=kill_rank,
                                   dense_per_model=kill_moat, missing_dense_cells=missing_kill))


if __name__ == "__main__":
    execute09(arguments09())
