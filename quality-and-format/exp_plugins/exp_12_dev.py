"""EXP-12 Dev-only 64K scan and Qwen2.5 scale measurements."""
import json
import math
from pathlib import Path
from statistics import fmean

import exp_11_quality as quality


SCALE_MODELS = {
    "qwen25_14b": dict(name="Qwen/Qwen2.5-14B-Instruct",
                       revision="cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
                       shape=[48, 2, 8], GQA=5, head_dim=128),
    "qwen25_3b": dict(name="Qwen/Qwen2.5-3B-Instruct",
                      revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
                      shape=[36, 2, 2], GQA=8, head_dim=128),
}
YARN = dict(rope_type="yarn", factor=2.0, original_max_position_embeddings=32768)


def _roots(cfg07):
    return [Path(cfg07["input_paths"][k]) for k in ("frozen_pg19_books", "additional_pg19_books")]


def _nested_books(arch, tok, cfg07, cfg08, cfg11, forbidden_ids, extra_dev_ids):
    dense_rows = cfg08["module_a"]["samples"]
    dense = {r["id"]: r for r in dense_rows}
    old = {r["id"]: r for r in cfg11["effective"][arch]["aligned_32k"]}
    # Prefer the eight archived nested Dev books. Expand only inside named Dev manifests.
    others = [r["id"] for part in cfg07["module2"]["samples"].values() for r in part["rows"]]
    docs = dict.fromkeys([*old, *dense, *others, *extra_dev_ids])
    rows = []
    for doc in docs:
        if doc in forbidden_ids:
            if doc in old or doc in dense:
                raise ValueError(f"Frozen Dev book overlaps calibration or Test: {doc}")
            continue
        row = dense.get(doc, {"id": doc})
        source = quality._text(row, _roots(cfg07))
        ids = tok.encode(source, add_special_tokens=False)
        if len(ids) < 65536:
            continue
        if doc in old:
            preferred = old[doc]["end_token"]
        elif arch == "qwen":
            preferred = row.get("source_qwen_start_token", 0) + 16384
        else:
            cs = row.get("source_character_start", 0)
            preferred = len(tok.encode(source[:cs], add_special_tokens=False)) + 16384
        end = min(len(ids), max(65536, preferred))
        meta = dict(id=doc, start_token=end-65536, end_token=end, suffix_start=end-256,
                    book_native_tokens=len(ids), supplement=doc not in dense and doc not in old,
                    split="Dev_Val" if doc in dense or doc in old or doc in others else "D_dev")
        rows.append((meta, ids[end-65536:end]))
        if len(rows) == 8:
            return rows
    raise ValueError(f"{arch}: only {len(rows)} eligible 64K books in the authorized Dev manifests")


def _dense_books(tok, cfg07, cfg08, forbidden_ids):
    samples = cfg08["module_a"]["samples"]
    ids = [r["id"] for r in samples]
    if len(set(ids)) != 16 or len(ids) != 16 or set(ids) & forbidden_ids:
        raise ValueError("Frozen 16-book Dev cohort is incomplete or overlaps calibration/Test")
    return [(r["id"], quality._dev_tokens(tok, "qwen", r, quality._text(r, _roots(cfg07)), 16384))
            for r in samples]


def _iso(scores, length, windows):
    plans, policies = {}, {}
    for budget in quality.ANCHORS:
        for w in windows:
            cell = f"{budget}/W{w}"
            result = quality.iso_byte(len(scores), (length-256)//128, budget, w)
            plans[cell] = result
            if result["feasible"]:
                policies[f"iso/{cell}"] = (w, quality._rank(scores, result["k"]))
    return plans, policies


def _save_measure(checkpoint, name, context, measure):
    if checkpoint is None:
        return measure()
    path = Path(checkpoint) / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        row = json.loads(path.read_text())
        if row["context"] != context:
            raise ValueError(f"Dev checkpoint no longer matches frozen input: {path}")
        return row["value"]
    value = measure()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(context=context, value=value), allow_nan=False))
    tmp.replace(path)
    return value


def _pg_rows(model, books, length, policies, checkpoint):
    import torch
    pooled = {name: [] for name in policies}
    with torch.inference_mode():
        for idx, (metadata, ids) in enumerate(books):
            ctx = dict(book=metadata, L=length, policies=list(policies))
            readings = _save_measure(checkpoint, f"pg-{length}-{idx:02d}", ctx,
                                     lambda: quality._eval_pg(model, ids[-length:], policies))
            for name in policies:
                pooled[name].append(readings[name])
    return quality._rows(pooled)


def prepare_b1_books(arch, tok, cfg07, cfg08, cfg11, forbidden_ids, checkpoint, extra_dev_ids=()):
    context = dict(revision=cfg11["models"][arch]["revision"], length=65536, suffix=256,
                   prior_windows=cfg11["effective"][arch]["aligned_32k"],
                   excluded_ids=sorted(forbidden_ids), extra_dev_ids=list(extra_dev_ids))
    return _save_measure(checkpoint, "nested-books", context,
                         lambda: _nested_books(arch,tok,cfg07,cfg08,cfg11,set(forbidden_ids),extra_dev_ids))


def _bf16_ppl(model, ids):
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        cache, first = quality._prefill(model, ids[:-256])
        targets = torch.tensor(ids[-256:], device=model.device)
        hidden = model.model(input_ids=targets[:-1].unsqueeze(0), past_key_values=cache,
                             use_cache=True).last_hidden_state
        logits = model.lm_head(torch.cat((first, hidden), dim=1))[0].float()
        return math.exp(F.cross_entropy(logits, targets).item())


def _gate_samples(model, books, length, checkpoint):
    values = [_save_measure(checkpoint, f"ppl-{length}-{idx:02d}", dict(book=meta, L=length),
                            lambda: _bf16_ppl(model, ids[-length:]))
              for idx, (meta, ids) in enumerate(books)]
    return dict(mean=fmean(values), per_book=values, n=len(values))


def _scan_summary(readings):
    summary = {}
    for budget in quality.ANCHORS:
        parsed, previous = {}, None
        crossings = []
        for length in sorted(map(int, readings)):
            cells = readings[str(length)]
            avg = {w: cells[f"iso/{budget}/W{w}"]["mean"] for w in quality.WINDOWS
                   if f"iso/{budget}/W{w}" in cells}
            best = min(avg, key=lambda w: (avg[w], w))
            parsed[str(length)] = dict(W_star=best, W1_relative_regret=avg[1]/avg[best]-1,
                                       W2_minus_W1_KLD=avg[2]-avg[1], W4_minus_W1_KLD=avg[4]-avg[1])
            if previous is not None:
                prev_len, prev = previous
                for w in (2,4):
                    if prev[w] >= prev[1] and avg[w] < avg[1]:
                        crossings.append(dict(W=w, lower_length=prev_len, first_measured_better_length=length))
            previous = (length, avg)
        summary[budget] = dict(by_length=parsed, crossovers=crossings,
                               first_measured_L_star=next((int(n) for n, r in parsed.items()
                                   if min(r["W2_minus_W1_KLD"], r["W4_minus_W1_KLD"]) < 0), None),
                               W1_max_observed_relative_regret=max(r["W1_relative_regret"] for r in parsed.values()))
    return summary


def run_b1(arch, model_loader, tok, cfg07, cfg08, cfg11, scores, forbidden_ids, *,
           log=None, checkpoint=None, extra_dev_ids=()):
    """model_loader(rope_scaling) yields one loaded BF16 SDPA model in a context manager."""
    books = prepare_b1_books(arch,tok,cfg07,cfg08,cfg11,forbidden_ids,checkpoint,extra_dev_ids)
    layers, _, heads = cfg11["models"][arch]["shape"]
    if len(scores) != 2*layers*heads:
        raise ValueError(f"Wrong frozen slot score count for {arch}")
    plans, readings, ppl = {}, {}, {}
    rope64 = dict(YARN) if arch in ("qwen", "qwen3") else None

    def scan(model, length):
        plan, req = _iso(scores, length, quality.WINDOWS)
        plans[str(length)] = plan
        readings[str(length)] = _pg_rows(model, books, length, req, checkpoint)

    def finish64(model):
        plans["65536"], _ = _iso(scores, 65536, quality.WINDOWS)
        ppl["65536"] = _gate_samples(model, books, 65536, checkpoint)
        p32, p64 = (ppl[str(n)]["mean"] for n in (32768, 65536))
        passed = p64 <= 1.25*p32
        if log:
            log("64k_ppl_gate", arch=arch, BF16_PPL_32K=p32, BF16_PPL_64K=p64, passed=passed)
        if passed:
            scan(model, 65536)
        return passed

    with model_loader(None) as model:
        ppl["32768"] = _gate_samples(model, books, 32768, checkpoint)
        for length in (4096, 16384, 32768):
            scan(model, length)
        if rope64 is None:
            passed = finish64(model)
    del model
    if rope64 is not None:
        with model_loader(rope64) as model:
            passed = finish64(model)
    config = dict(books=[m for m, _ in books], rope_64k=rope64 or "checkpoint_native",
                  rope_shorter="checkpoint_native", test_split_touched=False, suffix_tokens=256,
                  calibration="frozen EXP-11 NLGN_Unverified, same ranked slots at every length",
                  PPL="mean of eight per-book exp(mean NLL over all 256 targets)",
                  iso_byte=plans, anchor="W4, largest affordable integer k, EXP-11 residual in bytes")
    metrics = dict(BF16_PPL=ppl, gate_passed=passed, gate_multiplier=1.25,
                   BF16_PPL_64k_over_32k=ppl["65536"]["mean"]/ppl["32768"]["mean"],
                   scan_64k_status="measured" if passed else "skipped_failed_BF16_PPL_gate",
                   pg19_nested=readings, oracle=_scan_summary(readings))
    return metrics, config


def _layer_lut(scores, heads, k):
    if k % heads:
        raise ValueError("Layer_b requires complete per-layer K or V groups")
    groups = range(0, len(scores), heads)
    order = sorted(groups, key=lambda start: (-sum(scores[start:start+heads]), start))
    selected = {i for begin in order[:k//heads] for i in range(begin, begin+heads)}
    return [3 if i in selected else 0 for i in range(len(scores))]


def _tables_at_k(scores, layers, heads, k):
    layouts = quality.physical_maps(scores, layers, heads, k)
    tables = dict(NLGN_Unverified=list(layouts["Unconstrained"]),
                  Shared_PA=list(layouts["Shared_PA"]), Layer_Balanced=list(layouts["Layer_Balanced"]))
    if k % heads == 0:
        tables["Layer_b"] = _layer_lut(scores, heads, k)
    for name in ("NLGN_Unverified", "Shared_PA"):
        tables[name+"_physical_to_logical"] = quality.geometry(tables[name], layers, heads)["physical_to_logical"]
    return tables


def scale_policies(scores, layers, heads):
    tables = {}
    for budget in quality.ANCHORS:
        k = round((float(budget)-2.25)*len(scores)/2)
        if k % 2 == 0:
            row = _tables_at_k(scores, layers, heads, k)
        else:
            state = quality._rank(scores, k)
            layer_k = math.ceil(k/heads)*heads
            row = dict(NLGN_Unverified=list(state),
                       NLGN_Unverified_physical_to_logical=quality.geometry(state, layers, heads)["physical_to_logical"],
                       Layer_b=_layer_lut(scores, heads, layer_k),
                       Layer_b_budget=dict(requested_k=k, actual_k=layer_k,
                                           actual_bpe=2.25+2*layer_k/len(scores),
                                           actual_controlled_page_bytes=len(scores)*4608+layer_k*4096,
                                           rounding="ceil", strict_equal_byte_eligible=False),
                       adjacent_even={str(n): _tables_at_k(scores, layers, heads, n) for n in (k-1,k+1)})
        tables[budget] = row
    return tables


def _scale_cal(model, tokens):
    import exp_11_calib as cal
    from scipy.stats import spearmanr
    start = cal._sync_time()
    proxies, _, _ = cal._proxies(model, tokens)
    scores = proxies["NLGN_Unverified"]
    seconds = cal._sync_time()-start
    layers, heads = len(model.model.layers), model.config.num_key_value_heads
    # Use only the pre-existing proxy ordering to stratify the 12 extra measurements.
    slots = cal._anchors(scores, layers, heads)
    native = [0.] * len(slots)
    error = None
    try:
        with cal._native_fp16(model):
            for ids in tokens:
                book = cal._book(model, ids)
                for j, slot in enumerate(slots):
                    layer, inner = divmod(slot, 2*heads)
                    kv, head = divmod(inner, heads)
                    native[j] += cal._one(model, book, layer, kv, head) / len(tokens)
                del book
    except FloatingPointError as err:
        error = str(err)
        native = None
    reference = cal._fp32_slots(model, tokens, slots)
    rho = float(spearmanr(native, reference).statistic) if native is not None else None
    return dict(slot_scores=scores, proxy_seconds=seconds, anchor_slots=slots,
                anchor_selection="NLGN rank, top/boundary/bottom in each layer quartile",
                fp16_KLD=native, streamed_fp32_KLD=reference, fp16_nonfinite=error,
                fp16_fp32_spearman=rho if rho is not None and math.isfinite(rho) else None)


def _scale_requests(tables, slots):
    req = dict(Uniform_2g128=(1, (0,)*slots), Uniform_4g128=(1, (3,)*slots))
    def add(prefix, row):
        for name in ("NLGN_Unverified", "Shared_PA", "Layer_Balanced", "Layer_b"):
            if name in row:
                label = "Unconstrained" if name == "NLGN_Unverified" else name
                req[f"{prefix}/{label}"] = (1,tuple(row[name]))
    for budget, row in tables.items():
        add(budget, row)
        for n, neighbors in row.get("adjacent_even", {}).items():
            add(f"{budget}/adjacent_k{n}", neighbors)
    return req


def run_b2(model, tok, arch, cfg07, cfg08, cfg10, forbidden_ids, *, checkpoint=None):
    import exp_11_calib as cal
    spec = SCALE_MODELS[arch]
    layers, _, heads = spec["shape"]
    config = model.config
    if (config.model_type != "qwen2" or config.num_hidden_layers != layers
            or config.num_attention_heads != heads*spec["GQA"] or config.num_key_value_heads != heads
            or config.hidden_size//config.num_attention_heads != spec["head_dim"]):
        raise ValueError(f"Unexpected HF geometry: {arch}")
    dense = _dense_books(tok, cfg07, cfg08, set(forbidden_ids))
    coordinates = cfg10["D_cal"]["qwen"][:4]
    if len(coordinates) != 4 or any(r["id"] not in forbidden_ids for r in coordinates):
        raise ValueError("Incomplete PG-19 calibration exclusion list")
    token_rows = cal.e10.cal_books10("qwen", tok, coordinates, Path(cfg10["D_cal_protocol"]["corpus"]))
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
    report = _save_measure(checkpoint, "cal", dict(model=spec["revision"], D_cal=coordinates),
                           lambda: _scale_cal(model, token_rows))
    scores = report["slot_scores"]
    tables = scale_policies(scores, layers, heads)
    wanted = _scale_requests(tables, len(scores))
    geometry = {}
    for key, (_, state) in wanted.items():
        if key.startswith("Uniform"):
            continue
        row = quality.geometry(state, layers, heads)
        row["pair_fractions"] = {pair: count/(layers*heads) for pair,count in row["pair_counts"].items()}
        budget = key.split("/")[0]
        if key == f"{budget}/Layer_b" and "Layer_b_budget" in tables[budget]:
            row.update(tables[budget]["Layer_b_budget"])
        geometry[key] = row
    pg, plans, penalty = {}, {}, {}
    for length in (4096, 16384):
        plan, req = _iso(scores, length, (0,1,2,4))
        req.update(wanted)
        result = _pg_rows(model, dense, length, req, checkpoint)
        pg[str(length)], plans[str(length)] = result, plan
        for key, row in result.items():
            if key.endswith("/Shared_PA"):
                plain = result[key.removesuffix("Shared_PA")+"Unconstrained"]["mean"]
                penalty[f"{length}/{key}"] = row["mean"]/plain-1
    config = dict(model=spec, D_cal=coordinates, dev_ids=[doc for doc,_ in dense],
                  calibration="EXP-11 NLGN_Unverified, four books, eight seeded Fisher probes per book",
                  test_split_touched=False, iso_byte=plans,
                  odd_k="At k=27 Layer_b uses ceil k=28; exclude from strict equal-byte win/loss. "
                        "Adjacent k=26,28 references are measured with matching unconstrained controls.")
    return dict(calibration=report, geometry=geometry, pg19=pg, Shared_PA_relative_KLD_penalty=penalty), config, tables
