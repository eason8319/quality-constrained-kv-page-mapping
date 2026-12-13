"""EXP-11 equal-byte policies, native Dev evaluation and shared physical head order."""

import json
import math
import gc
from itertools import accumulate, combinations
from pathlib import Path
from statistics import fmean


WINDOWS = (0, 1, 2, 4, 8)
ANCHORS = ("2.625", "3.000")
LENGTHS = (4096, 16384, 32768)
TASKS = ("hotpotqa", "2wikimqa")


def _baseline():
    import exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze as e10
    return e10


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def page_bytes(slots, pages, w, k):
    return (1 + w) * slots * 32768 + (pages - 1 - w) * (slots * 4608 + k * 4096)


def iso_byte(slots, pages, anchor, w):
    """Return the largest affordable k; residual is the unused anchor capacity."""
    k0 = round((float(anchor) - 2.25) * slots / 2)
    capacity = page_bytes(slots, pages, 4, k0)
    controlled = pages - 1 - w
    remainder = capacity - page_bytes(slots, pages, w, 0)
    if controlled < 0 or remainder < 0:
        return dict(feasible=False, N_pages=pages, anchor_bytes=capacity, k=None)
    k = min(slots, remainder // (4096 * controlled)) if controlled else slots
    used = page_bytes(slots, pages, w, k)
    return dict(feasible=True, N_pages=pages, N_ctrl=controlled, k=k, anchor_bytes=capacity,
                physical_total_bytes=used, residual_bytes=capacity - used)


def _rank(scores, k):
    chosen = set(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k])
    return tuple(3 if i in chosen else 0 for i in range(len(scores)))


def physical_maps(scores, layers, heads, k):
    """Every layout has one physical->logical permutation per layer for both tensors."""
    if k % 2:
        raise ValueError("An odd number of high slots cannot form equal-budget physical pairs")
    slots = 2 * layers * heads
    pairs = [[(l * 2 * heads + h, l * 2 * heads + heads + h)
              for h in range(heads)] for l in range(layers)]
    def joint(pair):
        a, b = pair
        return -(scores[a] + scores[b]), a
    ranked = [sorted(group, key=joint) for group in pairs]
    all_pairs = sorted((p for group in ranked for p in group), key=joint)
    low, rem = divmod(k // 2, layers)
    balanced = [p for group in ranked for p in group[:low]]
    if rem:
        balanced.extend(sorted((g[low] for g in ranked), key=joint)[:rem])
    def paired(subset):
        selected = {i for p in subset for i in p}
        return tuple(3 if i in selected else 0 for i in range(slots))
    return dict(Unconstrained=_rank(scores, k), Shared_PA=paired(all_pairs[:k // 2]),
                Layer_Balanced=paired(balanced), Uniform_2g128=(0,) * slots,
                Uniform_4g128=(3,) * slots)


def geometry(lut, layers, heads):
    hist = {"2,2": 0, "2,4": 0, "4,2": 0, "4,4": 0}
    perms, per_layer = [], []
    for l in range(layers):
        i = l * 2 * heads
        states = [(4 if lut[i+h] == 3 else 2, 4 if lut[i+heads+h] == 3 else 2)
                  for h in range(heads)]
        order = sorted(range(heads), key=lambda h: (*states[h], h))
        perms.append(order)
        counts = dict.fromkeys(hist, 0)
        for a, b in states:
            key = f"{a},{b}"
            hist[key] += 1
            counts[key] += 1
        per_layer.append(counts)
    mixed = hist["2,4"] + hist["4,2"]
    k = sum(v == 3 for v in lut)
    return dict(physical_to_logical=perms, pair_counts=hist, per_layer=per_layer,
                hetero_pairs=mixed, hetero_pairs_pct=100 * mixed / (heads * layers),
                high_slots=k, avg_ctrl_bpe=2.25+2*k/len(lut),
                controlled_page_bytes=len(lut)*4608+k*4096)


def _text(row, roots):
    doc = Path(row["id"])
    if doc.parent.as_posix() != "train" or not doc.stem.isdigit() or doc.suffix != ".txt":
        raise ValueError(f"Unexpected PG-19 Dev ID {doc}")
    for root in roots:
        for path in (root / doc.name, root / doc):
            if path.is_file():
                return path.read_bytes().decode("utf-8")
    raise FileNotFoundError(row["id"])


def _dev_tokens(tok, arch, row, text, n):
    qt = row.get("source_qwen_start_token", 0)
    cs = row.get("source_character_start", 0)
    ids = tok.encode(text if arch == "qwen" else text[cs:], add_special_tokens=False)
    start = qt if arch == "qwen" else 0
    selection = ids[start:start+n]
    if len(selection) != n:
        raise ValueError(f"{row['id']} has too few native tokens at its frozen offset")
    return selection


def _render(arch, tok, prompt):
    options = {"enable_thinking": False} if arch == "qwen3" else {}
    return tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=False,
                                   add_generation_prompt=True, **options)


def _longbench(arch, tok, key, row, template):
    e07 = _baseline().e08.e07
    prompt = template.format(**row)
    rendered = _render(arch, tok, prompt)
    marker = rendered.index(prompt) + prompt.rindex("Question: " + row["input"])
    encoded = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    q = next(i for i, (a, b) in enumerate(encoded["offset_mapping"]) if a <= marker < b)
    packed = e07._ds_pack(key, encoded["input_ids"], row["answers"], 16384)
    offset = 0
    for a, b in packed["meta"]["retained_ranges"]:
        if a <= q < b:
            q = offset + q - a
            break
        offset += b-a
    else:
        raise ValueError(f"Frozen LongBench question truncated: {key}")
    packed["meta"].update(question_start_token=q, stage1_end=q // 128 * 128)
    return packed


def _uuid(tok, row, base, trailer, pages):
    e08 = _baseline().e08
    doc = row["id"]
    pairs = e08._b_uuids08(doc, len(pages))
    target = int(e08._b_rng08(doc, "depth").random() * len(pages))
    order = list(range(1, len(pages)))
    e08._b_rng08(doc, "placements").shuffle(order)
    order.insert(target, 0)
    prefix = list(base)
    for page, index in zip(pages, order):
        key, value = pairs[index]
        needle = tok.encode(e08.B_NEEDLE08.format(key=key, value=value), add_special_tokens=False)
        if len(needle) > 128:
            raise ValueError(f"Needle does not fit one KV page for {doc}")
        start = page * 128 + (128-len(needle)) // 2
        prefix[start:start+len(needle)] = needle
    key, value = pairs[0]
    query = tok.encode(e08.B_QUERY08.format(key=key) + trailer, add_special_tokens=False)
    return dict(ids=prefix + query, expected=value, meta=dict(id=doc, target_page=pages[target],
                stage1_end=len(prefix), question_start_token=len(prefix)))


def prepare(arch, tok, cfg07, cfg08, cfg10, dev_index, *, extra_dev_rows=()):
    """Access text only after checking the archived Dev identity lists."""
    roots = [Path(cfg07["input_paths"][k]) for k in ("frozen_pg19_books", "additional_pg19_books")]
    splits = _read(cfg07["input_paths"]["exp02_config"])["splits"]
    cal_ids = {r["id"] for rows in cfg10["D_cal"].values() for r in rows}
    forbidden = cal_ids | {v for part in splits.values() for k in ("Dev/Cal","Test") for v in part[k]}
    dense_rows = cfg08["module_a"]["samples"]
    uuid_set = cfg07["module2"]["samples"]["niah_16k"]
    sample_ids = [r["id"] for r in dense_rows + uuid_set["rows"]]
    sample_ids.extend(r["id"] for task in TASKS for r in cfg08["module_c"]["tasks"][task]["rows"])
    lb_manifest_root = Path(cfg08["module_c"]["split_root"]) / "longbench"
    for task in TASKS:
        for name in ("D_test.txt", "Test.txt"):
            path = lb_manifest_root / task / name
            if path.is_file():
                forbidden.update(path.read_text(encoding="utf-8").splitlines())
    if forbidden.intersection(sample_ids) or cfg10["test_split_touched"]:
        raise ValueError("Frozen Dev selections overlap calibration or test")
    frozen = {}
    if arch in ("qwen", "llama"):
        records = _read(cfg08["module_a"]["frozen_native_token_inputs"][arch])["sets"]["pg19_16k"]
        if [r[0]["id"] for r in records] != [r["id"] for r in dense_rows]:
            raise ValueError("EXP-10 Dev book order mismatch")
        frozen = {r[0]["id"]: r[1] + r[3] for r in records}
    dense = []
    for row in dense_rows:
        ids = frozen.get(row["id"])
        if ids is None:
            ids = _dev_tokens(tok, arch, row, _text(row, roots), 16384)
        if len(ids) != 16384:
            raise ValueError(f"Frozen 16K Dev passage missing: {row['id']}")
        dense.append(dict(id=row["id"], ids=ids))

    paired = []
    fallback = [r for group in cfg07["module2"]["samples"].values() for r in group["rows"]]
    fallback.extend(dict(id=doc) for doc in splits["A"]["Dev/Val"])
    seen = set()
    for row in [*dense_rows, *fallback, *extra_dev_rows]:
        doc = row["id"]
        if doc in seen or doc in forbidden:
            continue
        seen.add(doc)
        text = _text(row, roots)
        native = tok.encode(text, add_special_tokens=False)
        if len(native) < 32768:
            continue
        # Among windows of length 32K, stay as near the frozen 16K suffix as possible.
        qt = row.get("source_qwen_start_token", 0)
        if arch != "qwen":
            qt = len(tok.encode(text[:row.get("source_character_start", 0)], add_special_tokens=False))
        end = min(len(native), max(32768, qt + 16384))
        paired.append(dict(id=doc, ids=native[end-32768:end], start_token=end-32768,
                           end_token=end, book_native_tokens=len(native),
                           supplement=doc not in {r["id"] for r in dense_rows}))
        if len(paired) == 8:
            break
    if len(paired) != 8:
        raise ValueError(f"Found {len(paired)}/8 eligible 32K Dev books in authorized manifests")
    marker = "EXP04_USER_CONTENT_MARKER"
    header, trailer = _render(arch, tok, marker).split(marker)
    head_ids = tok.encode(header, add_special_tokens=False)
    inherited = cfg10["Dev_Val"]["qwen" if arch == "qwen3" else arch]["uuid_niah"]["niah_16k"]
    choices = ({n: [1+round(i*123/(n-1)) for i in range(n)] for n in (4,8,12)}
               if arch == "mistral" else {inherited["needle_count"]: inherited["pages"]})
    uuid = {str(n): [] for n in choices}
    for row in uuid_set["rows"]:
        n = uuid_set["prefix_tokens"] - len(head_ids)
        base = head_ids + _dev_tokens(tok, arch, row, _text(row, roots), n)
        for tier, pages in choices.items():
            uuid[str(tier)].append(_uuid(tok, row, base, trailer, pages))
    ix = _read(dev_index) if isinstance(dev_index, (str, Path)) else dev_index
    tasks = {t: [_longbench(arch, tok, key, row, cfg08["module_c"]["templates"][t])
                 for key, row in _baseline()._selected_longbench10(t, cfg08["module_c"]["tasks"][t], ix)]
             for t in TASKS}
    downstream = [s for group in [*uuid.values(), *tasks.values()] for s in group]
    question_count = sum(s["meta"]["question_start_token"] < s["meta"]["stage1_end"] for s in downstream)
    ids_used = set(sample_ids) | {s["id"] for s in paired}
    if ids_used & forbidden or question_count:
        raise ValueError("Dev boundary check failed")
    split = dict(D_cal_overlap=sorted(ids_used & cal_ids), forbidden_overlap=sorted(ids_used & forbidden),
                 test_split_touched=False, question_in_stage1_count=question_count,
                 pg19_frozen_ids=[s["id"] for s in dense],
                 uuid_ids=[r["id"] for r in uuid_set["rows"]],
                 longbench_ids={t: [s["meta"]["id"] for s in tasks[t]] for t in TASKS})
    return dict(dense=dense, paired=paired, uuid=uuid, tasks=tasks, split=split)


def extra_ks(prepared, layers, heads):
    slots = 2 * layers * heads
    counts = {(n - 256) // 128 for n in LENGTHS}
    counts.update(s["meta"]["stage1_end"] // 128 for group in
                  [*prepared["uuid"].values(), *prepared["tasks"].values()] for s in group)
    return {p["k"] for pages in counts for b in ANCHORS for w in
            (WINDOWS if pages in {(n - 256) // 128 for n in LENGTHS} else (0, 1, 4))
            if (p := iso_byte(slots, pages, b, w))["feasible"]}


def _prefill(model, tokens):
    import torch
    cache = None
    chunk = 1024 if len(tokens) > 16384 else len(tokens)
    for start in range(0, len(tokens), chunk):
        ids = torch.tensor([tokens[start:start+chunk]], device=model.device)
        step = model.model(input_ids=ids, past_key_values=cache, use_cache=True)
        cache, last = step.past_key_values, step.last_hidden_state[:, -1:].clone()
        del step
    return cache, last


class _WireBank:
    """Keep both real packed formats, plus just the BF16 sink and largest recent window."""

    def __init__(self, cache, prefix_len, reuse_decoded=False, force_host_wire=False):
        import torch
        self.n = prefix_len
        self.layers = []
        e10 = _baseline()
        x = cache.layers[0].keys
        whole = len(cache.layers)*2*x.size(1)*prefix_len*x.size(3)*x.element_size()
        allocated = torch.cuda.memory_allocated(x.device) if x.is_cuda else 0
        self.decoded = not force_host_wire and reuse_decoded and allocated + 2*whole < 21.8*2**30
        wire_bytes = whole * (4608+8704)/32768
        recent_bytes = whole * min(9*128/prefix_len, 1)
        # During a 32K replay we still need the native BF16 state and dequantization
        # temporaries. Keep the actual codewords on the host if both no longer fit.
        self.host_wire = force_host_wire or (
            x.is_cuda and not self.decoded and allocated + wire_bytes + recent_bytes + 1.5*2**30 > 23.0*2**30)
        del x
        for layer in cache.layers:
            pair = []
            for attr, axis in (("keys", "channel"), ("values", "token")):
                raw = getattr(layer, attr)[:, :, :prefix_len]
                pages = raw[:, :, 128:].unflatten(2, (-1, 128))
                wire = {}
                for b in (2,4):
                    stream, meta = e10._pack_pages10(pages,b,128,axis,"BF16_32b",None)
                    if self.decoded:
                        wire[b] = e10._unpack_pages10(stream,meta,b,128,axis,"BF16_32b")
                    elif self.host_wire:
                        wire[b] = stream.cpu(), meta.cpu()
                    else:
                        wire[b] = stream, meta
                    del stream, meta
                pair.append((raw[:, :, :128].clone(), raw[:, :, -8*128:].clone(), wire))
                setattr(layer, attr, None)
                del raw, pages
            self.layers.append(pair)

    def restore(self, state, w):
        return self.restore_many([(w,state)])

    def restore_many(self, choices):
        from transformers import DynamicCache
        from transformers.cache_utils import DynamicLayer
        e10 = _baseline()
        live = DynamicCache()
        for l, pair in enumerate(self.layers):
            heads = pair[0][0].size(1)
            start = l * 2 * heads
            indices = []
            for _,state in choices:
                bits = [state[start:start+heads], state[start+heads:start+2*heads]]
                order = sorted(range(heads), key=lambda h: (bits[0][h],bits[1][h],h))
                indices.append([[tuple(h for h in order if codes[h] == b) for b in (0,3)] for codes in bits])
            dest = []
            for kv, (sink, recent, wires) in enumerate(pair):
                axis = "token" if kv else "channel"
                output = sink.new_empty((len(choices), heads, self.n, 128))
                output[:, :, :128].copy_(sink)
                for row,(w, _) in enumerate(choices):
                    controlled = self.n // 128 - 1 - w
                    if w:
                        output[row, :, -128*w:].copy_(recent[0, :, -128*w:])
                    # K and V are both read in physical order and restored to the
                    # logical head numbering that native GQA expects.
                    for width,logical in zip((2,4), indices[row][kv]):
                        if not logical or not controlled:
                            continue
                        if self.decoded:
                            out = wires[width][:,logical,:controlled]
                        else:
                            data, meta = wires[width]
                            codes = data[:,logical,:controlled].to(sink.device)
                            metadata = meta[:,logical,:controlled].to(sink.device)
                            out = e10._unpack_pages10(codes, metadata,
                                                      width, 128, axis, "BF16_32b")
                            del codes, metadata
                        output[row,logical,128:128*(1+controlled)] = out[0].flatten(1,2)
                        del out
                dest.append(output)
            # DynamicCache(ddp_cache_data) calls cat even when each initial
            # cache is empty. Transfer ownership of the decoded tensors to the
            # frozen runtime directly so there is only one full native copy.
            layer = DynamicLayer()
            layer.lazy_initialization(*dest)
            layer.keys, layer.values = dest
            live.layers.append(layer)
        return live


def _layouts(plan, slots, pages, windows, maps, q3=True):
    """Associate descriptive cells with (W, logical LUT); requests coalesce by this pair."""
    wanted, configs = {}, {}
    for b in ANCHORS:
        for w in windows:
            p = iso_byte(slots, pages, b, w)
            configs[f"{b}/W{w}"] = p
            if p["feasible"]:
                s = plan["by_k"][str(p["k"])]
                wanted[f"iso/{b}/W{w}"] = (w, _rank(s, p["k"]))
        if q3:
            for w in ((1,4) if b == "3.000" else (1,)):
                for name, state in maps[b].items():
                    wanted[f"shared/{b}/W{w}/{name}"] = (w,state)
    return wanted, configs


def _eval_pg(model, tokens, requested):
    import torch
    try:
        return _eval_pg_once(model,tokens,requested,force_host_wire=False)
    except torch.cuda.OutOfMemoryError:
        pass
    # Release the failed frame, including packed pages/prefill outputs, before retrying.
    gc.collect()
    torch.cuda.empty_cache()
    return _eval_pg_once(model,tokens,requested,force_host_wire=True)


def _eval_pg_once(model, tokens, requested, force_host_wire):
    import torch
    prefix, suffix = tokens[:-256], tokens[-256:]
    batch = torch.tensor([suffix[:-1]], device=model.device)
    cache, _ = _prefill(model, prefix)
    reference = model.model(input_ids=batch, past_key_values=cache, use_cache=True).last_hidden_state
    ref = model.lm_head(reference)[0].float().log_softmax(-1)
    del reference
    bank = _WireBank(cache, len(prefix), reuse_decoded=True,force_host_wire=force_host_wire)
    measured = {}
    for w, state in dict.fromkeys(requested.values()):
        live = bank.restore(state, w)
        hidden = model.model(input_ids=batch, past_key_values=live, use_cache=True).last_hidden_state
        del live
        policy_logp = model.lm_head(hidden)[0].float().log_softmax(-1)
        del hidden
        total = torch.zeros((), dtype=torch.float32, device=model.device)
        for i in range(0, len(suffix)-1, 32):
            r = ref[i:i+32]
            q = policy_logp[i:i+32]
            total += (r.exp() * (r-q)).sum()
        # EXP-10 credits the first of 256 predictions with its unmodified prefix logit.
        kl = total.item() / len(suffix)
        if not math.isfinite(kl):
            raise FloatingPointError("Nonfinite native PG-19 KLD")
        measured[w,state] = kl
        del q, policy_logp
    return {name: measured[policy] for name, policy in requested.items()}


def _generate(model, tok, sample, task, wanted, bf_only=False):
    import torch
    e08 = _baseline().e08
    is_uuid = task == "uuid"
    end = sample["meta"]["stage1_end"]
    tail = torch.tensor([sample["ids"][end:]], device=model.device)
    def score(live, count):
        hidden = model.model(input_ids=tail.expand(count,-1), past_key_values=live, use_cache=True).last_hidden_state
        first = model.lm_head(hidden[:, -1:])
        del hidden
        text = e08.greedy08(model, tok, live, first, 48 if is_uuid else 64, is_uuid)
        if is_uuid:
            return [e08._b_score08(x, sample["expected"])["Exact_Match"] for x in text]
        return [e08.e07._ds_score("hotpotqa", x, sample["answers"]) for x in text]
    cache, _ = _prefill(model, sample["ids"][:end])
    if bf_only:
        return score(cache, 1)[0]
    bank = _WireBank(cache, end)
    # Reserve SDPA/reconstruction workspace. Allocate one final batch-shaped
    # cache per layer so no independent full-size source variant remains live.
    layers = model.config.num_hidden_layers
    per_row = (layers+2)*2*model.config.num_key_value_heads*128*2*(len(sample["ids"])+64)
    available = 22.0 * 2**30 - torch.cuda.memory_allocated(model.device)
    width = max(1, min(8, int(available // per_row)))
    distinct = list(dict.fromkeys(wanted.values()))
    values = {}
    start = 0
    while start < len(distinct):
        batch = distinct[start:start+width]
        try:
            result = score(bank.restore_many(batch),len(batch))
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        else:
            values.update(zip(batch,result))
            start += len(batch)
            continue
        # No partial scores are published; retry from the same policy index.
        gc.collect()
        torch.cuda.empty_cache()
        width = max(1,len(batch)//2)
    return {name: values[policy] for name, policy in wanted.items()}


def _rows(cells):
    return {k: dict(n=len(v), mean=fmean(v), per_book=v) for k,v in cells.items()}


def _predict(plan, slots, lengths, oracle=None):
    """Fixed 4K recency term; head term scaled by the surviving old-page fraction."""
    recency = plan["recency_4k"]
    base = float(recency["1"])
    # Both inputs are nat/token at W1. Discount the 2->BF16 marginal by
    # 1-(3/15)^2 for the affine 2->4 step; there are no fitted Dev parameters.
    gain = {b:list(accumulate(sorted(plan["scores_by_budget"][b]["Budget_Verify"],reverse=True),
                              initial=0.0)) for b in ANCHORS}
    def coefficients(w,k,b):
        # The mean density of affected KV positions is normalized to 4K W=1.
        g = 0.96 * gain[b][k] / (28 / 30)
        return float(recency[str(w)]) - base - g, (1+w)*g
    def choose(pages,b):
        y = {}
        for w in WINDOWS:
            p = iso_byte(slots, pages, b, w)
            if p["feasible"]:
                intercept, slope = coefficients(w,p["k"],b)
                y[w] = intercept + slope/pages
        return min(y, key=lambda w: (y[w], w)), y
    result = {}
    regrets, hits = [], []
    for b in ANCHORS:
        last = None
        changes = []
        # Past this page count the integer k for every W is constant, because
        # saving/spending W pages can no longer buy a full upgrade. Each later
        # pairwise score difference is a+b/N with at most one real root.
        k0 = round((float(b)-2.25)*slots/2)
        max_transfer = max(abs((4-w)*(slots*(32768-4608)-k0*4096)) for w in WINDOWS)
        stable = math.ceil(max_transfer/4096) + max(WINDOWS) + 2
        future = set()
        coeff = [coefficients(w,iso_byte(slots,stable,b,w)["k"],b) for w in WINDOWS]
        for (a1,b1),(a2,b2) in combinations(coeff,2):
            if a1 != a2:
                p = (b2-b1)/(a1-a2)
                if math.isfinite(p) and p >= stable:
                    future.update((math.floor(p),math.floor(p)+1))
        for pg in [*range(30, stable+1), *sorted(p for p in future if p>stable)]:
            w, _ = choose(pg,b)
            if last is not None and w != last:
                changes.append(dict(context_tokens=pg*128+256, from_W=last, to_W=w))
            last = w
        cells = {}
        for n in lengths:
            w, estimates = choose((n-256)//128,b)
            cell = cells[str(n)] = dict(W_pred=w, predicted_relative_scores={str(x):y for x,y in estimates.items()})
            if oracle is None:
                continue
            actual = {x:oracle[str(n)][f"iso/{b}/W{x}"]["mean"] for x in estimates}
            best = min(actual,key=lambda x:(actual[x],x))
            regret = actual[w]-actual[best]
            rel = regret/actual[best] if actual[best]>0 else None
            cell.update(W_oracle=best, KLD_pred=actual[w], KLD_oracle=actual[best],
                        KLD_regret=regret, relative_KLD_regret=rel)
            hits.append(w == best)
            if rel is not None:
                regrets.append(rel)
        l_star = next((c["context_tokens"] for c in changes if c["to_W"]>c["from_W"]),None)
        result[b] = dict(lengths=cells, transitions=changes, L_star=l_star,
                         L_star_extrapolated=l_star>32768 if l_star is not None else None,
                         cumulative_head_gain_2_to_reference=gain[b])
    prediction = dict(anchors=result, recency_4k=recency, calibration_only=True)
    if oracle is not None:
        prediction.update(W_hit_rate=fmean(hits), mean_relative_regret=fmean(regrets) if regrets else None)
    return prediction


def _resume(path, context, measure):
    if path is None:
        return measure()
    if path.is_file():
        return _read(path)["values"]
    values = measure()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**context,"values":values},allow_nan=False),encoding="utf-8")
    tmp.replace(path)
    return values


def run_quality(arch, model, tok, prepared, cal_tokens, plan, log, checkpoint=None):
    import torch
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        checkpoint.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        return _run_quality(arch, model, tok, prepared, plan, log, checkpoint)


def _run_quality(arch, model, tok, prepared, plan, log, checkpoint):
    from exp_11_calib import pg_policies
    layers, heads = model.config.num_hidden_layers, model.config.num_key_value_heads
    slots = 2*layers*heads
    maps, geo, shared_luts = {}, {}, {}
    for b, methods in plan["scores_by_budget"].items():
        k = round((float(b)-2.25)*slots/2)
        scores = methods["Budget_Verify"]
        # All four frozen shapes/budgets yield even k, permitting an exact PA match.
        layouts = physical_maps(scores, layers, heads, k)
        shape = geometry(layouts["Shared_PA"],layers,heads)
        if shape["hetero_pairs"]:
            raise ValueError("Shared_PA produced a mixed physical head")
        shared_luts[b] = dict(logical_lut=list(layouts["Shared_PA"]), **shape)
        if b in ANCHORS:
            maps[b] = layouts
            geo[b] = {name:geometry(s,layers,heads) for name,s in layouts.items()}
    nominal = {str(n): {f"{b}/W{w}":iso_byte(slots,n//128,b,w) for b in ANCHORS for w in WINDOWS}
               for n in LENGTHS}
    pg_config, pg, pairs_pg, shared_pg, q2_raw = {}, {}, {}, {}, {}
    extra = pg_policies(plan)
    for n in LENGTHS:
        base, pg_config[str(n)] = _layouts(plan,slots,(n-256)//128,WINDOWS,maps,q3=n<=16384)
        pair_policies = {k:v for k,v in base.items() if k.startswith("iso/")}
        requests = {}
        def place(sample, group, idx, policies):
            # Native token tuples distinguish different suffix cohorts from the same book.
            key = (sample["id"], tuple(sample["ids"][-n:]))
            req, groups = requests.setdefault(key, ({}, []))
            req.update(policies)
            groups.append((group,idx,tuple(policies)))
        if n <= 16384:
            for idx, s in enumerate(prepared["dense"]):
                policies = base.copy()
                if n == 16384:
                    policies.update({f"q2/{name}":(1, tuple(lut)) for name,(lut,count) in extra.items()
                                     if idx < count})
                place(s, "full", idx, policies)
        for idx,s in enumerate(prepared["paired"]):
            place(s, "paired", idx, pair_policies)
        pooled = {"full": {}, "paired": {}}
        for i,((doc,tokens),(req,groups)) in enumerate(requests.items()):
            path = checkpoint / f"pg-{n}-{i:02d}.json" if checkpoint else None
            values = _resume(path,dict(id=doc, length=n, metric="KLD",
                                       cohorts=[(g,j) for g,j,_ in groups]),
                             lambda: _eval_pg(model, tokens, req))
            for group,idx,names in groups:
                for name in names:
                    pooled[group].setdefault(name,{})[idx] = values[name]
        pooled = {group:{name:[rows[i] for i in sorted(rows)] for name,rows in methods.items()}
                  for group,methods in pooled.items()}
        rows = _rows(pooled["full"] if n<=16384 else pooled["paired"])
        pg[str(n)] = {k:v for k,v in rows.items() if k.startswith("iso/")}
        pairs_pg[str(n)] = _rows(pooled["paired"])
        if n<=16384:
            shared_pg[str(n)] = {k:v for k,v in rows.items() if k.startswith("shared/")}
        if n==16384:
            q2_raw = {k[3:]:v for k,v in pooled["full"].items() if k.startswith("q2/")}
    tiers = {}
    if arch == "mistral":
        for n,samples in prepared["uuid"].items():
            vals = []
            for idx,s in enumerate(samples):
                path = checkpoint / f"needle-{n}-{idx:02d}.json" if checkpoint else None
                vals.append(_resume(path,dict(id=s["meta"]["id"],needle_count=int(n),metric="BF16_EM"),
                                    lambda: _generate(model,tok,s,"uuid",{},bf_only=True)))
            tiers[str(n)] = dict(n=len(vals), EM=fmean(vals), per_prompt=vals)
        eligible = [int(k) for k,v in tiers.items() if v["EM"] >= .8]
        tier = max(eligible) if eligible else None
        log("mistral_needle_calibration", tiers=tiers, selected=tier)
    else:
        tier = int(next(iter(prepared["uuid"])))
    downstream, q3_down, specs = {}, {}, {}
    suites = dict(prepared["tasks"])
    if tier is not None:
        suites["uuid"] = prepared["uuid"][str(tier)]
    else:
        for result in (downstream,q3_down):
            result["uuid"] = dict(status="unavailable", reason="No BF16 tier achieved EM >= 0.80",
                                  calibration=tiers)
    for task,samples in suites.items():
        cells, per_sample = {}, {}
        for idx,s in enumerate(samples):
            pages = s["meta"]["stage1_end"] // 128
            req, policy_config = _layouts(plan,slots,pages,(0,1,4),maps)
            per_sample[s["meta"]["id"]] = dict(N_pages=pages, cells=policy_config)
            path = checkpoint / f"{task}-{idx:02d}.json" if checkpoint else None
            vals = _resume(path,dict(id=s["meta"]["id"], N_pages=pages, iso_byte=policy_config,
                                     metric="EM" if task=="uuid" else "token_F1"),
                           lambda: _generate(model,tok,s,task,req))
            for key,value in vals.items():
                cells.setdefault(key,[]).append(value)
        scores = {key: dict(n=len(v), score_pt=100*fmean(v), per_prompt=v,
                            metric="EM" if task=="uuid" else "token_F1") for key,v in cells.items()}
        downstream[task] = {k:v for k,v in scores.items() if k.startswith("iso/")}
        q3_down[task] = {k:v for k,v in scores.items() if k.startswith("shared/")}
        specs[task] = per_sample
    predictor = _predict(plan,slots,LENGTHS,pg)
    paired_predictor = _predict(plan,slots,LENGTHS,pairs_pg)
    predictor["aligned_eight_books"] = dict(W_hit_rate=paired_predictor["W_hit_rate"],
        mean_relative_regret=paired_predictor["mean_relative_regret"],
        anchors={b:r["lengths"] for b,r in paired_predictor["anchors"].items()})
    pairs = [{k:v for k,v in s.items() if k!="ids"} for s in prepared["paired"]]
    cfg = dict(split=prepared["split"], aligned_32k=pairs, nominal_iso_byte=nominal, pg_iso_byte=pg_config,
               downstream_iso_byte=specs, needle_count=tier, mistral_needle_calibration=tiers,
               question_in_stage1_count=prepared["split"]["question_in_stage1_count"],
               predictor="R4 4K recency minus 0.96 times the cumulative estimated single-slot gain, "
                         "scaled by old-page fraction relative to 4K/W1; first upward transition "
                         "on the integer page grid from 4K, including analytic extrapolation; ties prefer smaller W",
               prefix_count="Dense L includes the 256 targets; charge (L-256)/128 prefix pages. "
                            "Charge complete question-free stage-1 pages per downstream prompt.",
               qwen3_uuid_reference="EXP-10 Qwen2.5 frozen tier", longbench_limit=16384)
    m1 = dict(pg19=pg, iso_byte=pg_config, pg19_nested=pairs_pg, downstream=downstream,
              predictor=predictor, downstream_iso_byte=specs)
    m3 = dict(geometry=geo, pg19=shared_pg, downstream=q3_down)
    return m1,m3,q2_raw,cfg,shared_luts
