"""EXP-03 runner. Use the EXP-02 plugin on PYTHONPATH and its archived --baseline."""
import argparse
import heapq
import math
import statistics
from pathlib import Path

import torch

import exp_02_clean_gate0 as base


NAME = "EXP-03_head_diag_and_topdown_bg"
CAL, VAL = "Dev/Cal", "Dev/Val"
HEADS = {"1A_b": [4, 9, 13, 18, 22], "1B_g": [12, 24, 36, 48, 60]}
BAND_UNITS = {"1A_b": [125, 251, 376, 502, 627], "1B_g": [335, 669, 1004, 1338, 1673]}
BANDS = ((1, 9), (10, 19), (20, 28))
CAPS = [3.0000, 2.6518, 2.4509, 2.3706, 2.3304, 2.2902]
REMAIN = {"TD_b": [84, 45, 22, 13, 9, 4], "TD_g": [120, 60, 36, 24, 12]}
FORMATS = ("C0", "C_g", "C_b")
UNIT_BYTES = tuple(base.FORMATS[c][2] for c in FORMATS)
HEAD_SHAPE = base.GRID[:3]
NHEAD = math.prod(HEAD_SHAPE)
FOCUS = {"A": "train/4225.txt", "B": "train/36336.txt"}
TASKS = ("A", "B")


def load_inputs(baseline):
    cfg = base.read(baseline / "config.yaml")
    assert cfg["experiment"] == "EXP-02_clean_gate0" and cfg["test_split_touched"] is False
    specs = base.assignments(cfg)
    dev_ids = []
    for task in TASKS:
        assert set(cfg["samples"][task]) == {CAL, VAL}
        for part in (CAL, VAL):
            docs = cfg["samples"][task][part]
            ids = [d["id"] for d in docs]
            assert len(ids) == 16 and ids == cfg["splits"][task][part]
            dev_ids.extend(ids)
            if task == "B":
                assert all(specs[d["id"]]["needle_pages"] == d["needle_pages"] for d in docs)
    assert len(set(dev_ids)) == 64
    source = Path(cfg["local_model_path"]).parent
    assert str(source / "model") == cfg["local_model_path"]
    assert cfg["seed"] == 42 and cfg["attention"] == "sdpa" and cfg["dtype"] == "bfloat16"
    assert cfg["grid"]["units"] == base.UNITS and tuple(cfg["grid"]["shape"]) == base.GRID
    assert all(cfg["formats"][c]["unit_bytes"] == n for c, n in zip(FORMATS, UNIT_BYTES))
    return cfg, specs, source


def samples(model, tok, cfg, specs, source, task, part):
    assert task in TASKS and part in (CAL, VAL)
    result = []
    for meta in cfg["samples"][task][part]:
        sample = base.prepare(model, tok, task, meta, source, specs)
        assert sample["meta"] == meta and sample["ref"].isfinite().all()
        sample["greedy"] = sample["ref"].argmax(-1)
        result.append(sample)
    return result


def scores_for(model, tok, docs, target, mask):
    total = torch.zeros(base.GRID, dtype=torch.float32)
    for doc in docs:
        branch = base.Branch(model, tok, doc, target)
        _, scores = branch.evaluate(mask, grad=True, metrics=False)
        total += scores.masked_fill_(mask, 0)
        del branch
    return total / len(docs)


def band_upgrade(mask, scores, budget):
    rank = torch.stack([scores[..., a - 1:b].mean(-1) for a, b in BANDS], -1)
    used = int(mask.sum())
    new = mask.clone()
    for index in rank.flatten().argsort(descending=True, stable=True).tolist():
        head, band = divmod(index, len(BANDS))
        a, b = BANDS[band]
        slot = new.view(NHEAD, 28)[head, a - 1:b]
        if not slot[0] and used + slot.numel() <= budget:
            slot.fill_(True)
            used += slot.numel()
    assert used == int(new.sum()) <= budget
    return new


def fit(model, tok, docs, axis, band=False):
    masks = [base.blank()]
    for r in range(1, 6):
        mask = masks[-1]
        scores = scores_for(model, tok, docs, base.AXES[axis][0], mask)
        new = (band_upgrade(mask, scores, BAND_UNITS[axis][r - 1]) if band else
               base.upgrade(mask, scores, "I0_head", axis, r, 5))
        masks.append(new)
    return masks[1:]


def slots(mask, band=False):
    if band:
        return [[l, k, h, a, b] for a, b in BANDS
                for l, k, h in mask[..., a - 1].nonzero().tolist()]
    return mask[..., 0].nonzero().tolist()


def as_mask(frozen):
    heads = torch.zeros(HEAD_SHAPE, dtype=torch.bool)
    for slot in frozen:
        heads[tuple(slot)] = True
    return heads[..., None].expand(base.GRID).clone()


def overlap(left, right):
    a, b = set(map(tuple, left)), set(map(tuple, right))
    return dict(intersection=len(a & b), jaccard=len(a & b) / len(a | b))


def measurement(doc, row):
    return dict(id=doc["meta"]["id"], **row)


def trajectory(axis, rounds, masks, band=False):
    result = []
    for r, (rows, mask) in enumerate(zip(rounds, masks), 1):
        count = int(mask.sum())
        limit = BAND_UNITS[axis][r - 1] if band else HEADS[axis][r - 1] * 28
        assert count <= limit if band else count == limit
        target = base.AXES[axis][0]
        result.append(dict(round=r, realized_bpe=base.bpe(count, target),
                           bpe_cap=base.bpe(limit, target), upgraded_units=count,
                           dev_val=base.summarize(rows), raw=rows))
    return result


def evaluate_masks(model, tok, docs, axis, masks, band=False):
    rounds = [[] for _ in masks]
    for doc in docs:
        branch = base.Branch(model, tok, doc, base.AXES[axis][0])
        for rows, mask in zip(rounds, masks):
            rows.append(measurement(doc, branch.evaluate(mask)[0]))
        del branch
    out = trajectory(axis, rounds, masks, band)
    for entry, mask in zip(out, masks):
        entry["frozen_slots"] = slots(mask, band)
    return out


def sample_trajectory(model, tok, docs, axis):
    rounds = [[] for _ in range(5)]
    for doc in docs:
        branch = base.Branch(model, tok, doc, base.AXES[axis][0])
        mask = base.blank()
        _, scores = branch.evaluate(mask, grad=True, metrics=False)
        masks = []
        for r, rows in enumerate(rounds, 1):
            mask = base.upgrade(mask, scores.masked_fill_(mask, 0), "I0_head", axis, r, 5)
            masks.append(mask)
            row, scores = branch.evaluate(mask, grad=r < 5)
            rows.append(dict(**measurement(doc, row), frozen_slots=slots(mask)))
        del branch
    # Every sample has the same byte budget, while the chosen slots can differ.
    return trajectory(axis, rounds, masks)


def focus_rows(entries, task):
    return [dict(round=e["round"], **next(row for row in e["raw"] if row["id"] == FOCUS[task]))
            for e in entries]


def check_replay(lut, prior, task, axis):
    old = prior[task][axis]["I0_head"]["frozen_slots"]
    assert lut[-1] == old, (task, axis, "EXP-02 R5 mismatch", sorted(set(map(tuple, lut[-1])) ^ set(map(tuple, old))))
    assert [len(s) for s in lut] == HEADS[axis]
    print(task, axis, "I0_head R5 reproduced", flush=True)


def bottom(model, tok, cfg, specs, source, prior, task, axis, val_only):
    cal = samples(model, tok, cfg, specs, source, task, CAL) if task == "A" or not val_only else None
    val = samples(model, tok, cfg, specs, source, task, VAL)
    metrics = {}
    if not val_only:
        lut = [slots(mask) for mask in fit(model, tok, cal, axis)]
        check_replay(lut, prior, task, axis)
        metrics["LUT_" + task] = lut
    static = evaluate_masks(model, tok, val, axis, fit(model, tok, val, axis))
    dynamic = sample_trajectory(model, tok, val, axis)
    metrics.update({"I*_head_val": static, "I*_head_sample": dynamic})
    old = prior[task][axis]["I0_head"]["frozen_slots"]
    diag = dict(R5_vs_EXP02=overlap(static[-1]["frozen_slots"], old),
                sample_trajectory=dynamic, sample_focus=focus_rows(dynamic, task))
    if task == "A":
        masks = fit(model, tok, cal, axis, band=True)
        entries = evaluate_masks(model, tok, val, axis, masks, band=True)
        metrics["I0_head_band"] = entries
        diag["band_trajectory"] = [
            dict(round=e["round"], held_out=e["dev_val"]["held_out"], bands={
                f"{a}..{b}": dict(units=int(mask[..., a - 1:b].sum()),
                                  share_of_upgrades=int(mask[..., a - 1:b].sum()) / int(mask.sum()),
                                  fraction_of_band=int(mask[..., a - 1:b].sum()) / (NHEAD * (b-a+1)))
                for a, b in BANDS}) for e, mask in zip(entries, masks)]
        diag["band_focus"] = focus_rows(entries, task)
    return dict(metrics=metrics, diag=diag)


def joint_masks(model, tok, cfg, specs, source, axis):
    cal = {t: samples(model, tok, cfg, specs, source, t, CAL) for t in TASKS}
    target = base.AXES[axis][0]
    masks = []
    current = base.blank()
    for r in range(1, 6):
        used = current[..., 0]
        joint = torch.zeros(HEAD_SHAPE, dtype=torch.float32)
        for t in TASKS:
            s = scores_for(model, tok, cal[t], target, current).mean(-1).masked_fill_(used, 0)
            joint += 0.5 * s / (s.abs().sum() + 1e-12)
        assert joint.isfinite().all()
        order = joint.masked_fill(used, -torch.inf).flatten().argsort(descending=True, stable=True)
        selected = used.contiguous().clone().view(-1)
        selected[order[:HEADS[axis][r - 1] - int(used.sum())]] = True
        current = selected.view(HEAD_SHAPE)[..., None].expand(base.GRID).clone()
        masks.append(current)
    return masks


def transfer(model, tok, cfg, specs, source, work, axis, joint_first):
    pending = work / f"joint-{axis}.json"
    if not joint_first and pending.exists():
        part = base.read(pending)
        lut = base.read(work / f"bottom-B-{axis}.json")["metrics"]["LUT_B"]
        val = samples(model, tok, cfg, specs, source, "A", VAL)
        part["metrics"]["LUT_B_to_A"] = evaluate_masks(model, tok, val, axis, [as_mask(v) for v in lut])
        frozen = part["metrics"]["LUT_A+B_to_A"][-1]["frozen_slots"]
        part["diag"]["R5_joint_overlap"]["LUT_B"] = overlap(frozen, lut[-1])
        return part
    masks = joint_masks(model, tok, cfg, specs, source, axis)
    lut = {t: base.read(work / f"bottom-{t}-{axis}.json")["metrics"]["LUT_" + t]
           for t in (("A",) if joint_first else TASKS)}
    metrics = {}
    for t, other in (("A", "B"), ("B", "A")):
        val = samples(model, tok, cfg, specs, source, t, VAL)
        if other in lut:
            metrics[f"LUT_{other}_to_{t}"] = evaluate_masks(model, tok, val, axis, [as_mask(v) for v in lut[other]])
        metrics[f"LUT_A+B_to_{t}"] = evaluate_masks(model, tok, val, axis, masks)
        del val
    return dict(metrics=metrics, diag=dict(R5_joint_overlap={
        "LUT_" + t: overlap(slots(masks[-1]), lut[t][-1]) for t in lut}))


def mixed_cache(variants, state):
    codes = state.to(variants[0].device)[..., None, None, None]
    # Each representation already carries exact clean values on the protected pages.
    return torch.where(codes == 2, variants[2], torch.where(codes == 1, variants[1], variants[0]))


def margin_loss(logits, greedy):
    logits = logits[:len(greedy)].float()
    winner = greedy[:, None]
    chosen = logits.gather(-1, winner).squeeze(-1)
    others = logits.scatter(1, winner, -torch.inf)
    return (torch.logsumexp(others, dim=-1) - chosen).mean()


def errors_for(model, cal, state):
    total = torch.zeros((3, *HEAD_SHAPE), dtype=torch.float32)
    norms = []
    for doc in cal:
        fp = doc["fp"].cuda()
        variants = [base.variants(fp, c) for c in FORMATS]
        x = mixed_cache(variants, state).detach().requires_grad_()
        greedy = doc["greedy"] if doc["query_len"] else doc["greedy"][:128]
        loss = margin_loss(base.suffix_logits(model, x, doc), greedy.cuda())
        assert loss.isfinite()
        grad, = torch.autograd.grad(loss, x)
        del x, loss
        # Reduce one layer at a time to bound FP32 temporary allocation on the 4090.
        err = torch.empty_like(total, device=fp.device)
        layer_norms = []
        for layer in range(HEAD_SHAPE[0]):
            g = grad[layer, :, :, 1:29].float().abs_()
            clean = fp[layer, :, :, 1:29].float()
            layer_norms.append(torch.linalg.vector_norm(g))
            for c, variant in enumerate(variants):
                diff = (variant[layer, :, :, 1:29].float() - clean).abs_()
                err[c, layer] = (g * diff).sum((-1, -2, -3))
        norm = torch.linalg.vector_norm(torch.stack(layer_norms)).item()
        assert math.isfinite(norm) and err.isfinite().all()
        norms.append(dict(id=doc["meta"]["id"], l2=norm))
        total += err.cpu()
        del grad, variants, fp, variant, err, clean, diff, g
    assert total.isfinite().all()
    return total, norms


def state_bpe(state):
    byte_sum = sum(n * int((state == c).sum()) for c, n in enumerate(UNIT_BYTES))
    return byte_sum * 8 / (NHEAD * base.PAGE ** 2)


def descend(state, errors, cap, rail):
    # Heap key is (cost, flat head in layer/KV/head order, C_g before C0, destination).
    new = state.flatten().clone()
    errors = errors.reshape(3, NHEAD)
    costs = {(src, dst): ((errors[dst] - errors[src]) / (UNIT_BYTES[src] - UNIT_BYTES[dst])).tolist()
             for src, dst in ((2, 1), (2, 0), (1, 0))}
    pool = []
    via_g = []
    for h, src in enumerate(new.tolist()):
        if src == 0:
            continue
        dst = 0
        if rail == "TD_joint" and src == 2 and costs[2, 1][h] < costs[2, 0][h]:
            dst = 1
            via_g.append(h)
        heapq.heappush(pool, (costs[src, dst][h], h, -dst, dst))
    byte_sum = sum(UNIT_BYTES[c] for c in new.tolist())
    # Decimal caps have four places. Compare exact integer byte totals to the literal cap.
    cap_scaled = round(cap * 10000)
    while byte_sum * 8 * 10000 > cap_scaled * NHEAD * base.PAGE ** 2:
        _, h, _, dst = heapq.heappop(pool)
        src = int(new[h])
        byte_sum -= UNIT_BYTES[src] - UNIT_BYTES[dst]
        new[h] = dst
        if dst == 1:
            heapq.heappush(pool, (costs[1, 0][h], h, 0, 0))
    new = new.view(HEAD_SHAPE)
    assert state_bpe(new) <= cap and (new <= state).all()
    return new, dict(all=len(via_g), K=sum((h // 4) % 2 == 0 for h in via_g),
                     V=sum((h // 4) % 2 == 1 for h in via_g))


def describe_state(state):
    groups, frozen = {}, {}
    for c, name in enumerate(FORMATS):
        mask = state == c
        frozen[name] = mask.nonzero().tolist()
        count = len(frozen[name])
        by_kv = {k: int(mask[:, i].sum()) for i, k in enumerate("KV")}
        groups[name] = dict(count=count, by_kv=by_kv,
                            within_format={k: n / count if count else None for k, n in by_kv.items()},
                            within_kv={k: n / (NHEAD // 2) for k, n in by_kv.items()})
    top5 = {}
    for name, mask in (("C_b", state == 2), ("C_g", state == 1), ("upgraded", state != 0)):
        counts = mask.sum((1, 2)).tolist()
        top5[name] = [dict(layer=i, heads=counts[i]) for i in
                      sorted(range(len(counts)), key=lambda i: (-counts[i], i))[:5] if counts[i]]
    return dict(formats=groups, top5_layers=top5, frozen_slots=frozen)


def eval_states(model, tok, val, states, caps, task):
    rounds = [[] for _ in states]
    with torch.no_grad():
        for doc in val:
            fp = doc["fp"].cuda()
            variants = [base.variants(fp, c) for c in FORMATS]
            ref = doc["ref"].cuda()
            for rows, state in zip(rounds, states):
                x = mixed_cache(variants, state)
                logp = base.suffix_logits(model, x, doc).log_softmax(-1)
                _, row = base.quality(logp, ref, doc["labels"], task)
                if task == "B":
                    row.update(base.retrieval(model, tok, x, doc))
                rows.append(measurement(doc, row))
                del x, logp
            del fp, variants, ref
    return [dict(round=r, bpe_cap=cap, realized_bpe=state_bpe(state), **describe_state(state),
                 dev_val=base.summarize(rows), raw=rows)
            for r, (cap, state, rows) in enumerate(zip(caps, states, rounds), 1)]


def norm_stats(rows):
    values = [v["l2"] for v in rows]
    assert len(values) == 16 and min(values) > 0
    return dict(mean=statistics.fmean(values), std=statistics.pstdev(values),
                median=statistics.median(values), min=min(values), max=max(values),
                max_sample_share=max(values) / sum(values), raw=rows)


def topdown(model, tok, cfg, specs, source, task):
    cal, val = [samples(model, tok, cfg, specs, source, task, part) for part in (CAL, VAL)]
    initial = {}
    metrics, diag = {}, {}
    for rail in ("TD_b", "TD_g", "TD_joint"):
        start = 1 if rail == "TD_g" else 2
        caps = CAPS[1:] if rail == "TD_g" else CAPS
        state = torch.full(HEAD_SHAPE, start, dtype=torch.uint8)
        states = []
        for r, cap in enumerate(caps):
            if r == 0 and start in initial:
                errors, norms = initial[start]
            else:
                errors, norms = errors_for(model, cal, state)
            if r == 0:
                initial[start] = errors, norms
                diag[rail] = dict(round1_gradient_norms=norm_stats(norms))
            state, hull = descend(state, errors, cap, rail)
            if rail in REMAIN:
                assert int((state == start).sum()) == REMAIN[rail][r]
            elif r == 0:
                diag[rail]["round1_hull_b_to_g"] = hull
            states.append(state)
            print(task, rail, r + 1, state_bpe(state), flush=True)
        metrics[rail] = eval_states(model, tok, val, states, caps, task)
        if rail == "TD_joint":
            diag[rail]["checkpoints"] = [{k: v for k, v in e.items() if k not in ("raw", "dev_val")}
                                         for e in metrics[rail]]
    return dict(metrics=metrics, diag=diag)


def effective_config(cfg, environments):
    keep = ("model", "local_model_path", "dtype", "weights_frozen", "attention", "seed",
            "page_tokens", "prefix_tokens", "protected", "pool_pages", "grid", "quantizer",
            "formats", "realized_bpe_denominator", "task_A", "task_B", "summary",
            "score", "score_scope", "ranking", "test_split_touched")
    config = {k: cfg[k] for k in keep}
    config["task_B"] = {k: v for k, v in cfg["task_B"].items() if k != "hard_gate"}
    config.update(experiment=NAME, baseline=cfg["experiment"], environment=environments,
                  rounds_bottom_up=5, samples=cfg["samples"],
                  splits={t: {part: cfg["splits"][t][part] for part in (CAL, VAL)} for t in TASKS},
                  test_locked_per_task=64,
                  axes={axis: dict(target=base.AXES[axis][0], cumulative_heads=HEADS[axis],
                                   cumulative_band_unit_caps=BAND_UNITS[axis]) for axis in HEADS},
                  bottom_up=dict(aggregation="sum numerator / sum delta bytes over eligible pages and samples",
                                 static_reference="Dev/Val", dynamic_reference="each Dev/Val sample",
                                 bands=BANDS, band_calibration=CAL, band_ranking="stable score descending; skip if too large",
                                 transfer="single-task Dev/Cal LUTs reconstructed R1-R5; R5 checked against EXP-02",
                                 B_group_calibration="full EXP-02 Task B execution order; capture each returned I0_head LUT",
                                 joint="per-task remaining-head scores, divide by L1 norm + 1e-12; equal weights; recalibrate each round"),
                  top_down=dict(calibration=CAL, validation=VAL, format_order=list(FORMATS),
                                start={"TD_b": "C_b", "TD_g": "C_g", "TD_joint": "C_b"},
                                caps={"TD_b": CAPS, "TD_g": CAPS[1:], "TD_joint": CAPS},
                                binary_remaining_heads=REMAIN, target_A=[0, 128], target_B="answer tokens",
                                clean_target="greedy class per target from frozen clean prefill/cache forward",
                                objective="mean(logsumexp(non-winner current logits) - current frozen-winner logit), FP32",
                                error="sum |current margin gradient| * |format reconstruction - clean| over Dev/Cal and 28 pages",
                                edge_bytes={"b->g": 2560, "g->0": 1536, "b->0": 4096},
                                edges="ascending signed error increment / saved unit bytes; fixed gradients per checkpoint",
                                joint_edges="b->g iff cheaper than b->0; immediately enqueue g->0 after b->g",
                                ties="layer/KV/head, then C_g before C0; K=0, V=1",
                                budget="exact integer pool bytes versus literal four-decimal upper bound",
                                diagnostic_norm="one L2 norm per Dev/Cal sample over controllable K and V; FP32"),
                  defaults=["zero-based layers and KV heads, K=0/V=1; inclusive one-based band endpoints",
                            "gradient norms cover controllable pages; max sample share uses the sum of the 16 norms",
                            "top-five ranks by head count then layer index; zero-count layers omitted",
                            "JSON encoding valid as YAML 1.2"])
    return config


def check_slots(frozen, band):
    assert len(frozen) == len(set(map(tuple, frozen)))
    total = 0
    for l, k, h, *bounds in frozen:
        assert 0 <= l < 28 and 0 <= k < 2 and 0 <= h < 4
        if band:
            assert tuple(bounds) in BANDS
            total += bounds[1] - bounds[0] + 1
        else:
            assert not bounds
            total += 28
    return total


def check_trajectory(entries, cfg, task, axis=None, band=False, dynamic=False, rail=None):
    top = rail is not None
    expected = (CAPS[1:] if rail == "TD_g" else CAPS) if top else (
        BAND_UNITS[axis] if band else [h * 28 for h in HEADS[axis]])
    assert len(entries) == len(expected)
    last = {}
    for r, (e, limit) in enumerate(zip(entries, expected), 1):
        assert e["round"] == r
        rows = e["raw"]
        assert [row["id"] for row in rows] == cfg["splits"][task][VAL]
        assert e["dev_val"] == base.summarize(rows)
        if top:
            assert e["bpe_cap"] == limit
            heads = {}
            for c, name in enumerate(FORMATS):
                group = e["frozen_slots"][name]
                check_slots(group, band=False)
                assert len(group) == e["formats"][name]["count"]
                for slot in map(tuple, group):
                    assert slot not in heads and c <= last.get(slot, 1 if rail == "TD_g" else 2)
                    heads[slot] = c
            assert len(heads) == NHEAD
            calc = sum(UNIT_BYTES[c] for c in heads.values()) * 8 / (NHEAD * base.PAGE ** 2)
            if rail in REMAIN:
                hi = 1 if rail == "TD_g" else 2
                assert set(heads.values()) <= {0, hi} and list(heads.values()).count(hi) == REMAIN[rail][r-1]
            last = heads
        else:
            selections = [(row["id"], row["frozen_slots"]) for row in rows] if dynamic else [("LUT", e["frozen_slots"])]
            for key, group in selections:
                count = check_slots(group, band)
                assert count == e["upgraded_units"] and count <= limit
                assert band or count == limit
                current = set(map(tuple, group))
                assert last.get(key, set()) <= current
                last[key] = current
            calc = base.bpe(e["upgraded_units"], base.AXES[axis][0])
            assert e["bpe_cap"] == base.bpe(limit, base.AXES[axis][0])
        assert calc == e["realized_bpe"] <= e["bpe_cap"]


def merge(work, cfg, prior):
    metrics = dict(experiment=NAME, test_split_touched=False, bottom_up={}, transfer={}, top_down={})
    diag = dict(experiment=NAME, test_split_touched=False, bottom_up={}, transfer={}, top_down={})
    env = {}
    for axis in HEADS:
        static = {}
        for task in TASKS:
            key = f"bottom-{task}-{axis}"
            shard = base.read(work / (key + ".json"))
            env[key] = shard["environment"]
            group = shard["metrics"]
            lut = group["LUT_" + task]
            assert len(lut) == 5 and lut[-1] == prior[task][axis]["I0_head"]["frozen_slots"]
            last = set()
            for frozen, n in zip(lut, HEADS[axis]):
                assert check_slots(frozen, False) == n * 28 and last <= set(map(tuple, frozen))
                last = set(map(tuple, frozen))
            static[task] = lut
            for method, entries in group.items():
                if method != "LUT_" + task:
                    check_trajectory(entries, cfg, task, axis, band=method == "I0_head_band",
                                     dynamic=method == "I*_head_sample")
            metrics["bottom_up"].setdefault(task, {})[axis] = group
            diag["bottom_up"].setdefault(task, {})[axis] = shard["diag"]
        key = f"transfer-{axis}"
        shard = base.read(work / (key + ".json"))
        env[key] = shard["environment"]
        group = shard["metrics"]
        for task, other in (("A", "B"), ("B", "A")):
            cross, joint = group[f"LUT_{other}_to_{task}"], group[f"LUT_A+B_to_{task}"]
            assert [e["frozen_slots"] for e in cross] == static[other]
            for entries in (cross, joint):
                check_trajectory(entries, cfg, task, axis)
        assert [e["frozen_slots"] for e in group["LUT_A+B_to_A"]] == [e["frozen_slots"] for e in group["LUT_A+B_to_B"]]
        metrics["transfer"][axis], diag["transfer"][axis] = group, shard["diag"]
    for task in TASKS:
        key = "topdown-" + task
        shard = base.read(work / (key + ".json"))
        env[key] = shard["environment"]
        for rail in ("TD_b", "TD_g", "TD_joint"):
            check_trajectory(shard["metrics"][rail], cfg, task, rail=rail)
            norms = shard["diag"][rail]["round1_gradient_norms"]
            assert [r["id"] for r in norms["raw"]] == cfg["splits"][task][CAL]
            assert norms == norm_stats(norms["raw"])
        metrics["top_down"][task], diag["top_down"][task] = shard["metrics"], shard["diag"]
    assert all(v == cfg["environment"]["A"] for v in env.values())
    effective = effective_config(cfg, env)
    assert effective["samples"] == cfg["samples"] and effective["test_split_touched"] is False
    out = work / "out"
    out.mkdir(exist_ok=True)
    metrics["status"] = "complete"
    diag["self_check"] = "passed"
    for filename, obj in (("config.yaml", effective), ("metrics.json", metrics), ("diag.log", diag)):
        base.dump(out / filename, obj)  # allow_nan=False also checks diagnostic-only scalars
    assert {p.name for p in out.iterdir()} == {"config.yaml", "metrics.json", "diag.log"}
    print("self-check passed", flush=True)


def replay_calibration(work, cfg, prior, source, task):
    # Preserve EXP-02's model launches, anchor evaluations and calibration order.
    # Only the metadata validator and the observer on the returned LUTs are replaced.
    scratch = work / ("replay-" + task)
    scratch.mkdir(exist_ok=True)
    dev = dict(samples=cfg["samples"], splits={
        t: {p: cfg["splits"][t][p] for p in (CAL, VAL)} for t in TASKS})
    base.dump(scratch / "inputs.json", dev)
    base.dump(scratch / "gate.json", prior["hard_gate"])
    original_train, original_check = base.train_lut, base.check_splits

    def check_dev(data):
        assert data == dev

    def capture(model, tok, cal, axis, method):
        masks, rows = original_train(model, tok, cal, axis, method)
        if method == "I0_head":
            tables = [slots(m) for m in masks[1:]]
            base.dump(scratch / (axis + ".json"), tables)
            ref = prior[task][axis]["I0_head"]["frozen_slots"]
            diff = sorted(set(map(tuple, tables[-1])) ^ set(map(tuple, ref)))
            print("R5 symmetric difference", task, axis, diff, flush=True)
        return masks, rows

    base.check_splits, base.train_lut = check_dev, capture
    try:
        base.run(task, scratch, source)
    finally:
        base.check_splits, base.train_lut = original_check, original_train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("bottom", "bottom-val", "joint", "transfer", "topdown", "replay", "merge"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--axis", choices=HEADS)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--replay-lut", type=Path)
    args = parser.parse_args()
    cfg, specs, source = load_inputs(args.baseline)
    prior = base.read(args.baseline / "metrics.json")
    assert prior["status"] == "complete" and prior["hard_gate"]["passed"]
    if args.stage == "merge":
        return merge(args.work, cfg, prior)
    if args.stage == "replay":
        assert args.task
        return replay_calibration(args.work, cfg, prior, source, args.task)
    replay_lut = args.replay_lut
    if args.stage == "bottom" and (args.task, args.axis) == ("B", "1B_g") and replay_lut is None:
        replay_lut = args.work / "replay-B" / "1B_g.json"
        if not replay_lut.exists():
            replay_calibration(args.work, cfg, prior, source, args.task)
    if replay_lut:
        assert args.stage == "bottom" and args.task and args.axis
        lut = base.read(replay_lut)
        check_replay(lut, prior, args.task, args.axis)
        key = f"bottom-{args.task}-{args.axis}"
        val_path = args.work / f"val-{args.task}-{args.axis}.json"
        if val_path.exists():
            data = base.read(val_path)
        else:
            model, tok = base.load_model(source)
            data = bottom(model, tok, cfg, specs, source, prior, args.task, args.axis, val_only=True)
            data["environment"] = base.environment()
        data["metrics"]["LUT_" + args.task] = lut
        data["diag"]["calibration_source"] = "EXP-02 full execution-order replay after isolated R5 mismatch"
        base.dump(args.work / (key + ".json"), data)
        return
    model, tok = base.load_model(source)
    if args.stage in ("bottom", "bottom-val"):
        assert args.task and args.axis
        val_only = args.stage == "bottom-val"
        data = bottom(model, tok, cfg, specs, source, prior, args.task, args.axis, val_only)
        key = f"{'val' if val_only else 'bottom'}-{args.task}-{args.axis}"
    elif args.stage in ("transfer", "joint"):
        assert args.axis
        data = transfer(model, tok, cfg, specs, source, args.work, args.axis, args.stage == "joint")
        key = f"{args.stage}-{args.axis}"
    else:
        assert args.task
        data = topdown(model, tok, cfg, specs, source, args.task)
        key = f"topdown-{args.task}"
    data["environment"] = base.environment()
    base.dump(args.work / (key + ".json"), data)
    print(key, "complete", flush=True)


if __name__ == "__main__":
    main()
