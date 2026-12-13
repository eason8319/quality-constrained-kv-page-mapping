"""EXP-10. Dev/Cal calibration, format gate, then hardware and model comparisons."""
import argparse
import gc
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import DynamicCache

ROOT10 = Path.home() / "workspace"
NAME10 = "EXP-10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze"
REV10 = "c170c708c41dac9275d15a8fff4eca08d52bab71"
MISTRAL10 = Path.home() / "hf-cache/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots" / REV10
ARCH10 = ("qwen", "llama", "mistral")
SHAPE10 = {"qwen": (28, 4), "llama": (32, 8), "mistral": (32, 8)}
BUDGET10 = ("2.625", "3.000", "3.250")
MOD10 = ("module_a_clean_gold_and_hybrid", "module_b_32b_format_and_soa",
         "module_c_hw_balanced_mapping", "module_d_mistral_and_quarot")
sys.path.append(str(ROOT10 / "EXP-09_head_sensitivity_mechanism_and_fast_proxy"))
import exp_09_head_sensitivity_mechanism_and_fast_proxy as e09

e08 = e09.e08
read10, write10 = e08.read_doc, e08.e05.write


def load10(arch, mistral_path):
    if arch != "mistral":
        model, tok = e08.e05.load_model(arch)
    else:
        tok = transformers.AutoTokenizer.from_pretrained(mistral_path, local_files_only=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            mistral_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
        model = model.eval().requires_grad_(False).to("cuda")
        cfg = model.config
        if (cfg.model_type, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.num_attention_heads,
            cfg.head_dim, cfg.sliding_window) != ("mistral", 32, 8, 32, 128, None):
            raise ValueError("Expected the v0.3 full-attention Mistral architecture")
        eos = model.generation_config.eos_token_id
        e09.frozen.EOS = set(eos if isinstance(eos, list) else [eos])
    if model.config._attn_implementation != "sdpa" or any(
            p.requires_grad or p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("Expected frozen native BF16 weights and SDPA")
    return model, tok


def mapping10(arch, calibration, archived):
    layers, heads = SHAPE10[arch]
    scores = calibration["report"]["slot_scores"]["Proxy_NLGN_H16"]
    n = layers * heads * 2
    head_tables = calibration["tables"].copy()
    head_tables["Head_unconstrained"] = head_tables["Proxy_NLGN_H16"].copy()
    for family in ("Head_layer_balanced", "Head_pair_aligned", "Layer_NLGN"):
        head_tables[family] = {}
    if arch in archived:
        for name in ("Refined_b", "Layer_b"):
            head_tables[name] = {b: archived[arch][name][b] for b in BUDGET10}
    def ranked(indices):
        return sorted(indices, key=lambda i: (-scores[i], i))
    def make(picks):
        lut = [0] * n
        for i in picks:
            lut[i] = 3
        return lut
    groups = [list(range(i, i+heads)) for i in range(0, n, heads)]
    layer_groups = [ranked(range(i, i+2*heads)) for i in range(0, n, 2*heads)]
    pairs = []
    for group in groups:
        order = ranked(group)
        pairs.extend(zip(order[::2], order[1::2]))
    def group_key(g):
        return (-sum(scores[i] for i in g), min(g))
    if arch == "mistral":
        gold = calibration["report"]["delta_KLD_BF16_to_2g128"]
        head_tables["Head_gold"] = cal_table10(gold)
        gold_groups = sorted(groups, key=lambda g: (-statistics.mean(gold[i] for i in g), g[0]))
        head_tables["Layer_gold"] = {
            b: make(i for group in gold_groups[:lut.count(3)//heads] for i in group)
            for b,lut in head_tables["Head_gold"].items()
        }
    pairs.sort(key=group_key)
    groups.sort(key=group_key)
    for b in BUDGET10:
        k = round((float(b)-2.25)*n/2)
        head_tables["Head_pair_aligned"][b] = make(i for p in pairs[:k//2] for i in p)
        low, remainder = divmod(k, layers)
        marginal = sorted(range(layers), key=lambda l: (-scores[layer_groups[l][low]], l))
        extra = set(marginal[:remainder])
        head_tables["Head_layer_balanced"][b] = make(
            i for l, group in enumerate(layer_groups) for i in group[:low+int(l in extra)])
        head_tables["Layer_NLGN"][b] = make(i for g in groups[:math.ceil(k/heads)] for i in g)
    geometry = {}
    for family, rows in head_tables.items():
        geometry[family] = {}
        for b, lut in rows.items():
            k = round((float(b)-2.25)*n/2)
            if arch == "qwen" and b == "2.625" and family in ("Layer_NLGN", "Layer_b"):
                k = 44
            if len(lut) != n or not set(lut) <= {0, 3} or lut.count(3) != k:
                raise ValueError(f"Invalid table {arch}/{family}/{b}")
            per_group = [lut[i:i+heads].count(3) for i in range(0, n, heads)]
            counts = [a+c for a, c in zip(per_group[::2], per_group[1::2])]
            if family in ("Layer_NLGN", "Layer_b", "Layer_gold") and not set(per_group) <= {0, heads}:
                raise ValueError("Layer policy splits an identical-format KV group")
            if family == "Head_pair_aligned" and any(c%2 for c in per_group):
                raise ValueError("Pair alignment failed")
            if family == "Head_layer_balanced" and max(counts)-min(counts) > int(k%layers != 0):
                raise ValueError("Layer balance failed")
            size = [2*heads*4608 + c*4096 for c in counts]
            if sum(size) != (n*4608 + k*4096) or any(x%512 for x in size):
                raise ValueError("Invalid closed-page allocation")
            geometry[family][b] = dict(high_slots=k, actual_bpe=2.25 + 2*k/n,
                closed_page_B=sum(size), high_slots_by_layer=counts, min=min(counts), max=max(counts),
                std=statistics.pstdev(counts), max_over_mean_layer_bytes=max(size)/statistics.mean(size))
    return head_tables, geometry


def format_gate10(results):
    relative, em, drops, audit = {}, {}, {}, {}
    for arch in ARCH10[:2]:
        measured = results[arch]
        def names(fmt):
            return fmt+"/Proxy_NLGN_H16@3.000"
        strict, fake = names("BF16_32b"), names("FP32_fake")
        relative[arch] = {}
        em[arch] = {}
        for n in ("4096", "16384"):
            cells = measured["pg19"][n]["windows"]["1"]
            relative[arch][n] = cells[strict]["KLD"]["mean"]/cells[fake]["KLD"]["mean"]-1
        for label, row in measured["uuid_niah"].items():
            cells = row["policies"]
            em[arch][label] = 100*(cells[strict]["Exact_Match"]-cells[fake]["Exact_Match"])
        audit[arch] = measured["format_stats"]["max_abs_error"]
        if arch == "llama":
            for task in e08.C_TASKS:
                cells = measured["longbench"][task]["policies"]
                drops[task] = cells[fake]["score_pt"]-cells[strict]["score_pt"]
    flags = dict(pg19=all(v <= .02 for rows in relative.values() for v in rows.values()),
        uuid=all(v >= 0 for rows in em.values() for v in rows.values()),
        longbench=statistics.mean(drops.values()) <= .5,
        bit_exact=all(v == 0 for v in audit.values()))
    return dict(passed=all(flags.values()), checks=flags, relative_KLD_increase=relative,
        delta_Exact_Match_pt=em, llama_longbench_drop_pt=drops,
        llama_mean_longbench_drop_pt=statistics.mean(drops.values()), max_abs_error=audit)


def selected_results10(result, keep):
    """Project one measured grid into its assigned archive module."""
    def select(rows):
        return {name: value for name, value in rows.items() if keep(name)}
    return dict(pg19={n: {"windows": {w: select(p) for w, p in rows["windows"].items()}}
                      for n, rows in result["pg19"].items()},
                **{task: {k: {**v, "policies": select(v["policies"])} for k,v in result[task].items()}
                   for task in ("uuid_niah", "longbench")})


def repro10(result, old):
    errors = {}
    for n, row in result["pg19"].items():
        for family in ("Layer_b@3.000", "Refined_b@3.000"):
            x = row["windows"]["1"]["FP32_fake/"+family]
            y = old[n]["windows"]["1"][family]
            errors[n+"/"+family] = {m: max(abs(v-y[m][s]) for s,v in x[m].items())
                                     for m in ("KLD", "PPL")}
    return errors


def compare10(cd, comparator, candidate="Head_unconstrained@3.000"):
    pg, downstream, uuid, lb = {}, {}, {}, {}
    for arch, result in cd.items():
        for n, row in result["pg19"].items():
            for w, cells in row["windows"].items():
                ref = cells[comparator]["KLD"]["mean"]
                pg[f"{arch}/{n}/W{w}"] = 1-cells[candidate]["KLD"]["mean"]/ref
        for label, row in result["uuid_niah"].items():
            cells = row["policies"]
            delta = 100*(cells[candidate]["Exact_Match"]-cells[comparator]["Exact_Match"])
            uuid[f"{arch}/{label}"] = delta
            if row["gate"]["cliff_passed"]:
                downstream[f"{arch}/{label}"] = delta
        for task, row in result["longbench"].items():
            if row["gate"]["cliff_passed"]:
                cells = row["policies"]
                lb[f"{arch}/{task}"] = cells[candidate]["score_pt"]-cells[comparator]["score_pt"]
                downstream[f"{arch}/{task}"] = lb[f"{arch}/{task}"]
    return dict(pg19_relative_KLD_reduction=pg, mean_pg19_reduction=statistics.mean(pg.values()),
        uuid_delta_EM_pt=uuid, qualifying_longbench_delta_pt=lb, qualifying_downstream_delta_pt=downstream,
        mean_downstream_delta_pt=statistics.mean(downstream.values()) if downstream else None)


def verdict10(cal, ab, gate, cd, self_checks):
    summary = dict(format_gate=gate["checks"], all_four_self_checks_passed=all(self_checks.values()))
    h = "Proxy_NLGN_H16"
    ranks = {a: c["report"]["ranking"][h]["spearman"] for a,c in cal.items()}
    clocks = {a: c["report"]["calibration"][h]["end_to_end_seconds"] for a,c in cal.items()}
    mrr = {f"{a}/{n}/W{w}": cells["FP32_fake/"+h+"@3.000"]["MRR"]
           for a,r in ab.items() for n,row in r["pg19"].items() for w,cells in row["windows"].items()}
    q_mrr = {w: cells["FP32_fake/"+h+"@2.625"]["MRR"]
             for w,cells in ab["qwen"]["pg19"]["16384"]["windows"].items()}
    flags = dict(clock=len(clocks)==3 and all(v <= 60 for v in clocks.values()),
        clean_rank=len(ranks)==3 and all(v["joint"] >= .88 and min(v["K"],v["V"]) >= .82 for v in ranks.values()),
        qwen_2625_both=all(v >= .75 for v in q_mrr.values()), dual_mean_MRR=statistics.mean(mrr.values()) >= .95,
        format=gate["passed"])
    summary.update(spearman=ranks, end_to_end_seconds=clocks, Qwen_2625_16K_MRR=q_mrr,
                   dual_3000_MRR=mrr, dual_3000_mean_MRR=statistics.mean(mrr.values()), go_conditions=flags)
    if not gate["passed"]:
        summary.update(verdict="Pivot" if not gate["checks"]["pg19"] else "Inconclusive",
                       modules_C_D="held at module B fidelity gate", EXP11_unlocked=False)
        return summary
    if set(cd) != set(ARCH10):
        summary.update(verdict="Incomplete", EXP11_unlocked=False)
        return summary
    named = {c: compare10(cd, c) for c in ("KIVI_2g32_sink", "1st_Order_Taylor@3.000",
                                           "QuaRot_2g32@3.000", "QuaRot_3g128@3.250")}
    balanced = compare10(cd, "Layer_NLGN@3.000", "Head_layer_balanced@3.000")
    hotpot = balanced["qualifying_longbench_delta_pt"].get("llama/hotpotqa")
    summary["include_parallel_balanced_in_EXP11_if_unlocked"] = (
        balanced["mean_pg19_reduction"] >= .10 and hotpot is not None and hotpot >= 6)
    m = dict(mistral=cd["mistral"])
    layer, kivi = [compare10(m, ref) for ref in ("Layer_NLGN@3.000","KIVI_2g32_sink")]
    m_drops = {k: 100*(row["policies"]["BF16"]["Exact_Match"]-
                        row["policies"]["Head_unconstrained@3.000"]["Exact_Match"])
               for k,row in m["mistral"]["uuid_niah"].items()}
    reference_gates = {k:r["gate"]["bf16_sane"] for k,r in m["mistral"]["uuid_niah"].items()}
    reference_gates.update({k:r["gate"]["bf16_sanity_passed"] for k,r in m["mistral"]["longbench"].items()})
    measured = (set(m["mistral"]["pg19"]) == {"4096","16384"} and
                set(m["mistral"]["uuid_niah"]) == {"niah_4k","niah_16k"} and
                set(m["mistral"]["longbench"]) == set(e08.C_TASKS))
    summary.update(cross_family_comparisons=named, balanced_vs_layer=balanced, mistral_vs_layer=layer,
                   mistral_vs_KIVI=kivi, mistral_UUID_drop_vs_BF16_pt=m_drops,
                   mistral_all_Dev_slices_measured=measured, mistral_BF16_reference_sanity=reference_gates)
    flags.update(mistral_all_Dev=measured and all(reference_gates.values()),
                 mistral_pg19_all_4=min(layer["pg19_relative_KLD_reduction"].values()) >= .15,
                 mistral_uuid=max(m_drops.values()) <= 3,
                 mistral_cliffs=all(r["mean_downstream_delta_pt"] is not None and
                                   r["mean_downstream_delta_pt"] > 0 for r in (layer,kivi)),
                 beats_named_baselines=all(r["mean_pg19_reduction"] > 0 and
                     r["mean_downstream_delta_pt"] is not None and r["mean_downstream_delta_pt"] > 0
                     for c,r in named.items() if c != "QuaRot_3g128@3.250"))
    gains = layer["qualifying_downstream_delta_pt"]
    kill = layer["mean_pg19_reduction"] < .05 and bool(gains) and all(x <= 0 for x in gains.values())
    qr = named["QuaRot_2g32@3.000"]
    rotated_wins = (all(x < 0 for x in qr["pg19_relative_KLD_reduction"].values()) and
                    bool(qr["qualifying_downstream_delta_pt"]) and
                    all(x < 0 for x in qr["qualifying_downstream_delta_pt"].values()))
    gold = cd["mistral"]["gold_MRR"]
    pivot2 = gold["pivot_2"]["triggered"]
    go = summary["all_four_self_checks_passed"] and all(flags.values()) and not pivot2
    summary.update(verdict="Kill" if kill else "Go" if go else "Pivot" if rotated_wins or pivot2 else "Inconclusive",
                   EXP11_unlocked=go, fully_dominant_equal_byte_QuaRot=rotated_wins,
                   Mistral_gold_MRR=gold)
    return summary


def arguments10():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "cal", "B", "CD", "rotation", "archive"), default="all")
    parser.add_argument("--arch", nargs="+", choices=ARCH10, default=list(ARCH10))
    parser.add_argument("--work", type=Path, default=ROOT10/NAME10)
    parser.add_argument("--archive06", type=Path, default=ROOT10/e08.EXP06/"out")
    parser.add_argument("--archive07", type=Path)
    parser.add_argument("--archive08", type=Path, default=ROOT10/e08.NAME/"out")
    parser.add_argument("--archive09", type=Path, default=ROOT10/e09.NAME09/"out")
    parser.add_argument("--dev-index", type=Path)
    parser.add_argument("--mistral-path", type=Path, default=MISTRAL10)
    args = parser.parse_args()
    if args.archive07 is None:
        args.archive07 = Path(read10(args.archive09/"config.yaml")["tables"]["reference"]).parent
    if args.dev_index is None:
        args.dev_index = args.archive08.parent/"private"/"longbench_dev96_byte_offsets.json"
    return args


def check_precision10(arch, model, prefix, labels, private, log):
    path = private/f"rot-precision-{arch}.json"
    if path.is_file():
        result = read10(path)
    else:
        def prior_kld(name):
            p = private/f"{name}-{arch}.json"
            return read10(p)["rotated_unquantized_KLD"] if p.is_file() else None
        result = rotation_precision10(model, prefix, labels, known_fp32=prior_kld("rot-writeback"),
                                      known_online=prior_kld("rot"))
        independent = private/f"rotation-diagnostics-{arch}.json"
        if independent.is_file():
            variants = read10(independent)["rotated"]
            result["quarot_online_bf16_fast_kld"] = variants["fwht"]["native_full_to_rotated_full_KLD"]
        write10(path,result)
        log("quarot_unquantized_precision", arch=arch, **result)
    if not (result["hadamard_fp64_infinity_norm"] < 1e-12 and result["quarot_unquantized_fp64_kld"] < 1e-5):
        raise ValueError(f"{arch}: FP64 rotation equivalence failed: {result}")
    return result


def validate_model10(arch, model, tok, args, private, phase, log):
    cfg07, cfg08 = [read10(a/"config.yaml") for a in (args.archive07,args.archive08)]
    prepared, manifest = prepare_eval10(arch, tok, cfg07, cfg08, args.archive08.parent/"private",
            longbench_dev_index=args.dev_index if arch == "mistral" else None)
    cal = read10(private/f"cal-{arch}.json")
    state, geometry = mapping10(arch, cal, read10(args.archive07/"luts.json")["models"])
    if not e09.split_disjoint09(cal["coordinates"], cfg08):
        raise ValueError("Dev/Cal overlaps frozen Dev/Val")
    stats = {}
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    measured = evaluate10(arch, model, tok, prepared, state, phase, log, stats,
                          private/f"progress-{phase}-{arch}.json",
                          calibration=cal, config06_path=args.archive06/"config.yaml")
    if phase == "B":
        failed_lengths = []
        for n,row in measured["pg19"].items():
            cells = row["windows"]["1"]
            fake = cells["FP32_fake/Proxy_NLGN_H16@3.000"]["KLD"]["mean"]
            if cells["BF16_32b/Proxy_NLGN_H16@3.000"]["KLD"]["mean"] / fake - 1 > .02:
                failed_lengths.append(n)
        if failed_lengths:
            measured["mixed_metadata_pivot"] = format_pivot10(model, prepared, state, failed_lengths, stats)
    torch.cuda.synchronize()
    measured["format_stats"] = format_stats10(stats)
    log("evaluation", arch=arch, phase=phase, seconds=time.perf_counter()-start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), **measured["format_stats"])
    write10(private/f"manifest-{arch}.json", manifest)
    write10(private/f"{phase}-{arch}.json", measured)
    return measured


def run10(args, log):
    private = args.work/"private"
    stages = ("cal", "B", "rotation", "CD", "archive") if args.stage == "all" else (args.stage,)
    if args.stage != "archive":
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 4090":
            raise RuntimeError("Exactly one RTX 4090 must be visible")
        random.seed(42)
        torch.manual_seed(42)
    for stage in stages:
        if stage == "archive":
            archive10(args, private, log)
            continue
        if stage == "CD":
            gate = format_gate10({a:read10(private/f"B-{a}.json") for a in ARCH10[:2]})
            log("hardware_format_gate", **gate)
            if not gate["passed"]:
                continue
        for arch in args.arch:
            if stage == "B" and arch == "mistral":
                continue
            if (private/f"{stage}-{arch}.json").is_file():
                continue
            model, tok = load10(arch, args.mistral_path)
            if stage == "rotation":
                # Use only the first frozen PG-19 Dev/Val book for the numerical gate.
                cfg = read10(args.archive08/"config.yaml")["module_a"]
                if arch == "mistral":
                    paths = read10(args.archive07/"config.yaml")["input_paths"]
                    books = [Path(paths[k]) for k in ("frozen_pg19_books","additional_pg19_books")]
                    ids = _book_slice10(tok, cfg["samples"][0], books, 16384)
                    prefix, labels = ids[-4096:-256], ids[-256:]
                else:
                    record = read10(cfg["frozen_native_token_inputs"][arch])["sets"]["pg19_16k"][0]
                    prefix, labels = record[1][-3840:], record[3]
                check_precision10(arch,model,prefix,labels,private,log)
            elif stage == "cal":
                result = calibrate10(arch, model, tok, read10(args.archive06/"config.yaml"),
                                     read10(args.archive06/"metrics.json"), log)
                write10(private/f"cal-{arch}.json", result)
            else:
                validate_model10(arch, model, tok, args, private, stage, log)
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()


def config10(args, manifests, cal):
    cfg08 = read10(args.archive08/"config.yaml")
    paths07 = read10(args.archive07/"config.yaml")["input_paths"]
    return dict(experiment=NAME10, seed=42, dtype="torch.bfloat16", attention="sdpa", weights_frozen=True,
        page_tokens=128, test_split_touched=False, gpu="one RTX 4090 24GB", target_seconds=9000,
        environment=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda),
        models={a:dict(name=("mistralai/Mistral-7B-Instruct-v0.3" if a=="mistral" else e08.prior.NAMES[a]),
            path=str(args.mistral_path if a=="mistral" else e08.prior.PATHS[a]),
            shape=[SHAPE10[a][0],2,SHAPE10[a][1]], head_dim=128, GQA=7 if a=="qwen" else 4) for a in ARCH10},
        mistral_revision=REV10, archives={f"EXP-{i:02d}":str(getattr(args,f"archive{i:02d}")) for i in (6,7,8,9)},
        D_cal={a:c["coordinates"] for a,c in cal.items()}, Dev_Val=manifests,
        longbench_dev_row_index=str(args.dev_index),
        D_cal_protocol=dict(n=16,tokens=4096,add_special_tokens=False,prefix=3840,suffix_inputs=255,
            corpus=read10(args.archive06/"config.yaml")["data_source"],
            control_interval=[128,3712],qwen="frozen native start_token",
            llama_mistral="native tokenization from frozen source_character_start",
            quantizer="EXP-09 FP32_fake, C0",calibration_formula="L2_nl_gn_seq_R8",
            hybrid="replace 16 highest L1_resid_rel slots by exact BF16-anchored KL in nat; no scaling",
            probes="seed 42, EXP-09 Rademacher, R4 independently timed with the matching probe subset",
            timing="resident model, includes native tokenization, synchronized estimator, 3 LUTs and H16 replays",
            gold="all slots, 16 books, exact 255-position KL(BF16||slot C0); outside proxy clock",
            taylor="clean 255-target NLL backward; per-book absolute slot inner product, then mean over books"),
        validation=dict(PG19={"4096":16,"16384":16},W=[1,4],UUID={"4096":32,"16384":16},
            PG19_book_roots=[paths07[k] for k in ("frozen_pg19_books","additional_pg19_books")],
            UUID_text=dict(needle=e08.B_NEEDLE08,query=e08.B_QUERY08),
            UUID_tiers="EXP-08 frozen effective tiers for Qwen/Llama; Mistral 4K=28, 16K=62 then 28 if BF16 EM <0.90",
            UUID_assignment=cfg08["module_b"]["llama"]["assignment"],
            UUID_cliff="BF16 EM >= 0.90 and drop to uniform 2g128 >= 5 points; all UUID cells measured",
            LongBench={t:32 for t in e08.C_TASKS}, LongBench_gate="EXP-08 BF16 sanity and >=5 pt uniform gap",
            LongBench_BF16_floor_pt=e08.C_SANITY, LongBench_templates=cfg08["module_c"]["templates"],
            two_stage=cfg08["two_stage"],decode=cfg08["decode"],QA="native chat with question in stage 2",
            repobench_p="raw continuation; EXP-08 truncation; no chat template"),
        formats=dict(FP32_fake="2 x FP32 affine parameters, 64 physical metadata bits/group, historical",
            BF16_32b="scale_bf16 then min_bf16, little-endian, round before code assignment and dequantization",
            FP16_32b="scale_fp16 then min_fp16; count rounded zero scales and floor at 2^-24",
            affine="clamp scale at 1e-8 before casting; nearest-even saturated affine code; BF16 reconstruction",
            quantization_axes="K channel-wise, V token-wise; rotate-domain 2g32 K comparison on 4K Dev W=1",
            SoA=dict(low_code_B=4096,high_code_B=8192,meta_B=512,alignment_B=512),
            AoS=dict(low_sectors=9,high_sectors=17,sector_B=512)),
        maps=dict(slot_order="layer,K then V,KV head",encodings={"0":"2g128","3":"4g128"},
            tie_break="descending score, ascending flat slot index",source="frozen Proxy_NLGN_H16",
            pair="sort within layer and K/V, pair consecutive heads, select pairs by score sum",
            balanced="per-layer floor(k/L), assign extra slots by next marginal score",
            Layer_NLGN="mean of H16 scores for the same layer and K/V, entire group selected",
            qwen_2625="user-approved: Layer_NLGN and EXP-07 Layer_b 44 high slots, actual 2.642857142857; heads 42",
            head_high_slot_counts={a:[round((float(b)-2.25)*2*l*h/2) for b in BUDGET10] for a,(l,h) in SHAPE10.items()}),
        mistral_gold=dict(source="512 BF16-anchor single-slot D_cal KL values, zero search",budgets=list(BUDGET10),
            Head_gold="global largest k individual clean KL values",
            Layer_gold="rank layer x K/V groups by mean clean KL, upgrade all eight heads per selected group",
            metric="(KLD_Layer_gold - KLD_proxy) / (KLD_Layer_gold - KLD_Head_gold)",
            aggregation="four PG-19 context/window cells, arithmetic mean over strictly positive denominators",
            Pivot_2="a mean MRR <0.75 at 2.625 or 3.000 and a slot outside L1 Top-16 with clean KL >=1e-4 nat and >=5 x R8",
            repair="independent R8 plus exact BF16 replays of L1 Top-24; measure inclusive 60 s limit"),
        QuaRot=dict(matrix="normalized Sylvester H128",
            implementation="user-approved FP32 rotation-domain quantization and inverse-rotation writeback",
            K="post-RoPE, rotate over head_dim", V="rotate over head_dim",metadata="BF16_32b",
            unquantized_self_check="FP64 H128 and transpose, BF16 cache writeback and native SDPA; KLD <1e-5, H infinity residual <1e-12",
            auxiliary_precision_diagnostics="FP32 no-quant writeback and BF16 online transformation are measured separately",
            reconstruction="unpack rotated values to FP32, multiply by H transpose, cast to native BF16 once",
            attention="original BF16 Q, native BF16 SDPA with reconstructed K/V, native output projection",
            charged_storage="rotation-domain codewords and metadata; native BF16 writeback is the simulator interface",
            k_2g32="select lower 4K W1 Dev KLD",page0_and_tail="preserve original native BF16",
            formats={"2g32":3.0,"3g128":3.25}),
        batching="PG-19 single book; UUID/LongBench single prompt, policies batched 2 up to 8192 tokens and 1 above",
        fp16_zero_scale_count="cumulative groups encountered by actual pack calls before fp16 underflow guard",
        aggregation="equal weight across measured PG cells; across BF16-sane qualifying downstream slices in points",
        go_thresholds=dict(clock_s=60,joint_rho=.88,K_V_rho=.82,Qwen_2625_MRR=.75,dual_3bpe_mean_MRR=.95,
            BF16_32b_KLD_increase=.02,UUID_EM_drop=0,llama_LB_drop_pt=.5,Mistral_KLD_reduction=.15,
            Mistral_UUID_drop_pt=3,balanced_KLD_reduction=.10,balanced_hotpot_gain_pt=6))


def cal_books10(arch, tok, coordinates, source_dir):
    # EXP-06 Qwen starts in the original token stream. Both other models
    # tokenize the frozen source-character suffix with their own vocabulary.
    token_arch = "llama" if arch == "mistral" else arch
    return e09.cal_tokens09(token_arch, tok, coordinates, source_dir)


def cal_table10(values):
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    tables = {}
    for budget, k in zip(("2.625", "3.000", "3.250"),
                         (len(values)*3//16, len(values)*3//8, len(values)//2)):
        lut = [0]*len(values)
        for slot in order[:k]:
            lut[slot] = 3
        tables[budget] = lut
    return tables


def cal_ranks10(values, gold, heads):
    rho, overlap = {}, {}
    for name, mode in (("joint", None), ("K", 0), ("V", 1)):
        indices = [i for i in range(len(gold)) if mode is None or i//heads%2 == mode]
        rho[name] = e09.rho09([values[i] for i in indices], [gold[i] for i in indices])
    truth = cal_table10(gold)
    for b, selected in cal_table10(values).items():
        picks = [i for i, c in enumerate(selected) if c == 3]
        target = [i for i, c in enumerate(truth[b]) if c == 3]
        overlap[b] = dict(K=sum(i//heads%2 == 0 for i in picks), V=sum(i//heads%2 for i in picks),
                          gold_K=sum(i//heads%2 == 0 for i in target), gold_V=sum(i//heads%2 for i in target),
                          top_k_overlap=len(set(picks).intersection(target))/len(target))
    return dict(spearman=rho, budgets=overlap)


def missed_cliffs10(report):
    top16 = set(report["top16_slots"])
    seq = report["slot_scores"]["L2_nl_gn_seq_R8"]
    gold = report["delta_KLD_BF16_to_2g128"]
    return [dict(slot=i, clean_KLD=x, seq_KLD=seq[i]) for i,x in enumerate(gold)
            if i not in top16 and x >= 1e-4 and x >= 5*seq[i]]


def calibrate_h24_10(model, tok, cfg06, log):
    coords = e09.cal_coordinates09(cfg06)
    torch.cuda.synchronize(model.device)
    torch.cuda.reset_peak_memory_stats(model.device)
    start = time.perf_counter()
    ids = cal_books10("mistral", tok, coords, cfg06["data_source"])
    input_seconds = time.perf_counter() - start
    l1, seq = cal_seq10(model, ids, 8)
    top = sorted(range(len(l1)), key=lambda i: (-l1[i], i))[:24]
    torch.cuda.synchronize(model.device)
    t24 = time.perf_counter()
    exact, _ = cal_exact10(model, ids, top)
    torch.cuda.synchronize(model.device)
    replay_seconds = time.perf_counter() - t24
    for i in top:
        seq[i] = exact[i]
    tables = cal_table10(seq)
    torch.cuda.synchronize(model.device)
    timing = dict(end_to_end_seconds=time.perf_counter()-start, input_seconds=input_seconds,
                  top24_forward_seconds=replay_seconds, probes=8, top24_slots=top,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device))
    if not all(map(math.isfinite, seq)):
        raise ArithmeticError("Nonfinite Mistral repaired calibration score")
    log("calibration_gpu", arch="mistral", mode="Proxy_NLGN_H24", **timing)
    return dict(slot_scores=seq, tables=tables, calibration=timing)


@torch.no_grad()
def cal_local10(data, grads, weight):
    # Reuse the EXP-09 grouped-query/RoPE layout and nonlinear softmax
    # perturbations. The L1 score uses the same delta_x as NL-GN.
    q = e09._query09(data)
    h, g, t, d = q.shape
    keys, values = data["k"], data["v"]
    prefix = keys.shape[1] - t
    if (prefix, t, d) != (3840, 255, 128):
        raise ValueError(f"Unexpected calibration dimensions {(prefix, t, d)}")
    lo, hi = 128, prefix-128
    qflat = q.flatten(1, 2).float()
    logits = torch.bmm(qflat, keys.transpose(1, 2).float()).view(h, g, t, -1)
    logits.mul_(d**-0.5)
    positions = torch.arange(t, device=q.device)
    future = positions[None, :] > positions[:, None]
    logits[..., prefix:].masked_fill_(future, -torch.inf)
    prob = logits.softmax(-1)
    k2 = e09._quant_ctrl09(keys, 0, lo, hi)
    changed = torch.bmm(qflat, k2.float().transpose(1, 2)).mul_(d**-0.5)
    logits[..., lo:hi] = changed.view(h, g, t, hi-lo)
    del changed, k2
    delta_prob = logits.softmax(-1).sub_(prob)
    del logits
    delta_k = torch.bmm(delta_prob.flatten(1, 2), values.float())
    del delta_prob
    delta_v = torch.bmm(prob[..., lo:hi].reshape(h, g*t, hi-lo),
                        e09._quant_ctrl09(values, 1, lo, hi).float()-values[:, lo:hi].float())
    del prob
    attention_delta = torch.stack((delta_k, delta_v)).view(2, h, g, t, d)
    inputs = attention_delta.transpose(2, 3).reshape(2, h, t, g*d)
    blocks = weight.reshape(-1, h, g*d).permute(1, 2, 0).float()
    dx = torch.stack([torch.bmm(inputs[kv], blocks) for kv in range(2)])
    reference = data["post_attention_residual"][0].float().square().sum(-1)
    l1 = (dx.square().sum(-1) / reference.clamp_min(1e-30)).mean(-1)
    adjoints = torch.stack(grads).float()
    projected = torch.bmm(dx.flatten(0, 1).transpose(0, 1), adjoints.permute(1, 2, 0))
    seq = projected.sum(0).square().mean(-1).view(2, h) / (2*t)
    return l1, seq


@torch.inference_mode(False)
def cal_seq10(model, tokens, r):
    device = model.device
    generator = torch.Generator(device=device).manual_seed(42)
    layers = model.model.layers
    shape = (len(layers), 2, model.config.num_key_value_heads)
    l1 = torch.zeros(shape, dtype=torch.float64, device=device)
    seq = torch.zeros_like(l1)
    for ids in tokens:
        prefix, suffix = (torch.tensor([s], device=device) for s in (ids[:3840], ids[3840:-1]))
        captures, logits, _ = e09._capture_suffix09(model, prefix, suffix, True, False)
        injections = [data.pop("injection") for data in captures]
        grads = [[] for _ in layers]
        probability = logits.detach().softmax(-1)
        root = probability.sqrt()
        rng_start = generator.get_offset()
        for probe in range(r):
            noise = e09._probe09(probability, root, generator)
            adjoints = torch.autograd.grad(logits, injections, grad_outputs=noise, retain_graph=probe+1 < r)
            for row, gradient in zip(grads, adjoints):
                row.append(gradient[0].detach())
        # Preserve the EXP-09 R4 subset of R8 on every book, including books
        # after the first. Skip the four unused CUDA Philox blocks of draws.
        if r == 4:
            rng_end = generator.get_offset()
            generator.set_offset(rng_end + rng_end-rng_start)
        del probability, root, logits, injections, adjoints, gradient, noise
        for i, capture in enumerate(captures):
            a, b = cal_local10(capture, grads[i], layers[i].self_attn.o_proj.weight)
            l1[i].add_(a)
            seq[i].add_(b)
        del captures, capture, grads
    return [x.div_(len(tokens)).flatten().tolist() for x in (l1, seq)]


@torch.inference_mode(False)
def cal_taylor10(model, tokens):
    # Per-book CE is the NLL mean over the 255 predicted suffix targets. The
    # slot inner product covers the entire controllable pool of that book.
    shape = (len(model.model.layers), 2, model.config.num_key_value_heads)
    total = torch.zeros(shape, dtype=torch.float64, device=model.device)
    for ids in tokens:
        row = torch.tensor([ids], device=model.device)
        with torch.no_grad():
            original = model.model(input_ids=row[:, :3840], use_cache=True).past_key_values
        leaves = [(layer.keys.detach().requires_grad_(), layer.values.detach().requires_grad_())
                  for layer in original.layers]
        del original
        with torch.enable_grad():
            hidden = model.model(input_ids=row[:, 3840:-1], past_key_values=DynamicCache(leaves),
                                 use_cache=True).last_hidden_state
            ce = F.cross_entropy(model.lm_head(hidden)[0].float(), row[0, 3841:])
            ordered = [x for pair in leaves for x in pair]
            gradients = torch.autograd.grad(ce, ordered)
        del ce, hidden
        with torch.no_grad():
            for index, (raw, grad) in enumerate(zip(ordered, gradients)):
                l, kv = divmod(index, 2)
                ctrl = raw[0, :, 128:3712].float()
                error = e09._quant_ctrl09(raw[0], kv, 128, 3712).float()-ctrl
                dot = (grad[0, :, 128:3712].float()*error).sum((1, 2)).abs()
                total[l, kv].add_(dot)
        del gradients, leaves, ordered, raw, grad, ctrl, error
    return total.div_(len(tokens)).flatten().tolist()


@torch.inference_mode()
def cal_exact10(model, tokens, selected, check=False):
    # For a single downgraded slot only layers >= its layer need replay.
    # Recreate the same cache for every replay; DynamicCache.update appends
    # suffix tokens into new tensors and leaves the prefix tensors reusable.
    layers = model.model.layers
    heads = model.config.num_key_value_heads
    by_slot = {i: 0.0 for i in selected}
    max_error = None
    for book, ids in enumerate(tokens):
        x = torch.tensor([ids], device=model.device)
        suffix = x[:, 3840:-1]
        pre = model.model(input_ids=x[:, :3840], use_cache=True).past_key_values
        pairs = [(l.keys, l.values) for l in pre.layers]
        del pre
        inputs = []

        def save_inputs(layer, args, kwargs):
            inputs.append((args[0], {k: v for k, v in kwargs.items() if k != "past_key_values"}))

        hooks = [layer.register_forward_pre_hook(save_inputs, with_kwargs=True) for layer in layers]
        try:
            native = model.model(input_ids=suffix, past_key_values=DynamicCache(pairs),
                                 use_cache=True).last_hidden_state
        finally:
            for hook in hooks:
                hook.remove()
        reference = model.lm_head(native)[0].float().log_softmax(-1)
        prob = reference.exp()
        del native
        for slot in selected:
            layer, inner = divmod(slot, 2*heads)
            kv, head = divmod(inner, heads)
            raw = pairs[layer][kv][0, head:head+1]
            ctrl = raw[:, 128:3712]
            original = ctrl.clone()
            ctrl.copy_(e09._quant_ctrl09(raw, kv, 128, 3712))
            past = DynamicCache(pairs)
            hidden = inputs[layer][0]
            for i in range(layer, len(layers)):
                hidden = layers[i](hidden, past_key_values=past, **inputs[i][1])
            logits = model.lm_head(model.model.norm(hidden))[0].float()
            # Mathematically identical to KL(p||q); the nonnegative expression
            # avoids cancellation of first-order terms for near-identical heads.
            diff = logits.log_softmax(-1).sub_(reference)
            loss = ((torch.expm1(diff)-diff)*prob).sum(-1).mean().item()
            if check and book == 0 and slot in (selected[0], selected[len(selected)//2], selected[-1]):
                direct = model.model(input_ids=suffix, past_key_values=DynamicCache(pairs),
                                     use_cache=True).last_hidden_state
                err = (model.lm_head(direct)[0].float()-logits).abs().amax().item()
                max_error = max(err, max_error or 0.0)
                del direct
            if not math.isfinite(loss) or loss < 0:
                raise ArithmeticError(f"Invalid BF16-anchor KL for slot {slot}: {loss}")
            by_slot[slot] += loss
            ctrl.copy_(original)
            del past, hidden, diff, logits, raw, ctrl, original
        del inputs, prob, reference, pairs
    return {i: x/len(tokens) for i, x in by_slot.items()}, max_error


def sparse_v10(heads, gold, scores, lut):
    rows = []
    for layer in range(len(lut)//(2*heads)):
        start = (2*layer+1)*heads
        slots = range(start, start+heads)
        chosen = [i for i in slots if lut[i] == 3]
        other = [i for i in slots if lut[i] == 0]
        if not chosen or not other:
            continue
        series = {"BF16_anchor_KLD": gold, **scores}
        features = {name: dict(selected_median=statistics.median(values[i] for i in chosen),
                               other_median=statistics.median(values[i] for i in other))
                    for name, values in series.items()}
        rows.append(dict(layer=layer, selected_V_heads=[i-start for i in chosen],
                         other_V_heads=[i-start for i in other], features=features))
    return rows


def calibrate10(arch, model, tok, cfg06, metrics06, log):
    coords = e09.cal_coordinates09(cfg06)
    heads, layers = model.config.num_key_value_heads, len(model.model.layers)
    n = 2*heads*layers
    timers, scores, tables = {}, {}, {}

    def start():
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
        return time.perf_counter()

    def timing(key, since, **extra):
        torch.cuda.synchronize(model.device)
        timers[key] = dict(end_to_end_seconds=time.perf_counter()-since,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device), **extra)
        log("calibration_gpu", arch=arch, mode=key, **timers[key])

    for r in (4, 8):
        since = start()
        ids = cal_books10(arch, tok, coords, cfg06["data_source"])
        input_seconds = time.perf_counter()-since
        l1, seq = cal_seq10(model, ids, r)
        key = f"L2_nl_gn_seq_R{r}"
        scores[key] = seq
        tables[key] = cal_table10(seq)
        timing(key, since, input_seconds=input_seconds, probes=r)
        if r == 8:
            scores["L1_resid_rel"] = l1
            top = sorted(range(n), key=lambda i: (-l1[i], i))[:16]
            t16 = time.perf_counter()
            exact, _ = cal_exact10(model, ids, top)
            torch.cuda.synchronize(model.device)
            seconds16 = time.perf_counter()-t16
            hybrid = list(seq)
            for i in top:
                hybrid[i] = exact[i]
            scores["Proxy_NLGN_H16"] = hybrid
            tables["Proxy_NLGN_H16"] = cal_table10(hybrid)
            timing("Proxy_NLGN_H16", since, input_seconds=input_seconds, probes=r,
                   top16_forward_seconds=seconds16, top16_slots=top)
    tables["L1_resid_rel"] = cal_table10(l1)
    tables["Proxy_NLGN_seq"] = tables["L2_nl_gn_seq_R8"]
    since = start()
    ids = cal_books10(arch, tok, coords, cfg06["data_source"])
    input_seconds = time.perf_counter()-since
    taylor = cal_taylor10(model, ids)
    scores["1st_Order_Taylor"] = taylor
    tables["1st_Order_Taylor"] = cal_table10(taylor)
    timing("1st_Order_Taylor", since, input_seconds=input_seconds)
    since = start()
    measured, replay_error = cal_exact10(model, ids, list(range(n)), check=True)
    gold = [measured[i] for i in range(n)]
    timing("clean_gold", since, replay_max_abs_logit_error=replay_error)
    if replay_error is None or replay_error >= 1e-5:
        raise ValueError(f"{arch} layer replay differs from direct BF16 suffix forward: {replay_error}")
    if any(not all(map(math.isfinite, values)) for values in scores.values()):
        raise ArithmeticError(f"Nonfinite calibration scores for {arch}")
    ranking = {k: cal_ranks10(v, gold, heads) for k, v in scores.items()}
    report = dict(delta_KLD_BF16_to_2g128=gold, slot_scores=scores, ranking=ranking,
                  top16_slots=top, calibration=timers,
                  proxy_nlgn_seq_formula="L2_nl_gn_seq_R8")
    if arch == "mistral":
        report["sparse_V_within_layer_at_3.000"] = sparse_v10(heads, gold, scores, tables["Proxy_NLGN_H16"]["3.000"])
    else:
        historical, _ = e09.gold09(metrics06, arch)
        # EXP-06 includes the first unchanged prefix prediction (256 slots).
        aligned = [v*256/255 for v in historical]
        differences = [a-b for a, b in zip(aligned, gold)]
        report["all_4g128_anchor_comparison"] = dict(
            EXP06_delta_KLD_raw=historical, numerator_alignment_factor=256/255,
            EXP06_minus_clean_mean_nat=statistics.mean(differences),
            EXP06_minus_clean_median_nat=statistics.median(differences),
            EXP06_negative_slot_count=sum(x<0 for x in historical),
            EXP06_vs_clean=cal_ranks10(aligned, gold, heads),
            score_vs_EXP06_spearman={k: cal_ranks10(v, aligned, heads)["spearman"] for k,v in scores.items()})
    return dict(report=report, tables=tables, coordinates=coords,
                diagnostics=dict(replay_max_abs_logit_error=replay_error, calibration=timers))


_FORMAT_DTYPES10 = {
    "BF16_32b": (torch.bfloat16, torch.bfloat16),
    "FP16_32b": (torch.float16, torch.float16),
    "FP16scale_BF16min_32b": (torch.float16, torch.bfloat16),
}


def _pack_codes10(codes, bits):
    """Little-endian codewords, token-major within each head-page."""
    elements = 8 if bits == 3 else 8 // bits
    v = codes.reshape(*codes.shape[:-2], -1, elements).unbind(-1)
    if bits == 2:
        return v[0] | (v[1] << 2) | (v[2] << 4) | (v[3] << 6)
    if bits == 4:
        return v[0] | (v[1] << 4)
    if bits != 3:
        raise ValueError(f"unsupported code width {bits}")
    octets = (v[0] | (v[1] << 3) | (v[2] << 6),
              (v[2] >> 2) | (v[3] << 1) | (v[4] << 4) | (v[5] << 7),
              (v[5] >> 1) | (v[6] << 2) | (v[7] << 5))
    return torch.stack(octets, -1).flatten(-2)


def _unpack_codes10(stream, bits):
    if bits in (2, 4):
        mask = (1 << bits) - 1
        values = tuple((stream >> offset) & mask for offset in range(0, 8, bits))
    elif bits == 3:
        a, b, c = stream.unflatten(-1, (-1, 3)).unbind(-1)
        values = (a & 7, (a >> 3) & 7, (a >> 6) | ((b & 1) << 2),
                  (b >> 1) & 7, (b >> 4) & 7, (b >> 7) | ((c & 3) << 1),
                  (c >> 2) & 7, c >> 5)
    else:
        raise ValueError(f"unsupported code width {bits}")
    return torch.stack(values, -1).reshape(*stream.shape[:-1], 128, 128)


def _group_pages10(x, group, axis):
    if x.shape[-2:] != (128, 128) or group not in (32, 64, 128):
        raise ValueError("expected whole 128-token, 128-channel pages")
    if axis == "channel":
        x = x.transpose(-1, -2)
    elif axis != "token":
        raise ValueError(f"unsupported quantization axis {axis}")
    return x.reshape(*x.shape[:-2], -1, group)


def _ungroup_pages10(x, axis):
    pages = x.reshape(*x.shape[:-2], 128, 128)
    return pages.transpose(-1, -2) if axis == "channel" else pages


def _pack_pages10(x, bits, group, axis, fmt, stats):
    if sys.byteorder != "little":
        raise RuntimeError("hardware metadata serialization requires a little-endian host")
    sdtype, mdtype = _FORMAT_DTYPES10[fmt]
    values = _group_pages10(x, group, axis).float()
    lo = values.amin(-1)
    scale = ((values.amax(-1) - lo) / ((1 << bits) - 1)).clamp_min(1e-8).to(sdtype)
    lo = lo.to(mdtype)
    if sdtype == torch.float16:
        if stats is not None:
            count = (scale == 0).sum()
            stats["fp16_zero_scale_group_count"] = stats.get("fp16_zero_scale_group_count", 0) + count
        scale = scale.clamp_min(2.0 ** -24)
    q = ((values - lo.float().unsqueeze(-1)) / scale.float().unsqueeze(-1)).round()
    q = _ungroup_pages10(q.clamp_(0, (1 << bits) - 1).to(torch.uint8), axis)
    words = torch.stack((scale.contiguous().view(torch.int16), lo.contiguous().view(torch.int16)), -1)
    meta = words.contiguous().view(torch.uint8).flatten(-2)
    return _pack_codes10(q, bits), meta


def _unpack_pages10(stream, meta, bits, group, axis, fmt, dtype=torch.bfloat16):
    sdtype, mdtype = _FORMAT_DTYPES10[fmt]
    if stream.dtype != torch.uint8 or meta.dtype != torch.uint8:
        raise TypeError("wire buffers must be uint8")
    if stream.size(-1) != 2048 * bits or meta.size(-1) != 65536 // group:
        raise ValueError("incorrect codeword or metadata page byte count")
    words = meta.contiguous().view(torch.int16).unflatten(-1, (-1, 2))
    s, m = words.unbind(-1)
    scale = s.contiguous().view(sdtype).float().unsqueeze(-1)
    lower = m.contiguous().view(mdtype).float().unsqueeze(-1)
    q = _group_pages10(_unpack_codes10(stream, bits), group, axis)
    return _ungroup_pages10((q.float() * scale + lower).to(dtype), axis)


def _fake_pages10(x, bits, group, axis, fmt, dtype=torch.bfloat16):
    # Floating reference; independent of code packing, metadata serialization and unpacking.
    values = _group_pages10(x, group, axis).float()
    upper = (1 << bits) - 1
    lo = values.amin(-1, keepdim=True)
    scale = ((values.amax(-1, keepdim=True) - lo) / upper).clamp_min(1e-8)
    if fmt != "FP32_fake":
        sdtype, mdtype = _FORMAT_DTYPES10[fmt]
        lo = lo.to(mdtype).float()
        scale = scale.to(sdtype).float()
        if sdtype == torch.float16:
            scale = scale.clamp_min(2.0 ** -24)
    codes = ((values - lo) / scale).round().clamp(0, upper)
    return _ungroup_pages10((codes * scale + lo).to(dtype), axis)


def format_pages10(x, bits, group, axis, fmt, stats=None, audit=False, dtype=torch.bfloat16):
    if fmt == "FP32_fake":
        return _fake_pages10(x, bits, group, axis, fmt, dtype)
    stream, metadata = _pack_pages10(x, bits, group, axis, fmt, stats)
    restored = _unpack_pages10(stream, metadata, bits, group, axis, fmt, dtype)
    if audit:
        if stats is None or fmt != "BF16_32b":
            raise ValueError("bit-exact book audit requires BF16_32b and a statistics sink")
        reference = _fake_pages10(x, bits, group, axis, fmt, dtype)
        err = (restored.float() - reference.float()).abs().amax()
        stats["max_abs_error"] = torch.maximum(stats.get("max_abs_error", err), err)
        key = f"audited_{bits}bit_head_pages"
        stats[key] = stats.get(key, 0) + stream.numel() // stream.size(-1)
    return restored


def format_stats10(stats):
    return {k: v.item() if torch.is_tensor(v) else v for k, v in stats.items()}


def _rotate10(x):
    """Normalized symmetric H128, with FP32 butterfly arithmetic in both directions."""
    if x.size(-1) != 128:
        raise ValueError("expected 128-channel heads")
    flat = x.reshape(-1, 128).float()
    for width in (1, 2, 4, 8, 16, 32, 64):
        a, b = flat.reshape(-1, 2, width).unbind(-2)
        flat = torch.stack((a + b, a - b), dim=-2).reshape(-1, 128)
    return (flat * (128 ** -0.5)).reshape_as(x)


def format_cache10(base, policy, pool_end, stats=None, audit=False):
    """Encode sealed pages and restore them to the native attention basis."""
    state = policy.get("state")
    rotation = policy.get("rotation")
    if state is None and not rotation:
        return tuple(base)
    if rotation not in (None, "2g32", "3g128", "unquantized"):
        raise ValueError(f"unsupported rotated format {rotation}")
    start = 128 if policy.get("sink", True) else 0
    if not 0 <= pool_end <= base[0][0].size(2) or pool_end % 128:
        raise ValueError("incomplete sealed page")
    fmt = policy.get("fmt", "BF16_32b")
    formats = ((2, 128), (2, 64), (2, 32), (4, 128))
    output = []
    for layer, pair in enumerate(base):
        converted = []
        for kv, raw in enumerate(pair):
            if raw.dtype != torch.bfloat16 or raw.ndim != 4 or raw.size(-1) != 128:
                raise ValueError("expected native BF16 [batch,heads,time,128] cache")
            dest = raw.clone()
            if pool_end > start:
                heads = raw.size(1)
                axis = "token" if kv else policy.get("k_axis", "channel")
                if rotation:
                    pages = raw[:, :, start:pool_end].unflatten(2, (-1, 128))
                    rotated = _rotate10(pages)
                    if rotation != "unquantized":
                        bits, group = (2, 32) if rotation == "2g32" else (3, 128)
                        rotated = format_pages10(rotated, bits, group, axis, fmt, stats, audit, torch.float32)
                    dest[:, :, start:pool_end].copy_(_rotate10(rotated).flatten(2, 3))
                    del rotated
                else:
                    offset = (layer * 2 + kv) * heads
                    codes = state[offset:offset + heads]
                    for code in sorted(set(codes)):
                        idx = [i for i, c in enumerate(codes) if c == code]
                        pages = raw[:, idx, start:pool_end].unflatten(2, (-1, 128))
                        bits, group = formats[code]
                        decoded = format_pages10(pages, bits, group, axis, fmt, stats, audit)
                        dest[:, idx, start:pool_end] = decoded.flatten(2, 3)
            converted.append(dest)
        output.append(tuple(converted))
    return tuple(output)


@torch.inference_mode()
def rotation_equivalence10(model, prefix, labels):
    """Run both suffix forwards from the same native prefill, with W=1 as in the 4K Dev table."""
    if len(prefix) != 3840 or len(labels) != 256:
        raise ValueError("expected one 4K PG-19 book")
    ids = torch.as_tensor([prefix], device=model.device)
    out = model.model(input_ids=ids, use_cache=True)
    base = e08.cache_pairs(out.past_key_values)
    first = model.lm_head(out.last_hidden_state[:, -1]).float()
    del out
    restored = format_cache10(base, dict(rotation="unquantized", sink=True), len(prefix) - 128)
    native = e08.e07._m2_lprobs(model, base, first, [], labels, model.device)
    rotated = e08.e07._m2_lprobs(model, restored, first, [], labels, model.device)
    h = _rotate10(torch.eye(128, dtype=torch.float32, device=model.device)).double()
    identity = torch.eye(128, device=h.device, dtype=h.dtype)
    err = torch.linalg.matrix_norm(h @ h.T - identity, ord=float("inf")).item()
    kld = (native.exp() * (native - rotated)).sum(-1).mean().item()
    return dict(hadamard_infinity_norm=err, rotated_unquantized_KLD=kld)


def _online_rotation_kl10(model, prefix, labels, h):
    """Historical full-sequence BF16 SDPA with post-RoPE Q/K and V in the rotated basis."""
    import inspect
    from contextlib import ExitStack
    from unittest.mock import patch

    ids = torch.as_tensor([list(prefix) + list(labels[:-1])], device=model.device)
    layers = [layer.self_attn for layer in model.model.layers]
    module = inspect.getmodule(type(layers[0]))
    native_rope = module.apply_rotary_pos_emb

    def rotate(x):
        return (x.reshape(-1, 128).float() @ h).reshape_as(x).to(x.dtype)

    def post_rope(*args, **kwargs):
        q, k = native_rope(*args, **kwargs)
        return rotate(q), rotate(k)

    def distribution():
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        return model.lm_head(hidden[:, -len(labels):]).float().log_softmax(-1)

    native = distribution()
    with ExitStack() as stack:
        stack.enter_context(patch.object(module, "apply_rotary_pos_emb", post_rope))
        for attn in layers:
            stack.enter_context(attn.v_proj.register_forward_hook(lambda mod, args, v: rotate(v)))
            stack.enter_context(attn.o_proj.register_forward_pre_hook(lambda mod, args: (rotate(args[0]), *args[1:])))
        rotated = distribution()
    return float((native.exp() * (native - rotated)).sum(-1).mean())


@torch.inference_mode()
def rotation_precision10(model, prefix, labels, known_fp32=None, known_online=None):
    """FP64 algebra check and paired precision diagnostics on one frozen 4K Dev book."""
    if len(prefix) != 3840 or len(labels) != 256:
        raise ValueError("expected one 4K PG-19 book")
    h = torch.ones((1, 1), dtype=torch.float64, device=model.device)
    while h.size(0) < 128:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    h = h * (128 ** -0.5)
    identity = torch.eye(128, dtype=torch.float64, device=model.device)
    norm = float(torch.linalg.matrix_norm(h @ h.T - identity, ord=float("inf")))
    ids = torch.as_tensor([prefix], device=model.device)
    pre = model.model(input_ids=ids, use_cache=True)
    base = e08.cache_pairs(pre.past_key_values)
    first = model.lm_head(pre.last_hidden_state[:, -1]).float()
    del pre
    native = e08.e07._m2_lprobs(model, base, first, [], labels, model.device)

    def compare(cache):
        other = e08.e07._m2_lprobs(model, cache, first, [], labels, model.device)
        return float((native.exp() * (native - other)).sum(-1).mean())

    end = len(prefix) - 128
    restored = []
    for pair in base:
        layer = []
        for raw in pair:
            dest = raw.clone()
            # The forward and inverse stay FP64 until the single native BF16 writeback.
            rotated = raw[:, :, 128:end].double() @ h
            dest[:, :, 128:end].copy_(rotated @ h.T)
            del rotated
            layer.append(dest)
        restored.append(tuple(layer))
    fp64 = compare(restored)
    del restored, layer, raw, dest, pair
    if known_fp32 is None:
        known_fp32 = compare(format_cache10(base, dict(rotation="unquantized", sink=True), end))
    del base, native, first
    if known_online is None:
        known_online = _online_rotation_kl10(model, prefix, labels, h.float())
    return dict(quarot_unquantized_fp64_kld=fp64, hadamard_fp64_infinity_norm=norm,
                quarot_unquantized_fp32_kld=float(known_fp32), quarot_online_bf16_kld=float(known_online))


def soa_ledger10(arch, tables):
    """Page-granular storage and one full context read at a page boundary, in bytes."""
    slots = {"qwen": 224, "llama": 512, "mistral": 512}[arch]
    native = slots * 32768

    def entry(code, meta, lut, sink=True):
        page = code + meta
        contexts = {}
        for n in (4096, 16384, 131072):
            pages = n // 128
            protected = 4 + int(sink)
            ctrl = pages - protected
            total = ctrl * page + protected * native
            contexts[str(n)] = dict(
                context_pages=pages, controlled_pages=ctrl, controlled_storage_B=ctrl * page,
                codeword_pool_B=ctrl * code, metadata_pool_B=ctrl * meta,
                protected_BF16_B=protected * native, total_bytes=total,
                metadata_fraction_of_context=ctrl * meta / total,
                tail_buffer_B=4 * native, tail_fraction_of_pages=4 / pages,
                W4_tail_BF16_read_fraction=4 * native / total,
                W4_minus_W1_extra_read_B=3 * (native - page),
                W4_minus_W1_extra_read_fraction_of_W4=3 * (native - page) / total,
                alignment_padding_B=0)
        return dict(controlled_bytes_per_page=page, codeword_bytes_per_page=code,
                    metadata_bytes_per_page=meta, metadata_fraction_of_closed_page=meta / page,
                    alignment_bytes=512, alignment_padding_B_per_page=0,
                    static_lut_bytes=lut, contexts=contexts)

    rows = {}
    for budget, table in tables.items():
        if len(table) != slots or not set(table) <= {0, 3}:
            raise ValueError("SoA ledger requires a full 2g128/4g128 head table")
        four = table.count(3)
        two = slots - four
        code = two * 4096 + four * 8192
        meta = slots * 512
        soa = entry(code, meta, slots // 8)
        soa.update(low_codeword_B=4096, high_codeword_B=8192, metadata_block_B=512,
                   low_pool_blocks=two, high_pool_blocks=four)
        aos = entry(code, meta, slots // 8)
        aos.update(low_block_B=4608, high_block_B=8704, low_512B_sectors=9, high_512B_sectors=17)
        rows[budget] = dict(SoA=soa, AoS=aos)
    return dict(
        accounting=("One contiguous payload read per attention step at a page boundary; "
                    "Page 0 and four trailing pages stored in BF16. The 128K row is analytical. "
                    "512-byte sectors, pooled by size for SoA, contiguous 9/17-sector blocks for AoS. "
                    "W4 minus W1 isolates the incremental three-page bandwidth and storage premium. "
                    "Static head LUT is one on-chip bit per slot; uniform formats have no head LUT."),
        head_tables=rows, BF16=entry(native, 0, 0),
        KIVI_2g32=entry(slots * 4096, slots * 2048, 0),
        QuaRot_3g128=entry(slots * 6144, slots * 512, 0))


# EXP-10 replays EXP-08 Dev/Val coordinates with the selected cache format.
def _book_slice10(tok, row, roots, size):
    doc = Path(row["id"])
    if doc.parent.as_posix() != "train" or not doc.stem.isdigit() or doc.suffix != ".txt":
        raise ValueError(f"Unrecognized Dev book coordinate: {doc}")
    options = [path for root in roots for path in (root / doc.name, root / doc)]
    book = next((path for path in options if path.is_file()), None)
    if book is None:
        raise FileNotFoundError(f"Missing frozen Dev book {doc}")
    source = book.read_bytes().decode("utf-8")[row["source_character_start"]:]
    ids = tok.encode(source, add_special_tokens=False)[:size]
    if len(ids) != size:
        raise ValueError(f"Mistral {doc} at frozen character {row['source_character_start']}: "
                         f"{len(ids)} native tokens available, {size} required")
    return ids


def _selected_longbench10(task, frozen_task, index):
    """Read payloads only at an explicitly authorized Dev ID or byte interval."""
    ids = [r["id"] for r in frozen_task["rows"]]
    if index is None:
        raise FileNotFoundError("Mistral requires the frozen Dev LongBench rows or their ID-to-byte index")
    refs = index.get(task, index)
    if len(ids) != 32 or len(set(ids)) != 32 or not set(ids) <= refs.keys():
        raise ValueError(f"Incomplete frozen Dev rows for {task}")
    for key in ids:
        entry = refs[key]
        if "offset" in entry and "length" in entry:
            path = Path(entry.get("path", frozen_task["data_path"]))
            if entry["offset"] < 0 or entry["length"] <= 0:
                raise ValueError(f"Invalid frozen Dev interval for {key}")
            with path.open("rb", buffering=0) as stream:
                stream.seek(entry["offset"])
                row = json.loads(stream.read(entry["length"]))
        else:
            row = entry
        if key != f"longbench/{task}/{row['_id']}":
            raise ValueError(f"LongBench Dev index does not match {key}")
        yield key, row


def prepare_eval10(arch, tok, cfg07, cfg08, private08, *, longbench_dev_index=None):
    """Return native evaluation material and the compact archive coordinate manifest."""
    frozen_dense = cfg08["module_a"]["samples"]
    lengths = {"niah_4k": 32, "niah_16k": 16}
    if arch in ("qwen", "llama"):
        prepared = e08.read_doc(Path(private08) / f"prepared-{arch}.json")
        dense = e08.read_doc(cfg08["module_a"]["frozen_native_token_inputs"][arch])["sets"]["pg19_16k"]
        uuid_raw, downstream = prepared["b"]["samples"], prepared["c"]
    elif arch == "mistral":
        roots = [Path(cfg07["input_paths"][key]) for key in ("frozen_pg19_books", "additional_pg19_books")]
        dense = []
        for row in frozen_dense:
            ids = _book_slice10(tok, row, roots, 16384)
            dense.append((row, ids[:-256], [], ids[-256:], None))
        header, trailer = e08.prior.template_parts(tok)
        head = tok.encode(header, add_special_tokens=False)
        uuid_raw = {}
        for label in lengths:
            group = cfg07["module2"]["samples"][label]
            need = group["prefix_tokens"] - len(head)
            uuid_raw[label] = []
            for row in group["rows"]:
                ids = head + _book_slice10(tok, row, roots, need)
                meta = {k: row[k] for k in ("id", "source_character_start", "source_qwen_start_token")}
                meta.update(source_tokens_from_start=need, prefix_tokens=len(ids))
                uuid_raw[label].append((meta, ids, trailer))
        if longbench_dev_index is None:
            candidate = Path(private08) / "longbench_dev96_byte_offsets.json"
            if candidate.is_file():
                longbench_dev_index = candidate
        if isinstance(longbench_dev_index, (str, Path)):
            longbench_dev_index = e08.read_doc(longbench_dev_index)
        downstream = {}
        for task, frozen_task in cfg08["module_c"]["tasks"].items():
            if (longbench_dev_index is None or
                    (task not in longbench_dev_index and frozen_task["rows"][0]["id"] not in longbench_dev_index)):
                continue
            template = cfg08["module_c"]["templates"][task]
            downstream[task] = [e08._c_pack(tok, task, row, template, key)
                                for key, row in _selected_longbench10(task, frozen_task, longbench_dev_index)]
    else:
        raise ValueError(arch)
    coords = ("id", "source_qwen_start_token", "source_character_start")
    if (len(dense) != 16 or len({s["id"] for s in frozen_dense}) != 16 or
        [[r[0][k] for k in coords] for r in dense] != [[r[k] for k in coords] for r in frozen_dense] or
        any((len(r[1]), len(r[3])) != (16128, 256) for r in dense)):
        raise ValueError(f"{arch} dense native tokens do not match EXP-08 Dev/Val")
    manifest = dict(pg19=dict(rows=frozen_dense, prefix_ranges=cfg08["module_a"]["prefix_ranges"],
                              suffix_range=cfg08["module_a"]["suffix_range"],
                              first_logit=cfg08["module_a"]["first_logit"]),
                    uuid_niah={}, longbench={}, question_in_stage1_count=0)
    tiers = {}
    for label, n in lengths.items():
        expected = cfg08["module_b"]["llama" if arch == "mistral" else arch]["samples"][label]["attempts"][-1]
        if (len(uuid_raw[label]) != n or len({r[0]["id"] for r in uuid_raw[label]}) != n or
            [[r[0][k] for k in coords] for r in uuid_raw[label]] != [[r[k] for k in coords] for r in expected["rows"]]):
            raise ValueError(f"{arch}/{label}: UUID Dev coordinates changed")
        tiers[label] = "tier_1" if arch == "mistral" else expected["tier"]
        if arch != "mistral":
            manifest["uuid_niah"][label] = {k: expected[k] for k in ("tier", "needle_count", "pages", "rows")}
    for task, samples in downstream.items():
        rows = [r["meta"] for r in samples]
        expected = cfg08["module_c"]["tasks"][task]["rows"]
        if len(rows) != 32 or [r["id"] for r in rows] != [r["id"] for r in expected]:
            raise ValueError(f"{arch}/{task}: frozen LongBench IDs changed")
        if arch != "mistral" and rows != [dict(id=r["id"], **r[arch]) for r in expected]:
            raise ValueError(f"{arch}/{task}: native LongBench ranges changed")
        manifest["longbench"][task] = rows
        if task != "repobench-p":
            manifest["question_in_stage1_count"] += sum(r["question_start_token"] < r["pool_end"] for r in rows)
    if manifest["question_in_stage1_count"]:
        raise ValueError(f"{arch}: question_in_stage1_count={manifest['question_in_stage1_count']}")
    manifest["pending_longbench_dev_sources"] = [k for k in cfg08["module_c"]["tasks"] if k not in downstream]
    return dict(dense=dense, uuid=uuid_raw, tiers=tiers, downstream=downstream, manifest=manifest), manifest


def _policies10(arch, tables, phase):
    n = 224 if arch == "qwen" else 512
    budgets = ("2.625", "3.000", "3.250")
    result = {}

    def add(label, state, fmt="BF16_32b", sink=True, rotation=None, k_axis="channel"):
        result[label] = dict(state=state, fmt=fmt, sink=sink, rotation=rotation, k_axis=k_axis)

    add("BF16", None)
    add("2g128", [0] * n)
    if phase == "B":
        for b in budgets:
            for family in ("Proxy_NLGN_seq", "Proxy_NLGN_H16", "Layer_b", "Refined_b"):
                add(f"FP32_fake/{family}@{b}", tables[family][b], "FP32_fake")
            if b != "3.250":
                for fmt in ("BF16_32b", "FP16_32b"):
                    add(f"{fmt}/Proxy_NLGN_H16@{b}", tables["Proxy_NLGN_H16"][b], fmt)
        return result
    if phase != "CD":
        raise ValueError(phase)
    for family in ("Head_unconstrained", "Head_pair_aligned", "Head_layer_balanced", "Layer_NLGN"):
        for b in budgets[:2]:
            add(f"{family}@{b}", tables[family][b])
    if arch == "mistral":
        # The oracle comparators and the third H16 budget are PG-19-only.
        for family in ("Head_gold", "Layer_gold", "Proxy_NLGN_H16"):
            for b in budgets:
                add(f"{family}@{b}", tables[family][b])
    if arch in ("llama", "qwen"):
        for family in ("Layer_b", "Refined_b"):
            add(f"{family}@3.000", tables[family]["3.000"])
    add("1st_Order_Taylor@3.000", tables["1st_Order_Taylor"]["3.000"])
    add("KIVI_2g32_vanilla", [2] * n, sink=False)
    add("KIVI_2g32_sink", [2] * n)
    heads = 4 if arch == "qwen" else 8
    add("AsymKV@3.250", [3 if (i // heads) % 2 == 0 else 0 for i in range(n)])
    for axis in ("channel", "token"):
        add(f"QuaRot_2g32@3.000/{axis}", [2] * n, rotation="2g32", k_axis=axis)
    add("QuaRot_3g128@3.250", [0] * n, rotation="3g128")
    return result


def _same_policy10(p):
    return (tuple(p["state"]) if p["state"] is not None else None, p["fmt"], p["sink"], p["rotation"], p["k_axis"])


def mistral_gold_mrr10(pg19, candidate, budgets, log):
    summary = {}
    for b in budgets:
        cells = {}
        for n, data in pg19.items():
            for w, policies in data["windows"].items():
                actual = policies[f"{candidate}@{b}"]
                proxy = actual["KLD"]["mean"]
                layer = policies[f"Layer_gold@{b}"]["KLD"]["mean"]
                head = policies[f"Head_gold@{b}"]["KLD"]["mean"]
                denom = layer - head
                mrr = (layer-proxy)/denom if denom > 0 else None
                if mrr is None:
                    log("mistral_gold_MRR_undefined", candidate=candidate, budget=b,
                        context_tokens=int(n), W=int(w), layer_minus_head_KLD=denom)
                actual["MRR_Mistral"] = mrr
                cells[f"{n}/W{w}"] = dict(MRR=mrr, layer_gold_KLD=layer, head_gold_KLD=head,
                    proxy_KLD=proxy, relative_KLD_reduction_vs_Layer_gold=1-proxy/layer if layer > 0 else None)
        valid = [v["MRR"] for v in cells.values() if v["MRR"] is not None]
        reductions = [v["relative_KLD_reduction_vs_Layer_gold"] for v in cells.values()
                      if v["relative_KLD_reduction_vs_Layer_gold"] is not None]
        summary[b] = dict(cells=cells, valid_cells=len(valid), mean_MRR=statistics.mean(valid) if valid else None,
                          mean_relative_KLD_reduction_vs_Layer_gold=statistics.mean(reductions) if reductions else None)
    return summary


@torch.inference_mode()
def _pg10(model, examples, length, policies, stats, phase):
    pooled = {str(w): {} for w in (1, 4)}
    for idx, (_, full_pre, _, labels, _) in enumerate(examples):
        prefix = full_pre[16384 - length:]
        ids = torch.tensor([prefix], dtype=torch.long, device=model.device)
        target = torch.tensor(labels, device=model.device)[:, None]
        out = model.model(input_ids=ids, use_cache=True)
        base = e08.cache_pairs(out.past_key_values)
        first = model.lm_head(out.last_hidden_state[:, -1]).float()
        del out
        ref = e08.e07._m2_lprobs(model, base, first, [], labels, model.device)
        prob = ref.exp()
        _pg_windows10(model, idx, length, labels, base, first, target, ref, prob, policies,
                      pooled, phase, stats)
        del first, base, ref, prob
    for cells in pooled.values():
        for name, rows in list(cells.items()):
            cells[name] = e08.e07._m2_summarize(rows)
        for name, cell in cells.items():
            if phase != "B" or not name.startswith("FP32_fake/") or "@" not in name:
                continue
            b = name.rsplit("@", 1)[1]
            if f"FP32_fake/Layer_b@{b}" not in cells:
                continue
            layer = cells[f"FP32_fake/Layer_b@{b}"]["KLD"]["mean"]
            refined = cells[f"FP32_fake/Refined_b@{b}"]["KLD"]["mean"]
            cell["MRR"] = (layer - cell["KLD"]["mean"]) / (layer - refined) if layer != refined else None
    return {"windows": pooled}


def _pg_windows10(model, idx, length, labels, base, first, target, ref, prob, policies, pooled, phase, stats):
    for w in (1, 4):
        aliases, cells = {}, pooled[str(w)]
        for name, policy in policies.items():
            # Format fidelity measures the strict metadata variants at W=1. C/D use both.
            if w == 4 and (phase == "pivot" or
                          (phase == "B" and name.startswith(("BF16_32b/", "FP16_32b/")))):
                continue
            key = _same_policy10(policy)
            if key in aliases:
                row = aliases[key]
            elif name == "BF16":
                row = dict(KLD=0., PPL=math.exp(-ref.gather(1, target).mean().item()))
            else:
                audit = (idx, length, w, phase, name) == (0, 4096, 1, "B", "BF16_32b/Proxy_NLGN_H16@3.000")
                raw = format_cache10(base, policy, length - 256 - 128 * w, stats=stats, audit=audit)
                logp = e08.e07._m2_lprobs(model, raw, first, [], labels, model.device)
                row = dict(KLD=float((prob * (ref - logp)).sum(-1).mean()),
                           PPL=math.exp(-logp.gather(1, target).mean().item()))
                del raw, logp
                if not all(math.isfinite(v) for v in row.values()):
                    raise ValueError(f"Nonfinite PG-19 {name}/{length}/{w}")
            aliases[key] = row
            cells.setdefault(name, []).append(row)


def _batches10(groups, width):
    if "BF16" in groups:
        yield ["BF16"]
    names = [name for name in groups if name != "BF16"]
    for i in range(0, len(names), width):
        yield names[i:i+width]


def _live_batch10(base, policies, end, stats):
    if len(policies) == 1:
        return DynamicCache(format_cache10(base, policies[0], end, stats=stats))
    # Allocate the final batch once; at most one temporary policy cache is live.
    buf = None
    for idx, p in enumerate(policies):
        raw = format_cache10(base, p, end, stats=stats)
        if buf is None:
            buf = [tuple(x.new_empty((len(policies), *x.shape[1:])) for x in pair) for pair in raw]
        for src, dst in zip(raw, buf):
            for x, y in zip(src, dst):
                y[idx:idx+1].copy_(x)
        del raw
    return DynamicCache(buf)


@torch.inference_mode()
def _decode10(model, tok, samples, policies, task, stats):
    uuid = task.startswith("niah_")
    effective = {}
    if uuid:
        effective["BF16"] = dict(state=None, fmt="BF16_32b", sink=True, rotation=None, k_axis="channel")
    effective.update(policies)
    results = {n: [] for n in effective}
    for sample in samples:
        ids = torch.tensor([sample["ids"]], dtype=torch.long, device=model.device)
        end = sample["meta"]["pool_end"]
        ref = None
        # Match EXP-08. DynamicCache and the UUID teacher can each require a
        # second cache of this batch size while the base prefix is still live.
        width = 1 if ids.size(1) > 8192 else 2
        grouped, alias = {}, {}
        seen = {}
        for name, p in effective.items():
            key = _same_policy10(p)
            if key in seen:
                alias[name] = seen[key]
            else:
                seen[key] = name
                grouped[name] = p
        pre = model.model(input_ids=ids[:, :end], use_cache=True)
        base = e08.cache_pairs(pre.past_key_values)
        del pre
        for group in _batches10(grouped, width):
            live = _live_batch10(base, [effective[k] for k in group], end, stats)
            tail = ids[:, end:].expand(len(group), -1)
            h = model.model(input_ids=tail, past_key_values=live, use_cache=True).last_hidden_state
            first = model.lm_head(h[:, -1:])
            del h
            if uuid:
                logp = e08.answer_lprobs(model, live, first, sample["labels"])
                if group == ["BF16"]:
                    ref = logp
                kl = (ref.exp() * (ref - logp)).sum(-1).mean(-1).tolist()
                if not all(math.isfinite(x) for x in kl):
                    raise ValueError(f"Nonfinite UUID KLD {task}")
                del logp
            if group != ["BF16"] or "BF16" in policies or "BF16" in alias.values():
                preds = e08.greedy08(model, tok, live, first, 48 if uuid else 64, uuid)
                for j, (name, pred) in enumerate(zip(group, preds)):
                    if uuid:
                        score = dict(KLD=kl[j], **e08._b_score08(pred, sample["expected"]))
                    else:
                        score = e08.e07._ds_score("hotpotqa" if task == "2wikimqa" else task,
                                                  pred, sample["answers"])
                    results[name].append(score)
            del live, first
        for name, other in alias.items():
            results[name].append(results[other][-1])
        del base, ref
    if uuid:
        return {k: e08._b_summary08(results[k]) for k in policies}
    metric = "Edit_Similarity" if task == "repobench-p" else "token_F1"
    return {k: dict(metric=metric, n=len(v), score_pt=100 * statistics.fmean(v),
                    official_score=round(100 * statistics.fmean(v), 2)) for k, v in results.items()}


def evaluate10(arch, model, tok, prepared, tables, phase, log, stats, checkpoint,
               *, calibration=None, config06_path=None):
    """Phase B contains A's historical-format ablation; phase CD requires the dual-model format gate."""
    if phase == "B" and arch == "mistral":
        raise ValueError("Module B covers Qwen and Llama")
    policies = _policies10(arch, tables, phase)
    result = dict(pg19={}, uuid_niah={}, longbench={})
    if checkpoint.exists():
        prior = read10(checkpoint)
        result = prior["result"]
        stats.update(prior["stats"])
        prepared["manifest"]["uuid_niah"].update(prior["uuid_coordinates"])
    def save():
        write10(checkpoint, dict(result=result, stats=format_stats10(stats),
                                 uuid_coordinates=prepared["manifest"]["uuid_niah"]))
    if phase == "CD":
        _, prefix, _, suffix, _ = prepared["dense"][0]
        result["quarot_unquantized"] = check_precision10(arch,model,prefix[-3840:],suffix,checkpoint.parent,log)
    for length in (4096, 16384):
        existing = result["pg19"].get(str(length))
        if (existing is None or (arch == "mistral" and
                not set(policies).issubset(existing["windows"]["1"]))):
            result["pg19"][str(length)] = _pg10(model, prepared["dense"], length, policies, stats, phase)
        if phase == "CD" and length == 4096:
            cell = result["pg19"]["4096"]["windows"]
            prefix = "QuaRot_2g32@3.000"
            means = {axis: cell["1"][f"{prefix}/{axis}"]["KLD"]["mean"] for axis in ("channel", "token")}
            choice = min(means, key=means.get)
            result["quarot_2g32_k_axis"] = dict(chosen=choice, candidates=means, selection_metric="4K W=1 mean KLD")
            policies[prefix] = policies[f"{prefix}/{choice}"]
            for axis in means:
                del policies[f"{prefix}/{axis}"]
            for window in cell.values():
                window[prefix] = window[f"{prefix}/{choice}"]
        log("pg19", arch=arch, phase=phase, length=length, books=len(prepared["dense"]))
        save()
    if arch == "mistral" and "gold_MRR" not in result:
        original = mistral_gold_mrr10(result["pg19"], "Proxy_NLGN_H16", BUDGET10, log)
        low = [b for b in BUDGET10[:2] if original[b]["mean_MRR"] is not None
               and original[b]["mean_MRR"] < .75]
        missed = missed_cliffs10(calibration["report"])
        triggered = bool(low and missed)
        pivot = dict(triggered=triggered, below_075_budgets=low, missed_cliff_slots=missed)
        log("mistral_pivot_2", arch=arch, **pivot)
        if triggered:
            frozen = checkpoint.parent/"cal-mistral-h24.json"
            if not frozen.is_file():
                write10(frozen, calibrate_h24_10(model, tok, read10(config06_path), log))
            repair = read10(frozen)
            name = "Proxy_NLGN_H24"
            repaired_policies = {}
            for b in low:
                for family in ("Head_gold", "Layer_gold", "Proxy_NLGN_H16"):
                    key = f"{family}@{b}"
                    repaired_policies[key] = policies[key]
                repaired_policies[f"{name}@{b}"] = dict(policies[f"Proxy_NLGN_H16@{b}"], state=repair["tables"][b])
            repaired_pg = {str(n): _pg10(model, prepared["dense"], n, repaired_policies, stats, phase)
                           for n in (4096,16384)}
            pivot["repaired_MRR"] = mistral_gold_mrr10(repaired_pg, name, low, log)
            pivot["repaired_end_to_end_seconds"] = repair["calibration"]["end_to_end_seconds"]
            pivot["repaired_within_60s"] = pivot["repaired_end_to_end_seconds"] <= 60
            for n,row in repaired_pg.items():
                for w,cells in row["windows"].items():
                    result["pg19"][n]["windows"][w].update(
                        {k:v for k,v in cells.items() if k.startswith(name+"@")})
        result["gold_MRR"] = dict(Proxy_NLGN_H16=original, pivot_2=pivot)
        save()
    controls = {k: policies[k] for k in ("BF16", "2g128")}
    if phase == "B":
        # Refined/layer comparisons and MRR come from the matching PG-19 control runs.
        grid = {k:v for k,v in policies.items() if "Proxy_NLGN_" in k}
    else:
        grid = {k:v for k,v in policies.items() if k not in controls and
                not k.startswith(("Head_gold@", "Layer_gold@", "Proxy_NLGN_H16@"))}
    for label, raw in prepared["uuid"].items():
        if label in result["uuid_niah"]:
            continue
        tier = prepared["tiers"][label]
        while True:
            batch = [e08._b_prompt08(arch, tok, s, label, tier, {arch:tok}) for s in raw]
            made = dict(tier=tier, pages=e08._b_pages08(label, tier), rows=[s["meta"] for s in batch])
            made["needle_count"] = len(made["pages"])
            if arch in ("llama", "qwen") and made != prepared["manifest"]["uuid_niah"][label]:
                raise ValueError(f"{arch}/{label}: UUID native data differ from EXP-08")
            cell = _decode10(model, tok, batch, controls, label, stats)
            bf, low = (cell[k]["Exact_Match"] for k in controls)
            log("uuid_gate", arch=arch, phase=phase, label=label, tier=tier, bf16=bf, uniform=low)
            if arch == "mistral" and label == "niah_16k" and tier == "tier_1" and bf < .9:
                tier = "reduced_28"
                continue
            break
        if arch == "mistral":
            prepared["manifest"]["uuid_niah"][label] = made
        gate = dict(bf16_sane=bf >= .90, cliff_drop_pt=100*(bf-low), cliff_passed=bf >= .90 and bf-low >= .05)
        cell.update(_decode10(model, tok, batch, grid, label, stats))
        result["uuid_niah"][label] = dict(gate=gate, tier=tier, needle_count=made["needle_count"], policies=cell)
        save()
    for task, samples in prepared["downstream"].items():
        if task in result["longbench"]:
            continue
        cell = _decode10(model, tok, samples, controls, task, stats)
        bf, low = (cell[k]["score_pt"] for k in controls)
        passed = bf >= e08.C_SANITY[task] and bf - low >= 5.
        gate = dict(bf16_sanity_passed=bf >= e08.C_SANITY[task], cliff_drop_pt=bf-low, cliff_passed=passed)
        task_grid = {k:v for k,v in grid.items() if k != "KIVI_2g32_vanilla"}
        if phase == "B" and arch != "llama":
            task_grid = {k:v for k,v in task_grid.items() if k.startswith("FP32_fake/")}
        if phase == "B" or passed:
            cell.update(_decode10(model, tok, samples, task_grid, task, stats))
        result["longbench"][task] = dict(gate=gate, policies=cell)
        log("longbench_gate", arch=arch, phase=phase, task=task, **gate)
        save()
    return result


def format_pivot10(model, prepared, tables, failed_lengths, stats):
    """On a >2% KLD cell, measure the prespecified FP16-scale/BF16-min repair."""
    policies = {"BF16": dict(state=None, fmt="BF16_32b", sink=True, rotation=None, k_axis="channel")}
    for fmt in ("FP32_fake", "BF16_32b", "FP16scale_BF16min_32b"):
        policies[f"{fmt}/Proxy_NLGN_H16@3.000"] = dict(
            state=tables["Proxy_NLGN_H16"]["3.000"], fmt=fmt, sink=True, rotation=None, k_axis="channel")
    return {str(n): _pg10(model, prepared["dense"], int(n), policies, stats, "pivot")["windows"]["1"]
            for n in failed_lengths}


def archive10(args, private, log):
    def shards(tag):
        return {a:read10(private/f"{tag}-{a}.json") for a in ARCH10 if (private/f"{tag}-{a}.json").is_file()}
    cal, ab, cd, manifests = (shards(s) for s in ("cal", "B", "CD", "manifest"))
    if set(cal) != set(ARCH10) or set(ab) != set(ARCH10[:2]):
        raise ValueError("Calibration and dual-model format gate must finish before archive")
    gate = format_gate10(ab)
    if gate["passed"] and set(cd) != set(ARCH10):
        raise ValueError("Hardware gate passed; missing C/D result")
    old = read10(args.archive09/"metrics.json")["module_b1_pg19"]
    reproduction = {a: repro10(r,old[a]) for a,r in ab.items()}
    prior = read10(args.archive07/"luts.json")["models"]
    tables, geometry, ledger = {}, {}, {}
    a_rows, b_rows, c_rows = {}, {}, {}
    for a, record in cal.items():
        if a == "mistral" and cd.get(a,{}).get("gold_MRR",{}).get("pivot_2",{}).get("triggered"):
            repair = read10(private/"cal-mistral-h24.json")
            key = "Proxy_NLGN_H24"
            record["tables"][key] = repair["tables"]
            report = record["report"]
            report["slot_scores"][key] = repair["slot_scores"]
            report["calibration"][key] = repair["calibration"]
            report["ranking"][key] = cal_ranks10(repair["slot_scores"], report["delta_KLD_BF16_to_2g128"], 8)
        tables[a], geometry[a] = mapping10(a,record,prior)
        ledger[a] = soa_ledger10(a,tables[a]["Head_unconstrained"])
        a_rows[a] = dict(**record["report"])
        features = a_rows[a]["slot_scores"]
        timers = a_rows[a]["calibration"]
        r4, r8 = "L2_nl_gn_seq_R4", "L2_nl_gn_seq_R8"
        a_rows[a]["R4_vs_R8"] = dict(
            R8_over_R4_wall_time=timers[r8]["end_to_end_seconds"]/timers[r4]["end_to_end_seconds"],
            rank_and_top_k=cal_ranks10(features[r4],features[r8],SHAPE10[a][1]))
        if a == "mistral":
            a_rows[a]["missed_cliffs_outside_L1_top16"] = missed_cliffs10(record["report"])
        else:
            anchor = a_rows[a]["all_4g128_anchor_comparison"]
            gold = record["report"]["delta_KLD_BF16_to_2g128"]
            old_delta = anchor["EXP06_delta_KLD_raw"]
            # The 2.3e-5 hypothesis is summarized without subtracting this
            # constant from either measured gold profile.
            band = [i for i,x in enumerate(old_delta) if abs(x) <= 2.3e-5]
            aligned = [x * anchor["numerator_alignment_factor"] for x in old_delta]
            anchor["EXP06_small_delta_band"] = dict(abs_threshold_nat=2.3e-5,slots=len(band),
                median_clean_nat=statistics.median(gold[i] for i in band) if band else None,
                median_abs_anchor_difference_nat=statistics.median(abs(aligned[i]-gold[i]) for i in band)
                if band else None,
                spearman=e09.rho09([aligned[i] for i in band],[gold[i] for i in band]))
        if a in ab:
            a_rows[a]["Dev_Val"] = selected_results10(ab[a], lambda s:s.startswith("FP32_fake/"))
            b_rows[a] = selected_results10(ab[a], lambda s:s.endswith(
                ("Proxy_NLGN_H16@2.625","Proxy_NLGN_H16@3.000")))
            b_rows[a]["format_stats"] = ab[a]["format_stats"]
            slots = 2*SHAPE10[a][0]*SHAPE10[a][1]
            b_rows[a]["bytes_per_controlled_page"] = {
                b: dict(BF16_32b=entry["closed_page_B"], FP16_32b=entry["closed_page_B"],
                        FP32_fake_historical_charge=entry["closed_page_B"],
                        FP32_scale_min_if_serialized=entry["closed_page_B"]+512*slots)
                for b,entry in geometry[a]["Proxy_NLGN_H16"].items() if b in BUDGET10[:2]}
            if "mixed_metadata_pivot" in ab[a]:
                b_rows[a]["mixed_metadata_pivot"] = ab[a]["mixed_metadata_pivot"]
        c_rows[a] = dict(geometry=geometry[a])
        if a in cd:
            c_rows[a]["quality"] = selected_results10(cd[a], lambda s:s.startswith(
                ("Head_unconstrained@", "Head_pair_aligned@", "Head_layer_balanced@", "Layer_NLGN@")))
    rot = shards("rot-precision")
    for a in cd.keys() & rot.keys():
        cd[a]["quarot_unquantized"] = rot[a]
    exact_ok = all(r["format_stats"]["max_abs_error"] == 0 and
                   all(r["format_stats"][f"audited_{b}bit_head_pages"] == 28*n for b,n in
                       ((2,len(tables[a]["Head_unconstrained"]["3.000"])-geometry[a]["Head_unconstrained"]["3.000"]["high_slots"]),
                        (4,geometry[a]["Head_unconstrained"]["3.000"]["high_slots"]))) for a,r in ab.items())
    cfg08 = read10(args.archive08/"config.yaml")
    split = all(e09.split_disjoint09(c["coordinates"],cfg08) for c in cal.values())
    mistral_inputs = manifests.get("mistral", {})
    clean = (split and mistral_inputs.get("question_in_stage1_count") == 0 and
             len(mistral_inputs.get("longbench",{})) == 3)
    replay = {a:c["diagnostics"]["replay_max_abs_logit_error"] for a,c in cal.items()}
    checks = dict(isolation_dtype_sdpa_and_finite=clean, exact_wire_and_lut_bytes=exact_ok,
        replay_and_rotation=(set(rot)==set(ARCH10) and all(x < 1e-5 for x in replay.values()) and all(
            v["hadamard_fp64_infinity_norm"] < 1e-12 and v["quarot_unquantized_fp64_kld"] < 1e-5 for v in rot.values())),
        FP32_fake_reference_reproduced=all(v < 1e-4 for r in reproduction.values() for p in r.values() for v in p.values()))
    summary = verdict10(cal,ab,gate,cd,checks)
    # Include failed engineering attempts in the single-card allocation total.
    jobs = sorted({m[1] for p in private.glob("*.out") if
                   (m := re.fullmatch(r"(?:cal|b|cd|rotcheck|rot|mistral|writeback-diagnose)-(\d+)\.out", p.name))})
    if jobs and shutil.which("sacct"):
        data = subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(jobs),
            "-o","JobIDRaw,JobName,State,ElapsedRaw,Start,End"],text=True)
        accounting = []
        for line in data.splitlines():
            job, name, state, seconds, started, ended = line.split("|")[:6]
            if job in jobs:
                accounting.append(dict(id=job,name=name,state=state,seconds=int(seconds),start=started,end=ended))
        total = sum(row["seconds"] for row in accounting)
        summary["single_gpu_allocation_seconds_including_retries"] = total
        summary["gpu_time_target_met"] = total <= 9000
        if accounting and all(row["end"] not in ("Unknown","") for row in accounting):
            earliest = min(datetime.fromisoformat(row["start"]) for row in accounting)
            latest = max(datetime.fromisoformat(row["end"]) for row in accounting)
            summary["first_GPU_start_to_last_GPU_end_seconds_including_gaps"] = (latest-earliest).total_seconds()
        log("single_gpu_runtime",jobs=accounting,total_seconds=total,target_seconds=9000)
    metrics = dict(zip(MOD10,(a_rows,dict(models=b_rows,format_gate=gate,SoA_ledger=ledger),
                             c_rows,cd)))
    if cd:
        metrics[MOD10[3]] = dict(models=cd, hardware_cost=dict(
            controlled_bpe={"Head_unconstrained":3.0,"QuaRot_2g32":3.0,"QuaRot_3g128":3.25},
            bytes_per_head_page={"Head_unconstrained_3bpe_mean":6144,"QuaRot_2g32":6144,"QuaRot_3g128":6656},
            high_byte_reference_increment=6656/6144-1,
            FP32_writeback=dict(forward_and_inverse_FWHTs_per_closed_K_or_V_vector=2,
                butterflies_per_128_point_transform=448, additions_subtractions_per_transform=896,
                normalization_multiplications_per_transform=128),
            Head_Static_FWHTs_per_closed_vector=0))
    metrics["verdict_summary"] = summary
    all_luts = dict(models=tables, encoding={"0":"2g128","3":"4g128"},
        fixed_formats=dict(BF16="all BF16", KIVI_2g32_vanilla="all 2g32; quantize page 0",
            KIVI_2g32_sink="all 2g32; preserve page 0",AsymKV="K4g128/V2g128",
            QuaRot_2g32="rotate, all 2g32",QuaRot_3g128="rotate, all 3g128"))
    for a,lut in tables.items():
        layers,heads = SHAPE10[a]
        lut["AsymKV"] = {"3.250": ([3]*heads + [0]*heads)*layers}
    out = args.work/"out"
    write10(out/"config.yaml",config10(args,manifests,cal))
    write10(out/"luts.json",all_luts)
    write10(out/"metrics.json",metrics)
    online_diag = private/"rotation-diagnostics-qwen.json"
    if online_diag.is_file():
        log("superseded_online_bf16_rotation", original_events="quarot_unquantized in the module B pilot",
            original_measured=shards("rot"), comparison=read10(online_diag))
    log("self_check", passed=all(checks.values()), checks=checks, replay_logit_max_abs=replay,
        rotation=rot, reproduction=reproduction, test_split_touched=False,
        D_cal_Dev_Val_disjoint=split, Mistral_question_in_stage1_count=mistral_inputs.get("question_in_stage1_count"))
    files = [private/"cal-diag.log", private/"diag.log"]
    with (out/"diag.log").open("wb") as dst:
        for f in files:
            if f.exists():
                with f.open("rb") as src:
                    shutil.copyfileobj(src,dst)


if __name__ == "__main__":
    args10 = arguments10()
    logdir10 = args10.work/"private"
    logdir10.mkdir(parents=True, exist_ok=True)
    def log10(event, **fields):
        data = json.dumps(dict(event=event, time_unix=time.time(), **fields),allow_nan=False,separators=(",",":"))
        with (logdir10/"diag.log").open("a",encoding="utf8") as fp:
            fp.write(data+"\n")
        print(data,flush=True)
    run10(args10,log10)
