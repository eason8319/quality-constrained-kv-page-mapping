"""EXP-01 Gate 0. Run with --task A or B, then --task merge, in the same --work directory."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


REV = "a09a35458c702b33eeacc393d103063234e8bc28"
PAGE, PREFIX, UNITS = 128, 3840, 6496
# Storage order is layer, K/V, KV head, controllable page (page ID minus one).
GRID = (28, 2, 4, 29)
AXES = {"1A_b": ("C_b", 1299), "1B_g": ("C_g", 3465)}
FORMATS = {"C0": (2, 128, 4608), "C_b": (4, 128, 8704), "C_g": (2, 32, 6144)}
METHODS = ("I0_layer", "I0_head", "I*_R1", "I*_R5")
QUERY = "\nRetrieve the values of keys ALPHA and BRAVO. Give the two seven-digit numbers in that order, separated by a space.\nAnswer:"
NEEDLE = "\nThe value of key {key} is {value}.\n"
EOS = None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def check_splits(splits):
    ids = []
    assert set(splits) == {"A", "B"}
    for part in splits.values():
        assert {k:len(v) for k,v in part.items()} == {"Dev/Cal":16,"Dev/Val":16,"Test":64}
        ids.extend(doc for docs in part.values() for doc in docs)
    assert len(ids) == len(set(ids)) == 192 and all(re.fullmatch(r"train/\d+\.txt", x) for x in ids)


def make_inputs(tokenizer, task, doc, root):
    data = (root / "books" / Path(doc).name).read_bytes()
    rng = random.Random(int(sha(f"42/{task}/{doc}".encode()), 16))
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    full = encode(data.decode("utf-8"))
    length = 4096 if task=="A" else PREFIX
    start = rng.randrange(len(full)-length+1)
    prefix = full[start:start+PREFIX]
    meta = dict(id=doc, source_sha256=sha(data), start_token=start)
    if task=="A":
        query, labels = [], full[start+PREFIX:start+4096]
    else:
        pages = rng.sample(range(1,30), 2)
        numbers = list(map(str, rng.sample(range(1000000,10000000), 2)))
        for p,key,value in zip(pages, ("ALPHA","BRAVO"), numbers):
            needle = encode(NEEDLE.format(key=key,value=value))
            assert len(needle)<=PAGE
            left = p*PAGE+(PAGE-len(needle))//2
            prefix[left:left+len(needle)] = needle
        query = encode(QUERY)
        labels = encode(" "+" ".join(numbers))
        meta.update(needle_pages=pages, values=numbers)
    assert len(prefix)==PREFIX and labels and (task=="B" or len(labels)==256)
    meta["tokens_sha256"] = sha(json.dumps([prefix,query,labels],separators=(",",":")).encode())
    return meta, prefix, query, labels


def quantize(x, name, kv):
    bits,g,_ = FORMATS[name]
    # x [head,page,token,channel]; transpose K so groups always reduce on the last axis.
    y = x.transpose(-1,-2) if kv==0 else x
    groups = y.float().reshape(*y.shape[:-1],PAGE//g,g)
    lo = groups.amin(-1,keepdim=True)
    step = ((groups.amax(-1,keepdim=True)-lo)/(2**bits-1)).clamp_min(1e-8)
    dq = (((groups-lo)/step).round().clamp(0,2**bits-1)*step+lo).reshape(y.shape).to(x.dtype)
    return dq.transpose(-1,-2) if kv==0 else dq


def variants(fp, name):
    q = torch.empty_like(fp)
    for layer in range(GRID[0]):
        for kv in range(2):
            q[layer,kv,:,:1].copy_(fp[layer,kv,:,:1])
            q[layer,kv,:,1:].copy_(quantize(fp[layer,kv,:,1:],name,kv))
    return q


def cache(x):
    # New wrapper on every branch. DynamicCache.update concatenates the suffix out-of-place.
    layers = x.reshape(28,2,1,4,PREFIX,PAGE)
    return DynamicCache([(k,v) for k,v in layers.unbind(0)])


def suffix_logits(model, x, sample):
    tokens = sample["teacher_input"]
    hidden = model.model(input_ids=tokens, past_key_values=cache(x), use_cache=True).last_hidden_state
    if sample["query_len"]:
        hidden = hidden[:,sample["query_len"]-1:]
        return model.lm_head(hidden)[0].float()
    return torch.cat((sample["prefix_logit"],model.lm_head(hidden)[0].float()),dim=0)


@torch.no_grad()
def prepare(model, tokenizer, task, doc, root):
    meta, prefix, query, labels = make_inputs(tokenizer,task,doc,root)
    tokens = lambda seq: torch.tensor([seq],dtype=torch.long,device="cuda")
    out = model.model(input_ids=tokens(prefix),use_cache=True)
    fp = torch.stack([torch.stack([layer.keys[0],layer.values[0]]) for layer in out.past_key_values.layers])
    fp = fp.reshape(28,2,4,30,PAGE,PAGE)
    sample = dict(meta=meta, prefix_logit=model.lm_head(out.last_hidden_state[:,-1]).float(),
                  query_len=len(query), query=tokens(query), labels=tokens(labels)[0],
                  teacher_input=tokens(query+labels[:-1]))
    del out
    sample["ref"] = suffix_logits(model,fp,sample).log_softmax(-1).cpu()
    sample["fp"] = fp.cpu()
    return sample


@torch.no_grad()
def retrieval(model, tokenizer, x, sample):
    state = cache(x)
    ids = sample["query"]
    answer = []
    for _ in range(32):
        hidden = model.model(input_ids=ids,past_key_values=state,use_cache=True).last_hidden_state
        ids = model.lm_head(hidden[:,-1:]).argmax(-1)
        n = ids.item()
        if n in EOS: break
        answer.append(n)
    decoded = tokenizer.decode(answer,skip_special_tokens=True)
    predicted = re.findall(r"\d+",decoded)
    expected = sample["meta"]["values"]
    return dict(Strict_EM=float(predicted==expected),
                Needle_Recall=sum(n in predicted for n in expected)/2, decoded=decoded)


class Branch:
    def __init__(self, model, tokenizer, sample, target):
        self.model, self.tokenizer, self.sample = model,tokenizer,sample
        self.fp = sample["fp"].to("cuda")
        self.ref = sample["ref"].to("cuda")
        self.base = variants(self.fp,"C0")
        self.target = variants(self.fp,target)
        self.delta_bytes = FORMATS[target][2]-FORMATS["C0"][2]

    def evaluate(self, mask=None, *, grad=False, metrics=True, anchor=None):
        if anchor is not None:
            x = {"FP16":self.fp, "C0":self.base, "target":self.target}[anchor]
        else:
            active = torch.nn.functional.pad(mask.to("cuda"),(1,0))
            x = torch.where(active[...,None,None], self.target,self.base)
        x = x.detach().requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            logp = suffix_logits(self.model,x,self.sample).log_softmax(-1)
            kld = (self.ref.exp()*(self.ref-logp)).sum(-1).mean()
            row = dict(KLD=kld.item())
            assert math.isfinite(row["KLD"])
            if metrics and not self.sample["query_len"]:
                row["PPL"] = math.exp(-logp.detach().gather(-1,self.sample["labels"][:,None]).mean().item())
            scores = None
            if grad:
                gradient, = torch.autograd.grad(kld,x)
                scores = torch.stack([
                    -(g[:,: ,1:].float()*(t[:,:,1:].float()-b[:,:,1:].float())).sum((-1,-2))
                    for g,t,b in zip(gradient,self.target,self.base)
                ]).cpu().double()/self.delta_bytes
                assert scores.shape==GRID and scores.isfinite().all()
        if metrics and self.sample["query_len"]:
            row.update(retrieval(self.model,self.tokenizer,x.detach(),self.sample))
        return row,scores


def upgrade(mask, scores, method, budget, r, rounds):
    # Equal-sized slots: a mean over all documents and units is sum(numerator)/sum(delta bytes).
    if method=="I0_layer":
        rank = scores.mean((2,3))
        used = mask[:,:,0,0]
    elif method=="I0_head":
        rank = scores.mean(3)
        used = mask[:,:,:,0]
    else:
        rank,used = scores,mask
    slot_size = UNITS//used.numel()
    slots = (budget+slot_size//2)//slot_size
    cumulative = (2*slots*r+rounds)//(2*rounds)
    needed = cumulative-int(used.sum())
    order = rank.masked_fill(used,-torch.inf).reshape(-1).argsort(descending=True,stable=True)
    new = used.contiguous().clone().flatten()
    new[order[:needed]] = True
    new = new.reshape(used.shape+(1,)*(4-used.ndim)).expand(GRID).clone()
    assert int(new.sum())==cumulative*slot_size and (new|mask).equal(new)
    return new


def blank():
    return torch.zeros(GRID,dtype=torch.bool)


def summarize(rows):
    return {k:dict(mean=statistics.fmean(row[k] for row in rows),
                   std=statistics.pstdev(row[k] for row in rows))
            for k in rows[0] if k in ("KLD","PPL","Strict_EM","Needle_Recall")}


def train_lut(model, tokenizer, cal, axis, method):
    target,budget = AXES[axis]
    masks = [blank()]
    for r in range(1,6):
        scores = torch.zeros(GRID,dtype=torch.float64)
        for sample in cal:
            branch = Branch(model,tokenizer,sample,target)
            scores += branch.evaluate(masks[-1],grad=True,metrics=False)[1]
            del branch
        masks.append(upgrade(masks[-1],scores/len(cal),method,budget,r,5))
    rows = []
    for sample in cal:
        branch = Branch(model,tokenizer,sample,target)
        row,_ = branch.evaluate(masks[-1],metrics=False)
        rows.append(dict(id=sample["meta"]["id"],**row))
        del branch
    return masks,rows


def composition(masks):
    counts = torch.stack(masks).sum(0)
    total = int(counts.sum())
    by_layer = counts.sum((1,2,3)).tolist()
    by_page = counts.sum((0,1,2))
    return dict(K_ratio=int(counts[:,0].sum())/total,V_ratio=int(counts[:,1].sum())/total,
                top5_layers=Counter(dict(enumerate(by_layer))).most_common(5),
                page_band_ratio=[int(v.sum())/total for v in (by_page[:10],by_page[10:20],by_page[20:])])


def enrichment(masks, val):
    out = {}
    for kv,label in enumerate("KV"):
        hits=total=0
        for m,sample in zip(masks,val):
            counts = m[:,kv].sum((0,1))
            hits += sum(int(counts[p-1]) for p in sample["meta"]["needle_pages"])
            total += int(counts.sum())
        frac = hits/total if total else None
        out[label] = dict(hits=hits,upgrades=total,fraction=frac,uniform=2/29,
                          enrichment_ratio=frac/(2/29) if total else None)
    return out


def run_axis(model, tokenizer, task, axis, cal, val, anchors):
    target,budget = AXES[axis]
    lut,cal_rows = {},{}
    for method in METHODS[:2]:
        lut[method],cal_rows[method] = train_lut(model,tokenizer,cal,axis,method)
        print(task,axis,method,"calibrated",flush=True)
    rows = {m:[] for m in METHODS}
    masks = {m:[] for m in METHODS}
    traj = {m:[[] for _ in range(6)] for m in ("I0_head","I*_R5")}
    for sample in val:
        doc = sample["meta"]["id"]
        branch = Branch(model,tokenizer,sample,target)
        base,initial = branch.evaluate(blank(),grad=True)
        if axis=="1A_b":
            anchors["C0"].append(dict(id=doc,**base))
            fp,_ = branch.evaluate(anchor="FP16")
            assert fp["KLD"]==0
            anchors["FP16"].append(dict(id=doc,**fp))
        row,_ = branch.evaluate(anchor="target")
        anchors[target].append(dict(id=doc,**row))
        for method in METHODS:
            if method in traj: traj[method][0].append(dict(id=doc,**base))
            mask = blank()
            scores = initial
            rounds = 1 if method=="I*_R1" else 5
            for r in range(1,rounds+1):
                mask = lut[method][r] if method in lut else upgrade(mask,scores,method,budget,r,rounds)
                if method=="I0_layer" and r<rounds: continue
                row,scores = branch.evaluate(mask,grad=(method=="I*_R5" and r<5))
                if method in traj: traj[method][r].append(dict(id=doc,**row))
            rows[method].append(dict(id=doc,**row))
            masks[method].append(mask)
        del branch
    result,diag = {},dict(trajectory={},composition={},needle_enrichment={})
    for method in METHODS:
        count = int(masks[method][0].sum())
        assert all(int(m.sum())==count for m in masks[method])
        bpe = 2.25+count/UNITS*(FORMATS[target][2]-4608)*8/16384
        entry = dict(upgraded=count,realized_bpe=bpe,dev_val=summarize(rows[method]),raw=rows[method])
        if method in lut:
            entry.update(dev_cal=summarize(cal_rows[method]),dev_cal_raw=cal_rows[method])
            slots = lut[method][-1][:,:,:,0] if method=="I0_head" else lut[method][-1][:,:,0,0]
            entry["frozen_slots"] = slots.nonzero().tolist()
        result[method] = entry
        if method in traj:
            diag["trajectory"][method] = [dict(round=r,**summarize(v)) for r,v in enumerate(traj[method])]
            diag["composition"][method] = composition(masks[method])
        if task=="B" and method.startswith("I*"):
            diag["needle_enrichment"][method] = enrichment(masks[method],val)
    return result,diag


def run(task, root):
    global EOS
    start=time.monotonic()
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    splits=read(root/"splits.json")
    check_splits(splits)
    model_dir=root/"model"
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,dtype=torch.bfloat16,
                                               attn_implementation="sdpa").to("cuda").eval().requires_grad_(False)
    c=model.config
    assert (c.model_type,c.num_hidden_layers,c.num_attention_heads,c.num_key_value_heads,c.hidden_size)==("qwen2",28,28,4,3584)
    eos=model.generation_config.eos_token_id
    EOS = {eos} if isinstance(eos,int) else set(eos)
    samples={k:[prepare(model,tok,task,doc,root) for doc in splits[task][k]] for k in ("Dev/Cal","Dev/Val")}
    anchors={name:[] for name in ("FP16","C0","C_g","C_b")}
    metrics,diag={},{}
    for axis in AXES:
        metrics[axis],diag[axis]=run_axis(model,tok,task,axis,samples["Dev/Cal"],samples["Dev/Val"],anchors)
        print(task,axis,"complete",flush=True)
    metrics["anchors"]={k:dict(dev_val=summarize(v),raw=v) for k,v in anchors.items()}
    diag.update(runtime_seconds=time.monotonic()-start,peak_vram_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_vram_reserved_bytes=torch.cuda.max_memory_reserved())
    dump(root/f"task-{task}.json",dict(metrics=metrics,diag=diag,
         samples={k:[s["meta"] for s in v] for k,v in samples.items()},
         env=dict(torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                  cuda=torch.version.cuda,eos=sorted(EOS))))


def merge(root):
    splits=read(root/"splits.json")
    check_splits(splits)
    results={t:read(root/f"task-{t}.json") for t in "AB"}
    for t,v in results.items():
        for k,docs in v["samples"].items():
            assert [s["id"] for s in docs]==splits[t][k]
        assert all(len(a["raw"])==16 for a in v["metrics"]["anchors"].values())
        for axis,(_,budget) in AXES.items():
            for m,row in v["metrics"][axis].items():
                assert len(row["raw"])==16
                assert row["upgraded"]==budget if m.startswith("I*") else len(row["dev_cal_raw"])==16
    config=dict(experiment="EXP-01_gate0",model="Qwen/Qwen2.5-7B-Instruct",revision=REV,
        model_file_manifest=read(root/"model-manifest.json"),dtype="bfloat16",weights_frozen=True,
        attention="sdpa",seed=42,page_tokens=128,prefix_tokens=3840,protected=["page 0","entire suffix"],
        pool_pages=[1,29],grid=dict(order=["layer","K/V","kv_head","page_minus_one"],shape=GRID,units=UNITS),
        quantizer=dict(K="group token axis per channel",V="group channel axis per token",zero_point="minimum",
                       scale="max((max-min)/(2**bits-1),1e-8)",rounding="ties to even",arithmetic="FP32 fake quant, BF16 reconstruction",
                       metadata="4 bytes/group (FP16 scale + FP16 minimum) in byte model"),
        formats={k:dict(bits=b,group=g,unit_bytes=n) for k,(b,g,n) in FORMATS.items()},
        axes=AXES,rounds=5,target_bpe=2.65,rounding="nearest final whole slot; nearest cumulative r/5; ties up",
        score="negative gradient dot (target minus C0), divided by delta bytes",
        ranking="stable descending, ties in storage order; only remaining C0 slots or units",
        fp_reference="one clean prefix prefill per document; first A target uses its final cached logit",
        data="PG-19 train, deepmind-gutenberg, sorted train/<integer>.txt of at least 65536 bytes, random.Random(42).shuffle",
        partition="first 96 IDs for A, next 96 for B; each Cal 16, Val 16, Test 64",
        splits=splits,split_hashes={t:{k:sha(("\n".join(ids)+"\n").encode()) for k,ids in s.items()} for t,s in splits.items()},
        test_split_touched=False,samples={t:v["samples"] for t,v in results.items()},
        sample_rng="Python Random(int(SHA256('42/{task}/{document_id}'),16)); uniform contiguous window",
        task_A="256 suffix targets, full vocab forward KL and exp(mean NLL) per sample",
        task_B=dict(query=QUERY,needle=NEEDLE,keys=["ALPHA","BRAVO"],answer=" {ALPHA} {BRAVO}",
                    placement="sample two pages without replacement; replace centered equal-length span in each",
                    teacher_forcing="answer tokens only; prefix/query/answer encoded separately without special tokens",
                    decoding="greedy, stop at model EOS or 32 new tokens",Strict_EM="all digit runs exactly equal the ordered pair",
                    Needle_Recall="fraction of two values appearing as exact digit runs"),
        summary="unweighted mean and population std over sample metrics",
        diagnostic_conventions="layers zero-based; page bands [1,10], [11,20], [21,29]; enrichment pooled within K or V",
        environment={t:v["env"] for t,v in results.items()},plugin_sha256=sha(Path(__file__).read_bytes()))
    out=root/"out"
    out.mkdir(exist_ok=True)
    # JSON is also valid YAML 1.2.
    dump(out/"config.yaml",config)
    dump(out/"metrics.json",{t:v["metrics"] for t,v in results.items()})
    dump(out/"diag.log",{t:v["diag"] for t,v in results.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",choices=("A","B","merge"),required=True)
    parser.add_argument("--work",type=Path,required=True)
    args=parser.parse_args()
    if args.task=="merge": merge(args.work)
    else: run(args.task,args.work)
