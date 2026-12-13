"""EXP-14 physical-order prefill and graph-replayed W=1 decode."""
import importlib
import time

import torch
import triton
import triton.language as tl
from transformers.cache_utils import DynamicCache

from exp_12_part_a import _offline
from exp_13_write import _pack_page
from exp_14_kernels import read, workspace

DENSE = "BF16_Dense"
QUANT = ("Unconstrained", "Shared_PA")
BF = torch.bfloat16


def _ints(x):
    return torch.tensor(x, device="cuda", dtype=torch.int32)


@triton.jit
def _append(K, V, DEST, LAST, LEN, H: tl.constexpr):
    bh = tl.program_id(0)
    d = tl.arange(0, 128)
    page = tl.load(LAST + bh // H)
    off = ((page * 2 * H + bh % H) * 128 + tl.load(LEN) - 1) * 128 + d
    tl.store(DEST + off, tl.load(K + bh * 128 + d))
    tl.store(DEST + off + H * 16384, tl.load(V + bh * 128 + d))


class Layer:
    def __init__(self, pairs, batch, ctrl):
        self.h = h = len(pairs)
        self.pairs = pairs
        widths = [v for axis in zip(*pairs) for v in axis]
        self.strides = {w: widths.count(w)*2048*w for w in (2, 4)}
        self.bases = {2: 0, 4: self.strides[2]*batch*(ctrl+2)}
        offsets = self.bases.copy()
        slots = []
        for w in widths:
            slots.append((offsets[w], self.strides[w]))
            offsets[w] += 2048*w
        self.host_desc = [(i, *pair, *slots[i], *slots[h+i]) for i, pair in enumerate(pairs)]
        self.desc = _ints(self.host_desc)
        self.code = torch.empty(batch*(ctrl+2)*sum(self.strides.values()),
                                device="cuda", dtype=torch.uint8)
        self.meta = torch.empty((batch*(ctrl+2), 2, h, 128, 2), device="cuda", dtype=BF)
        self.dense = torch.zeros((3*batch, 2, h, 128, 128), device="cuda", dtype=BF)
        # Prefix rows are book-major. Each seal writes one contiguous batch of rows.
        self.dest = []
        for seg in range(2):
            start = batch*(ctrl+seg)
            desc = _ints([(i, k, v, ko+start*ks, ks, vo+start*vs, vs)
                          for i, k, v, ko, ks, vo, vs in self.host_desc])
            self.dest.append((desc, self.meta[start:start+batch]))

    def plane(self, width, index, ctrl):
        stride = self.strides[width]
        offset = self.bases[width] + index*ctrl*stride
        return self.code[offset:offset+ctrl*stride]


class Prefix(DynamicCache):
    """Hand off a prefix layer when HF produces its post-RoPE KV."""
    def __init__(self, cell, method):
        super().__init__()
        self.cell, self.method = cell, method

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        c = self.cell
        cache = c.layers[self.method][layer_idx]
        def pages(t):
            return t.view(c.h, c.pages-2, 128, 128).transpose(0, 1)
        kv = torch.stack((pages(key_states), pages(value_states)), 1)
        if self.method == DENSE:
            cache[:-2].copy_(kv)
        else:
            cache.dense[0].copy_(kv[0])
            cache.dense[1].copy_(kv[-1])
            _pack_page[(8, 2*c.h, c.ctrl)](kv, c.prefix_ids, cache.desc, cache.code,
                                            cache.meta, c.h, num_warps=4)
        return key_states, value_states


class Engine:
    def __init__(self, model, tables):
        self.model = model
        cfg = model.config
        self.h = h = cfg.num_key_value_heads
        self.g = cfg.num_attention_heads // h
        self.order = {DENSE: [list(range(h)) for _ in model.model.layers]}
        self.bits = {}
        self.current = DENSE
        self.length = None
        self.prefixes = {}
        self.rope = importlib.import_module(type(model.model.layers[0].self_attn).__module__).apply_rotary_pos_emb
        tab = tables["3.000"]
        for method, name in zip(QUANT, ("NLGN_Unverified", "Shared_PA")):
            self.order[method] = perm = tab[name+"_physical_to_logical"]
            self.bits[method] = [[tuple(4 if tab[name][(2*l+a)*h+i] == 3 else 2
                                       for a in range(2)) for i in layer]
                                 for l, layer in enumerate(perm)]

    @torch.inference_mode()
    def select(self, method):
        # Reuse weight addresses across graphs. All order changes precede prefill/replay.
        if self.current != method:
            change = [[old.index(i) for i in new] for old, new in
                      zip(self.order[self.current], self.order[method])]
            _offline(self.model, change)
            self.current = method

    @torch.inference_mode()
    def cell(self, length, batch):
        if length != self.length:
            self.length = length
            self.prefixes.clear()
        return Cell(self, length, batch)


class Cell:
    def __init__(self, engine, length, batch):
        self.engine, self.length, self.b = engine, length, batch
        self.select = engine.select
        self.h, self.g = h, g = engine.h, engine.g
        self.pages = p = length//128
        self.ctrl = ctrl = p-4
        n = len(engine.model.model.layers)
        self.ws = workspace(batch, h, g, p+1)
        self.token = torch.empty((batch, 1), dtype=torch.long, device="cuda")
        self.pos = torch.empty_like(self.token)
        self.active_len = _ints([1])
        self.out = torch.empty((batch, engine.model.config.vocab_size), dtype=BF, device="cuda")
        self.prefix_ids = _ints(list(range(1, ctrl+1)))
        payload = {m: batch*sum(6*h*32768+(ctrl+2)*sum(2048*w+512 for pair in layer for w in pair)
                                for layer in engine.bits[m]) for m in QUANT}
        payload[DENSE] = n*batch*p*2*h*32768
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        cap, reserve = int(23.5*2**30), 256*2**20
        dual = total-free + reserve + sum(payload[m] for m in QUANT)
        projected = dual + payload[DENSE]
        self.methods = (*QUANT, DENSE) if projected < cap else QUANT
        self.residency = dict(cache_bytes=payload, device_used_before_caches_bytes=total-free,
                              capture_reserve_bytes=reserve, cap_bytes=cap,
                              weight_bytes=sum(x.numel()*x.element_size() for x in engine.model.parameters()),
                              dual_projected_bytes=dual, projected_bytes=projected,
                              dense_shortfall_bytes=max(0, projected-cap+1),
                              resident=list(self.methods))
        if dual >= cap:
            raise MemoryError(f"Compressed residency exceeds cap: {self.residency}")
        self.layers = {m:[Layer(pairs, batch, ctrl) for pairs in engine.bits[m]] for m in QUANT}
        if DENSE in self.methods:
            self.layers[DENSE] = [torch.zeros((batch*p, 2, h, 128, 128), device="cuda", dtype=BF)
                                  for _ in range(n)]
        self.ids, self.last, self.old = {}, {}, {}
        for seg in range(2):
            active, recent = (2-seg)*batch, (1+seg)*batch
            self.old[seg] = _ints([recent+b for b in range(batch)])
            self.last[False,seg] = _ints([active+b for b in range(batch)])
            self.last[True,seg] = _ints([b*p+p-2+seg for b in range(batch)])
            self.ids[False,seg] = _ints([
                [-1-b, *range(b*ctrl,(b+1)*ctrl), *([ctrl*batch+b] if seg else []),
                 -1-recent-b, -1-active-b] for b in range(batch)])
            self.ids[True,seg] = _ints([list(range(b*p, b*p+p-1+seg)) for b in range(batch)])
        self.tail, self.first, self.recent = {}, {}, {}
        self.graphs, self.queries, self.choices = {}, {}, {}
        self.stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(257)]

    def _snapshot(self, method):
        layers = self.layers[method]
        if method == DENSE:
            return [x[:-2].cpu() for x in layers]
        return [(x.plane(2,0,self.ctrl).cpu(), x.plane(4,0,self.ctrl).cpu(),
                 x.meta[:self.ctrl].cpu(), x.dense[:2].cpu()) for x in layers]

    def _load(self, method, index, saved):
        for x, src in zip(self.layers[method], saved):
            if method == DENSE:
                x[index*self.pages:(index+1)*self.pages-2].copy_(src, non_blocking=True)
            else:
                low, high, meta, full = src
                x.plane(2,index,self.ctrl).copy_(low, non_blocking=True)
                x.plane(4,index,self.ctrl).copy_(high, non_blocking=True)
                x.meta[index*self.ctrl:(index+1)*self.ctrl].copy_(meta, non_blocking=True)
                x.dense[index].copy_(full[0], non_blocking=True)
                x.dense[self.b+index].copy_(full[1], non_blocking=True)

    @torch.inference_mode()
    def prefill(self, method, books, keep=True):
        self.engine.select(method)
        model = self.engine.model
        prefixes = self.engine.prefixes
        self.queries.pop(method, None)
        if len(books) != self.b:
            raise ValueError("Prompt count differs from batch size")
        tokens = torch.tensor([book["ids"][-self.length:] for book in books], device="cuda")
        self.tail[method] = tokens[:, -256:].T.contiguous()
        first = []
        for b, book in enumerate(books):
            key = method, book["id"]
            if key in prefixes:
                scores, saved = prefixes[key]
                self._load(method, b, saved)
                first.append(scores.to("cuda"))
            else:
                if self.b != 1:
                    raise ValueError(f"Missing B=1 prefix for {key}")
                x = model.model(input_ids=tokens[:, :-256], past_key_values=Prefix(self, method),
                                use_cache=True).last_hidden_state
                scores = model.lm_head(x[:, -1])
                del x
                first.append(scores)
                if keep:
                    prefixes[key] = scores.cpu(), self._snapshot(method)
        self.first[method] = torch.cat(first)
        if method != DENSE:
            self.recent[method] = [x.dense[self.b:2*self.b].cpu() for x in self.layers[method]]

    def _reset(self, method):
        self.engine.select(method)
        if method != DENSE:
            for x, recent in zip(self.layers[method], self.recent[method]):
                x.dense[self.b:2*self.b].copy_(recent, non_blocking=True)
        self.pos.fill_(self.length-256)
        self.active_len.fill_(1)
        self.token.copy_(self.tail[method][0,:,None])

    def _step(self, method, mode, pps, seg, queries=None):
        model = self.engine.model
        decoder = model.model
        b, h, g = self.b, self.h, self.g
        dense = method == DENSE
        x = decoder.embed_tokens(self.token)
        cos, sin = decoder.rotary_emb(x, self.pos)
        for block, layer in zip(decoder.layers, self.layers[method]):
            a = block.self_attn
            n = block.input_layernorm(x)
            q = a.q_proj(n).view(b,1,h*g,128)
            k = a.k_proj(n).view(b,1,h,128)
            v = a.v_proj(n).view(b,1,h,128)
            if hasattr(a,"q_norm"):
                q, k = a.q_norm(q), a.k_norm(k)
            q,k = self.engine.rope(q.transpose(1,2),k.transpose(1,2),cos,sin)
            _append[(b*h,)](k.contiguous(),v,layer if dense else layer.dense,
                            self.last[dense,seg],self.active_len,h,num_warps=1)
            q = q.contiguous().view(b,h,g,128)
            if queries is not None:
                queries.append(q)
            y = read(q,layer,self.ids[dense,seg],self.active_len,self.ws,mode,pps)
            x = x + a.o_proj(y.view(b,1,h*g*128))
            x = x + block.mlp(block.post_attention_layernorm(x))
        self.out.copy_(model.lm_head(decoder.norm(x))[:,0])

    def _pack(self, method, seg):
        for x in self.layers[method]:
            desc, meta = x.dest[seg]
            _pack_page[(8,2*self.h,self.b)](x.dense,self.old[seg],desc,x.code,meta,self.h,num_warps=4)

    def _graph(self, call, temporary=False):
        graph = torch.cuda.CUDAGraph()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            graph.capture_begin(pool=None if temporary else self.pool)
            call()
            graph.capture_end()
        torch.cuda.current_stream().wait_stream(self.stream)
        return graph

    @torch.inference_mode()
    def prepare_tune(self, method):
        self._reset(method)
        self.queries[method] = []
        mode = method if method == DENSE else method+"_HoistedLUT"
        self._step(method,mode,1,0,self.queries[method])

    @torch.inference_mode()
    def tune(self, method, mode, pps):
        self.active_len.fill_(1)
        def stack():
            for q,x in zip(self.queries[method],self.layers[method]):
                read(q,x,self.ids[method==DENSE,0],self.active_len,self.ws,mode,pps)
        stack()
        graph = self._graph(stack, temporary=True)
        graph.replay()
        self.events[0].record()
        for i in range(5):
            graph.replay()
            self.events[i+1].record()
        self.events[5].synchronize()
        return [self.events[i].elapsed_time(self.events[i+1]) for i in range(5)]

    @torch.inference_mode()
    def capture(self, method, mode, pps):
        if self.choices.get(method) == (mode,pps):
            return
        self._reset(method)
        self._step(method,mode,pps,0)
        steps, packs = [], []
        for seg in range(2):
            steps.append(self._graph(lambda:self._step(method,mode,pps,seg)))
            if method != DENSE:
                packs.append(self._graph(lambda:self._pack(method,seg)))
        self.graphs[method] = steps,packs
        self.choices[method] = mode,pps

    @torch.inference_mode()
    def warmup(self, method, seconds=2):
        self._reset(method)
        torch.cuda.synchronize()
        end = time.perf_counter()+seconds
        while time.perf_counter() < end:
            for _ in range(4):
                self.graphs[method][0][0].replay()
            torch.cuda.synchronize()

    def _verify(self, method, seg):
        from exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze import (
            _unpack_pages10, _fake_pages10)
        peak = torch.zeros((),device="cuda")
        start = (self.ctrl+seg)*self.b
        for x in self.layers[method]:
            for i, row in enumerate(x.host_desc):
                for axis, name in enumerate(("channel","token")):
                    w = row[1+axis]
                    offset,stride = row[3+2*axis:5+2*axis]
                    code = x.code.as_strided((self.b,2048*w),(stride,1),offset+start*stride)
                    meta = x.meta[start:start+self.b,axis,i].contiguous().view(torch.uint8).flatten(1)
                    src = x.dense[(1+seg)*self.b:(2+seg)*self.b,axis,i]
                    actual = _unpack_pages10(code,meta,w,128,name,"BF16_32b")
                    ref = _fake_pages10(src,w,128,name,"BF16_32b")
                    peak = torch.maximum(peak,(actual.float()-ref.float()).abs().max())
        err = peak.item()
        if err != 0.0:
            raise RuntimeError(f"KILL: {method} seal {seg+1} max_abs_err={err}")
        return err

    @torch.inference_mode()
    def run(self, method, greedy=False, quality=False, verify=False):
        self._reset(method)
        self.queries.pop(method,None)
        steps,packs = self.graphs[method]
        if quality or greedy:
            logits = torch.empty((257,self.out.shape[-1]),device="cuda",dtype=BF)
            logits[0].copy_(self.first[method][0])
        if greedy:
            self.token.copy_(self.first[method].argmax(-1,keepdim=True))
        seals, err = 0,None
        self.events[0].record()
        for s in range(256):
            seg = s//128
            self.pos.fill_(self.length-256+s)
            self.active_len.fill_(s%128+1)
            if not greedy:
                self.token.copy_(self.tail[method][s,:,None])
            steps[seg].replay()
            if greedy:
                self.token.copy_(self.out.argmax(-1,keepdim=True))
            if quality or greedy:
                logits[s+1].copy_(self.out[0])
            seal = packs and s%128 == 127
            if seal:
                packs[seg].replay()
                seals += 1
            self.events[s+1].record()
            if seal and verify:
                err = self._verify(method,seg)
                if s == 127:
                    resume = torch.cuda.Event(enable_timing=True)
                    resume.record()
        self.events[-1].synchronize()
        if seals != (0 if method == DENSE else 2):
            raise RuntimeError(f"KILL: {method} seal count {seals}")
        times = [self.events[i].elapsed_time(self.events[i+1]) for i in range(256)]
        if seals and verify:
            times[128] = resume.elapsed_time(self.events[129])
        row = dict(samples_ms=times,seal_count=seals,pack_max_abs_err=err)
        if quality:
            row["logits"] = logits
        if greedy:
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f"KILL: {method} nonfinite greedy logits")
            row["tokens"] = logits[:-1].argmax(-1).tolist()
        return row
