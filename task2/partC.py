"""Part C: KV-cache compression of Qwen2.5-1.5B-Instruct at one matched, case-specific byte budget.

Budget (per prompt) = serialised bytes of the uniform INT4 channel-wise-K / token-wise-V cache of the pre-question
context  (Mb(L_ctx), group 64, 4 B metadata/group, FP16 trailing L mod 64 tokens).  Five compressed policies + FP16 ref:
  ref        full FP16 cache
  sinkrecent FP16 retention: 8 sink + most recent positions, as many as the budget allows
  qaware     FP16 retention: 8 sink + 64 recent + highest question-attention positions (SnapKV-inspired, simplified)
  int4_tok   INT4, token-wise K and V                (all positions kept)
  int4_chk   INT4, channel-wise K / token-wise V     (all positions kept)  == the budget reference itself
  hybrid     8 sink + 64 recent + top-importance FP16 positions, rest INT2 channel-K/token-V in complete 64-groups
Retention is SHARED across all heads and layers (one global token set; scores averaged over layers, heads and
question queries).  Gold evidence spans are used only for the evidence-retention diagnostic, never by a policy.
Quantised caches are evaluated by dequantising into the FP16 cache tensors (fake-quant through the REAL packer);
serialised bytes are those of the packed tensors.
"""
import copy, gzip, json, os, re, time
import numpy as np
import torch
import torch.nn.functional as F

import kvq
from kvq import GS, Dims

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SINK, RECENT, IDX_BYTES, MAX_NEW = 8, 64, 4, 12
POLICIES = ["ref", "sinkrecent", "qaware", "int4_tok", "int4_chk", "hybrid"]


def sync():
    torch.cuda.synchronize()


def timed(fn):
    sync(); t = time.perf_counter(); r = fn(); sync()
    return r, (time.perf_counter() - t) * 1000.0


# ----------------------------------------------------------------------------- data / encoding
def load_cases(data_dir):
    p = os.path.join(data_dir, "data", "kv_retrieval", "kv_retrieval_cases.jsonl.gz")
    return [json.loads(l) for l in gzip.open(p, "rt")]


def encode_case(tok, case):
    rendered = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], tokenize=False, add_generation_prompt=True)
    enc = tok(rendered, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    u0 = rendered.find(case["user_text"]); assert u0 >= 0
    qc = rendered.rfind("QUESTION_BEGIN"); assert qc > 0
    split = next(i for i, (a, b) in enumerate(offs) if b > qc)         # first token reaching the question block
    es, ee = u0 + case["evidence_char_start"], u0 + case["evidence_char_end"]
    evid = [i for i, (a, b) in enumerate(offs) if a < ee and b > es]
    return dict(ids=ids, split=split, evidence=evid, L=len(ids), rendered_head=rendered[:60])


def extract(text):
    m = re.search(r"(?<!\d)(\d{5})(?!\d)", text)
    return m.group(1) if m else None


# ----------------------------------------------------------------------------- cache helpers
def make_cache(kv):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(kv):
        c.update(k.unsqueeze(0).clone(), v.unsqueeze(0).clone(), i)
    return c


def cache_kv(cache):
    return [(l.keys[0], l.values[0]) for l in cache.layers]


@torch.no_grad()
def forward_ids(model, ids, cache, abs_start):
    """Run `ids` through the model with an (edited) cache.  Absolute rotary positions start at abs_start;
    cache_position is the PHYSICAL cache length (consistent after eviction)."""
    n = len(ids)
    phys = cache.get_seq_length()
    x = torch.tensor([ids], device=model.device)
    return model(input_ids=x, past_key_values=cache, use_cache=True,
                 position_ids=torch.arange(abs_start, abs_start + n, device=model.device)[None],
                 cache_position=torch.arange(phys, phys + n, device=model.device)).logits[0]


class QState:
    """Keeps the 'complete 64-token groups are quantised, the FP16 tail is not' invariant while tokens are appended."""
    def __init__(self, layout, bits, n_quant, nl):
        self.layout, self.bits, self.nq = layout, bits, [n_quant] * nl

    @torch.no_grad()
    def maintain(self, cache):
        for i, layer in enumerate(cache.layers):
            while layer.keys.shape[2] - self.nq[i] >= GS:
                a = self.nq[i]
                kh, vh, _ = kvq.qdq_block(layer.keys[:, :, a:a + GS], layer.values[:, :, a:a + GS], self.layout, self.bits)
                layer.keys[:, :, a:a + GS], layer.values[:, :, a:a + GS] = kh, vh
                self.nq[i] += GS


def kl_div(p_logits, q_logits):
    """KL(P || Q), P = reference logits, Q = policy logits, over the full vocabulary (FP32)."""
    lp, lq = F.log_softmax(p_logits.float(), -1), F.log_softmax(q_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


# ----------------------------------------------------------------------------- importance (question-aware scoring)
@torch.no_grad()
def score_importance(model, kv_ctx, suffix_ids, L_ctx):
    """Attention from the question/observation suffix onto context keys.  Runs the suffix through a COPY of the
    FP16 cache with the working SDPA model; forward hooks recompute the suffix queries from the layer input
    (q_proj + RoPE) and form masked FP32 softmax attention against the already rotary-positioned cached keys.
    Returns per-position importance averaged over layers, heads and suffix queries (shared selection)."""
    from transformers.models.qwen2.modeling_qwen2 import rotate_half
    cfg = model.config
    Hq, Hkv, dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
    n = len(suffix_ids)
    acc = torch.zeros(L_ctx, device=model.device)
    handles = []

    def hook(mod, args, kwargs, out):
        h = kwargs.get("hidden_states", args[0] if args else None)
        cos, sin = kwargs["position_embeddings"]
        cache = kwargs.get("past_key_values", kwargs.get("past_key_value"))
        q = mod.q_proj(h).view(1, n, Hq, dh).transpose(1, 2)
        q = (q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)).float()
        K = cache.layers[mod.layer_idx].keys.float().repeat_interleave(Hq // Hkv, dim=1)
        s = torch.matmul(q, K.transpose(-1, -2)) / dh ** 0.5                        # (1,Hq,n,L_ctx+n)
        j = torch.arange(K.shape[2], device=s.device)[None, :]
        t = (L_ctx + torch.arange(n, device=s.device))[:, None]
        s = s.masked_fill(j > t, float("-inf"))
        a = torch.softmax(s, -1)[..., :L_ctx]
        acc.add_(a.mean((0, 1, 2)))

    for layer in model.model.layers:
        handles.append(layer.self_attn.register_forward_hook(hook, with_kwargs=True))
    try:
        forward_ids(model, suffix_ids, make_cache(kv_ctx), L_ctx)
    finally:
        for h in handles:
            h.remove()
    return (acc / len(model.model.layers)).cpu()


# ----------------------------------------------------------------------------- policies
def fp16_retention_n(dims, budget):
    """Largest number of FP16 positions (K+V all layers, + 4 B index each) fitting the budget."""
    return int(budget // (dims.fp16_token_bytes() + IDX_BYTES))


def select_sinkrecent(L, n):
    keep = list(range(SINK)) + list(range(L - (n - SINK), L))
    return sorted(set(keep))


def select_qaware(L, n, imp):
    fixed = set(range(SINK)) | set(range(L - RECENT, L))
    rest = [i for i in torch.argsort(imp, descending=True).tolist() if i not in fixed]
    return sorted(fixed | set(rest[:max(n - len(fixed), 0)]))


def hybrid_plan(L, dims, budget, imp):
    """Choose the number h of extra FP16 positions: scan h and keep the largest whose TOTAL actual bytes <= budget.
    Low set = everything not FP16; its complete 64-groups go to INT2, the incomplete residual (the r most important
    low positions) stays FP16.  Bytes = FP16 positions + 4 B index each + presence bitmap (ceil(L/8)) + INT2 groups."""
    fixed = sorted(set(range(SINK)) | set(range(L - RECENT, L)))
    fixed_set = set(fixed)
    order = [i for i in torch.argsort(imp, descending=True).tolist() if i not in fixed_set]
    best = None
    for h in range(0, len(order) + 1):
        P_low = L - len(fixed) - h
        g, r = divmod(P_low, GS)
        n16 = len(fixed) + h + r
        b = n16 * (dims.fp16_token_bytes() + IDX_BYTES) + (L + 7) // 8 + g * dims.channels * (GS * 2 // 8 + 4)
        if b <= budget:
            best = (h, g, r, b)
    h, g, r, b = best
    extra = order[:h]
    low = sorted(set(range(L)) - set(fixed) - set(extra))
    low_by_imp = sorted(low, key=lambda i: -float(imp[i]))
    resid = low_by_imp[:r]
    int2 = sorted(set(low) - set(resid))
    assert len(int2) == g * GS
    fp16 = sorted(set(fixed) | set(extra) | set(resid))
    return dict(fp16=fp16, int2=int2, h=h, groups=g, residual=r, bytes=b)


@torch.no_grad()
def build_policy(policy, kv, L, dims, budget, imp):
    """Returns (list of per-layer (K,V) physical tensors, kept original positions, QState or None, info dict)."""
    info = dict(policy=policy)
    allpos = list(range(L))
    if policy == "ref":
        info["stored_bytes"] = dims.m16(L)
        return [(k.clone(), v.clone()) for k, v in kv], allpos, None, info
    if policy in ("sinkrecent", "qaware"):
        n = fp16_retention_n(dims, budget)
        keep = select_sinkrecent(L, n) if policy == "sinkrecent" else select_qaware(L, n, imp)
        idx = torch.tensor(keep, device=kv[0][0].device)
        info.update(n_fp16=len(keep), stored_bytes=len(keep) * (dims.fp16_token_bytes() + IDX_BYTES), index_bytes=len(keep) * IDX_BYTES)
        return [(k[:, idx].clone(), v[:, idx].clone()) for k, v in kv], keep, None, info
    if policy in ("int4_tok", "int4_chk"):
        layout = "token" if policy == "int4_tok" else "channel"
        out, tot = [], 0
        for k, v in kv:
            kh, vh, nb = kvq.qdq_block(k.unsqueeze(0), v.unsqueeze(0), layout, 4)
            tot += nb; out.append((kh[0], vh[0]))
        info.update(stored_bytes=tot, n_fp16=L % GS, formula_bytes=dims.mb(L, 4))
        return out, allpos, QState(layout, 4, (L // GS) * GS, dims.nl), info
    if policy == "hybrid":
        plan = hybrid_plan(L, dims, budget, imp)
        i2 = torch.tensor(plan["int2"], device=kv[0][0].device)
        out, tot = [], 0
        for k, v in kv:
            kk, vv = k.clone(), v.clone()
            if len(plan["int2"]):
                kh, vh, nb = kvq.qdq_block(k[:, i2].unsqueeze(0), v[:, i2].unsqueeze(0), "channel", 2)
                kk[:, i2], vv[:, i2] = kh[0], vh[0]; tot += nb
            out.append((kk, vv))
        n16 = len(plan["fp16"])
        info.update(stored_bytes=tot + n16 * (dims.fp16_token_bytes() + IDX_BYTES) + (L + 7) // 8, n_fp16=n16, extra_fp16=plan["h"],
                    int2_groups=plan["groups"], fp16_residual=plan["residual"], plan_bytes=plan["bytes"], int2_bytes_measured=tot)
        return out, plan["fp16"], None, info
    raise ValueError(policy)


# ----------------------------------------------------------------------------- one prompt, one policy
@torch.no_grad()
def evaluate_policy(model, tok, enc, case, policy, kv, dims, budget, imp, ref_cache=None):
    L, split = enc["split"], enc["split"]
    suffix = enc["ids"][split:]
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    mem0 = torch.cuda.memory_allocated()
    (built, build_ms) = timed(lambda: build_policy(policy, kv, L, dims, budget, imp))
    kvp, keep, qstate, info = built
    code_ids = tok(case["code"], add_special_tokens=False)["input_ids"]
    rec = dict(build_ms=build_ms, **info)
    rec["fp16_tensor_bytes_allocated"] = sum(k.numel() * 2 + v.numel() * 2 for k, v in kvp)
    rec["frac_of_fp16"] = info["stored_bytes"] / dims.m16(L)
    ev = set(enc["evidence"])
    if policy in ("sinkrecent", "qaware", "hybrid", "ref"):
        rec["evidence_retained_frac"] = len(ev & set(keep)) / max(len(ev), 1)
    else:
        rec["evidence_retained_frac"] = None

    # --- teacher-forced pass: gold code appended -> NLL and logit KL
    cache = make_cache(kvp)
    if qstate: qstate.nq = list(qstate.nq)
    lg, pre_ms = timed(lambda: forward_ids(model, suffix, cache, L))
    if qstate: qstate.maintain(cache)
    last = lg[-1]
    tf_in = code_ids[:-1]
    lg_tf = forward_ids(model, tf_in, cache, L + len(suffix)) if tf_in else lg[-1:][:0]
    all_logits = torch.cat([last[None], lg_tf], 0)                        # predicts code tokens 0..4
    tgt = torch.tensor(code_ids, device=all_logits.device)
    nll = F.cross_entropy(all_logits.float(), tgt, reduction="none")
    rec.update(prefill_suffix_ms=pre_ms, nll_sum=float(nll.sum()), nll_mean=float(nll.mean()), last_logits_finite=bool(torch.isfinite(last).all()))
    rec["_last"] = last.float().cpu(); rec["_tf"] = all_logits.float().cpu()
    del cache

    # --- free-running greedy generation (cache rebuilt, quantisation applied to generated entries as well)
    cache = make_cache(kvp)
    qs = QState(qstate.layout, qstate.bits, qstate.nq[0], dims.nl) if qstate else None
    qs_n0 = (L // GS) * GS
    if qs: qs.nq = [qs_n0] * dims.nl
    sync(); t0 = time.perf_counter()
    lg = forward_ids(model, suffix, cache, L)
    if qs: qs.maintain(cache)
    gen, nxt, pos = [], int(lg[-1].argmax()), L + len(suffix)
    for _ in range(MAX_NEW):
        gen.append(nxt)
        if nxt in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            break
        lg = forward_ids(model, [nxt], cache, pos); pos += 1
        if qs: qs.maintain(cache)
        nxt = int(lg[-1].argmax())
    sync(); rec["gen_ms"] = (time.perf_counter() - t0) * 1000.0
    text = tok.decode(gen, skip_special_tokens=True)
    pred = extract(text)
    rec.update(gen_text=text, pred=pred, correct=bool(pred == case["code"]), n_gen=len(gen))
    n_new = len(suffix) + len(gen)
    rec["decode_time_component_bytes_fp16"] = dims.m16(n_new)               # shared question + generated tokens (FP16)
    phys_ctx = len(keep) if policy not in ("int4_tok", "int4_chk") else L
    rec["total_live_bytes_end"] = (dims.mb(L + n_new, 4) if policy in ("int4_tok", "int4_chk") else info["stored_bytes"] + dims.m16(n_new))
    rec["peak_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
    rec["peak_over_baseline_mb"] = (torch.cuda.max_memory_allocated() - mem0) / 2**20
    del cache
    return rec, keep


# ----------------------------------------------------------------------------- validation (C1)
@torch.no_grad()
def validate_reference(model, tok, cases, dims, n=6):
    out = []
    for case in cases[:: max(len(cases) // n, 1)][:n]:
        enc = encode_case(tok, case)
        ids, split = enc["ids"], enc["split"]
        full = model(input_ids=torch.tensor([ids], device=model.device), logits_to_keep=1).logits[0, -1].float()
        from transformers import DynamicCache
        c = DynamicCache()
        model(input_ids=torch.tensor([ids[:split]], device=model.device), past_key_values=c, use_cache=True, logits_to_keep=1)
        kv = cache_kv(c)
        lg = forward_ids(model, ids[split:], make_cache(kv), split)[-1].float()
        # 100% retention via the editing path (gather all indices)
        kv_all = [(k[:, torch.arange(split, device=k.device)], v[:, torch.arange(split, device=v.device)]) for k, v in kv]
        lg2 = forward_ids(model, ids[split:], make_cache(kv_all), split)[-1].float()
        ref_gen = model.generate(torch.tensor([ids], device=model.device), max_new_tokens=MAX_NEW, do_sample=False)[0, len(ids):]
        ref_text = tok.decode(ref_gen, skip_special_tokens=True)
        out.append(dict(id=case["id"], L=len(ids), split=split, max_abs_logit_diff_split=float((full - lg).abs().max()),
                        max_abs_logit_diff_edit=float((full - lg2).abs().max()), argmax_equal=bool(full.argmax() == lg.argmax() == lg2.argmax()),
                        finite=bool(torch.isfinite(full).all() and torch.isfinite(lg).all()), hf_generate_text=ref_text))
    return out


# ----------------------------------------------------------------------------- main loop
@torch.no_grad()
def run(data_dir, out_dir, limit=None, log=print, seed=6304):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import model_info
    import gc
    gc.collect(); torch.cuda.empty_cache()
    log(f"[C] GPU memory in use at start: {torch.cuda.memory_allocated() / 2**20:.0f} MB")
    torch.manual_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    dims = Dims(model.config)
    try:
        rev = model_info(MODEL).sha
    except Exception:
        rev = None
    cases = load_cases(data_dir)
    if limit:
        cases = cases[::max(len(cases) // limit, 1)][:limit]
    meta = dict(model=MODEL, revision=rev, dtype="float16", attn=model.config._attn_implementation, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0), n_cases=len(cases), layers=dims.nl, hkv=dims.hkv, dh=dims.dh, group=GS,
                sink=SINK, recent=RECENT, idx_bytes=IDX_BYTES, max_new=MAX_NEW, policies=POLICIES,
                retention="shared across heads/layers (one global token set)", importance="mean attention of question suffix queries over layers/heads/queries")
    json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=1)
    json.dump(validate_reference(model, tok, cases, dims), open(f"{out_dir}/c1_validation.json", "w"), indent=1)
    gc.collect(); torch.cuda.empty_cache()
    log(f"[C1] validation written; GPU memory in use: {torch.cuda.memory_allocated() / 2**20:.0f} MB")
    show_ids = {c["id"] for c in cases if c["distractors"] == 8 and c["id"].endswith("-00")}
    recs, aligned = [], []
    f = open(f"{out_dir}/per_prompt_policy.jsonl", "w")
    for ci, case in enumerate(cases):
        enc = encode_case(tok, case)
        L, split = enc["L"], enc["split"]
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        c = __import__("transformers").DynamicCache()
        _, prefill_ms = timed(lambda: model(input_ids=torch.tensor([enc["ids"][:split]], device="cuda"), past_key_values=c, use_cache=True, logits_to_keep=1))
        prefill_peak = torch.cuda.max_memory_allocated() / 2**20
        kv = [(k.clone(), v.clone()) for k, v in cache_kv(c)]
        del c
        budget = dims.mb(split, 4)
        imp, score_ms = timed(lambda: score_importance(model, kv, enc["ids"][split:], split))
        ref_last = ref_tf = None
        sel, cur = {}, []
        for pol in POLICIES:
            rec, keep = evaluate_policy(model, tok, enc, case, pol, kv, dims, budget, imp)
            if pol == "ref":
                ref_last, ref_tf, ref_correct = rec["_last"], rec["_tf"], rec["correct"]
            rec["id"], rec["target_tokens"], rec["position"], rec["distractors"] = case["id"], case["target_tokens"], case["position"], case["distractors"]
            rec.update(L_total=L, L_ctx=split, budget_bytes=budget, prefill_ms=prefill_ms, prefill_peak_mb=prefill_peak, score_ms=score_ms if pol in ("qaware", "hybrid") else 0.0,
                       n_evidence=len(enc["evidence"]), gold=case["code"], policy=pol)
            rec["ref_correct"] = ref_correct
            kl_tf = kl_div(ref_tf, rec["_tf"])
            rec.update(kl_last=float(kl_div(ref_last, rec["_last"])), kl_tf_mean=float(kl_tf.mean()), kl_tf=[float(x) for x in kl_tf])
            rec.pop("_last"); rec.pop("_tf")
            if pol != "ref":
                assert rec["stored_bytes"] <= budget, (case["id"], pol, rec["stored_bytes"], budget)
            sel[pol] = keep
            cur.append(rec)
        # reconstruction error of the two INT4 layouts (relative L2, K and V separately, averaged over layers)
        for pol, layout in (("int4_tok", "token"), ("int4_chk", "channel")):
            ek, ev_ = [], []
            for k, v in kv:
                kh, vh, _ = kvq.qdq_block(k.unsqueeze(0), v.unsqueeze(0), layout, 4)
                ek.append(float((kh[0].float() - k.float()).norm() / k.float().norm())); ev_.append(float((vh[0].float() - v.float()).norm() / v.float().norm()))
            for r in cur:
                if r["policy"] == pol:
                    r["recon_err_K"], r["recon_err_V"] = float(np.mean(ek)), float(np.mean(ev_))
        for r in cur:
            f.write(json.dumps(r) + "\n")
        f.flush(); recs.extend(cur)
        if case["id"] in show_ids:
            aligned.append(dict(id=case["id"], gold=case["code"], evidence_tokens=[min(enc["evidence"]), max(enc["evidence"])], L_ctx=split,
                                gens={r["policy"]: r["gen_text"] for r in cur},
                                fp16_positions={p: _ranges(sel[p]) for p in ("sinkrecent", "qaware", "hybrid")}))
        if ci % 10 == 0:
            log(f"  [C] {ci + 1}/{len(cases)} {case['id']} L={L} budget={budget / 1e6:.1f}MB "
                + " ".join(f"{r['policy']}={'Y' if r['correct'] else 'n'}" for r in cur))
    f.close()
    json.dump(aligned, open(f"{out_dir}/aligned_generations.json", "w"), indent=1)
    return recs


def _ranges(idx):
    idx = sorted(idx); out = []
    for i in idx:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


# ----------------------------------------------------------------------------- systems benchmark (C5)
@torch.no_grad()
def bench_codec(out_dir, model=None, reps=10, warm=3, log=print):
    """Real packed-cache encode/decode and decode-step timing, batch 1 and 8, context 2048 and 4096."""
    from transformers import AutoModelForCausalLM, DynamicCache
    own = model is None
    if own:
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    dims = Dims(model.config)
    rows = []

    def tm(fn):
        for _ in range(warm):
            fn()
        sync(); ts = []
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); sync(); ts.append(s.elapsed_time(e))
        return float(np.median(ts)), float(np.mean(ts)), float(np.std(ts))

    for B in (1, 8):
        for L in (2048, 4096):
            kv = [(torch.randn(B, dims.hkv, L, dims.dh, device="cuda").half(), torch.randn(B, dims.hkv, L, dims.dh, device="cuda").half()) for _ in range(dims.nl)]
            tok_ids = torch.zeros(B, 1, dtype=torch.long, device="cuda")
            fp16_bytes = sum(k.numel() * 2 + v.numel() * 2 for k, v in kv)

            def step_ref():
                c = DynamicCache()
                for i, (k, v) in enumerate(kv):
                    c.update(k, v, i)
                model(input_ids=tok_ids, past_key_values=c, use_cache=True, position_ids=torch.full((B, 1), L, device="cuda"),
                      cache_position=torch.tensor([L], device="cuda"))
            r_ref = tm(step_ref)
            for name, layout, bits in (("int4_tok", "token", 4), ("int4_chk", "channel", 4), ("int2_chk", "channel", 2)):
                encs = []
                def enc_all():
                    encs.clear(); [encs.append(kvq.enc_layer(k, v, layout, bits)) for k, v in kv]
                enc_ms = tm(enc_all)
                nbytes = sum(kvq.layer_bytes(e) for e in encs)
                dec_ms = tm(lambda: [kvq.dec_layer(e) for e in encs])

                def step_q():
                    c = DynamicCache()
                    for i, e in enumerate(encs):
                        k, v = kvq.dec_layer(e); c.update(k, v, i)
                    model(input_ids=tok_ids, past_key_values=c, use_cache=True, position_ids=torch.full((B, 1), L, device="cuda"),
                          cache_position=torch.tensor([L], device="cuda"))
                step_ms = tm(step_q)
                formula = dims.mb(L, bits) * B
                rows.append(dict(batch=B, L=L, method=name, bits=bits, layout=layout, serialized_bytes=nbytes, formula_bytes=formula,
                                 bytes_match=nbytes == formula, fp16_bytes=fp16_bytes, ratio=nbytes / fp16_bytes,
                                 encode_ms_median=enc_ms[0], encode_ms_mean=enc_ms[1], encode_ms_std=enc_ms[2],
                                 decode_ms_median=dec_ms[0], decode_ms_mean=dec_ms[1], decode_ms_std=dec_ms[2],
                                 step_with_unpack_ms_median=step_ms[0], step_with_unpack_ms_std=step_ms[2],
                                 step_fp16_ms_median=r_ref[0], step_fp16_ms_std=r_ref[2]))
                del encs
            del kv
            torch.cuda.empty_cache()
            log(f"  [C5] B={B} L={L} done")
    json.dump(rows, open(f"{out_dir}/codec_bench.json", "w"), indent=1)
    return rows
