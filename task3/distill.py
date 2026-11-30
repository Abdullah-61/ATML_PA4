"""LoRA draft distillation: off-policy (frozen teacher rollouts) vs on-policy (fresh student rollouts).

Student  : Qwen2.5-0.5B-Instruct, frozen FP16 backbone, FP32 LoRA (r=8, alpha=16, dropout 0) on q/k/v/o_proj.
Teacher  : Qwen2.5-1.5B-Instruct (also the speculative target), FP16, frozen.
Objective: forward token KL  KL(p_T(.|h) || q_phi(.|h))  over the full vocabulary at every supervised response prefix h.
Budget   : 40,000 teacher-scored response tokens per (method, seed): 30,000 mathematics + 10,000 short-form.
Updates  : one AdamW step (lr 3e-4, wd 0.01, constant) per >= 256 scored tokens, microbatch 1, FP16 autocast + dynamic grad
           scaler (unscale before clipping at global norm 1.0); KL normalised by the supervised tokens of the update.
The LoRA wrapper is written here (no PEFT dependency); merging adds (alpha/r) B A to the FP16 base weight in FP32.
"""
import json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from t3_common import chat_ids, eos_ids, seeded_gen, sync

R, ALPHA = 8, 16
QUOTA = dict(math=30_000, short=10_000)
CAPS = dict(math=192, short=32)
UPDATE_TOKENS = 256
LR, WD = 3e-4, 0.01
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    def __init__(self, base, r=R, alpha=ALPHA):
        super().__init__()
        self.base, self.scale, self.enabled = base, alpha / r, True
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


def add_lora(model, seed):
    """Wrap the target projections; A ~ kaiming-uniform (seeded), B = 0.  Returns the list of (name, module)."""
    g = torch.get_rng_state(); cg = torch.cuda.get_rng_state()
    torch.manual_seed(seed)
    mods = []
    for i, layer in enumerate(model.model.layers):
        for n in TARGET_MODULES:
            parent = layer.self_attn
            w = LoRALinear(getattr(parent, n))
            setattr(parent, n, w)
            mods.append((f"layers.{i}.{n}", w))
    torch.set_rng_state(g); torch.cuda.set_rng_state(cg)
    return mods


def lora_params(mods):
    return [p for _, m in mods for p in (m.A, m.B)]


def set_lora(mods, enabled):
    for _, m in mods:
        m.enabled = enabled


def adapter_state(mods):
    return {n: dict(A=m.A.detach().cpu(), B=m.B.detach().cpu()) for n, m in mods}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def merge_adapter(fresh_model, state):
    """W <- W + (alpha/r) B A  (computed in FP32, stored FP16) on a FRESH FP16 backbone; returns the model."""
    for i, layer in enumerate(fresh_model.model.layers):
        for n in TARGET_MODULES:
            lin = getattr(layer.self_attn, n)
            s = state[f"layers.{i}.{n}"]
            delta = (s["B"].to(lin.weight.device).float() @ s["A"].to(lin.weight.device).float()) * (ALPHA / R)
            lin.weight.copy_((lin.weight.float() + delta).to(lin.weight.dtype))
    return fresh_model


# ----------------------------------------------------------------------------- schedule / rollouts
class Schedule:
    """Fixed seeded round-robin permutations within the two categories (prompts are reused after exhaustion); the
    category of the next presentation is the one furthest behind its token quota (ties -> mathematics)."""
    def __init__(self, math_pool, short_pool, seed):
        self.pools = dict(math=math_pool, short=short_pool)
        self.perm, self.ptr = {}, dict(math=0, short=0)
        for c, pool in self.pools.items():
            idx = list(range(len(pool)))
            random.Random(f"PA4-T3-perm:{seed}:{c}").shuffle(idx)
            self.perm[c] = idx
        self.scored = dict(math=0, short=0)

    def next_category(self):
        open_ = [c for c in ("math", "short") if self.scored[c] < QUOTA[c]]
        if not open_:
            return None
        return min(open_, key=lambda c: (self.scored[c] / QUOTA[c], c != "math"))

    def next_prompt(self, cat):
        p = self.pools[cat][self.perm[cat][self.ptr[cat] % len(self.perm[cat])]]
        k = self.ptr[cat]; self.ptr[cat] += 1
        return p, k


@torch.no_grad()
def sample_responses(model, tok, prompts, cap, seed, batch=1):
    """Temperature-1, top-p-1 sampling with the model's own policy (HF generate; left padding for batches).
    Returns [(response_ids incl. EOS, termination)], elapsed_ms."""
    eos = eos_ids(tok)
    outs = []
    sync(); t0 = time.perf_counter()
    for b in range(0, len(prompts), batch):
        chunk = prompts[b:b + batch]
        ids = [chat_ids(tok, p) for p in chunk]
        L = max(len(x) for x in ids)
        inp = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        for i, x in enumerate(ids):
            inp[i, L - len(x):] = torch.tensor(x); att[i, L - len(x):] = 1
        torch.manual_seed(seed + b); torch.cuda.manual_seed_all(seed + b)
        gen = model.generate(input_ids=inp.to(model.device), attention_mask=att.to(model.device), max_new_tokens=cap, do_sample=True, temperature=1.0,
                             top_p=1.0, top_k=0, repetition_penalty=1.0, pad_token_id=tok.pad_token_id, eos_token_id=list(eos))[:, L:].cpu().tolist()
        for g in gen:
            resp, term = [], "cap"
            for t in g:
                resp.append(t)
                if t in eos:
                    term = "eos"; break
            outs.append((resp, term))
    sync()
    return outs, (time.perf_counter() - t0) * 1000.0


def build_teacher_pool(teacher, tok, sched_args, seed, log=print):
    """Frozen teacher-response collection for OFF-policy training: walks the same prompt schedule (quota-driven category choice
    on TEACHER token counts), generating in small same-category batches, until both quotas are covered."""
    sched = Schedule(*sched_args, seed)
    pool, gen_ms, tokens_generated = [], 0.0, 0
    bs = dict(math=8, short=32)
    while True:
        cat = sched.next_category()
        if cat is None:
            break
        batch = []
        for _ in range(bs[cat]):
            p, k = sched.next_prompt(cat); batch.append((p, k))
        rseed = seed * 1000 + len(pool)
        resp, ms = sample_responses(teacher, tok, [p["prompt"] for p, _ in batch], CAPS[cat], rseed, batch=len(batch))
        gen_ms += ms
        for (p, k), (r, term) in zip(batch, resp):
            pool.append(dict(source_id=p["id"], category=cat, cycle_index=k, rollout_seed=rseed, response=r, termination=term))
            tokens_generated += len(r)
            sched.scored[cat] += len(r)
            if sched.scored[cat] >= QUOTA[cat]:
                break                                   # surplus responses of the batch are not part of the pool
        log(f"    [teacher pool seed {seed}] {sched.scored} / {QUOTA}")
    return pool, dict(generation_ms=gen_ms, tokens_generated=tokens_generated, n_responses=len(pool))


# ----------------------------------------------------------------------------- one training run
def kl_sum(student, teacher, prompt_ids, resp, n_use):
    """Sum over the first n_use response positions of KL(p_T || q_student) on the full vocabulary.  Returns (loss, teacher_ms, student_ms)."""
    L = len(prompt_ids)
    x = torch.tensor([prompt_ids + resp[:-1]], device=student.device)[:, :L + n_use - 1]
    sync(); t0 = time.perf_counter()
    with torch.no_grad():
        lt = teacher(input_ids=x).logits[0, L - 1:L - 1 + n_use].float().log_softmax(-1)
    sync(); t1 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.float16):
        ls = student(input_ids=x).logits[0, L - 1:L - 1 + n_use]
    ls = ls.float().log_softmax(-1)
    loss = F.kl_div(ls, lt, log_target=True, reduction="sum")
    return loss, (t1 - t0) * 1000.0, (time.perf_counter() - t1) * 1000.0


def set_quota(q):
    global QUOTA
    QUOTA = dict(q)


def train_run(method, seed, student, teacher, tok, math_pool, short_pool, out_dir, log=print, teacher_pool=None, rev=None):
    """method in {'off_policy','on_policy'}.  `student` must be a FRESH FP16 0.5B model (LoRA is added here)."""
    tag = f"{method}_s{seed}"
    mods = add_lora(student, seed)
    params = lora_params(mods)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda")
    student.train()
    sched = Schedule(math_pool, short_pool, seed)
    n_lora = sum(p.numel() for p in params)
    torch.cuda.reset_peak_memory_stats(); t_run = time.perf_counter()
    acct = dict(teacher_scoring_ms=0.0, student_fwd_bwd_ms=0.0, student_rollout_ms=0.0, optimizer_ms=0.0, teacher_rollout_ms=0.0)
    pres_log, upd_log = [], []
    skipped = 0
    if method == "off_policy":
        assert teacher_pool is not None
        pool, pool_cost = teacher_pool
        acct["teacher_rollout_ms"] = pool_cost["generation_ms"]
        ptr = 0
        by_id = {p["id"]: p for p in list(math_pool) + list(short_pool)}
    acc_tokens, acc_cat, upd_loss = 0, dict(math=0, short=0), 0.0
    opt.zero_grad(set_to_none=True)
    n_updates = 0
    sync()
    while True:
        cat = sched.next_category()
        if cat is None:
            break
        if method == "off_policy":
            # consume the frozen teacher collection in order (cycling deterministically); skip items of a category whose quota is full
            while True:
                pres = pool[ptr % len(pool)]; ptr += 1
                if sched.scored[pres["category"]] < QUOTA[pres["category"]]:
                    break
            cat = pres["category"]
            src = by_id[pres["source_id"]]
            resp, term, rseed = pres["response"], pres["termination"], pres["rollout_seed"]
            k = pres["cycle_index"]
        else:
            src, k = sched.next_prompt(cat)
            rseed = seed * 100_000 + len(pres_log)
            student.eval()
            with torch.no_grad():
                (r,), ms = sample_responses(student, tok, [src["prompt"]], CAPS[cat], rseed, batch=1)
            student.train()
            resp, term = r
            acct["student_rollout_ms"] += ms
        n_use = min(len(resp), QUOTA[cat] - sched.scored[cat])
        truncated = n_use < len(resp)
        prompt_ids = chat_ids(tok, src["prompt"])
        loss, t_ms, s_ms = kl_sum(student, teacher, prompt_ids, resp, n_use)
        sync(); t1 = time.perf_counter()
        scaler.scale(loss / UPDATE_TOKENS).backward()
        sync(); acct["student_fwd_bwd_ms"] += s_ms + (time.perf_counter() - t1) * 1000.0
        acct["teacher_scoring_ms"] += t_ms
        sched.scored[cat] += n_use
        acc_tokens += n_use; acc_cat[cat] += n_use; upd_loss += float(loss)
        pres_log.append(dict(source_id=src["id"], category=cat, cycle_index=k, rollout_seed=rseed, response_token_ids=resp, termination=term,
                             scored_tokens=n_use, truncated_at_quota=truncated, response_len=len(resp)))
        last = sched.next_category() is None
        if acc_tokens >= UPDATE_TOKENS or last:
            t2 = time.perf_counter()
            scaler.unscale_(opt)
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(UPDATE_TOKENS / acc_tokens)           # normalise by the supervised tokens of THIS update
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            before = scaler.get_scale()
            scaler.step(opt); scaler.update()
            overflow = scaler.get_scale() < before
            skipped += int(overflow)
            opt.zero_grad(set_to_none=True)
            sync(); acct["optimizer_ms"] += (time.perf_counter() - t2) * 1000.0
            n_updates += 1
            upd_log.append(dict(update=n_updates, tokens=acc_tokens, math_tokens=acc_cat["math"], short_tokens=acc_cat["short"], mean_kl_per_token=upd_loss / acc_tokens,
                                lr=LR, grad_norm=gn, overflow_skipped=bool(overflow), scored_total=dict(sched.scored), elapsed_s=time.perf_counter() - t_run,
                                n_presentations=len(pres_log)))
            if n_updates % 10 == 0 or last:
                log(f"    [{tag}] update {n_updates} scored={sched.scored} KL/token={upd_log[-1]['mean_kl_per_token']:.4f} skipped={skipped}")
            acc_tokens, acc_cat, upd_loss = 0, dict(math=0, short=0), 0.0
    total_s = time.perf_counter() - t_run
    state = adapter_state(mods)
    # ---- merge into a FRESH FP16 backbone; compare merged vs unmerged logits on a fixed prompt batch
    from t3_common import fresh_draft
    student.eval()
    sync(); t_l = time.perf_counter(); fresh = fresh_draft(rev); sync(); load_ms = (time.perf_counter() - t_l) * 1000.0
    sync(); t_m = time.perf_counter(); merge_adapter(fresh, state); sync(); merge_ms = (time.perf_counter() - t_m) * 1000.0
    merge_check = []
    with torch.no_grad():
        for src in (list(math_pool[:4]) + list(short_pool[:4])):
            x = torch.tensor([chat_ids(tok, src["prompt"])], device=student.device)
            a, b = student(input_ids=x).logits.float(), fresh(input_ids=x).logits.float()
            merge_check.append(dict(id=src["id"], max_abs_logit_diff=float((a - b).abs().max()), max_logit_abs=float(a.abs().max()),
                                    mean_abs_diff=float((a - b).abs().mean()), argmax_agree=float((a.argmax(-1) == b.argmax(-1)).float().mean())))
    del fresh
    os.makedirs(out_dir, exist_ok=True)
    torch.save(state, f"{out_dir}/adapter_{tag}.pt")
    summary = dict(method=method, seed=seed, n_updates=n_updates, skipped_overflow_updates=skipped, scored_tokens=dict(sched.scored), quota=dict(QUOTA),
                   n_presentations=len(pres_log), lora_params=n_lora, student_params_base=count_params(student) - n_lora,
                   train_seconds=total_s, peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20, cost_ms=acct,
                   n_truncated_presentations=sum(p["truncated_at_quota"] for p in pres_log), lr=LR, wd=WD, r=R, alpha=ALPHA,
                   response_len_mean=float(np.mean([p["response_len"] for p in pres_log])),
                   termination_counts={t: sum(p["termination"] == t for p in pres_log) for t in ("eos", "cap")},
                   merge=dict(backbone_load_ms=load_ms, merge_ms=merge_ms, check=merge_check))
    if method == "off_policy":
        summary["teacher_pool"] = pool_cost
    with open(f"{out_dir}/train_{tag}.json", "w") as f:
        json.dump(dict(summary=summary, updates=upd_log), f)
    with open(f"{out_dir}/presentations_{tag}.jsonl", "w") as f:
        for p in pres_log:
            f.write(json.dumps(p) + "\n")
    # restore the base model (remove wrappers) so the caller can reuse it
    return summary, state


def load_adapter_into(model, state):
    """Attach UNMERGED LoRA wrappers carrying a saved adapter (used only to time the wrapper overhead)."""
    mods = add_lora(model, 0)
    with torch.no_grad():
        for n, m in mods:
            m.A.copy_(state[n]["A"].to(m.A.device)); m.B.copy_(state[n]["B"].to(m.B.device))
    return mods
