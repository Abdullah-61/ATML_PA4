"""Task 3 evaluation: prefix banks + distribution metrics, speculative benchmark, accuracy, isolated costs, cost model."""
import json, math, os, random, re, time
import numpy as np
import torch
import torch.nn.functional as F

from t3_common import chat_ids, eos_ids, seeded_gen, sync, read_jsonl
from spec_decode import speculative_generate, target_only_generate
from distill import sample_responses

POS_SPEC = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]


def domain3(pid, domain_hint=None):
    if pid.startswith("GSM8K"):
        return "math"
    return "short_familiar" if "familiar" in pid else "short_shifted"


# ----------------------------------------------------------------------------- banks
def positions_for(pid, which, seq_len):
    """Same position-sampling rule as the course prefix-bank script: up to 8/8/16/16 positions in [1,16],[17,32],[33,64],[65,192]."""
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{which}")
    pos = []
    for lo, hi, n in POS_SPEC:
        cand = list(range(lo, min(hi, seq_len) + 1))
        pos.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return pos


def bank_records(prompts, responses, which, seed0, producer=None):
    out = []
    for j, (pr, seq) in enumerate(zip(prompts, responses)):
        for pos in positions_for(pr["id"], which, len(seq)):
            out.append(dict(prompt_id=pr["id"], domain="math" if pr["domain"] == "math" else "short", bank=which, position=pos, prompt=pr["prompt"],
                            response_prefix_token_ids=seq[:pos - 1], source_length=len(seq), source_generation_seed=seed0 + 10007 * j, producer=producer))
    return out


@torch.no_grad()
def generate_bank_sequences(model, tok, prompts, cap=192, seed0=6304, batch=8):
    resp, ms = sample_responses(model, tok, [p["prompt"] for p in prompts], cap, seed0, batch=batch)
    return [r for r, _ in resp], ms


@torch.no_grad()
def generate_spec_bank_sequences(target, draft, tok, prompts, gamma=4, cap=192, seed0=6304):
    eos = eos_ids(tok)
    seqs, stats = [], []
    for j, p in enumerate(prompts):
        o = speculative_generate(target, draft, chat_ids(tok, p["prompt"]), cap, gamma, seeded_gen(seed0 + 10007 * j + 777), eos)
        seqs.append(o["tokens"]); stats.append(o["stats"])
    return seqs, stats


def softmax32(lg):
    return torch.softmax(lg.float(), -1)


@torch.no_grad()
def bank_metrics(teacher, drafts, tok, records, log=print):
    """For every record (prompt + saved response prefix) compute, for every draft, forward KL(pT||q), reverse KL(q||pT), TV,
    greedy next-token agreement and expected one-token acceptance 1-TV, all at the SAME prefix.  One forward per (bank, prompt) over
    the longest prefix; shorter prefixes of the same saved sequence are read off the same causal pass."""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in records:
        groups[(r["bank"], r["prompt_id"])].append(r)
    rows = []
    for gi, ((bank, pid), recs) in enumerate(groups.items()):
        pids = chat_ids(tok, recs[0]["prompt"])
        longest = max(recs, key=lambda r: len(r["response_prefix_token_ids"]))["response_prefix_token_ids"]
        for r in recs:
            assert longest[:len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"], (bank, pid)
        x = torch.tensor([pids + longest], device=teacher.device)
        idx = [len(pids) + len(r["response_prefix_token_ids"]) - 1 for r in recs]
        lt = teacher(input_ids=x).logits[0, idx].float()
        lpt = lt.log_softmax(-1); pt = lpt.exp()
        for name, m in drafts.items():
            lq = m(input_ids=x).logits[0, idx].float().log_softmax(-1); q = lq.exp()
            fkl = (pt * (lpt - lq)).sum(-1); rkl = (q * (lq - lpt)).sum(-1); tv = 0.5 * (pt - q).abs().sum(-1)
            agree = (pt.argmax(-1) == q.argmax(-1)).float()
            for k, r in enumerate(recs):
                rows.append(dict(draft=name, bank=bank, prompt_id=pid, domain=domain3(pid), position=r["position"], fkl=float(fkl[k]), rkl=float(rkl[k]),
                                 tv=float(tv[k]), agree=float(agree[k]), exp_accept=float(1 - tv[k]), teacher_entropy=float(-(pt[k] * lpt[k]).sum()),
                                 producer=r.get("producer"), source_length=r["source_length"]))
        if gi % 40 == 0:
            log(f"    [bank metrics] {gi}/{len(groups)}")
    return rows


@torch.no_grad()
def sequence_stats_under_target(target, tok, prompts, seqs):
    """Mean per-token log-prob (and entropy) of each sampled response under the TARGET: consistency control for target vs speculative samples."""
    out = []
    for p, seq in zip(prompts, seqs):
        pids = chat_ids(tok, p["prompt"])
        x = torch.tensor([pids + seq[:-1]], device=target.device)
        lg = target(input_ids=x).logits[0, len(pids) - 1:].float().log_softmax(-1)
        tgt = torch.tensor(seq, device=target.device)
        lp = lg.gather(1, tgt[:, None])[:, 0]
        ent = -(lg.exp() * lg).sum(-1)
        out.append(dict(prompt_id=p["id"], domain=domain3(p["id"]), length=len(seq), mean_logp=float(lp.mean()), mean_entropy=float(ent.mean()),
                        first_token=int(seq[0]), sum_logp=float(lp.sum())))
    return out


# ----------------------------------------------------------------------------- accuracy
def extract_math(text):
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    s = m[-1] if m else None
    if s is None:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        s = nums[-1] if nums else None
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    nums = re.findall(r"-?\d+\.?\d*", s)
    return nums[-1] if nums else None


def same_number(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except Exception:
        return False


def norm_short(t):
    return re.sub(r"[\s\.\!]+$", "", t.strip()).strip().lower()


@torch.no_grad()
def accuracy_eval(model, tok, prompts, sample, seed=6304, batch=20, name=""):
    """Standalone answer correctness with answer-appropriate caps (512 math / 32 extraction).  Greedy or temperature-1 sampling."""
    rows = []
    eos = eos_ids(tok)
    for dom_filter, cap in (("math", 512), ("short", 32)):
        sub = [p for p in prompts if (p["domain"] == "math") == (dom_filter == "math")]
        for b in range(0, len(sub), batch):
            chunk = sub[b:b + batch]
            ids = [chat_ids(tok, p["prompt"]) for p in chunk]
            L = max(len(x) for x in ids)
            inp = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(ids), L), dtype=torch.long)
            for i, x in enumerate(ids):
                inp[i, L - len(x):] = torch.tensor(x); att[i, L - len(x):] = 1
            torch.manual_seed(seed + b); torch.cuda.manual_seed_all(seed + b)
            kw = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0) if sample else dict(do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
            gen = model.generate(input_ids=inp.to(model.device), attention_mask=att.to(model.device), max_new_tokens=cap, pad_token_id=tok.pad_token_id,
                                 eos_token_id=list(eos), **kw)[:, L:].cpu().tolist()
            for p, g in zip(chunk, gen):
                toks, term = [], "cap"
                for t in g:
                    toks.append(t)
                    if t in eos:
                        term = "eos"; break
                text = tok.decode(toks, skip_special_tokens=True)
                row = dict(model=name, prompt_id=p["id"], domain=p["domain"], sample=sample, n_tokens=len(toks), termination=term, truncated=(term == "cap"), text=text[:400])
                if p["domain"] == "math":
                    ans = extract_math(text)
                    row.update(extracted=ans, extractable=ans is not None, correct=bool(ans is not None and same_number(ans, p["answer"])))
                else:
                    t = norm_short(text); gold = norm_short(p["answer"])
                    row.update(extracted=t[:60], extractable=True, format_compliant=(t == gold), correct=(t == gold or re.search(rf"(?<![\w]){re.escape(gold)}(?![\w])", t) is not None))
                rows.append(row)
    return rows


# ----------------------------------------------------------------------------- speculative benchmark
def _gen_seed(j, rep, gamma):
    return 6304 + 7919 * j + 104729 * rep + 13 * gamma


@torch.no_grad()
def warm_setup(target, draft, tok, prompts, eos):
    """Warm-up (not timed in the main benchmark) + the time of the very first call, reported separately."""
    ids = chat_ids(tok, prompts[0]["prompt"])
    sync(); t = time.perf_counter()
    speculative_generate(target, draft, ids, 8, 4, seeded_gen(1), eos); sync()
    first = (time.perf_counter() - t) * 1000.0
    for g in (2, 4):
        for p in prompts[:3]:
            speculative_generate(target, draft, chat_ids(tok, p["prompt"]), 16, g, seeded_gen(2), eos)
            target_only_generate(target, chat_ids(tok, p["prompt"]), 16, seeded_gen(3), eos)
    return dict(first_call_ms=first)


@torch.no_grad()
def bench_block(target, draft, tok, prompts, gamma, rep, name, cap=64, stop_on_eos=True, spec_first_parity=0, log=print):
    eos = eos_ids(tok)
    rows = []
    for j, p in enumerate(prompts):
        ids = chat_ids(tok, p["prompt"])
        seed = _gen_seed(j, rep, gamma)
        order = "spec_first" if (j + rep + spec_first_parity) % 2 == 0 else "target_first"
        res = {}
        for which in (("spec", "target") if order == "spec_first" else ("target", "spec")):
            if which == "spec":
                res["spec"] = speculative_generate(target, draft, ids, cap, gamma, seeded_gen(seed), eos, stop_on_eos=stop_on_eos)["stats"]
            else:
                res["target"] = target_only_generate(target, ids, cap, seeded_gen(seed + 1), eos, stop_on_eos=stop_on_eos)["stats"]
        rows.append(dict(draft=name, gamma=gamma, rep=rep, prompt_id=p["id"], domain=domain3(p["id"]), order=order, prompt_len=len(ids), cap=cap, stop_on_eos=stop_on_eos,
                         spec=res["spec"], target_only=res["target"]))
    return rows


@torch.no_grad()
def isolated_costs(target, draft, tok, prompt_text, lengths=(64, 256, 512, 1024), gammas=(2, 4), reps=30):
    """Median decode-step cost of each model at several cache lengths, and target verification cost of gamma+1 tokens."""
    from transformers import DynamicCache
    base = chat_ids(tok, prompt_text)
    rows = []
    for L in lengths:
        ids = (base * (L // len(base) + 1))[:L]
        for name, m in (("target", target), ("draft", draft)):
            cache = DynamicCache(); m(input_ids=torch.tensor([ids], device=m.device), past_key_values=cache, use_cache=True, logits_to_keep=1)
            for ntok in [1] + ([g + 1 for g in gammas] if name == "target" else []):
                x = torch.tensor([ids[-ntok:] if ntok <= len(ids) else ids], device=m.device)
                ts = []
                for r in range(reps + 3):
                    sync(); t = time.perf_counter()
                    m(input_ids=x, past_key_values=cache, use_cache=True)
                    sync(); cache.crop(L)
                    if r >= 3:
                        ts.append((time.perf_counter() - t) * 1000.0)
                rows.append(dict(model=name, cache_len=L, n_tokens=ntok, ms_median=float(np.median(ts)), ms_mean=float(np.mean(ts)), ms_std=float(np.std(ts))))
    return rows


def predicted_speedup(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma, c, v):
    """Smallest alpha in [0,1] with 1 + sum_{j<=gamma} alpha^j > gamma*c + v, or None if even alpha=1 fails."""
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1)) - (gamma * c + v)
    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return hi


def boot_ci(x, n=2000, seed=6304, stat=np.mean):
    x = np.asarray(x, float); rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), (n, len(x)))
    v = np.array([stat(x[i]) for i in idx]) if stat is not np.mean else x[idx].mean(1)
    return float(stat(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


@torch.no_grad()
def make_course_banks(target, draft, tok, prompts, path, cap=192):
    """Re-implementation of `setup_data.py --prefix-banks` (teacher + original_draft banks).  The staff script passes
    `generator=` to HF generate, which transformers==4.57.1 rejects, so sampling here is seeded through the global RNG per
    batch.  Same prompts (60 GSM8K test + 60 short-form test), same position-sampling rule and record schema."""
    import gzip
    recs, times = [], {}
    for which, model, off in (("teacher", target, 0), ("original_draft", draft, 123)):
        seqs, ms = generate_bank_sequences(model, tok, prompts, cap, 6304 + off, batch=8)
        recs += bank_records(prompts, seqs, which, 6304 + off, producer=which)
        times[which] = ms
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf8") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    return times
