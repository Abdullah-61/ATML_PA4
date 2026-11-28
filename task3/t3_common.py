"""Shared helpers for Task 3 (speculative decoding + draft distillation)."""
import gzip, json, os, random, sys, time
import numpy as np
import torch

TARGET_ID, DRAFT_ID = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
SEEDS = [6304, 6305]
BASE_SEED = 6304


def import_setup_data(repo):
    sys.path.insert(0, os.path.join(repo, "scripts"))
    import setup_data as sd
    return sd


def read_jsonl(p):
    with open(p, encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_tokenizers(rev=None):
    from transformers import AutoTokenizer
    kw = lambda k: dict(revision=rev[k]) if rev else {}
    tt = AutoTokenizer.from_pretrained(TARGET_ID, **kw("model_target"))
    td = AutoTokenizer.from_pretrained(DRAFT_ID, **kw("model_draft"))
    return tt, td


def check_tokenizers(tt, td, prompts):
    """Token IDs and chat-template outputs must agree between the two models on a fixed prompt set."""
    out = dict(vocab_target=len(tt), vocab_draft=len(td), eos_target=tt.eos_token_id, eos_draft=td.eos_token_id, mismatches=[])
    for p in prompts:
        a, b = chat_ids(tt, p), chat_ids(td, p)
        ea, eb = tt.encode(p), td.encode(p)
        if a != b or ea != eb:
            out["mismatches"].append(p[:60])
    out["n_checked"], out["ok"] = len(prompts), len(out["mismatches"]) == 0
    return out


def load_models(rev=None, device="cuda", draft=True):
    from transformers import AutoModelForCausalLM
    kw = lambda k: dict(revision=rev[k]) if rev else {}
    tgt = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=torch.float16, attn_implementation="sdpa", **kw("model_target")).to(device).eval()
    dr = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=torch.float16, attn_implementation="sdpa", **kw("model_draft")).to(device).eval() if draft else None
    for m in (tgt, dr):
        if m is not None:
            for p in m.parameters():
                p.requires_grad_(False)
    return tgt, dr


def fresh_draft(rev=None, device="cuda"):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=torch.float16, attn_implementation="sdpa", **(dict(revision=rev["model_draft"]) if rev else {})).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def chat_ids(tok, prompt):
    """Common non-thinking assistant format: Qwen chat template with the default system prompt + generation prompt."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def eos_ids(tok):
    return {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}


# ----------------------------------------------------------------------------- task data
def load_task3_data(repo, sd=None):
    from datasets import load_dataset
    sd = sd or import_setup_data(repo)
    rev = sd.revisions()
    man = os.path.join(repo, "data", "public_manifests")
    out = {}
    for split, name in (("train", "gsm8k_train"), ("test", "gsm8k_test")):
        ids = read_jsonl(os.path.join(man, f"{name}_ids.jsonl"))
        ds = load_dataset("openai/gsm8k", "main", split=split, revision=rev["gsm8k"])
        rows = []
        for r in ids:
            ex = ds[r["row_index"]]
            pid = f'GSM8K-{r["order"]:04d}' if split == "test" else f'GSM8K-train-{r["order"]:04d}'
            rows.append(dict(id=pid, prompt=ex["question"], answer=ex["answer"].split("####")[-1].strip().replace(",", ""),
                             domain="math", row_index=r["row_index"]))
        out[f"math_{split}"] = rows
    st = read_jsonl(os.path.join(repo, "data", "short_form", "short_train.jsonl"))
    out["short_train"] = [dict(id=x["id"], prompt=x["input"], answer=x["answer"], domain="short_train", family=x["family"]) for x in st]
    te = read_jsonl(os.path.join(repo, "data", "short_form", "short_test.jsonl"))
    out["short_test"] = [dict(id=x["id"], prompt=x["input"], answer=x["answer"], family=x["family"],
                              domain="short_familiar" if x["split"] == "familiar" else "short_shifted") for x in te]
    out["test_prompts"] = out["math_test"] + out["short_test"]                      # 60 + 60 = 120
    out["revisions"] = rev
    return out


# ----------------------------------------------------------------------------- sampling helpers
def seeded_gen(seed, device="cuda"):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
