"""Data loading for Task 1.

The official manifests come from the course repo (`atml-pa4-datasets`, prepared with
`python scripts/setup_data.py --public`).  Their exact schema is not given in the handout, so
`load_manifest_records` accepts the common shapes (list / {"items": [...]} / JSONL) and each record
may carry token ids ("input_ids"/"tokens"), raw text ("text") plus optional token offsets
("start"/"end"), or ids into a public HF dataset.  If a manifest cannot be interpreted a clear
error is raised -- adapt `_record_to_tokens` in that case.

`--fallback-public` builds *seeded stand-in* selections straight from the public datasets.  Results
obtained that way are NOT the official manifests; the provenance is stored in every result file.
"""
import glob, json, os, re
import numpy as np
import torch

from common import SEED, file_sha


# ----------------------------------------------------------------------------- manifests
def find_manifest(data_dir, *keywords):
    cands = [p for p in glob.glob(os.path.join(data_dir, "**", "*"), recursive=True)
             if os.path.isfile(p) and p.endswith((".json", ".jsonl"))]
    keywords = [k.lower() for k in keywords]
    hits = [p for p in cands if all(k in os.path.basename(p).lower() or k in p.lower() for k in keywords)]
    if not hits:
        raise FileNotFoundError(f"no manifest in {data_dir} matching {keywords}; found {len(cands)} json files")
    return sorted(hits, key=len)[0]


def load_manifest_records(path):
    if path.endswith(".jsonl"):
        return [json.loads(l) for l in open(path) if l.strip()]
    obj = json.load(open(path))
    if isinstance(obj, list):
        return obj
    for k in ("items", "records", "sequences", "windows", "examples", "data", "ids"):
        if k in obj and isinstance(obj[k], list):
            return obj[k]
    raise ValueError(f"unrecognised manifest layout in {path}: keys={list(obj)[:10]}")


def _record_to_tokens(rec, tok, length=None):
    if isinstance(rec, list) and rec and isinstance(rec[0], int):
        ids = rec
    elif isinstance(rec, dict):
        for k in ("input_ids", "tokens", "token_ids"):
            if k in rec:
                ids = rec[k]; break
        else:
            if "text" not in rec:
                raise ValueError(f"record without tokens/text: keys={list(rec)}")
            ids = tok(rec["text"], add_special_tokens=False)["input_ids"]
            s, e = rec.get("start", rec.get("token_start", 0)), rec.get("end", rec.get("token_end"))
            ids = ids[s:e] if e is not None else ids[s:(s + length if length else None)]
    else:
        raise ValueError(f"unsupported record type {type(rec)}")
    return torch.tensor(ids[:length] if length else ids, dtype=torch.long)


def load_token_sequences(path, tok, length=512):
    recs = load_manifest_records(path)
    seqs = [_record_to_tokens(r, tok, length) for r in recs]
    return seqs


# ----------------------------------------------------------------------------- fallback (public)
def fallback_c4_sequences(tok, n, length=512, seed=SEED, offset=0, exclude=()):
    """Seeded stand-in: documents from the public C4 en train shard, first `length` tokens."""
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", data_files="en/c4-train.00000-of-01024.json.gz", split="train", streaming=True)
    rng = np.random.RandomState(seed)
    out, ids, k = [], [], 0
    for ex in ds:
        k += 1
        if rng.rand() > 0.1:
            continue
        t = tok(ex["text"], add_special_tokens=False)["input_ids"]
        if len(t) < length or k in exclude:
            continue
        if offset:
            offset -= 1; continue
        out.append(torch.tensor(t[:length])); ids.append(k)
        if len(out) == n:
            break
    return out, ids


def make_eval_windows(docs_tokens, n_scored=50_000, win=512):
    """Each doc tokenised separately; non-overlapping `win`-token windows, each an independent
    sequence whose first token is context only (win-1 scored tokens; the last window is truncated so
    exactly `n_scored` tokens are scored)."""
    wins, total = [], 0
    for t in docs_tokens:
        for s in range(0, len(t), win):
            w = t[s:s + win]
            if len(w) < 2:
                continue
            need = n_scored - total
            if need <= 0:
                return wins
            if len(w) - 1 > need:
                w = w[:need + 1]
            wins.append(w); total += len(w) - 1
    return wins


def fallback_eval_windows(tok, kind, n_scored=50_000, win=512):
    from datasets import load_dataset
    if kind == "wikitext2":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        docs = [x["text"] for x in ds if len(x["text"].strip()) > 0]
    else:  # c4 validation, disjoint from train
        ds = load_dataset("allenai/c4", data_files="en/c4-validation.00000-of-00008.json.gz", split="train", streaming=True)
        docs = []
        for ex in ds:
            docs.append(ex["text"])
            if len(docs) >= 1000:
                break
    toks = [torch.tensor(tok(d, add_special_tokens=False)["input_ids"]) for d in docs]
    return make_eval_windows(toks, n_scored, win)


# ----------------------------------------------------------------------------- HellaSwag
def hs_preprocess(text):
    """lm-evaluation-harness `hellaswag` preprocess (task version 1.0)."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def hs_doc(rec):
    ctx = rec["ctx_a"] + " " + rec["ctx_b"].capitalize()
    return dict(id=rec.get("ind", rec.get("id")),
                query=hs_preprocess(rec["activity_label"] + ": " + ctx),
                choices=[hs_preprocess(e) for e in rec["endings"]],
                gold=int(rec["label"]))


def load_hellaswag(data_dir=None, fallback=False, n=2000, seed=SEED):
    """Returns list of docs in manifest order (the first 512 = paired diagnostic subset)."""
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation", trust_remote_code=True)
    if fallback or data_dir is None:
        idx = np.random.RandomState(seed).permutation(len(ds))[:n].tolist()
    else:
        recs = load_manifest_records(find_manifest(data_dir, "hellaswag"))
        raw = [r if isinstance(r, int) else int(r.get("ind", r.get("index", r.get("idx", r.get("id"))))) for r in recs][:n]
        by_ind = {int(x): i for i, x in enumerate(ds["ind"])}      # manifest ids = HellaSwag `ind`; fall back to row index
        idx = [by_ind.get(r, r) for r in raw]
    docs = []
    for i in idx:
        rec = ds[i]
        d = hs_doc(rec); d["row"] = i
        docs.append(d)
    return docs, idx


# ----------------------------------------------------------------------------- official locked data
def _repo_data(data_dir):
    """data_dir may be the repo root or its `data/` folder."""
    for cand in (data_dir, os.path.join(data_dir, "data")):
        if os.path.isdir(os.path.join(cand, "public_locked")):
            return cand
    raise FileNotFoundError(f"{data_dir}: no public_locked/ -- run `python scripts/setup_data.py --public` first")


def _jsonl(path):
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_locked(data_dir):
    """Course-official materialised Task-1 data (atml-pa4-datasets, `setup_data.py --public`)."""
    d = _repo_data(data_dir); L = os.path.join(d, "public_locked")
    toks = lambda recs: [torch.tensor(r["token_ids"], dtype=torch.long) for r in recs]
    cal, dev = _jsonl(f"{L}/c4_calibration_locked.jsonl.gz"), _jsonl(f"{L}/c4_development_locked.jsonl.gz")
    wt, c4 = _jsonl(f"{L}/wikitext2_test_windows_locked.jsonl.gz"), _jsonl(f"{L}/c4_validation_windows_locked.jsonl.gz")
    hs = sorted(_jsonl(f"{L}/hellaswag_val_locked.jsonl.gz"), key=lambda r: r["order"])
    assert len(cal) == 128 and len(dev) == 32 and len(hs) == 2000, (len(cal), len(dev), len(hs))
    assert not ({r["source_row"] for r in cal} & {r["source_row"] for r in dev}), "calibration/dev overlap"
    for name, recs in (("wikitext2", wt), ("c4val", c4)):
        for r in recs:
            # every window: token_ids[0] is context only; targets are offsets [1, n+1)
            assert r["score_target_offsets"] == [1, len(r["token_ids"])], name
        assert sum(r["scored_tokens"] for r in recs) == 50000, name
    docs = []
    for r in hs:
        dd = hs_doc(r["example"]); dd["row"] = r["source_row_index"]; dd["order"] = r["order"]; docs.append(dd)
    rev_path = os.path.join(d, "local_source_revisions.json")
    prov = dict(source="official locked data (atml-pa4-datasets, setup_data.py --public)", data_dir=d,
                source_revisions=json.load(open(rev_path)) if os.path.exists(rev_path) else None,
                calib_source_rows=[r["source_row"] for r in cal], dev_source_rows=[r["source_row"] for r in dev],
                hellaswag_rows=[r["source_row_index"] for r in hs],
                wikitext2_source_rows=sorted({r["source_row"] for r in wt}), c4val_source_rows=sorted({r["source_row"] for r in c4}),
                n_scored=dict(wikitext2=sum(r["scored_tokens"] for r in wt), c4val=sum(r["scored_tokens"] for r in c4)),
                hellaswag_task="lm-eval hellaswag v1.0 preprocessing: query=preprocess(activity_label+': '+ctx_a+' '+ctx_b.capitalize()), "
                               "choices=preprocess(endings), continuation=' '+ending, acc_norm by char length of ending",
                locked_file_sha256={os.path.basename(p): file_sha(p) for p in glob.glob(f"{L}/*.jsonl.gz")})
    return dict(calib=toks(cal), dev=toks(dev), wikitext2=toks(wt), c4val=toks(c4), hellaswag=docs, provenance=prov)


def model_revision_from(data_dir):
    d = _repo_data(data_dir); p = os.path.join(d, "local_source_revisions.json")
    return json.load(open(p))["revisions"]["model_base"] if os.path.exists(p) else None


def load_all(tok, data_dir=None, fallback=False, n_calib=128, n_dev=32, length=512, n_scored=50_000):
    """Official locked data if `data_dir` is given, else (explicitly requested) seeded stand-ins."""
    if data_dir and not fallback:
        return load_locked(data_dir)
    prov = {}
    calib, cid = fallback_c4_sequences(tok, n_calib, length)
    dev, did = fallback_c4_sequences(tok, n_dev, length, seed=SEED + 1, exclude=set(cid))
    prov.update(source="FALLBACK public seeded selection (NOT the official manifests)", calib_doc_ids=cid, dev_doc_ids=did)
    wt = fallback_eval_windows(tok, "wikitext2", n_scored)
    c4 = fallback_eval_windows(tok, "c4", n_scored)
    hs, hs_idx = load_hellaswag(None, True)
    prov["hellaswag_rows"] = hs_idx
    prov["n_scored"] = dict(wikitext2=sum(len(w) - 1 for w in wt), c4val=sum(len(w) - 1 for w in c4))
    return dict(calib=calib, dev=dev, wikitext2=wt, c4val=c4, hellaswag=hs, provenance=prov)
