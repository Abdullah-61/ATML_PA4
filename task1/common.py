"""Shared utilities for PA4 Task 1: model loading, eligible-projection enumeration,
storage accounting (dense / sparse / packed low-bit) and bit packing."""
import json, os, random, time, hashlib
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

SEED = 6304
MODEL_ID = "Qwen/Qwen2.5-1.5B"
ELIGIBLE = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GROUP_SIZE = 128


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


# ----------------------------------------------------------------------------- model
def load_model(model_id=MODEL_ID, dtype=torch.float16, device=None, revision=None, attn="sdpa"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or get_device()
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, revision=revision,
                                                 attn_implementation=attn)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def snapshot(model):
    """CPU copy of every parameter (the unchanged FP16 weights)."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore(model, snap):
    """Reset to the unchanged checkpoint; every condition starts from an independent copy."""
    model.load_state_dict(snap, strict=True)
    return model


def eligible_linears(model):
    """name -> nn.Linear for the 7 projections of every block (nothing else)."""
    out = OrderedDict()
    for i, layer in enumerate(model.model.layers):
        for n in ELIGIBLE:
            parent = layer.self_attn if n in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
            out[f"model.layers.{i}.{'self_attn' if parent is layer.self_attn else 'mlp'}.{n}"] = getattr(parent, n)
    return out


def proj_type(name):
    return name.split(".")[-1]


def layer_idx(name):
    return int(name.split(".")[2])


def check_enumeration(model):
    """Sanity checks: eligible set is exactly 7*L matrices; tied weights counted once."""
    lin = eligible_linears(model)
    L = len(model.model.layers)
    assert len(lin) == 7 * L, (len(lin), L)
    names = set(lin)
    for n, p in model.named_parameters():
        mod = n.rsplit(".", 1)[0]
        if n.endswith(".weight") and mod in names:
            continue
        assert not (n.endswith("weight") and any(n.startswith(x) for x in names)), n
    tied = model.config.tie_word_embeddings
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    if tied:
        assert emb.data_ptr() == head.data_ptr(), "tied flag set but storage differs"
    return dict(n_eligible_matrices=len(lin), tie_word_embeddings=bool(tied),
                n_eligible_weights=sum(l.weight.numel() for l in lin.values()),
                n_params_unique=count_unique_params(model))


def count_unique_params(model):
    seen, tot = set(), 0
    for p in model.parameters():
        if id(p) in seen or p.data_ptr() in seen:
            continue
        seen.add(id(p)); seen.add(p.data_ptr()); tot += p.numel()
    return tot


def uncompressed_bytes(model, bytes_per=2):
    """FP16 bytes of everything that is NOT an eligible weight (embeddings, norms, biases, head;
    tied parameters counted once)."""
    elig = {id(l.weight) for l in eligible_linears(model).values()}
    seen, tot = set(), 0
    for p in model.parameters():
        if id(p) in elig or id(p) in seen or p.data_ptr() in seen:
            continue
        seen.add(id(p)); seen.add(p.data_ptr()); tot += p.numel() * bytes_per
    return tot


# ----------------------------------------------------------------------------- storage models
def dense_fp16_bytes(model):
    return count_unique_params(model) * 2


def sparse_bytes_matrix(W):
    """Unstructured 16-bit sparse format: 1 mask bit per weight (byte aligned) + 16 bits per nonzero."""
    n = W.numel(); nnz = int((W != 0).sum())
    return (n + 7) // 8 + 2 * nnz


def sparse_model_bytes(model):
    s = uncompressed_bytes(model)
    nnz = tot = 0
    for l in eligible_linears(model).values():
        s += sparse_bytes_matrix(l.weight.data)
        nnz += int((l.weight.data != 0).sum()); tot += l.weight.numel()
    return dict(bytes=s, eligible_nnz=nnz, eligible_total=tot, nonzero_fraction=nnz / tot)


def packed_matrix_bytes(dout, din, bits, gs=GROUP_SIZE):
    """Packed asymmetric group-wise storage for one matrix: codes bit-packed (byte aligned per
    matrix, columns zero-padded to a multiple of gs), FP16 scale (2 B) + uint8 zero-point (1 B)
    per group."""
    din_p = ((din + gs - 1) // gs) * gs
    n_groups = dout * (din_p // gs)
    return (dout * din_p * bits + 7) // 8 + n_groups * 3


def quant_model_bytes(model, bits_map, gs=GROUP_SIZE):
    """bits_map: eligible name -> bits. Includes all metadata and the uncompressed parameters."""
    tot = uncompressed_bytes(model)
    meta = 0
    for n, l in eligible_linears(model).items():
        dout, din = l.weight.shape
        b = packed_matrix_bytes(dout, din, bits_map[n], gs)
        tot += b
    return tot


def uniform_bits(model, b):
    return {n: b for n in eligible_linears(model)}


def avg_bits_per_eligible_weight(model, bits_map, gs=GROUP_SIZE):
    """Nominal bits (b) and effective bits including scale/zero metadata, per eligible weight."""
    nom = eff = tot = 0
    for n, l in eligible_linears(model).items():
        dout, din = l.weight.shape
        nom += bits_map[n] * l.weight.numel(); tot += l.weight.numel()
        eff += 8 * packed_matrix_bytes(dout, din, bits_map[n], gs)
    return nom / tot, eff / tot


# ----------------------------------------------------------------------------- bit packing
def pack_bits(codes, bits):
    """codes: uint8 ndarray (any shape) with values < 2**bits -> packed uint8 bytes (little-endian bit order)."""
    c = codes.reshape(-1).astype(np.uint8)
    shifts = np.arange(bits, dtype=np.uint8)
    bitmat = ((c[:, None] >> shifts[None, :]) & 1).astype(np.uint8)  # (n, bits)
    return np.packbits(bitmat.reshape(-1), bitorder="little")


def unpack_bits(packed, bits, n):
    b = np.unpackbits(packed, bitorder="little")[: n * bits].reshape(n, bits)
    return (b << np.arange(bits, dtype=np.uint8)[None, :]).sum(1).astype(np.uint8)
