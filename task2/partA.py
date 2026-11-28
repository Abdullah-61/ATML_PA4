"""Part A: exact attention operators -- numerical fidelity, causality, timing and memory.

Shapes follow the handout: B=2, H=4, d=64, L in {256,...,8192}, FP16 and FP32.
Reference = dense causal attention in FP32 evaluated on the *same (dtype-rounded) inputs* upcast to FP32,
so the reported error isolates the arithmetic of each implementation, not the input rounding.
Gradients: loss = sum(out.float() * G) with a fixed random G; dq/dk/dv compared against the FP32 reference.
"""
import json, math, os, statistics, time
import numpy as np
import torch

from attn_ops import dense_attention, tiled_attention, sdpa_attention, causal_bool

B, H, D = 2, 4, 64
LENGTHS = [256, 512, 1024, 2048, 4096, 8192]
REF_MAX_L = 4096                      # dense FP32 forward+backward reference is attempted up to here (8192 -> tried, may OOM)
REPS, WARM = 10, 3
DT = {"fp16": torch.float16, "fp32": torch.float32}


def make_inputs(L, seed, device, scale=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    q, k, v, G = (torch.randn(B, H, L, D, generator=g) for _ in range(4))
    return [t.to(device) for t in (q * scale, k * scale, v, G)]


METHODS = {
    "dense": lambda q, k, v: dense_attention(q, k, v),
    "tiled_128": lambda q, k, v: tiled_attention(q, k, v, 128, 128),
    "sdpa_default": lambda q, k, v: sdpa_attention(q, k, v),
    "sdpa_flash": lambda q, k, v: sdpa_attention(q, k, v, "flash"),
    "sdpa_efficient": lambda q, k, v: sdpa_attention(q, k, v, "efficient"),
    "sdpa_math": lambda q, k, v: sdpa_attention(q, k, v, "math"),
    "sdpa_cudnn": lambda q, k, v: sdpa_attention(q, k, v, "cudnn"),
}


def _is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def fwd_bwd(fn, q, k, v, G):
    q, k, v = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    out = fn(q, k, v)
    (out.float() * G).sum().backward()
    return out.detach(), (q.grad, k.grad, v.grad)


def rel(a, ref):
    a, ref = a.float(), ref.float()
    return float((a - ref).norm() / ref.norm().clamp(min=1e-30)), float((a - ref).abs().max())


def reference(L, seed, device, scale=1.0, dtype="fp16"):
    """FP32 dense reference on dtype-rounded inputs.  Returns None when infeasible (OOM)."""
    q, k, v, G = make_inputs(L, seed, device, scale)
    qr, kr, vr = [t.to(DT[dtype]).float() for t in (q, k, v)]
    try:
        out, grads = fwd_bwd(METHODS["dense"], qr, kr, vr, G)
        return out, grads
    except Exception as e:
        if _is_oom(e):
            torch.cuda.empty_cache(); return None
        raise


# ----------------------------------------------------------------------------- correctness
def correctness(device, seed, log=print):
    rows = []
    for dtype in ("fp16", "fp32"):
        for L in LENGTHS:
            ref = reference(L, seed, device, 1.0, dtype)
            if ref is None:
                log(f"  [A1] reference infeasible at L={L} {dtype}");
            q, k, v, G = make_inputs(L, seed, device)
            qd, kd, vd = [t.to(DT[dtype]) for t in (q, k, v)]
            for name, fn in METHODS.items():
                row = dict(dtype=dtype, L=L, method=name, status="ok")
                try:
                    out, grads = fwd_bwd(fn, qd, kd, vd, G)
                    if not torch.isfinite(out.float()).all():
                        row["status"] = "non-finite output"
                    if ref is not None:
                        row["fwd_rel_l2"], row["fwd_max_abs"] = rel(out, ref[0])
                        for gn, ga, gr in zip("qkv", grads, ref[1]):
                            row[f"d{gn}_rel_l2"], row[f"d{gn}_max_abs"] = rel(ga, gr)
                except Exception as e:
                    row["status"] = "OOM" if _is_oom(e) else f"unsupported/error: {str(e).splitlines()[0][:160]}"
                    torch.cuda.empty_cache()
                rows.append(row)
            del ref; torch.cuda.empty_cache()
            log(f"  [A1/A2/A3 correctness] {dtype} L={L} done")
    return rows


def causality_check(device, seed):
    """Perturb K,V at positions > t0; outputs at positions <= t0 must be unchanged."""
    out = []
    L, t0 = 512, 255
    for dtype in ("fp16", "fp32"):
        q, k, v, _ = make_inputs(L, seed, device)
        q, k, v = [t.to(DT[dtype]) for t in (q, k, v)]
        k2, v2 = k.clone(), v.clone()
        g = torch.Generator(device="cpu").manual_seed(seed + 1)
        k2[:, :, t0 + 1:] = (torch.randn(k2[:, :, t0 + 1:].shape, generator=g) * 3).to(device).to(k2.dtype)
        v2[:, :, t0 + 1:] = (torch.randn(v2[:, :, t0 + 1:].shape, generator=g) * 3).to(device).to(v2.dtype)
        for name, fn in METHODS.items():
            try:
                a, b = fn(q, k, v), fn(q, k2, v2)
                out.append(dict(dtype=dtype, method=name, max_abs_change_past=float((a[:, :, :t0 + 1].float() - b[:, :, :t0 + 1].float()).abs().max()),
                                max_abs_change_future=float((a[:, :, t0 + 1:].float() - b[:, :, t0 + 1:].float()).abs().max())))
            except Exception as e:
                out.append(dict(dtype=dtype, method=name, error=str(e).splitlines()[0][:160]))
    return out


def edge_cases(device, seed):
    """Extreme scores (|s| ~ 1e2) and an all-masked row."""
    out = []
    L = 1024
    for dtype in ("fp16", "fp32"):
        ref = reference(L, seed, device, 6.0, dtype)
        q, k, v, G = make_inputs(L, seed, device, 6.0)
        qd, kd, vd = [t.to(DT[dtype]) for t in (q, k, v)]
        for name in ("dense", "tiled_128", "sdpa_default", "sdpa_math"):
            row = dict(case="extreme_scores(x6)", dtype=dtype, method=name)
            try:
                o, g = fwd_bwd(METHODS[name], qd, kd, vd, G)
                row.update(finite=bool(torch.isfinite(o.float()).all() and all(torch.isfinite(x.float()).all() for x in g)))
                row["fwd_rel_l2"], row["fwd_max_abs"] = rel(o, ref[0])
                row["dq_rel_l2"] = rel(g[0], ref[1][0])[0]
            except Exception as e:
                row["error"] = str(e).splitlines()[0][:160]
            out.append(row)
        # all-masked row in the explicit-mask dense path and in SDPA with a boolean mask
        q, k, v, _ = make_inputs(64, seed, device)
        q, k, v = [t.to(DT[dtype]) for t in (q, k, v)]
        mask = causal_bool(64, device).clone(); mask[5] = False
        o = dense_attention(q, k, v, mask)
        row = dict(case="all_masked_row", dtype=dtype, method="dense(explicit mask)", finite=bool(torch.isfinite(o.float()).all()),
                   masked_row_max_abs=float(o[:, :, 5].float().abs().max()))
        out.append(row)
        try:
            o2 = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            out.append(dict(case="all_masked_row", dtype=dtype, method="sdpa(bool mask)", finite=bool(torch.isfinite(o2.float()).all()),
                            masked_row_nan=bool(torch.isnan(o2[:, :, 5].float()).any())))
        except Exception as e:
            out.append(dict(case="all_masked_row", dtype=dtype, method="sdpa(bool mask)", error=str(e).splitlines()[0][:160]))
    return out


def tile_sweep(device, seed):
    rows = []
    L = 1024
    for dtype in ("fp16", "fp32"):
        ref = reference(L, seed, device, 1.0, dtype)
        q, k, v, G = make_inputs(L, seed, device)
        qd, kd, vd = [t.to(DT[dtype]) for t in (q, k, v)]
        outs = {}
        for bq, bk in [(32, 32), (64, 64), (128, 128), (256, 256), (64, 256), (256, 64)]:
            o, g = fwd_bwd(lambda a, b, c: tiled_attention(a, b, c, bq, bk), qd, kd, vd, G)
            outs[(bq, bk)] = o
            rows.append(dict(dtype=dtype, block_q=bq, block_k=bk, fwd_rel_l2=rel(o, ref[0])[0], dq_rel_l2=rel(g[0], ref[1][0])[0]))
        base = outs[(128, 128)]
        for r in rows:
            if r["dtype"] == dtype:
                r["fwd_max_abs_vs_tile128"] = float((outs[(r["block_q"], r["block_k"])].float() - base.float()).abs().max())
    return rows


# ----------------------------------------------------------------------------- timing / memory
def _timeit(fn, reps=REPS, warm=WARM):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return ts


def detect_backend(fn, q, k, v):
    """Which SDPA kernel family actually ran: inspect CUDA kernel names with the profiler."""
    from torch.profiler import profile, ProfilerActivity
    fn(q, k, v); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(q, k, v); torch.cuda.synchronize()
    names = " ".join(e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA).lower()
    for key, lab in (("cudnn", "cudnn"), ("pytorch_flash", "flash"), ("flash", "flash"), ("fmha_cutlass", "efficient"),
                     ("mem_eff", "efficient"), ("attention_kernel", "efficient"), ("efficient", "efficient")):
        if key in names:
            return lab
    return "math/other(gemm+softmax)"


def benchmark(device, seed, log=print):
    rows = []
    for dtype in ("fp16", "fp32"):
        for L in LENGTHS:
            q, k, v, G = make_inputs(L, seed, device)
            qd, kd, vd = [t.to(DT[dtype]).contiguous() for t in (q, k, v)]
            for name, fn in METHODS.items():
                row = dict(dtype=dtype, L=L, method=name, status="ok")
                try:
                    with torch.no_grad():
                        fn(qd, kd, vd)                                                  # support / OOM probe
                    row["backend"] = detect_backend(fn, qd, kd, vd) if name.startswith("sdpa") else "python/torch-ops"
                    with torch.no_grad():
                        t = _timeit(lambda: fn(qd, kd, vd))
                    row.update(fwd_ms_median=statistics.median(t), fwd_ms_mean=statistics.mean(t), fwd_ms_std=statistics.pstdev(t))
                    # forward-only peak memory
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                    with torch.no_grad():
                        fn(qd, kd, vd)
                    torch.cuda.synchronize()
                    row["fwd_peak_alloc_mb"] = (torch.cuda.max_memory_allocated() - base) / 2**20
                    row["fwd_peak_reserved_mb"] = torch.cuda.max_memory_reserved() / 2**20

                    def fb():
                        a, b, c = [x.detach().clone().requires_grad_(True) for x in (qd, kd, vd)]
                        (fn(a, b, c).float() * G).sum().backward()
                    t = _timeit(fb)
                    row.update(fwdbwd_ms_median=statistics.median(t), fwdbwd_ms_mean=statistics.mean(t), fwdbwd_ms_std=statistics.pstdev(t))
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                    fb(); torch.cuda.synchronize()
                    row["fwdbwd_peak_alloc_mb"] = (torch.cuda.max_memory_allocated() - base) / 2**20
                    row["fwdbwd_peak_reserved_mb"] = torch.cuda.max_memory_reserved() / 2**20
                except Exception as e:
                    row["status"] = "OOM" if _is_oom(e) else f"unsupported/error: {str(e).splitlines()[0][:160]}"
                    torch.cuda.empty_cache()
                rows.append(row)
            log(f"  [A bench] {dtype} L={L} done")
            del q, k, v, G, qd, kd, vd; torch.cuda.empty_cache()
    return rows


def run(out, seed=6304, log=print):
    os.makedirs(out, exist_ok=True)
    device = "cuda"
    meta = dict(B=B, H=H, d=D, lengths=LENGTHS, reps=REPS, warmup=WARM, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                cuda=torch.version.cuda, reference="dense FP32 on dtype-rounded inputs", seed=seed,
                notes="tiled backward = autograd through the Python loop (stores per-tile intermediates); not a fused kernel")
    res = dict(meta=meta)
    res["causality"] = causality_check(device, seed); log("[A] causality done")
    res["edge_cases"] = edge_cases(device, seed); log("[A] edge cases done")
    res["tile_sweep"] = tile_sweep(device, seed); log("[A] tile sweep done")
    res["correctness"] = correctness(device, seed, log)
    json.dump(res, open(f"{out}/partA_correctness.json", "w"), indent=1)
    res["benchmark"] = benchmark(device, seed, log)
    json.dump(res, open(f"{out}/partA.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    import sys
    run(sys.argv[1] if len(sys.argv) > 1 else "results2/partA")
