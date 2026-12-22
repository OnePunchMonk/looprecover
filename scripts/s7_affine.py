# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S7 (Job C), Turbo, simulated INT4 RTN g64. Timestep-wise affine velocity calibration, closed form (no gradient training).
Fit on 16 calibration prompts (not in the 12 eval prompts), seed 0, BF16 trajectory inputs:
  s   : v_hat_t = s_t v_q
  sb  : v_hat_t = s_t v_q + b_t                (scalars per timestep)
  ch  : v_hat_t = s_{t,c} v_q + b_{t,c}        (per output channel c = last dim)
Ridge toward (s=1, b=0). Held-out replay error on 8 eval prompts (seed 0), then 24-pair LPIPS vs S4's INT4."""
import os, sys, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import *
from diffusers import Krea2Pipeline

OUT = "/tmp/out7"; S = Saver(OUT, "s7_smoke" if SMOKE else "s7"); banner()
NCAL, NEV, NLP, STEPS = (2, 2, 2, 8) if SMOKE else (16, 8, 24, 8)
LAM = float(os.environ.get("LAM", "0.01"))
res = {"smoke": SMOKE, "lam": LAM}; t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); Q = Quant(tr)
lp = make_lpips(); check_int4_repro(pipe, Q, lp)

def collect(prompts):
    Q.all_bf16(); recs = [record_run(pipe, tr, p, 0, STEPS, 0.0)[1] for p in prompts]
    assert all(len(r) == STEPS for r in recs), "expected 1 transformer call per Turbo step"
    Q.all_int4()
    vq = []
    for rec in recs:
        row = []
        for t in range(STEPS):
            a, kw = to_gpu(rec[t]["inp"])
            with torch.no_grad(): row.append(vel(tr(*a, **kw)).cpu())
            rec[t]["inp"] = None
        vq.append(row)
    return recs, vq
cal_recs, cal_vq = collect(CAL16[:NCAL]); log("calibration collected")
ev_recs, ev_vq = collect(EVAL12[:NEV]); log("held-out collected")
C = cal_vq[0][0].shape[-1]; log("channels", C, "shape", tuple(cal_vq[0][0].shape))

def stats(t):
    sxx = sxy = sx = sy = 0.0; n = 0; cxx = cxy = cx = cy = 0.0
    for pi in range(NCAL):
        x = cal_vq[pi][t].float().reshape(-1, C).cuda(); y = cal_recs[pi][t]["v"].float().reshape(-1, C).cuda()
        sxx += (x * x).sum().item(); sxy += (x * y).sum().item(); sx += x.sum().item(); sy += y.sum().item(); n += x.numel()
        cxx = cxx + (x * x).sum(0); cxy = cxy + (x * y).sum(0); cx = cx + x.sum(0); cy = cy + y.sum(0)
    return sxx, sxy, sx, sy, n, cxx, cxy, cx, cy
def ridge(sxx, sxy, sx, sy, n):
    """min sum (s x + b - y)^2 + LAM*(sxx/n*(s-1)^2*n_eff...) : ridge toward s=1,b=0 with scale-normalised weight."""
    lam = LAM * n; m = sx / n; v = sxx / n
    # normal equations on centred form, ridge on s-1 and b with weights lam*v and lam*v
    A = np.array([[sxx + lam * v, sx], [sx, n + lam]]); r = np.array([sxy + lam * v, sy])
    return np.linalg.solve(A, r)
fits = {"s": [], "sb": [], "ch": []}
for t in range(STEPS):
    sxx, sxy, sx, sy, n, cxx, cxy, cx, cy = stats(t)
    fits["s"].append((float((sxy + LAM * sxx) / (sxx * (1 + LAM))), 0.0))
    s_, b_ = ridge(sxx, sxy, sx, sy, n); fits["sb"].append((float(s_), float(b_)))
    nc = n / C; lam = LAM * nc; vc = cxx / nc
    A11 = cxx + lam * vc; A12 = cx; A22 = nc + lam
    r1 = cxy + lam * vc; r2 = cy; det = A11 * A22 - A12 * A12
    fits["ch"].append(((r1 * A22 - A12 * r2) / det, (A11 * r2 - A12 * r1) / det))
res["fit_scalars"] = {k: [list(map(float, v)) for v in fits[k]] for k in ("s", "sb")}
res["ch_scale_summary"] = [{"t": t, "s_min": float(fits["ch"][t][0].min()), "s_max": float(fits["ch"][t][0].max()), "b_abs_max": float(fits["ch"][t][1].abs().max())} for t in range(STEPS)]
log("fit s", [round(s, 4) for s, _ in fits["s"]]); log("fit sb", [(round(s, 4), round(b, 5)) for s, b in fits["sb"]])

def apply(kind, v, t):
    s, b = fits[kind][t]
    if kind == "ch": s, b = s.to(v.device), b.to(v.device)
    return v.float() * s + b
def held_out(kind):
    num = [0.0] * STEPS; den = [0.0] * STEPS
    for pi in range(NEV):
        for t in range(STEPS):
            y = ev_recs[pi][t]["v"].float().reshape(-1, C).cuda(); x = ev_vq[pi][t].float().reshape(-1, C).cuda()
            xh = x if kind == "none" else apply(kind, x, t)
            num[t] += ((xh - y) ** 2).sum().item(); den[t] += (y ** 2).sum().item()
    return {"per_t_rel": [(a / b) ** .5 for a, b in zip(num, den)], "overall_rel": (sum(num) / sum(den)) ** .5, "sq_err": sum(num)}
H = {k: held_out(k) for k in ("none", "s", "sb", "ch")}
for k in ("s", "sb", "ch"): H[k]["sq_explained"] = 1 - H[k]["sq_err"] / H["none"]["sq_err"]
res["held_out_replay"] = H; log({k: (round(v["overall_rel"], 4), round(v.get("sq_explained", 0), 4)) for k, v in H.items()})
S.json(res, "S7_partial_replay")
del cal_vq, cal_recs, ev_vq, ev_recs

refs, s4l = s4_refs(NLP); pairs = PAIRS24[:NLP]; Q.all_int4()
def gen_corrected(kind, p, s):
    st = {"c": 0}
    def post(m, a, o):
        t = st["c"]; st["c"] += 1; assert t < STEPS
        if kind == "none": return None
        v = o[0] if isinstance(o, tuple) else o.sample
        nv = apply(kind, v.reshape(-1, C), t).reshape(v.shape).to(v.dtype)
        if isinstance(o, tuple): return (nv,) + tuple(o[1:])
        o.sample = nv; return o
    h = tr.register_forward_hook(post)
    try: return gen(pipe, p, s, STEPS, 0.0)
    finally: h.remove()
L = {}
for kind in ("none", "s", "sb", "ch"):
    vals = []
    for i, (p, s) in enumerate(pairs):
        img = gen_corrected(kind, p, s)
        with torch.no_grad(): vals.append(lp(to_t(img), to_t(refs[i])).item())
        if kind == "none" and i == 0: assert abs(vals[0] - s4l["int4"][0]) < 1e-3, f"INT4 not reproducing S4: {vals[0]} vs {s4l['int4'][0]}"
        if i < 2: img.resize((384, 384)).save(f"{OUT}/s7_{kind}_{i}.jpg")
    L[kind] = vals; log("LPIPS", kind, float(np.mean(vals)))
    if kind != "none": assert L[kind] != L["none"], "corrected renders identical to INT4: hook not applied" 
    res["LPIPS"] = L; S.json(res, "S7_partial_lpips")
res["paired_vs_int4"] = {k: dict(zip(("mean", "lo", "hi"), boot(L[k], L["none"]))) for k in ("s", "sb", "ch")}
res["int4_matches_s4_max_abs"] = float(np.max(np.abs(np.array(L["none"]) - np.array(s4l["int4"][:NLP]))))
log("paired", res["paired_vs_int4"]); S.json(res, "S7_affine"); S.folder(); log("done")
