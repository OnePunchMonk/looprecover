# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S13, Turbo. Stronger weight quantizer than RTN: sequential GPTQ (Hessian-based error compensation), W4 group 64, symmetric,
on the block Linears only (non-block layers stay BF16, as in the real community Krea 2 quantized checkpoints).
Still simulated (weights dequantized to BF16), not a kernel. Compared against RTN on the same layers:
 - layer-wise Hessian-weighted error ratio (sanity: GPTQ must be below RTN),
 - replay output error (4 prompts x 8 steps, BF16 trajectory),
 - 24-pair LPIPS vs BF16 (RTN blocks-only numbers come from S6)."""
import os, sys, json, time, torch, torch.nn as nn, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import *
from diffusers import Krea2Pipeline

OUT = "/tmp/out13"; S = Saver(OUT, "s13_smoke" if SMOKE else "s13"); banner()
STEPS = 8; NCALP = 3 if SMOKE else 12; CSTEPS = [0, 2, 5, 7]; NR = 2 if SMOKE else 4; NLP = 2 if SMOKE else 24
NBLK = 2 if SMOKE else None            # smoke: quantize only the first 2 blocks
res = {"smoke": SMOKE}; t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
torch.manual_seed(0)
pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); Q = Quant(tr); lp = make_lpips(); check_int4_repro(pipe, Q, lp)
blocks = tr.transformer_blocks; NB = len(blocks); QM = 7; GS = G

def out_tensor(o): return o[0] if isinstance(o, tuple) else o
def run_block(blk, a, kw, h):
    a2 = (h,) + tuple(a[1:]) if a else a; kw2 = dict(kw)
    if not a: kw2["hidden_states"] = h
    return out_tensor(blk(*a2, **kw2))

def rtn(W):
    return fq(W.to(torch.bfloat16)).float()
@torch.no_grad()
def gptq(W0, H, g=GS, qm=QM, bs=128, damp=0.01):
    W = W0.float().clone(); cols = W.shape[1]; H = H.clone()
    if cols % g or bs % g: return rtn(W0), None
    dead = torch.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    assert torch.isfinite(H).all(), "non-finite Hessian"
    H0 = H; eye = torch.eye(cols, device=H.device); dd = damp
    for _ in range(6):
        try:
            Hd = H0 + dd * torch.mean(torch.diag(H0)) * eye
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True); break
        except torch._C._LinAlgError: dd *= 10
    else: raise RuntimeError("Hessian not PD even with damp 1e3*0.01")
    Qw = torch.zeros_like(W)
    for i1 in range(0, cols, bs):
        i2 = min(i1 + bs, cols); W1 = W[:, i1:i2].clone(); Q1 = torch.zeros_like(W1); E1 = torch.zeros_like(W1); Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if i % g == 0: sc = (W1[:, i:i + g].abs().amax(1, keepdim=True) / qm).clamp_min(1e-8)
            w = W1[:, i]; d = Hi[i, i]
            q = ((w.unsqueeze(1) / sc).round().clamp(-qm - 1, qm) * sc).squeeze(1)
            Q1[:, i] = q; err = (w - q) / d; W1[:, i:] -= err.unsqueeze(1) @ Hi[i, i:].unsqueeze(0); E1[:, i] = err
        Qw[:, i1:i2] = Q1; W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Qw, True
def herr(Wq, W, H): D = (Wq - W).float(); return torch.sum((D @ H) * D).item()

# ---- calibration: block-0 inputs from BF16 trajectories (CAL16, seed 0), steps CSTEPS ----
Q.all_bf16(); cap = []
for pi, p in enumerate(CAL16[:NCALP]):
    st = {"c": 0}
    def pre(m, a, kw):
        if st["c"] in CSTEPS: cap.append(to_cpu((a, dict(kw))))
    def cnt(m, a, o): st["c"] += 1
    h1 = blocks[0].register_forward_pre_hook(pre, with_kwargs=True); h2 = tr.register_forward_hook(cnt)
    gen(pipe, p, 0, STEPS, 0.0); h1.remove(); h2.remove()
log("calibration samples", len(cap))
# check: non-hidden block kwargs identical across blocks (frozen-kw propagation valid), block returns a tensor
chk = {}
def pk(i):
    def f(m, a, kw): chk[i] = (a, dict(kw))
    return f
hh = [blocks[i].register_forward_pre_hook(pk(i), with_kwargs=True) for i in (0, 1, NB // 2, NB - 1)]
with torch.no_grad(): gen(pipe, CAL16[0], 0, 2, 0.0)
for h_ in hh: h_.remove()
def sig(a, kw):
    out = {}
    for k, v in kw.items():
        if k != "hidden_states" and torch.is_tensor(v): out[k] = v
    for j, v in enumerate(a[1:]):
        if torch.is_tensor(v): out[f"arg{j+1}"] = v
    return out
base = sig(*chk[0])
for i in chk:
    si = sig(*chk[i]); assert set(si) == set(base), (i, set(si), set(base))
    for k in base: assert si[k].shape == base[k].shape and torch.equal(si[k], base[k]), f"block {i} kwarg {k} differs from block 0: need per-block capture"
log("block kwargs identical across blocks", list(base))
args = [(to_gpu(c)) for c in cap]                       # (a, kw) on GPU
hin = [hs_of(a, kw) for a, kw in args]                   # block inputs, updated sequentially
gq = {}; layer_stats = []
for b in range(NBLK or NB):
    blk = blocks[b]; lins = {f"transformer_blocks.{b}.{n}": m for n, m in blk.named_modules() if isinstance(m, nn.Linear)}
    Hs = {n: torch.zeros(m.in_features, m.in_features, device="cuda") for n, m in lins.items()}; cnts = {n: 0 for n in lins}
    hooks = []
    for n, m in lins.items():
        def mk(n):
            def f(mod, a_, o_):
                x = a_[0].reshape(-1, a_[0].shape[-1]).float(); Hs[n].addmm_(x.T, x); cnts[n] += x.shape[0]
            return f
        hooks.append(m.register_forward_hook(mk(n)))
    with torch.no_grad():
        for (a, kw), h in zip(args, hin): run_block(blk, a, kw, h)
    for hk in hooks: hk.remove()
    for n, m in lins.items():
        H = Hs[n] / max(cnts[n], 1); W = m.weight.data.float()
        assert cnts[n] > 0, f"{n} never fired"
        Wr = rtn(m.weight.data); Wg, ok = gptq(W, H); assert ok is not None, f"{n} fell back to RTN (cols%group)"
        er, eg = herr(Wr, W, H), herr(Wg, W, H)
        layer_stats.append({"name": n, "rtn_err": er, "gptq_err": eg, "ratio": eg / er if er > 0 else None, "gptq_applied": ok is not None})
        gq[n] = Wg.to(torch.bfloat16).cpu(); m.weight.data.copy_(Wg.to(torch.bfloat16))
    del Hs
    with torch.no_grad(): hin = [run_block(blk, a, kw, h) for (a, kw), h in zip(args, hin)]
    rs = [x["ratio"] for x in layer_stats if x["name"].startswith(f"transformer_blocks.{b}.") and x["ratio"] is not None]
    log("block", b, "mean GPTQ/RTN Hessian-error ratio", round(float(np.mean(rs)), 3))
res["layer_stats"] = layer_stats; ratios = [x["ratio"] for x in layer_stats if x["ratio"] is not None]
res["ratio_mean"] = float(np.mean(ratios)); res["ratio_max"] = float(np.max(ratios)); log("ratio mean/max", res["ratio_mean"], res["ratio_max"])
if not SMOKE: assert res["ratio_mean"] < 1.0, "GPTQ is not beating RTN on its own objective: implementation bug"
S.json(res, "S13_partial_layers"); del args, hin, cap

# ---- evaluation modes ----
Q.all_bf16()
for n in gq: Q.lin[n].weight.data.copy_(Q.orig[n].cuda())      # restore BF16 after sequential edits
Q.int4 = {n: 0 for n in Q.lin}
bf = [record_run(pipe, tr, EVAL12[i], 0, STEPS, 0.0)[1] for i in range(NR)]; log("held-out BF16 traj")
def replay(mode):
    Q.int4 = {n: 0 for n in Q.lin}
    for n in Q.lin: Q.lin[n].weight.data.copy_(Q.orig[n].cuda())
    if mode == "rtn": Q.set(lambda n: 4 if (block_of(n) >= 0 and (NBLK is None or block_of(n) < NBLK)) else 0)
    elif mode == "gptq":
        for n in gq: Q.lin[n].weight.data.copy_(gq[n].cuda())
    num = np.zeros(STEPS); den = np.zeros(STEPS)
    for rec in bf:
        for t in range(STEPS):
            a, kw = to_gpu(rec[t]["inp"])
            with torch.no_grad(): v = vel(tr(*a, **kw)).cpu()
            num[t] += ((v - rec[t]["v"]) ** 2).sum().item(); den[t] += (rec[t]["v"] ** 2).sum().item()
    return {"overall_rel": float((num.sum() / den.sum()) ** .5), "per_t_rel": [float(x) for x in (num / den) ** .5]}
res["replay"] = {m: replay(m) for m in ("rtn", "gptq")}; log("replay", {k: round(v["overall_rel"], 4) for k, v in res["replay"].items()}); S.json(res, "S13_partial_replay")

# ---- LPIPS ----
refs, s4l = s4_refs(NLP); pairs = PAIRS24[:NLP]
s6 = json.load(open(hf_hub_download(REPO, "s6/S6_diag.json", repo_type="dataset")))["LPIPS"]
def lpips_cfg(mode):
    for n in Q.lin: Q.lin[n].weight.data.copy_(Q.orig[n].cuda())
    Q.int4 = {n: 0 for n in Q.lin}
    if mode == "gptq":
        for n in gq: Q.lin[n].weight.data.copy_(gq[n].cuda())
    vals = []
    for i, (p, s) in enumerate(pairs):
        img = gen(pipe, p, s, STEPS, 0.0)
        with torch.no_grad(): vals.append(lp(to_t(img), to_t(refs[i])).item())
        if i < 2: img.resize((384, 384)).save(f"{OUT}/s13_{mode}_{i}.jpg")
    return vals
L = {"all_int4_rtn": s4l["int4"][:NLP]}
if not SMOKE:
    Q.set(lambda n: 4 if block_of(n) >= 0 else 0); img = gen(pipe, *pairs[0], STEPS, 0.0)
    with torch.no_grad(): v = lp(to_t(img), to_t(refs[0])).item()
    assert abs(v - s6["nonblock_bf16"][0]) < 1e-3, f"RTN blocks-only not reproducing S6: {v} vs {s6['nonblock_bf16'][0]}"; log("RTN blocks-only repro OK")
    L["blocks_rtn"] = s6["nonblock_bf16"][:NLP]
L["blocks_gptq"] = lpips_cfg("gptq"); log("LPIPS gptq", float(np.mean(L["blocks_gptq"])))
res["LPIPS"] = L; res["lpips_mean"] = {k: float(np.mean(v)) for k, v in L.items()}
if "blocks_rtn" in L: res["gptq_vs_rtn"] = dict(zip(("mean", "lo", "hi"), boot(L["blocks_gptq"], L["blocks_rtn"]))); res["improved_pairs"] = int(sum(a < b for a, b in zip(L["blocks_gptq"], L["blocks_rtn"])))
res["gptq_vs_all_int4"] = dict(zip(("mean", "lo", "hi"), boot(L["blocks_gptq"], L["all_int4_rtn"])))
log(res["lpips_mean"], res.get("gptq_vs_rtn")); S.json(res, "S13_gptq"); S.folder(); log("done")
