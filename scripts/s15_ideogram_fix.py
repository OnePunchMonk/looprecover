# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S15, Ideogram 4.6 dev (9.3B, 34 layers, 12 steps, no CFG), simulated W4 g64 on the 272 block Linears only (non-block layers stay BF16;
S14 showed they do not matter here). Does anything recover the block damage?
  (a) GPTQ-style quantizer (sequential as in reference GPTQ: block-0 inputs from BF16 denoising trajectories, later blocks see the already-quantized earlier blocks; 48 calibration samples),
  (b) rank-32 LoRA correction (S3/S10 recipe: SVD-of-residual init, relative MSE on image-token velocity, lr 5e-5, 300 iters) on the RTN baseline.
Replay error on 4 held-out prompts x 12 steps (image tokens only) and 24-pair LPIPS vs BF16, paired against S14's RTN numbers."""
import os, sys, json, time, random, torch, torch.nn as nn, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import SMOKE, REPO, EVAL12, PAIRS24, CAL16, R, fq, boot, make_lpips, to_t, to_cpu, to_gpu, Saver, banner, LL, hf_hub_download
from diffusers import Ideogram46Pipeline
OUT_IMG = 2        # OUTPUT_IMAGE_INDICATOR in diffusers transformer_ideogram4_6

OUT = "/tmp/out15"; S = Saver(OUT, "s15_smoke" if SMOKE else "s15"); banner(); t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
STEPS = 12; NP = 2 if SMOKE else 24; pairs = PAIRS24[:NP]; RES = 1024; NBLK = 2 if SMOKE else 34
NCAL = 2 if SMOKE else 12; CSTEPS = [0, 3, 7, 11]; NTRAIN = 2 if SMOKE else 16; ITERS = 4 if SMOKE else int(os.environ.get("ITERS", 300)); NHELD = 2 if SMOKE else 4
res = {"smoke": SMOKE, "iters": ITERS, "ntrain_prompts": NTRAIN, "ncal_prompts": NCAL, "R": R, "loss": []}
rng = random.Random(0); torch.manual_seed(0)
SUBJ = ["an old fisherman", "a red vintage car", "a ceramic teapot", "a snow leopard", "a futuristic city skyline", "a bowl of ramen", "a child holding a balloon", "a medieval castle", "a robot gardener", "a field of sunflowers", "a violin on a table", "a sailing boat", "a street musician", "a glass greenhouse", "an astronaut on a beach"]
STYLE = ["35mm film photo", "oil painting", "watercolor", "studio product photo", "anime key visual", "pencil sketch", "cinematic still", "isometric 3d render", "macro photograph", "ukiyo-e print"]
SET_ = ["at sunrise", "in heavy fog", "under neon lights", "on a rainy night", "in soft window light", "at golden hour", "against a plain backdrop", "in a dense forest", "with text 'OPEN' on a sign", "in a crowded market"]
TRAIN = [f"{rng.choice(STYLE)} of {rng.choice(SUBJ)} {rng.choice(SET_)}" for _ in range(48)][:NTRAIN]
assert not set(TRAIN) & set(EVAL12) and not set(CAL16) & set(EVAL12)

pipe = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); blocks = tr.layers; NB = len(blocks); assert NB == 34
import inspect
sig = inspect.signature(pipe.__call__).parameters; assert {"height", "width", "generator"} <= set(sig)
STEP_KW = {"num_inference_steps": STEPS} if "num_inference_steps" in sig else {}
lin = {n: m for n, m in tr.named_modules() if isinstance(m, nn.Linear)}      # captured before wrapping; objects stay valid
isblk = lambda n: n.startswith("layers.")
blk_names = [n for n in lin if isblk(n)]; assert len(blk_names) == 34 * 8
orig = {n: lin[n].weight.data.cpu().clone() for n in lin}
assert all(lin[n].weight.shape[1] % 64 == 0 for n in lin)
lp = make_lpips()

def gen(prompt, seed):
    return pipe(prompt, height=RES, width=RES, generator=torch.Generator("cuda").manual_seed(seed), **STEP_KW).images[0]
def dist(a, b):
    with torch.no_grad(): return lp(to_t(a), to_t(b)).item()
def setw(mode, gq=None):
    """mode: bf16 | rtn (blocks fq4, non-block BF16) | gptq (blocks from gq, non-block BF16). All Linears are rewritten, no hidden state."""
    for n, m in lin.items():
        if mode == "bf16" or not isblk(n): w = orig[n].cuda()
        elif mode == "rtn": w = fq(orig[n].cuda(), 4)
        elif mode == "gptq": w = gq[n].cuda()
        else: raise ValueError(mode)
        m.weight.data.copy_(w)
STATE = {"mode": None}

# ---- BF16: refs, held-out + training trajectories, calibration inputs ----
setw("bf16")
def record(prompt, seed, keep_cal=False):
    rec, cal = [], []
    st = {"c": 0}
    def pre(m, a, kw): rec.append({"inp": to_cpu((a, dict(kw)))})
    def post(m, a, o): rec[-1]["v"] = (o[0] if isinstance(o, tuple) else o.sample).float().cpu()
    def pre0(m, a, kw):
        if st["c"] in CSTEPS: cal.append(to_cpu((a, dict(kw))))
    def cnt(m, a, o): st["c"] += 1
    hs = [tr.register_forward_pre_hook(pre, with_kwargs=True), tr.register_forward_hook(post), tr.register_forward_hook(cnt)]
    if keep_cal: hs.append(blocks[0].register_forward_pre_hook(pre0, with_kwargs=True))
    try: img = gen(prompt, seed)
    finally:
        for h in hs: h.remove()
    assert len(rec) == STEPS, f"{len(rec)} transformer calls, expected {STEPS}"
    return img, rec, cal
refs = []
for i, (p, s) in enumerate(pairs): refs.append(gen(p, s))
log("BF16 refs")
held = [record(EVAL12[i], 0)[1] for i in range(NHELD)]; log("held-out traj")
train = []
for i, p in enumerate(TRAIN): train += record(p, 100 + i)[1]
log("train samples", len(train))
cap = []
for p in CAL16[:NCAL]:
    c = record(p, 0, keep_cal=True)[2]; cap += c
assert len(cap) == NCAL * len(CSTEPS), len(cap); log("calibration samples", len(cap))
a0, kw0 = cap[0]; assert len(a0) == 4 and not kw0, (len(a0), list(kw0))     # block call is positional (h, mask, rope, adaln)

def replay(recs, adapter=False):
    num = np.zeros(STEPS); den = np.zeros(STEPS); set_adapter(adapter)
    for rec in recs:
        for t in range(STEPS):
            a, kw = to_gpu(rec[t]["inp"]); m = (kw["indicator"] == OUT_IMG).unsqueeze(-1).cpu()
            with torch.no_grad(): o = tr(*a, **kw); v = (o[0] if isinstance(o, tuple) else o.sample).float().cpu()
            v16 = rec[t]["v"]; num[t] += (((v - v16) * m) ** 2).sum().item(); den[t] += ((v16 * m) ** 2).sum().item()
    set_adapter(False)
    return {"overall_rel": float((num.sum() / den.sum()) ** .5), "per_t_rel": [float(x) for x in (num / den) ** .5]}

# ---- GPTQ (sequential, blocks only) ----
def out_t(o): return o[0] if isinstance(o, tuple) else o
GS, QM = 64, 7
def rtn(W): return fq(W.to(torch.bfloat16), 4).float()
@torch.no_grad()
def gptq(W0, H, g=GS, qm=QM, bs=128, damp=0.01):
    W = W0.float().clone(); cols = W.shape[1]; assert cols % g == 0 and bs % g == 0
    H = H.clone(); dead = torch.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    assert torch.isfinite(H).all(), "non-finite Hessian"
    eye = torch.eye(cols, device=H.device); dd = damp
    for _ in range(6):
        try:
            Hd = H + dd * torch.mean(torch.diag(H)) * eye
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True); break
        except torch._C._LinAlgError: dd *= 10
    else: raise RuntimeError("Hessian not PD")
    Qw = torch.zeros_like(W)
    for i1 in range(0, cols, bs):
        i2 = min(i1 + bs, cols); W1 = W[:, i1:i2].clone(); Q1 = torch.zeros_like(W1); E1 = torch.zeros_like(W1); Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if i % g == 0: sc = (W1[:, i:i + g].abs().amax(1, keepdim=True) / qm).clamp_min(1e-8)
            w = W1[:, i]; d = Hi[i, i]; q = ((w.unsqueeze(1) / sc).round().clamp(-qm - 1, qm) * sc).squeeze(1)
            Q1[:, i] = q; err = (w - q) / d; W1[:, i:] -= err.unsqueeze(1) @ Hi[i, i:].unsqueeze(0); E1[:, i] = err
        Qw[:, i1:i2] = Q1; W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Qw, dead.sum().item()
def herr(Wq, W, H): D = (Wq - W).float(); return torch.sum((D @ H) * D).item()

setw("bf16"); args = [to_gpu(c) for c in cap]; del cap
hin = [a[0] for a, _ in args]; gq = {}; stats = []
for b in range(NBLK):
    blk = blocks[b]; lins = {f"layers.{b}.{n}": m for n, m in blk.named_modules() if isinstance(m, nn.Linear)}; assert len(lins) == 8
    Hs = {n: torch.zeros(m.in_features, m.in_features, device="cuda") for n, m in lins.items()}; cnts = {n: 0 for n in lins}; hooks = []
    for n, m in lins.items():
        def mk(n):
            def f(mod, a_, o_): x = a_[0].reshape(-1, a_[0].shape[-1]).float(); Hs[n].addmm_(x.T, x); cnts[n] += x.shape[0]
            return f
        hooks.append(m.register_forward_hook(mk(n)))
    with torch.no_grad():
        for (a, _), h in zip(args, hin): blk(h, *a[1:])
    for hk in hooks: hk.remove()
    for n, m in lins.items():
        assert cnts[n] > 0, f"{n} never fired"
        H = Hs[n] / cnts[n]; W = m.weight.data.float(); Wg, ndead = gptq(W, H); Wr = rtn(m.weight.data)
        er, eg = herr(Wr, W, H), herr(Wg, W, H); stats.append({"name": n, "rtn_err": er, "gptq_err": eg, "ratio": eg / er if er > 0 else None, "dead_cols": ndead})
        gq[n] = Wg.to(torch.bfloat16).cpu(); m.weight.data.copy_(Wg.to(torch.bfloat16))
    del Hs
    with torch.no_grad(): hin = [out_t(blk(h, *a[1:])) for (a, _), h in zip(args, hin)]
    rs = [x["ratio"] for x in stats if x["name"].startswith(f"layers.{b}.") and x["ratio"] is not None]
    log("layer", b, "mean GPTQ/RTN Hessian-error ratio", round(float(np.mean(rs)), 3))
res["layer_stats"] = stats; ratios = [x["ratio"] for x in stats if x["ratio"] is not None]
res["ratio_mean"] = float(np.mean(ratios)); res["ratio_max"] = float(np.max(ratios)); res["dead_cols_total"] = int(sum(x["dead_cols"] for x in stats))
log("ratio mean/max", res["ratio_mean"], res["ratio_max"], "dead cols", res["dead_cols_total"])
if not SMOKE: assert res["ratio_mean"] < 1.0, "GPTQ not beating RTN on its own objective"
for n in blk_names:                                                # SMOKE only quantizes the first NBLK layers
    if n not in gq: assert SMOKE; gq[n] = orig[n].clone()
del args, hin; torch.cuda.empty_cache(); S.json(res, "S15_partial_gptq")

# ---- adapter wrapper (blocks only), RTN baseline ----
mods = {}
for ln, layer in enumerate(blocks):
    for n, m in list(layer.named_modules()):
        for cn, c in list(m.named_children()):
            if isinstance(c, nn.Linear):
                l = LL(c); setattr(m, cn, l); mods[f"layers.{ln}.{n}.{cn}".replace("..", ".")] = l
assert set(mods) == set(blk_names), (len(mods), len(blk_names))
def set_adapter(on):
    for l in mods.values(): l.on = bool(on)

setw("rtn"); res["replay"] = {"rtn": replay(held)}; log("replay rtn", res["replay"]["rtn"]["overall_rel"])
setw("gptq", gq); res["replay"]["gptq"] = replay(held); log("replay gptq", res["replay"]["gptq"]["overall_rel"])
S.json(res, "S15_partial_replay")

# ---- LoRA training on RTN ----
setw("rtn")
for n, l in mods.items():
    W = orig[n].cuda().float(); Wq = fq(orig[n].cuda(), 4).float()
    U, S_, V = torch.svd_lowrank(W - Wq, q=min(R + 8, *W.shape), niter=4); sq = S_[:R].sqrt(); l.B.data.copy_(U[:, :R] * sq); l.A.data.copy_((V[:, :R] * sq).T)
res["replay"]["rtn+svdinit"] = replay(held, True); log("replay svd init", res["replay"]["rtn+svdinit"]["overall_rel"])
ps = []
for l in mods.values(): l.A.requires_grad_(True); l.B.requires_grad_(True); ps += [l.A, l.B]
opt = torch.optim.AdamW(ps, lr=5e-5, weight_decay=0.0); tr.enable_gradient_checkpointing(); set_adapter(True); order = []
for it in range(ITERS):
    if not order: order = list(range(len(train))); random.Random(it).shuffle(order)
    r = train[order.pop()]; a, kw = to_gpu(r["inp"]); t = r["v"].cuda(); m = (kw["indicator"] == OUT_IMG).unsqueeze(-1)
    for g_ in opt.param_groups: g_["lr"] = 5e-5 * min(1.0, (it + 1) / 20)
    o = tr(*a, **kw); v = (o[0] if isinstance(o, tuple) else o.sample).float()
    loss = (((v - t) * m).norm() / (t * m).norm()) ** 2
    opt.zero_grad(set_to_none=True); loss.backward()
    if it == 0:
        ng = sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in ps); log('params with grad', ng, '/', len(ps)); assert ng == len(ps), 'no/partial gradient flow'
    opt.step(); res["loss"].append(loss.item())
    if it % 25 == 0: log("iter", it, "loss", round(float(np.mean(res["loss"][-25:])), 5))
tr.disable_gradient_checkpointing(); set_adapter(False)
for p_ in ps: p_.requires_grad_(False)
for l in mods.values(): l.A.data = l.A.data.to(torch.bfloat16).float(); l.B.data = l.B.data.to(torch.bfloat16).float()
torch.save({n: (l.A.data.cpu().to(torch.bfloat16), l.B.data.cpu().to(torch.bfloat16)) for n, l in mods.items()}, f"{OUT}/ideogram_rtn_lora_r32.pt")
res["replay"]["rtn+adapter"] = replay(held, True); log("replay trained", res["replay"]["rtn+adapter"]["overall_rel"]); S.json(res, "S15_partial_trained")
del held, train

# ---- 24-pair LPIPS, paired against S14 ----
s14 = json.load(open(hf_hub_download(REPO, "s14/S14_ideogram.json", repo_type="dataset")))["LPIPS"]
L = {"all_int4": s14["all_int4"][:NP], "rtn_blocks4": s14["blocks4_nonblock_bf16"][:NP]}
def lpips_mode(mode, adapter=False, tag=""):
    setw(mode, gq if mode == "gptq" else None); set_adapter(adapter); v = []
    for i, (p, s) in enumerate(pairs):
        im = gen(p, s); v.append(dist(im, refs[i]))
        if i < 2: im.resize((384, 384)).save(f"{OUT}/{tag}_{i}.jpg")
    set_adapter(False); return v
chk = lpips_mode("rtn", False, "rtn")
if not SMOKE: assert abs(chk[0] - L["rtn_blocks4"][0]) < 1e-3, f"RTN blocks not reproducing S14: {chk[0]} vs {L['rtn_blocks4'][0]}"
L["rtn_blocks4_s14"] = L["rtn_blocks4"]; L["rtn_blocks4"] = chk; log("RTN repro", chk[0], L["rtn_blocks4_s14"][0])
L["gptq_blocks4"] = lpips_mode("gptq", False, "gptq"); log("gptq", float(np.mean(L["gptq_blocks4"])))
L["rtn_blocks4+adapter"] = lpips_mode("rtn", True, "rtn_adapter"); log("rtn+adapter", float(np.mean(L["rtn_blocks4+adapter"])))
res["LPIPS"] = L; res["lpips_mean"] = {k: float(np.mean(v)) for k, v in L.items()}
P = lambda a, b: dict(zip(("mean", "lo", "hi"), boot(L[a], L[b]))) | {"improved_pairs": int(sum(x < y for x, y in zip(L[a], L[b])))}
res["paired"] = {"gptq_vs_rtn": P("gptq_blocks4", "rtn_blocks4"), "adapter_vs_rtn": P("rtn_blocks4+adapter", "rtn_blocks4"), "gptq_vs_all_int4": P("gptq_blocks4", "all_int4")}
log(res["lpips_mean"], res["paired"]); S.json(res, "S15_ideogram_fix"); S.folder(); log("done")
