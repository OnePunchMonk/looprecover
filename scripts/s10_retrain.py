# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S10 + S11, Turbo, simulated RTN g64.
S11 (replay only): restore each non-block group to BF16 individually (all else INT4); error per group and per timestep.
S10: retrain the rank-32 correction (S3 recipe: SVD-of-block-residual init, relative-MSE to BF16 output, lr 5e-5, grad checkpointing)
     on the corrected baseline = blocks INT4, non-block INT8. Compare with that baseline without adapter on 24 pairs (S9's nb_int8 renders)."""
import os, sys, json, time, random, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import *
from diffusers import Krea2Pipeline

OUT = "/tmp/out10"; S = Saver(OUT, "s10_smoke" if SMOKE else "s10"); banner()
STEPS = 8; NP = 2 if SMOKE else 8; NTRAIN = 3 if SMOKE else 32; ITERS = 8 if SMOKE else int(os.environ.get("ITERS", 300)); NLP = 2 if SMOKE else 24
res = {"smoke": SMOKE, "iters": ITERS, "ntrain_prompts": NTRAIN, "R": R, "loss": []}; t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
rng = random.Random(0); torch.manual_seed(0)
SUBJ = ["an old fisherman", "a red vintage car", "a ceramic teapot", "a snow leopard", "a futuristic city skyline", "a bowl of ramen", "a child holding a balloon", "a medieval castle", "a robot gardener", "a field of sunflowers", "a violin on a table", "a sailing boat", "a street musician", "a glass greenhouse", "a astronaut on a beach"]
STYLE = ["35mm film photo", "oil painting", "watercolor", "studio product photo", "anime key visual", "pencil sketch", "cinematic still", "isometric 3d render", "macro photograph", "ukiyo-e print"]
SET_ = ["at sunrise", "in heavy fog", "under neon lights", "on a rainy night", "in soft window light", "at golden hour", "against a plain backdrop", "in a dense forest", "with text 'OPEN' on a sign", "in a crowded market"]
TRAIN = [f"{rng.choice(STYLE)} of {rng.choice(SUBJ)} {rng.choice(SET_)}" for _ in range(48)][:NTRAIN]
assert not set(TRAIN) & set(EVAL12)

pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); mods = wrap(tr); Q = Quant(tr); lp = make_lpips(); check_int4_repro(pipe, Q, lp)
def cat(n):
    if block_of(n) >= 0: return "block"
    if n.startswith(("txt_in", "text_fusion")): return "text"
    if n.startswith(("time_embed", "time_mod_proj")): return "time"
    if n.startswith(("img_in", "final_layer")): return "io"
    return "other"
assert not any(cat(n) == "other" for n in Q.lin)
GROUPS = ["img_in", "final_layer", "txt_in", "text_fusion.layerwise_blocks", "text_fusion.refiner_blocks", "text_fusion.projector", "time_embed", "time_mod_proj"]
def ing(n, g): return n == g or n.startswith(g + ".")
assert all(any(ing(n, g) for n in Q.lin) for g in GROUPS) and all(any(ing(n, g) for g in GROUPS) for n in Q.lin if cat(n) != "block"), "group split does not cover non-block linears"

# ---- BF16 data: held-out replay inputs (8 prompts) and training samples ----
Q.all_bf16(); set_adapter(mods, False)
held = [record_run(pipe, tr, EVAL12[i], 0, STEPS, 0.0)[1] for i in range(NP)]; log("held-out BF16 traj")
train = []
for i, p in enumerate(TRAIN):
    rec = record_run(pipe, tr, p, 100 + i, STEPS, 0.0)[1]; assert len(rec) == STEPS; train += rec
log("train samples", len(train))
def replay(rec_set, pred, adapter=False):
    Q.set(pred); set_adapter(mods, adapter); num = np.zeros(STEPS); den = np.zeros(STEPS)
    for rec in rec_set:
        for t in range(STEPS):
            a, kw = to_gpu(rec[t]["inp"])
            with torch.no_grad(): v = vel(tr(*a, **kw)).cpu()
            v16 = rec[t]["v"]; num[t] += ((v - v16) ** 2).sum().item(); den[t] += (v16 ** 2).sum().item()
    set_adapter(mods, False)
    return {"overall_rel": float((num.sum() / den.sum()) ** .5), "per_t_rel": [float(x) for x in (num / den) ** .5]}

held4 = held[:4]
# ---- S11: restore one group at a time ----
S11 = {"all_int4": replay(held4, lambda n: 4), "nb_bf16": replay(held4, lambda n: 4 if cat(n) == "block" else 0), "nb_int8": replay(held4, lambda n: 4 if cat(n) == "block" else 8)}
for g in GROUPS:
    S11[f"restore:{g}"] = replay(held4, lambda n, g=g: 0 if ing(n, g) else 4)
    S11[f"only_int4:{g}"] = replay(held4, lambda n, g=g: 4 if ing(n, g) else 0)
    log("S11", g, "restore", round(S11[f"restore:{g}"]["overall_rel"], 4), "only_int4", round(S11[f"only_int4:{g}"]["overall_rel"], 4))
res["S11"] = S11; res["group_params"] = {g: sum(Q.nparams[n] for n in Q.lin if ing(n, g)) for g in GROUPS}; S.json(res, "S10_partial_S11")

# ---- S10: retrain ----
NB8 = lambda n: 4 if cat(n) == "block" else 8
Q.set(NB8); res["nominal_bits"] = Q.nominal_bits()
resume_ad = None
if os.environ.get("RESUME") == "1":
    try: resume_ad = hf_hub_download(REPO, "s10/turbo_nbint8_lora_r32.pt", repo_type="dataset"); log("resuming adapter from HF")
    except Exception as e: log("no adapter to resume", repr(e))
res["replay_before"] = replay(held, NB8, False)
def svd_init():
    for n, l in mods.items():
        W = Q.orig[n + ".base"].cuda().float(); Wq = fq(Q.orig[n + ".base"].cuda()).float()
        U, S_, V = torch.svd_lowrank(W - Wq, q=R + 8, niter=4); sq = S_[:R].sqrt()
        l.B.data.copy_(U[:, :R] * sq); l.A.data.copy_((V[:, :R] * sq).T)
svd_init(); res["replay_svd_init"] = replay(held, NB8, True); log("replay none/svd", res["replay_before"]["overall_rel"], res["replay_svd_init"]["overall_rel"])
if resume_ad:
    ad = torch.load(resume_ad, map_location="cpu", weights_only=False)
    for n, l in mods.items(): l.A.data.copy_(ad[n][0].float()); l.B.data.copy_(ad[n][1].float())
else:
    ps = []
    for l in mods.values(): l.A.requires_grad_(True); l.B.requires_grad_(True); ps += [l.A, l.B]
    opt = torch.optim.AdamW(ps, lr=5e-5, weight_decay=0.0); tr.enable_gradient_checkpointing(); set_adapter(mods, True); order = []
    for it in range(ITERS):
        if not order: order = list(range(len(train))); random.Random(it).shuffle(order)
        r = train[order.pop()]; a, kw = to_gpu(r["inp"]); t = r["v"].cuda()
        for g_ in opt.param_groups: g_["lr"] = 5e-5 * min(1.0, (it + 1) / 20)
        loss = ((vel(tr(*a, **kw)) - t).norm() / t.norm()) ** 2
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); res["loss"].append(loss.item())
        if it % 25 == 0: log("iter", it, "loss", round(float(np.mean(res["loss"][-25:])), 5))
    tr.disable_gradient_checkpointing(); set_adapter(mods, False)
    for p_ in ps: p_.requires_grad_(False)
    for l in mods.values(): l.A.data = l.A.data.to(torch.bfloat16).float(); l.B.data = l.B.data.to(torch.bfloat16).float()   # evaluate exactly what is saved
    ad = {n: (l.A.data.cpu().to(torch.bfloat16), l.B.data.cpu().to(torch.bfloat16)) for n, l in mods.items()}
    torch.save(ad, f"{OUT}/turbo_nbint8_lora_r32.pt"); S.json(res, "S10_partial_trained"); S.folder()
res["replay_trained"] = replay(held, NB8, True); log("replay trained", res["replay_trained"]["overall_rel"])
del held, train

# ---- 24-pair LPIPS ----
refs, s4l = s4_refs(NLP); pairs = PAIRS24[:NLP]
s9 = json.load(open(hf_hub_download(REPO, "s9/S9_cond.json", repo_type="dataset")))["LPIPS"]
Q.set(NB8); set_adapter(mods, False); img = gen(pipe, *pairs[0], STEPS, 0.0)
with torch.no_grad(): v = lp(to_t(img), to_t(refs[0])).item()
assert abs(v - s9["nb_int8"][0]) < 1e-3, f"nb_int8 not reproducing S9: {v} vs {s9['nb_int8'][0]}"; log("nb_int8 repro OK")
set_adapter(mods, True); vals = []
for i, (p, s) in enumerate(pairs):
    img = gen(pipe, p, s, STEPS, 0.0)
    with torch.no_grad(): vals.append(lp(to_t(img), to_t(refs[i])).item())
    if i < 2: img.resize((384, 384)).save(f"{OUT}/s10_trained_{i}.jpg")
set_adapter(mods, False)
L = {"all_int4": s4l["int4"][:NLP], "nb_int8": s9["nb_int8"][:NLP], "nb_int8+retrained": vals}
res["LPIPS"] = L; res["lpips_mean"] = {k: float(np.mean(v)) for k, v in L.items()}
res["retrained_vs_nb_int8"] = dict(zip(("mean", "lo", "hi"), boot(vals, L["nb_int8"]))); res["improved_pairs"] = int(sum(a < b for a, b in zip(vals, L["nb_int8"])))
res["retrained_vs_all_int4"] = dict(zip(("mean", "lo", "hi"), boot(vals, L["all_int4"])))
log(res["lpips_mean"], res["retrained_vs_nb_int8"], res["improved_pairs"]); S.json(res, "S10_retrain"); S.folder(); log("done")
