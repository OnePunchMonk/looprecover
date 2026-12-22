# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S3: learned low-rank correction for INT4 (fake-quant RTN g64) Krea-2.
Per-Linear additive LoRA-style residual y = Wq x + B(Ax), rank R, in all transformer blocks.
Init = SVD of the quantization residual (W - Wq)  [SVDQuant-style, no training]; then trained to match
BF16 transformer output on captured inputs (relative MSE). Raw-trained correction is transferred to Turbo."""
import os, sys, json, time, random, torch, torch.nn as nn, numpy as np, lpips
from diffusers import Krea2Pipeline
from huggingface_hub import HfApi

SMOKE = os.environ.get("SMOKE") == "1"
OUT = "/tmp/out3"; os.makedirs(OUT, exist_ok=True)
REPO = os.environ.get("RESULT_REPO", "OnePunchMonk101010/looprecover-s1")
R = 32; G = 64; H = 1024; NCAP = 4
M = {"raw":   dict(id="krea/Krea-2-Raw",   steps=28, csteps=20, cfg=3.5, nimg=2),
     "turbo": dict(id="krea/Krea-2-Turbo", steps=8,  csteps=8,  cfg=0.0, nimg=4)}
NTRAIN = 4 if SMOKE else 48
TRAIN_ITERS = 10 if SMOKE else int(os.environ.get("ITERS", 600))
which = sys.argv[1:] or (["turbo"] if SMOKE else ["raw", "turbo"])
EVAL = ["a fox in the snow, golden hour, photorealistic",
        "a crowded neon-lit street market at night, rain, detailed signage text 'NOODLES'",
        "macro photo of a dew-covered spider web, shallow depth of field",
        "flat vector illustration of a lighthouse on a cliff, limited palette"]
rng = random.Random(0)
SUBJ = ["an old fisherman", "a red vintage car", "a ceramic teapot", "a snow leopard", "a futuristic city skyline",
        "a bowl of ramen", "a child holding a balloon", "a medieval castle", "a robot gardener", "a field of sunflowers",
        "a violin on a table", "a sailing boat", "a street musician", "a glass greenhouse", "a astronaut on a beach"]
STYLE = ["35mm film photo", "oil painting", "watercolor", "studio product photo", "anime key visual", "pencil sketch",
         "cinematic still", "isometric 3d render", "macro photograph", "ukiyo-e print"]
SET = ["at sunrise", "in heavy fog", "under neon lights", "on a rainy night", "in soft window light", "at golden hour",
       "against a plain backdrop", "in a dense forest", "with text 'OPEN' on a sign", "in a crowded market"]
TRAIN = [f"{rng.choice(STYLE)} of {rng.choice(SUBJ)} {rng.choice(SET)}" for _ in range(NTRAIN)]

def fq(w, bits=4, g=G):
    o, i = w.shape
    if i % g: g = i
    x = w.float().reshape(o, i // g, g); qm = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qm
    return ((x / s).round().clamp(-qm - 1, qm) * s).reshape(o, i).to(w.dtype)

class LL(nn.Module):
    def __init__(s, base):
        super().__init__(); s.base = base; s.on = True
        o, i = base.weight.shape
        s.A = nn.Parameter(torch.zeros(R, i, device=base.weight.device)); s.B = nn.Parameter(torch.zeros(o, R, device=base.weight.device))
    def forward(s, x):
        y = s.base(x)
        if not s.on: return y
        return y + ((x @ s.A.to(x.dtype).T) @ s.B.to(x.dtype).T)

def wrap(tr):
    mods = {}
    for n, m in list(tr.transformer_blocks.named_modules()):
        for cn, c in list(m.named_children()):
            if isinstance(c, nn.Linear):
                l = LL(c); setattr(m, cn, l); mods[f"transformer_blocks.{n}.{cn}".replace("..", ".")] = l
    return mods

def gen(pipe, prompt, steps, cfg, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    return pipe(prompt, num_inference_steps=steps, guidance_scale=cfg, height=H, width=H, generator=g).images[0]

def capture(pipe, prompt, steps, cfg, seed):
    total = steps * (2 if cfg > 1 else 1)
    idx = {round(k * (total - 1) / (NCAP - 1)) for k in range(NCAP)}
    st = {"c": 0}; saved = []
    def pre(m, a, kw):
        if st["c"] in idx: saved.append((a, dict(kw)))
        st["c"] += 1
    h = pipe.transformer.register_forward_pre_hook(pre, with_kwargs=True)
    gen(pipe, prompt, steps, cfg, seed); h.remove(); return saved

def fwd(tr, a, kw):
    o = tr(*a, **kw); return (o[0] if isinstance(o, tuple) else o.sample).float()

@torch.no_grad()
def relerr(tr, data):  # data: list of (a, kw, teacher)
    return float(np.mean([((t - fwd(tr, a, kw)).norm() / t.norm()).item() for a, kw, t in data]))

lp = None
def init_lpips():
    global lp
    tl = torch.load; torch.load = lambda *a, **k: tl(*a, **{**k, "weights_only": False})
    lp = lpips.LPIPS(net="alex").cuda(); torch.load = tl
def to_t(im): return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
def LP(a, b): return lp(to_t(a), to_t(b)).item()

init_lpips()
api = HfApi(); api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
adapters = {}
for name in which:
    c = M[name]; t0 = time.time(); res = {"model": name, "rank": R, "iters": TRAIN_ITERS, "A": {}, "B": {}, "loss": []}
    pipe = Krea2Pipeline.from_pretrained(c["id"], torch_dtype=torch.bfloat16).to("cuda")
    tr = pipe.transformer; tr.requires_grad_(False)
    mods = wrap(tr)
    for l in mods.values(): l.A.requires_grad_(False); l.B.requires_grad_(False)
    lins = {n: m for n, m in tr.named_modules() if isinstance(m, nn.Linear)}
    orig = {n: m.weight.data.cpu().clone() for n, m in lins.items()}
    print(name, "loaded", int(time.time() - t0), "s; wrapped", len(mods), flush=True)
    def set_on(v):
        for l in mods.values(): l.on = v
    def quantize():
        for n, m in lins.items(): m.weight.data.copy_(fq(orig[n].cuda()))
    def dequantize():
        for n, m in lins.items(): m.weight.data.copy_(orig[n].cuda())
    def zero_lora():
        for l in mods.values(): l.A.data.zero_(); l.B.data.zero_()
    def svd_init():
        for n, l in mods.items():
            key = n + ".base"
            W = orig[key].cuda().float(); Wq = fq(orig[key].cuda()).float()
            U, S, V = torch.svd_lowrank(W - Wq, q=R + 8, niter=4)
            sq = S[:R].sqrt()
            l.B.data.copy_(U[:, :R] * sq); l.A.data.copy_((V[:, :R] * sq).T)
    # ---- data (BF16 teacher) ----
    zero_lora(); set_on(False)
    train = []
    with torch.no_grad():
        for i, p in enumerate(TRAIN):
            for a, kw in capture(pipe, p, c["csteps"], c["cfg"], seed=100 + i):
                train.append((a, kw, fwd(tr, a, kw)))
        held = []
        for i, p in enumerate(EVAL[:2]):
            for a, kw in capture(pipe, p, c["steps"], c["cfg"], seed=i):
                held.append((a, kw, fwd(tr, a, kw)))
        refimgs = [gen(pipe, EVAL[i], c["steps"], c["cfg"], i) for i in range(c["nimg"])]
    print(name, "data", len(train), "train samples,", len(held), "held", int(time.time() - t0), "s", flush=True)
    for i, im in enumerate(refimgs): im.save(f"{OUT}/{name}_bf16_p{i}.png")
    quantize()
    def evaluate(tag):
        res["A"][tag] = relerr(tr, held); v = []
        for i in range(c["nimg"]):
            im = gen(pipe, EVAL[i], c["steps"], c["cfg"], i); im.save(f"{OUT}/{name}_{tag}_p{i}.png"); v.append(LP(refimgs[i], im))
        res["B"][tag] = float(np.mean(v)); print(name, tag, "relerr", res["A"][tag], "LPIPS", res["B"][tag], flush=True)
    set_on(False); evaluate("int4")
    set_on(True); svd_init(); evaluate("int4_svd_init")
    if name == "turbo" and "raw" in adapters:       # transfer Raw-trained correction
        for n, l in mods.items(): l.A.data.copy_(adapters["raw"][n][0].cuda()); l.B.data.copy_(adapters["raw"][n][1].cuda())
        evaluate("int4_raw_trained_transfer"); svd_init()
    # ---- train ----
    ps = []
    for l in mods.values(): l.A.requires_grad_(True); l.B.requires_grad_(True); ps += [l.A, l.B]
    opt = torch.optim.AdamW(ps, lr=5e-5, weight_decay=0.0)
    tr.enable_gradient_checkpointing(); order = []
    for it in range(TRAIN_ITERS):
        if not order: order = list(range(len(train))); random.Random(it).shuffle(order)
        a, kw, t = train[order.pop()]
        for g_ in opt.param_groups: g_["lr"] = 5e-5 * min(1.0, (it + 1) / 20)
        loss = ((fwd(tr, a, kw) - t).norm() / t.norm()) ** 2
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        res["loss"].append(loss.item())
        if it % 25 == 0: print(name, "iter", it, "loss", round(float(np.mean(res["loss"][-25:])), 5), int(time.time() - t0), "s", flush=True)
    tr.disable_gradient_checkpointing()
    for p_ in ps: p_.requires_grad_(False)
    evaluate("int4_trained")
    adapters[name] = {n: (l.A.data.cpu().to(torch.bfloat16), l.B.data.cpu().to(torch.bfloat16)) for n, l in mods.items()}
    torch.save(adapters[name], f"{OUT}/{name}_lora_r{R}.pt")
    json.dump(res, open(f"{OUT}/{name}_S3{'_smoke' if SMOKE else ''}.json", "w"))
    api.upload_folder(folder_path=OUT, repo_id=REPO, repo_type="dataset", path_in_repo="s3_smoke" if SMOKE else "s3")
    adapters[name] = {n: (a.float(), b.float()) for n, (a, b) in adapters[name].items()}
    del pipe, tr, mods, orig, train, held; torch.cuda.empty_cache()
print("DONE")
