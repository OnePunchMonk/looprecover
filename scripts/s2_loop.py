# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S2: (A) isolated per-block quantization damage + loop effects via replayed transformer inputs;
(B) image-level baselines vs BF16 (LPIPS). Fake-quant RTN g64 on all transformer Linears.
Loop on block l:  h1 = blk(h);  h_{k+1} = h_k + alpha*(blk(h_k) - h_k)  (K total passes)."""
import os, sys, json, time, torch, torch.nn as nn, lpips, numpy as np
from diffusers import Krea2Pipeline
from huggingface_hub import HfApi

OUT = "/tmp/out2"; os.makedirs(OUT, exist_ok=True)
REPO = os.environ.get("RESULT_REPO", "OnePunchMonk101010/looprecover-s1")
M = {"turbo": dict(id="krea/Krea-2-Turbo", steps=8, xsteps=12, cfg=0.0, nimg=4),
     "raw":   dict(id="krea/Krea-2-Raw",   steps=28, xsteps=40, cfg=3.5, nimg=2)}
which = sys.argv[1:] or ["turbo", "raw"]
PROMPTS = ["a fox in the snow, golden hour, photorealistic",
           "a crowded neon-lit street market at night, rain, detailed signage text 'NOODLES'",
           "macro photo of a dew-covered spider web, shallow depth of field",
           "flat vector illustration of a lighthouse on a cliff, limited palette"]
SENS = [21, 22, 23, 24, 25, 26]   # from S1 (top sensitive blocks, both models)
NCAP, G, H = 4, 64, 1024

def fq(w, bits, g=G):
    o, i = w.shape
    if i % g: g = i
    x = w.float().reshape(o, i // g, g); qm = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qm
    return ((x / s).round().clamp(-qm - 1, qm) * s).reshape(o, i).to(w.dtype)

class Ctl:
    def __init__(s, pipe):
        s.pipe, s.tr = pipe, pipe.transformer
        s.blocks = s.tr.transformer_blocks
        s.lin = {n: m for n, m in s.tr.named_modules() if isinstance(m, nn.Linear)}
        s.orig = {n: m.weight.data.cpu().clone() for n, m in s.lin.items()}
        s.bits = {n: 16 for n in s.lin}
        s.fwd = {i: b.forward for i, b in enumerate(s.blocks)}
    def blk_of(s, n):
        if n.startswith("transformer_blocks."): return int(n.split(".")[1])
        return -1
    def quant(s, spec):   # spec(block_idx)->bits (16 = keep BF16)
        for n, m in s.lin.items():
            b = spec(s.blk_of(n))
            if b != s.bits[n]:
                w = s.orig[n].cuda()
                m.weight.data.copy_(w if b == 16 else fq(w, b)); s.bits[n] = b
    def loop(s, spec):    # spec: {block: (K, alpha)}
        for i, b in enumerate(s.blocks):
            if i in spec:
                K, a = spec[i]; f = s.fwd[i]
                def nf(h, *r, f=f, K=K, a=a, **kw):
                    x = f(h, *r, **kw)
                    for _ in range(K - 1): x = x + a * (f(x, *r, **kw) - x)
                    return x
                b.forward = nf
            else: b.forward = s.fwd[i]

def gen(pipe, prompt, steps, cfg, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    return pipe(prompt, num_inference_steps=steps, guidance_scale=cfg, height=H, width=H, generator=g).images[0]

def capture_inputs(pipe, prompt, steps, cfg, seed):
    total = steps * (2 if cfg > 1 else 1)
    idx = {round(k * (total - 1) / (NCAP - 1)) for k in range(NCAP)}
    st = {"c": 0}; saved = []
    def pre(m, a, kw):
        if st["c"] in idx: saved.append((a, dict(kw)))
        st["c"] += 1
    h = pipe.transformer.register_forward_pre_hook(pre, with_kwargs=True)
    gen(pipe, prompt, steps, cfg, seed); h.remove()
    return saved

@torch.no_grad()
def replay(tr, saved):
    outs = []
    for a, kw in saved:
        o = tr(*a, **kw); o = o[0] if isinstance(o, tuple) else o.sample
        outs.append(o.float())
    return outs

def relerr(ref, outs): return float(np.mean([((r - o).norm() / r.norm()).item() for r, o in zip(ref, outs)]))

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})  # lpips ships old-format weights (trusted pip pkg)
lp = lpips.LPIPS(net="alex").cuda()
torch.load = _tl
def to_t(im): return (torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1)
def LP(a, b): return lp(to_t(a), to_t(b)).item()

api = HfApi(); api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
for name in which:
    c = M[name]; t0 = time.time()
    pipe = Krea2Pipeline.from_pretrained(c["id"], torch_dtype=torch.bfloat16).to("cuda")
    ctl = Ctl(pipe); nb = len(ctl.blocks); res = {"model": name, "A": {}, "B": {}}
    print(name, "loaded", int(time.time() - t0), "s; blocks", nb, flush=True)
    # ---------- Part A: replay ----------
    caps = [capture_inputs(pipe, p, c["steps"], c["cfg"], seed=i) for i, p in enumerate(PROMPTS[:2])]
    with torch.no_grad():
        refs = [replay(pipe.transformer, s) for s in caps]
    def evalcond():
        return float(np.mean([relerr(r, replay(pipe.transformer, s)) for r, s in zip(refs, caps)]))
    A = res["A"]
    ctl.quant(lambda b: 4); A["int4_all"] = evalcond()
    ctl.quant(lambda b: 8); A["int8_all"] = evalcond()
    ctl.quant(lambda b: 8 if b in SENS else 4); A["mixed_sens8_else4"] = evalcond()
    ctl.quant(lambda b: 4)
    ctl.loop({i: (2, 1.0) for i in SENS}); A["int4_loop2_sens_a1.0"] = evalcond()
    ctl.loop({i: (2, 0.5) for i in SENS}); A["int4_loop2_sens_a0.5"] = evalcond()
    ctl.loop({i: (3, 1.0) for i in SENS}); A["int4_loop3_sens_a1.0"] = evalcond()
    A["loop2_single_block_a1.0"] = []
    for i in range(nb):
        ctl.loop({i: (2, 1.0)}); A["loop2_single_block_a1.0"].append(evalcond())
    ctl.loop({})
    A["iso_int4_block"] = []      # only block i quantized to INT4, rest BF16
    for i in range(nb):
        ctl.quant(lambda b, i=i: 4 if b == i else 16); A["iso_int4_block"].append(evalcond())
    ctl.quant(lambda b: 16)
    print(name, "A done", {k: v for k, v in A.items() if not isinstance(v, list)}, flush=True)
    del caps, refs; torch.cuda.empty_cache()
    # ---------- Part B: images ----------
    conds = {"int4": (lambda b: 4, {}, c["steps"]),
             "int4_extra_steps": (lambda b: 4, {}, c["xsteps"]),
             "mixed_sens8": (lambda b: 8 if b in SENS else 4, {}, c["steps"]),
             "int4_loop2_sens_a1.0": (lambda b: 4, {i: (2, 1.0) for i in SENS}, c["steps"]),
             "int4_loop2_sens_a0.5": (lambda b: 4, {i: (2, 0.5) for i in SENS}, c["steps"]),
             "int8": (lambda b: 8, {}, c["steps"])}
    ctl.quant(lambda b: 16); ctl.loop({})
    refimgs = []
    for i in range(c["nimg"]):
        im = gen(pipe, PROMPTS[i], c["steps"], c["cfg"], i); im.save(f"{OUT}/{name}_bf16_p{i}.png"); refimgs.append(im)
    for cn, (qs, ls, steps) in conds.items():
        ctl.quant(qs); ctl.loop(ls); v = []
        for i in range(c["nimg"]):
            im = gen(pipe, PROMPTS[i], steps, c["cfg"], i); im.save(f"{OUT}/{name}_{cn}_p{i}.png")
            v.append(LP(refimgs[i], im))
        res["B"][cn] = {"lpips_per_prompt": v, "lpips_mean": float(np.mean(v))}
        print(name, cn, "LPIPS", res["B"][cn]["lpips_mean"], flush=True)
    json.dump(res, open(f"{OUT}/{name}_S2.json", "w"))
    api.upload_folder(folder_path=OUT, repo_id=REPO, repo_type="dataset", path_in_repo="s2")
    del pipe, ctl; torch.cuda.empty_cache()
print("DONE")
