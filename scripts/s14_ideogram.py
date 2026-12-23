# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S14, second model: Ideogram 4.6 dev (9.3B single-stream DiT, 34 layers, 12 steps, no CFG), simulated RTN g64, A100-80GB.
Same factorial as S9 on Krea Turbo: where does simulated INT4 damage sit, blocks (layers.N.*) vs non-block Linears
(input_proj, ref_latent_proj, llm_cond_proj, adaln_proj, t_embedding, final_layer)? 24 pairs (12 prompts x 2 seeds), 1024^2,
LPIPS (alex) vs this model's own BF16 render, prompt-clustered paired bootstrap. Plain prompts, no magic-prompt upsampling. Weights are
under the Ideogram 4.6 non-commercial license; only metrics and small thumbnails are stored."""
import os, sys, json, time, torch, torch.nn as nn, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import SMOKE, EVAL12, PAIRS24, fq, boot, make_lpips, to_t, Saver, banner
from diffusers import Ideogram46Pipeline

OUT = "/tmp/out14"; S = Saver(OUT, "s14_smoke" if SMOKE else "s14"); banner(); t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
NP = 2 if SMOKE else 24; pairs = PAIRS24[:NP]; RES = 1024
pipe = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False)
import inspect
sig = inspect.signature(pipe.__call__).parameters; log("pipe params", list(sig)); assert {"height", "width", "generator"} <= set(sig)
STEP_KW = {"num_inference_steps": 12} if "num_inference_steps" in sig else {}
if "guidance_scale" in sig: log("guidance_scale default", sig["guidance_scale"].default)
log("step kw", STEP_KW, "default steps", sig.get("num_inference_steps").default if "num_inference_steps" in sig else None)
lin = {n: m for n, m in tr.named_modules() if isinstance(m, nn.Linear)}
orig = {n: m.weight.data.cpu().clone() for n, m in lin.items()}; cur = {n: 0 for n in lin}
isblk = lambda n: n.startswith("layers.")
nb = [n for n in lin if not isblk(n)]; blk = [n for n in lin if isblk(n)]
NPAR = {n: lin[n].weight.numel() for n in lin}; tot = sum(NPAR.values())
res = {"model": "ideogram-ai/Ideogram-4.6-dev", "smoke": SMOKE, "nonblock_linears": nb, "n_block_linears": len(blk),
       "nonblock_param_frac": sum(NPAR[n] for n in nb) / tot, "nonblock_params": {n: NPAR[n] for n in nb}}
log("linears", len(lin), "block", len(blk), "non-block", nb, "nonblock frac", round(res["nonblock_param_frac"], 4))
assert len(blk) == 34 * 8 and set(nb) == {"input_proj", "ref_latent_proj", "llm_cond_proj", "t_embedding.mlp_in", "t_embedding.mlp_out", "adaln_proj", "final_layer.linear", "final_layer.adaln_modulation"}, (len(blk), nb)
assert all(m.weight.shape[1] % 64 == 0 for m in lin.values()), [n for n, m in lin.items() if m.weight.shape[1] % 64]       # q k v out w1 w2 w3 adaln per layer

def setp(pred):
    for n, m in lin.items():
        b = int(pred(n)); assert b in (0, 4, 8)
        if b != cur[n]:
            w = orig[n].cuda(); m.weight.data.copy_(fq(w, b) if b else w); cur[n] = b
def bits():
    return sum(NPAR[n] * (cur[n] or 16) for n in lin) / tot

def gen(prompt, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    return pipe(prompt, height=RES, width=RES, generator=g, **STEP_KW).images[0]

lp = make_lpips()
def dist(a, b):
    with torch.no_grad(): return lp(to_t(a), to_t(b)).item()

# ---- BF16 refs + determinism guard ----
setp(lambda n: 0); refs = []
for i, (p, s) in enumerate(pairs):
    im = gen(p, s); refs.append(im); im.resize((384, 384)).save(f"{OUT}/bf16_{i}.jpg")
    if i == 0:
        d0 = dist(gen(p, s), im); log("BF16 determinism LPIPS", d0); assert d0 < 1e-3, f"BF16 render not reproducible: {d0}"
log("BF16 refs done"); res["bf16_determinism_lpips"] = d0

CONFIGS = {  # name -> pred(n) -> bits
 "all_int4":              lambda n: 4,
 "blocks4_nonblock_bf16": lambda n: 4 if isblk(n) else 0,
 "blocks4_nonblock_int8": lambda n: 4 if isblk(n) else 8,
 "blocks_bf16_nonblock4": lambda n: 0 if isblk(n) else 4,
 "all_int4_cond_proj_bf16": lambda n: 0 if n.startswith("llm_cond_proj") else 4,
 "all_int4_adaln_t_bf16":   lambda n: 0 if (n.startswith("t_embedding") or n.startswith("adaln_proj") or n.startswith("final_layer.adaln")) else 4,
 "all_int4_io_bf16":        lambda n: 0 if (n.startswith("input_proj") or n.startswith("ref_latent_proj") or n == "final_layer.linear") else 4,
}
L, BITS = {}, {}
for name, pred in CONFIGS.items():
    setp(pred); BITS[name] = bits(); v = []
    for i, (p, s) in enumerate(pairs):
        im = gen(p, s); v.append(dist(im, refs[i]))
        if i < 2: im.resize((384, 384)).save(f"{OUT}/{name}_{i}.jpg")
    L[name] = v; log(name, round(float(np.mean(v)), 4), "bits", round(BITS[name], 2))
    res.update({"LPIPS": L, "nominal_bits": BITS, "lpips_mean": {k: float(np.mean(x)) for k, x in L.items()}}); S.json(res, "S14_partial")
base = L["all_int4"]; res["paired_vs_all_int4"] = {}
assert len(base) % 2 == 0
for k_, f_ in {"all_int4_cond_proj_bf16": lambda n: n.startswith("llm_cond_proj"), "all_int4_adaln_t_bf16": lambda n: n.startswith(("t_embedding", "adaln_proj", "final_layer.adaln")), "all_int4_io_bf16": lambda n: n.startswith(("input_proj", "ref_latent_proj")) or n == "final_layer.linear"}.items():
    assert {n for n in nb if CONFIGS[k_](n) == 0} == {n for n in nb if f_(n)} and any(f_(n) for n in nb), k_
for k, v in L.items():
    if k != "all_int4": res["paired_vs_all_int4"][k] = dict(zip(("mean", "lo", "hi"), boot(v, base))) | {"improved_pairs": int(sum(a < b for a, b in zip(v, base)))}
log(res["lpips_mean"]); S.json(res, "S14_ideogram"); S.folder(); log("done")
