# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S16, robustness of the headline comparison: all-INT4 vs blocks-INT4/non-block-INT8 (simulated RTN g64, A100-80GB), on
Krea 2 Turbo and Ideogram 4.6 dev, 12 prompts x 4 seeds (0-3) = 48 pairs each, with
  LPIPS (alex) to the BF16 render, CLIP ViT-L/14 image-image cosine to the BF16 render, and CLIP text-image score (100*cos) to the prompt.
Per-seed deltas show seed-to-seed spread. Paired prompt-clustered bootstrap (seeds of a prompt kept together)."""
import os, sys, json, time, gc, torch, torch.nn as nn, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import SMOKE, REPO, EVAL12, fq, boot, make_lpips, to_t, Saver, banner, Quant, block_of, gen as kgen, check_int4_repro, hf_hub_download
OUT = "/tmp/out16"; S = Saver(OUT, "s16_smoke" if SMOKE else "s16"); banner(); t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
PROMPTS = EVAL12[:2] if SMOKE else EVAL12; SEEDS = [0, 1] if SMOKE else [0, 1, 2, 3]
PAIRS = [(p, s) for p in PROMPTS for s in SEEDS]; NS = len(SEEDS); NPR = len(PROMPTS)
lp = make_lpips()
from transformers import CLIPModel, CLIPProcessor
clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float16).cuda().eval(); cproc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
@torch.no_grad()
def cimg(im):
    pv = cproc(images=im, return_tensors="pt")["pixel_values"].cuda().half()
    return torch.nn.functional.normalize(clip.visual_projection(clip.vision_model(pixel_values=pv).pooler_output).float(), dim=-1)[0]
@torch.no_grad()
def ctxt(t):
    x = cproc.tokenizer([t], padding=True, truncation=True, max_length=77, return_tensors="pt")
    o = clip.text_model(input_ids=x["input_ids"].cuda(), attention_mask=x["attention_mask"].cuda()).pooler_output
    return torch.nn.functional.normalize(clip.text_projection(o).float(), dim=-1)[0]
TXT = {p: ctxt(p) for p in PROMPTS}

def run_model(tag, gen, configs, setcfg, guard):
    """configs: ordered names, first must be 'bf16'. setcfg(name) puts weights in that state."""
    R = {c: {"lpips": [], "clip_img": [], "clip_txt": []} for c in configs}; ref_emb = []; refs = []
    for ci, c in enumerate(configs):
        setcfg(c)
        for i, (p, s) in enumerate(PAIRS):
            im = gen(p, s); e = cimg(im); R[c]["clip_txt"].append(100 * float(e @ TXT[p]))
            if c == "bf16": refs.append(im); ref_emb.append(e); R[c]["lpips"].append(0.0); R[c]["clip_img"].append(1.0)
            else:
                with torch.no_grad(): R[c]["lpips"].append(lp(to_t(im), to_t(refs[i])).item())
                R[c]["clip_img"].append(float(e @ ref_emb[i]))
            if ci == 1 and i == 0 and not SMOKE: guard(R[c]["lpips"][0])
            if i < 2: im.resize((384, 384)).save(f"{OUT}/{tag}_{c}_{i}.jpg")
        log(tag, c, {m: round(float(np.mean(v)), 4) for m, v in R[c].items()})
    out = {"pairs": PAIRS, "seeds": SEEDS, "metrics": R, "means": {c: {m: float(np.mean(v)) for m, v in R[c].items()} for c in configs}}
    d = {}
    for m, sign in (("lpips", 1), ("clip_img", 1), ("clip_txt", 1)):
        a, b = R[configs[2]][m], R[configs[1]][m]; mean, lo, hi = boot(a, b, nseed=NS)
        per_seed = [float(np.mean([a[i * NS + k] - b[i * NS + k] for i in range(NPR)])) for k in range(NS)]
        d[m] = {"mean": mean, "lo": lo, "hi": hi, "per_seed": per_seed, "improved_pairs": int(sum((x < y) if m == "lpips" else (x > y) for x, y in zip(a, b)))}
    out["delta_nonblock_int8_vs_all_int4"] = d; log(tag, "delta", {m: round(v["mean"], 4) for m, v in d.items()}, "per-seed lpips", [round(x, 4) for x in d["lpips"]["per_seed"]])
    return out

res = {"smoke": SMOKE}
# ---------- Krea 2 Turbo ----------
from diffusers import Krea2Pipeline
pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda"); tr = pipe.transformer; tr.requires_grad_(False); Q = Quant(tr)
if not SMOKE: Q.all_int4(); check_int4_repro(pipe, Q, lp)
def kset(c):
    Q.set({"bf16": lambda n: 0, "all_int4": lambda n: 4, "nb_int8": lambda n: 4 if block_of(n) >= 0 else 8}[c])
res["turbo"] = run_model("turbo", lambda p, s: kgen(pipe, p, s, 8, 0.0), ["bf16", "all_int4", "nb_int8"], kset, lambda v: None)
S.json(res, "S16_partial"); del pipe, tr, Q; gc.collect(); torch.cuda.empty_cache()
# ---------- Ideogram 4.6 dev ----------
from diffusers import Ideogram46Pipeline
import inspect
pipe = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", dtype=torch.bfloat16).to("cuda"); tr = pipe.transformer; tr.requires_grad_(False)
sig = inspect.signature(pipe.__call__).parameters; KW = {"num_inference_steps": 12} if "num_inference_steps" in sig else {}
lin = {n: m for n, m in tr.named_modules() if isinstance(m, nn.Linear)}; orig = {n: m.weight.data.cpu().clone() for n, m in lin.items()}
assert len(lin) == 280 and all(m.weight.shape[1] % 64 == 0 for m in lin.values())
def iset(c):
    bits = {"bf16": lambda n: 0, "all_int4": lambda n: 4, "nb_int8": lambda n: 4 if n.startswith("layers.") else 8}[c]
    for n, m in lin.items(): b = bits(n); w = orig[n].cuda(); m.weight.data.copy_(fq(w, b) if b else w)
s14 = json.load(open(hf_hub_download(REPO, "s14/S14_ideogram.json", repo_type="dataset")))["LPIPS"]
def iguard(v): assert abs(v - s14["all_int4"][0]) < 1e-3, f"Ideogram all-INT4 not reproducing S14: {v} vs {s14['all_int4'][0]}"
res["ideogram"] = run_model("ideogram", lambda p, s: pipe(p, height=1024, width=1024, generator=torch.Generator("cuda").manual_seed(s), **KW).images[0], ["bf16", "all_int4", "nb_int8"], iset, iguard)
S.json(res, "S16_seeds_clip"); S.folder(); log("done")
