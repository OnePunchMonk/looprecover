# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S12, Raw (28 steps, cfg 3.5), simulated RTN g64. Does the Raw adapter gain survive the corrected baseline (blocks INT4, non-block INT8)?
24 pairs, LPIPS vs BF16 (BF16 refs regenerated here, saved to HF for reuse). All-INT4 and all-INT4+adapter numbers are reused from S8."""
import os, sys, json, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import *
from diffusers import Krea2Pipeline

OUT = "/tmp/out12"; S = Saver(OUT, "s12_smoke" if SMOKE else "s12"); banner()
STEPS, CFG = (4, 3.5) if SMOKE else (28, 3.5); NP = 2 if SMOKE else 24
res = {"smoke": SMOKE, "steps": STEPS, "cfg": CFG}; t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Raw", torch_dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); mods = wrap(tr); load_adapter(mods, "s3/raw_lora_r32.pt"); Q = Quant(tr); lp = make_lpips()
def cat(n): return "block" if block_of(n) >= 0 else "nonblock"
NB8 = lambda n: 4 if cat(n) == "block" else 8
pairs = PAIRS24[:NP]
s8 = json.load(open(hf_hub_download(REPO, "s8/S8_raw24.json", repo_type="dataset")))["LPIPS"]
assert len(s8["int4"]) == 24 and len(s8["adapter"]) == 24

Q.all_bf16(); set_adapter(mods, False); refs = []
for i, (p, s) in enumerate(pairs):
    refs.append(gen(pipe, p, s, STEPS, CFG)); refs[-1].save(f"{OUT}/bf16_{i}.png")
log("bf16 refs done")
if not SMOKE:   # guard: INT4 render of pair 0 must reproduce S8 (also proves refs reproduce)
    Q.all_int4(); img = gen(pipe, *pairs[0], STEPS, CFG)
    with torch.no_grad(): v = lp(to_t(img), to_t(refs[0])).item()
    assert abs(v - s8["int4"][0]) < 1e-3, f"INT4 not reproducing S8: {v} vs {s8['int4'][0]}"; log("INT4 repro OK", v)
L = {"all_int4": s8["int4"][:NP], "all_int4+adapter": s8["adapter"][:NP]}
for name, adapter in (("nb_int8", False), ("nb_int8+adapter", True)):
    Q.set(NB8); set_adapter(mods, adapter); vals = []
    for i, (p, s) in enumerate(pairs):
        img = gen(pipe, p, s, STEPS, CFG)
        with torch.no_grad(): vals.append(lp(to_t(img), to_t(refs[i])).item())
        if i < 2: img.resize((384, 384)).save(f"{OUT}/s12_{name.replace('+','_')}_{i}.jpg")
    set_adapter(mods, False); L[name] = vals; log("LPIPS", name, float(np.mean(vals)))
    res["LPIPS"] = L; S.json(res, "S12_partial")
res["bits_nb_int8"] = (lambda: (Q.set(NB8), Q.nominal_bits())[1])()
res["lpips_mean"] = {k: float(np.mean(v)) for k, v in L.items()}
B = lambda a, b: dict(zip(("mean", "lo", "hi"), boot(L[a], L[b])))
res["paired"] = {"nb_int8_vs_all_int4": B("nb_int8", "all_int4"), "nb_int8+adapter_vs_nb_int8": B("nb_int8+adapter", "nb_int8"),
                 "nb_int8+adapter_vs_all_int4": B("nb_int8+adapter", "all_int4"), "all_int4+adapter_vs_all_int4": B("all_int4+adapter", "all_int4")}
res["improved_adapter_on_corrected"] = int(sum(a < b for a, b in zip(L["nb_int8+adapter"], L["nb_int8"])))
log(res["lpips_mean"]); log(res["paired"]); S.json(res, "S12_raw_corrected"); S.folder(); log("done")
