# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S0+S1: per-block quantization error E_l for Krea-2 Raw and Turbo.
Fake-quant (RTN, group-wise symmetric) of transformer Linear weights at INT8/INT4.
For each model: BF16 pass (capture block outputs + image), then INT8 / INT4 passes
with the same seed, E_l = ||h_fp - h_q|| / ||h_fp|| per block per captured call.
Results -> /tmp/out, uploaded to a private HF dataset repo."""
import os, sys, json, time, torch, torch.nn as nn
from diffusers import Krea2Pipeline
from huggingface_hub import HfApi

OUT = "/tmp/out"; os.makedirs(OUT, exist_ok=True)
REPO = os.environ.get("RESULT_REPO", "OnePunchMonk101010/looprecover-s1")
MODELS = {"turbo": dict(id="krea/Krea-2-Turbo", steps=8, cfg=0.0),
          "raw":   dict(id="krea/Krea-2-Raw",   steps=28, cfg=3.5)}
which = sys.argv[1:] or ["turbo", "raw"]
PROMPTS = ["a fox in the snow, golden hour, photorealistic",
           "a crowded neon-lit street market at night, rain, detailed signage text 'NOODLES'",
           "macro photo of a dew-covered spider web, shallow depth of field",
           "flat vector illustration of a lighthouse on a cliff, limited palette"]
NCAP = 4          # captured transformer calls per pass (evenly spaced)
GROUP = 64
H = W = 1024

def fq(w, bits, g=GROUP):
    o, i = w.shape
    if i % g: g = i
    x = w.float().reshape(o, i // g, g)
    qmax = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax
    return ((x / s).round().clamp(-qmax - 1, qmax) * s).reshape(o, i).to(w.dtype)

def find_blocks(tr):
    best = None
    for n, m in tr.named_modules():
        if isinstance(m, nn.ModuleList) and len(m) > 4:
            if best is None or len(m) > len(best[1]): best = (n, m)
    return best

def run(pipe, blocks, prompt, steps, cfg, seed, capture_ref=None):
    caps, state = {}, {"call": 0, "on": False}
    total_calls = steps * (2 if cfg > 1 and not getattr(pipe, "_batched_cfg", False) else 1)
    idx = {round(k * (total_calls - 1) / (NCAP - 1)) for k in range(NCAP)}
    hs = [pipe.transformer.register_forward_pre_hook(
        lambda m, a, kw=None: state.update(on=state["call"] in idx), with_kwargs=False)]
    hs.append(pipe.transformer.register_forward_hook(lambda m, a, o: state.update(call=state["call"] + 1)))
    for li, b in enumerate(blocks):
        def hook(m, a, o, li=li):
            if not state["on"]: return
            t = o[0] if isinstance(o, tuple) else o
            key = (li, state["call"])
            if capture_ref is None: caps[key] = t.detach().clone()
            else:
                r = capture_ref[key].float(); d = t.float()
                caps[key] = ((r - d).norm() / r.norm()).item()
        hs.append(b.register_forward_hook(hook))
    g = torch.Generator("cuda").manual_seed(seed)
    img = pipe(prompt, num_inference_steps=steps, guidance_scale=cfg, height=H, width=W, generator=g).images[0]
    for h in hs: h.remove()
    return img, caps, state["call"]

api = HfApi(); api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
for name in which:
    cfgm = MODELS[name]; t0 = time.time()
    pipe = Krea2Pipeline.from_pretrained(cfgm["id"], torch_dtype=torch.bfloat16).to("cuda")
    bn, blocks = find_blocks(pipe.transformer)
    print(name, "blocks:", bn, len(blocks), "| load s", int(time.time() - t0), flush=True)
    print(pipe.transformer.__class__.__name__, "params(B)=",
          sum(p.numel() for p in pipe.transformer.parameters()) / 1e9, flush=True)
    lins = [(n, m) for n, m in pipe.transformer.named_modules() if isinstance(m, nn.Linear)]
    orig = {n: m.weight.data.cpu().clone() for n, m in lins}
    res = {"model": name, "block_path": bn, "n_blocks": len(blocks), "prompts": PROMPTS, "E": {}}
    refs = []
    for pi, p in enumerate(PROMPTS):
        img, caps, ncalls = run(pipe, blocks, p, cfgm["steps"], cfgm["cfg"], seed=pi)
        img.save(f"{OUT}/{name}_bf16_p{pi}.png"); refs.append(caps)
        print(name, "bf16 p", pi, "calls", ncalls, flush=True)
    for bits in (8, 4):
        for n, m in lins: m.weight.data.copy_(fq(orig[n].cuda(), bits))
        res["E"][f"int{bits}"] = []
        for pi, p in enumerate(PROMPTS):
            img, caps, _ = run(pipe, blocks, p, cfgm["steps"], cfgm["cfg"], seed=pi, capture_ref=refs[pi])
            img.save(f"{OUT}/{name}_int{bits}_p{pi}.png")
            res["E"][f"int{bits}"].append({f"{l}:{c}": v for (l, c), v in caps.items()})
        print(name, f"int{bits} done", flush=True)
        for n, m in lins: m.weight.data.copy_(orig[n].cuda())
    json.dump(res, open(f"{OUT}/{name}_E.json", "w"))
    api.upload_folder(folder_path=OUT, repo_id=REPO, repo_type="dataset")
    del pipe, refs, orig; torch.cuda.empty_cache()
print("DONE")
