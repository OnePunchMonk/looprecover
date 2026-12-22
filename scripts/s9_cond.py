# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S9, Turbo, simulated RTN g64. Corrected-baseline follow-up to S6. No training.
 Replay (8 prompts x 8 steps, BF16 inputs): per-timestep output error for precision allocations.
 LPIPS (24 pairs vs BF16, same as S4/S6): factorial cell blocks-BF16/non-block-INT4, non-block INT8, projector INT8,
 existing S3 adapter on blocks-INT4/non-block-BF16, and restoring each conditioning category (text / time / io) to BF16."""
import os, sys, json, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import *
from diffusers import Krea2Pipeline

OUT = "/tmp/out9"; S = Saver(OUT, "s9_smoke" if SMOKE else "s9"); banner()
NP = 2 if SMOKE else 8; NLP = 2 if SMOKE else 24; STEPS = 8
res = {"smoke": SMOKE}; t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); mods = wrap(tr); load_adapter(mods, "s3/turbo_lora_r32.pt")
Q = Quant(tr); lp = make_lpips(); check_int4_repro(pipe, Q, lp)

def cat(n):
    if block_of(n) >= 0: return "block"
    if n.startswith(("txt_in", "text_fusion")): return "text"
    if n.startswith(("time_embed", "time_mod_proj")): return "time"
    if n.startswith(("img_in", "final_layer")): return "io"
    return "other"
cats = {}
for n in Q.lin: cats.setdefault(cat(n), []).append(n)
res["cat_params"] = {c: sum(Q.nparams[n] for n in v) for c, v in cats.items()}
res["cat_names"] = {c: [n for n in v][:40] for c, v in cats.items() if c != "block"}
log("categories", res["cat_params"]); assert "other" not in cats, f"uncategorised non-block linears: {cats.get('other')}"
isproj = lambda n: n.startswith("text_fusion.projector")
assert any(isproj(n) for n in Q.lin), "projector not found"; log("projector linears:", [n for n in Q.lin if isproj(n)])
CFG = {  # name -> (pred, adapter_on)
 "all_int4": (lambda n: 4, False),
 "blk_bf16_nb_int4": (lambda n: 0 if cat(n) == "block" else 4, False),
 "nb_bf16": (lambda n: 4 if cat(n) == "block" else 0, False),
 "nb_int8": (lambda n: 4 if cat(n) == "block" else 8, False),
 "proj_int8": (lambda n: 8 if isproj(n) else 4, False),
 "proj_bf16_only": (lambda n: 0 if isproj(n) else 4, False),
 "nb_bf16+adapter": (lambda n: 4 if cat(n) == "block" else 0, True),
 "all_int4+adapter": (lambda n: 4, True),
 "restore_text": (lambda n: 0 if cat(n) == "text" else 4, False),
 "restore_time": (lambda n: 0 if cat(n) == "time" else 4, False),
 "restore_io": (lambda n: 0 if cat(n) == "io" else 4, False),
 "only_text_int4": (lambda n: 4 if cat(n) == "text" else 0, False),
 "only_time_int4": (lambda n: 4 if cat(n) == "time" else 0, False),
 "only_io_int4": (lambda n: 4 if cat(n) == "io" else 0, False)}
bits = {}
for k, (pr, ad) in CFG.items(): Q.set(pr); bits[k] = Q.nominal_bits()
res["nominal_bits"] = bits

RESUME = os.environ.get("RESUME") == "1"; have_rep = False; prev_L = {}
if RESUME:
    try:
        res["replay"] = json.load(open(hf_hub_download(REPO, "s9/S9_partial_replay.json", repo_type="dataset")))["replay"]; have_rep = True
        prev_L = json.load(open(hf_hub_download(REPO, "s9/S9_partial_lpips.json", repo_type="dataset"))).get("LPIPS", {}); log("resumed replay; prev LPIPS keys", list(prev_L))
    except Exception as e: log("resume failed, running fresh:", repr(e))
if not have_rep:
    # ---- replay: BF16 trajectory inputs ----
    Q.all_bf16(); set_adapter(mods, False); bf = []
    for pi in range(NP): bf.append(record_run(pipe, tr, EVAL12[pi], 0, STEPS, 0.0)[1]); assert len(bf[-1]) == STEPS
    log("bf16 traj recorded")
    def replay_cfg(name):
        pr, ad = CFG[name]; Q.set(pr); set_adapter(mods, ad); num = np.zeros(STEPS); den = np.zeros(STEPS)
        for pi in range(NP):
            for t in range(STEPS):
                a, kw = to_gpu(bf[pi][t]["inp"])
                with torch.no_grad(): v = vel(tr(*a, **kw)).cpu()
                v16 = bf[pi][t]["v"]; num[t] += ((v - v16) ** 2).sum().item(); den[t] += (v16 ** 2).sum().item()
        set_adapter(mods, False)
        return {"overall_rel": float((num.sum() / den.sum()) ** .5), "per_t_rel": [float(x) for x in (num / den) ** .5]}
    R = {}
    for k in CFG:
        R[k] = replay_cfg(k); log("replay", k, round(R[k]["overall_rel"], 4), "bits", round(bits[k], 3))
    res["replay"] = R; S.json(res, "S9_partial_replay"); del bf

# ---- LPIPS, 24 pairs ----
refs, s4l = s4_refs(NLP); pairs = PAIRS24[:NLP]
s6 = json.load(open(hf_hub_download(REPO, "s6/S6_diag.json", repo_type="dataset")))["LPIPS"]
LP = ["blk_bf16_nb_int4", "nb_int8", "proj_int8", "nb_bf16+adapter", "restore_text", "restore_time", "restore_io"]
if SMOKE: LP = ["blk_bf16_nb_int4", "nb_bf16+adapter"]
L = {"all_int4": s4l["int4"][:NLP]}
for k, v in prev_L.items():
    if k != "all_int4" and len(v) == NLP: L[k] = v
# guard: nb_bf16 pair 0 must reproduce S6
Q.set(CFG["nb_bf16"][0]); img = gen(pipe, *pairs[0], STEPS, 0.0)
with torch.no_grad(): v = lp(to_t(img), to_t(refs[0])).item()
assert abs(v - s6["nonblock_bf16"][0]) < 1e-3, f"nb_bf16 not reproducing S6: {v} vs {s6['nonblock_bf16'][0]}"
log("nb_bf16 repro OK", v)
for name in LP:
    if name in L: log("reused", name); continue
    pr, ad = CFG[name]; Q.set(pr); set_adapter(mods, ad); vals = []
    for i, (p, s) in enumerate(pairs):
        img = gen(pipe, p, s, STEPS, 0.0)
        with torch.no_grad(): vals.append(lp(to_t(img), to_t(refs[i])).item())
        if i < 2: img.resize((384, 384)).save(f"{OUT}/s9_{name.replace('+','_')}_{i}.jpg")
    set_adapter(mods, False); L[name] = vals; log("LPIPS", name, float(np.mean(vals)), "bits", round(bits[name], 3))
    res["LPIPS"] = L; S.json(res, "S9_partial_lpips")
L["nb_bf16"] = s6["nonblock_bf16"][:NLP]
res["LPIPS"] = L; res["lpips_mean"] = {k: float(np.mean(v)) for k, v in L.items()}
res["paired_vs_int4"] = {k: dict(zip(("mean", "lo", "hi"), boot(L[k], L["all_int4"]))) for k in L if k != "all_int4"}
if "nb_bf16+adapter" in L: res["adapter_vs_nb_bf16"] = dict(zip(("mean", "lo", "hi"), boot(L["nb_bf16+adapter"], L["nb_bf16"])))
log(res["lpips_mean"]); log(res["paired_vs_int4"]); S.json(res, "S9_cond"); S.folder(); log("done")
