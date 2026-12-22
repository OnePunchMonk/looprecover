# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S8 (Job B), Raw (28 steps, cfg 3.5), simulated INT4 RTN g64, existing S3 Raw adapter, no retraining.
B1: 24 paired renders (12 prompts x 2 seeds, same as Turbo): LPIPS vs BF16 for INT4 and INT4+adapter.
B2: guidance replay on 4 prompts, every 4th step: error of cond-only (guidance off), uncond, and the guided velocity
    cond + g (cond - uncond), for INT4 and INT4+adapter, on BF16-trajectory inputs. Tests whether guidance explains the Raw/Turbo asymmetry."""
import os, sys, json, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import *
from diffusers import Krea2Pipeline

OUT = "/tmp/out8"; S = Saver(OUT, "s8_smoke" if SMOKE else "s8"); banner()
STEPS, CFG = (4, 3.5) if SMOKE else (28, 3.5)
NP = 2 if SMOKE else 24; NR = 1 if SMOKE else 4; SEL = [0, 2] if SMOKE else list(range(0, 28, 4))
res = {"smoke": SMOKE, "steps": STEPS, "cfg": CFG}; t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Raw", torch_dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); mods = wrap(tr); load_adapter(mods, "s3/raw_lora_r32.pt"); Q = Quant(tr)
pairs = PAIRS24[:NP]; lp = make_lpips()

# B1 + B2 BF16 part
Q.all_bf16(); set_adapter(mods, False)
ref = []
for i, (p, s) in enumerate(pairs):
    ref.append(gen(pipe, p, s, STEPS, CFG))
    if i < 2: ref[-1].resize((384, 384)).save(f"{OUT}/s8_bf16_{i}.jpg")
log("bf16 refs done")
RESUME = os.environ.get("RESUME") == "1"; prev_L = {}; have_b2 = False
if RESUME:
    try:
        res["B2"] = json.load(open(hf_hub_download(REPO, "s8/S8_partial_B2.json", repo_type="dataset")))["B2"]; have_b2 = True
        prev_L = json.load(open(hf_hub_download(REPO, "s8/S8_partial_lpips.json", repo_type="dataset"))).get("LPIPS", {}); log("resumed B2; prev LPIPS keys", {k: len(v) for k, v in prev_L.items()})
    except Exception as e: log("resume failed, running fresh:", repr(e))
if not have_b2:
    traj = []
    for pi in range(NR):
        img, rec = record_run(pipe, tr, EVAL12[pi], 0, STEPS, CFG)
        assert len(rec) == 2 * STEPS, f"expected {2*STEPS} calls, got {len(rec)}"
        for k, r in enumerate(rec):
            if (k // 2) not in SEL: r["inp"] = None; r["v"] = None
        traj.append(rec)
    log("bf16 traj recorded")

    def replay_all(adapter):
        set_adapter(mods, adapter); out = []
        for rec in traj:
            row = {}
            for k, r in enumerate(rec):
                if r["inp"] is None: continue
                a, kw = to_gpu(r["inp"])
                with torch.no_grad(): row[k] = vel(tr(*a, **kw)).cpu()
            out.append(row)
        set_adapter(mods, False); return out
    Q.all_int4(); rq = replay_all(False); rqc = replay_all(True); log("replays done")
    G_ = CFG
    def guided(c, u): return c + G_ * (c - u)
    B2 = {"steps": SEL}
    for name, rr in (("int4", rq), ("adapter", rqc)):
        cond = [0.0, 0.0]; unc = [0.0, 0.0]; gd = [0.0, 0.0]; per_t = []
        for pi in range(NR):
            for st in SEL:
                c16, u16 = traj[pi][2 * st]["v"], traj[pi][2 * st + 1]["v"]; c, u = rr[pi][2 * st], rr[pi][2 * st + 1]
                cond[0] += ((c - c16) ** 2).sum().item(); cond[1] += (c16 ** 2).sum().item()
                unc[0] += ((u - u16) ** 2).sum().item(); unc[1] += (u16 ** 2).sum().item()
                g16 = guided(c16, u16); g = guided(c, u); gd[0] += ((g - g16) ** 2).sum().item(); gd[1] += (g16 ** 2).sum().item()
        B2[name] = {"cond_rel": (cond[0] / cond[1]) ** .5, "uncond_rel": (unc[0] / unc[1]) ** .5, "guided_rel": (gd[0] / gd[1]) ** .5}
    for k in ("cond_rel", "uncond_rel", "guided_rel"): B2[f"recovery_{k}"] = 1 - (B2["adapter"][k] / B2["int4"][k]) ** 2
    res["B2"] = B2; log("B2", B2); S.json(res, "S8_partial_B2")
    del traj, rq, rqc

refs = ref; L = {"int4": [], "adapter": []}
for adapter, name in ((False, "int4"), (True, "adapter")):
    if len(prev_L.get(name, [])) == NP: L[name] = prev_L[name]; log("reused", name); continue
    Q.all_int4(); set_adapter(mods, adapter)
    for i, (p, s) in enumerate(pairs):
        img = gen(pipe, p, s, STEPS, CFG)
        with torch.no_grad(): L[name].append(lp(to_t(img), to_t(refs[i])).item())
        if i < 2: img.resize((384, 384)).save(f"{OUT}/s8_{name}_{i}.jpg")
        if i % 6 == 5: log(name, i, float(np.mean(L[name]))); res["LPIPS"] = L; S.json(res, "S8_partial_lpips")
    set_adapter(mods, False)
res["LPIPS"] = L; res["lpips_mean"] = {k: float(np.mean(v)) for k, v in L.items()}
res["paired_adapter_vs_int4"] = dict(zip(("mean", "lo", "hi"), boot(L["adapter"], L["int4"])))
res["improved_pairs"] = int(sum(a < b for a, b in zip(L["adapter"], L["int4"])))
log(res["lpips_mean"], res["paired_adapter_vs_int4"], res["improved_pairs"])
S.json(res, "S8_raw24"); S.folder(); log("done")
