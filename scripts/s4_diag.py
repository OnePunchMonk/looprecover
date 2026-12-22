# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S4 diagnostic (spec from Codex review). Turbo, INT4 RTN g64, existing S3 adapter, NO retraining.
Conditions: BF16 | INT4 | adapter all 8 steps | adapter seen-only [0,2,5,7] | adapter unseen-only [1,3,4,6].
12 unseen prompts x 2 seeds, same noise, 1024^2, 8 steps, cfg 0.
Per timestep: (a) rel velocity err on BF16 states (BF16 inputs replayed through quantized model),
(b) rel velocity err on the condition's own states (BF16 teacher on those states),
(c) running latent distance to BF16 trajectory. Final: paired LPIPS per prompt/seed."""
import os, json, time, torch, torch.nn as nn, numpy as np, lpips
from diffusers import Krea2Pipeline
from huggingface_hub import HfApi, hf_hub_download

SMOKE = os.environ.get("SMOKE") == "1"
OUT = "/tmp/out4"; os.makedirs(OUT, exist_ok=True)
REPO = os.environ.get("RESULT_REPO", "OnePunchMonk101010/looprecover-s1")
R, G, H, STEPS = 32, 64, 1024, 8
SEEN, UNSEEN = {0, 2, 5, 7}, {1, 3, 4, 6}
PROMPTS = ["a lighthouse keeper reading a letter by candlelight, oil painting",
 "close-up photo of a honeybee on a lavender flower, morning dew",
 "a cyberpunk ramen stall at night, glowing sign reading 'RAMEN', rain reflections",
 "an elderly woman knitting in a sunlit kitchen, 35mm film photo",
 "a paper boat floating on a puddle after a storm, macro photograph",
 "a minimalist poster of a mountain at sunrise, flat vector, three colors",
 "a baroque cathedral interior with beams of light, wide angle",
 "a corgi wearing sunglasses on a skateboard, studio photo",
 "a steampunk clockwork owl on a workbench, detailed brass gears",
 "a foggy pine forest with a red tent, cinematic still",
 "a bowl of fresh strawberries on a marble counter, product photography",
 "a child's crayon drawing of a dragon above a castle"]
if SMOKE: PROMPTS = PROMPTS[:2]
SEEDS = [0] if SMOKE else [0, 1]
NSTATE = 10**6  # all pairs; was 2 if SMOKE else 24   # (prompt,seed) pairs for which own-state teacher error (b) is computed (all pairs)

def fq(w, bits=4, g=G):
    o, i = w.shape
    if i % g: g = i
    x = w.float().reshape(o, i // g, g); qm = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qm
    return ((x / s).round().clamp(-qm - 1, qm) * s).reshape(o, i).to(w.dtype)

class LL(nn.Module):
    def __init__(s, base):
        super().__init__(); s.base = base; s.on = False
        o, i = base.weight.shape
        s.A = nn.Parameter(torch.zeros(R, i, device=base.weight.device), requires_grad=False)
        s.B = nn.Parameter(torch.zeros(o, R, device=base.weight.device), requires_grad=False)
    def forward(s, x):
        y = s.base(x)
        return y + ((x @ s.A.to(x.dtype).T) @ s.B.to(x.dtype).T) if s.on else y

def wrap(tr):
    mods = {}
    for n, m in list(tr.transformer_blocks.named_modules()):
        for cn, c in list(m.named_children()):
            if isinstance(c, nn.Linear):
                l = LL(c); setattr(m, cn, l); mods[f"transformer_blocks.{n}.{cn}".replace("..", ".")] = l
    return mods

def hs_of(a, kw): return (kw["hidden_states"] if "hidden_states" in kw else a[0])
def vel(o): return (o[0] if isinstance(o, tuple) else o.sample).float()
def to_cpu(o):
    if torch.is_tensor(o): return o.detach().cpu().clone()
    if isinstance(o, dict): return {k: to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return type(o)(to_cpu(v) for v in o)
    return o
def to_gpu(o):
    if torch.is_tensor(o): return o.cuda()
    if isinstance(o, dict): return {k: to_gpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return type(o)(to_gpu(v) for v in o)
    return o
def rel(x, y): return ((x - y).norm() / y.norm()).item()

lp = None
tl = torch.load; torch.load = lambda *a, **k: tl(*a, **{**k, "weights_only": False})
lp = lpips.LPIPS(net="alex").cuda(); torch.load = tl
def to_t(im): return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1

pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); mods = wrap(tr)
ad = torch.load(hf_hub_download(REPO, "s3_smoke/turbo_lora_r32.pt" if (SMOKE and os.environ.get("USE_SMOKE_ADAPTER")) else "s3/turbo_lora_r32.pt", repo_type="dataset"), map_location="cpu", weights_only=False)
assert set(ad) == set(mods), "adapter keys do not match wrapped modules"
for n, l in mods.items(): l.A.data.copy_(ad[n][0].float()); l.B.data.copy_(ad[n][1].float())
lins = {n: m for n, m in tr.named_modules() if isinstance(m, nn.Linear)}
orig = {n: m.weight.data.cpu().clone() for n, m in lins.items()}
def quantize():
    for n, m in lins.items(): m.weight.data.copy_(fq(orig[n].cuda()))
def dequantize():
    for n, m in lins.items(): m.weight.data.copy_(orig[n].cuda())

def run(prompt, seed, active, record_inputs=False):
    """active: set of step indices where the correction is on (empty = off). Returns image, per-call (x_in, v_out, inputs)."""
    st = {"c": 0}; rec = []
    def pre(m, a, kw):
        on = st["c"] in active
        for l in mods.values(): l.on = on
        rec.append({"inp": to_cpu((a, dict(kw))) if record_inputs else None})
    def post(m, a, o):
        rec[-1]["v"] = vel(o).clone(); st["c"] += 1
    h1 = tr.register_forward_pre_hook(pre, with_kwargs=True); h2 = tr.register_forward_hook(post)
    posts = []; orig_step = pipe.scheduler.step
    def step_wrap(*a, **k):
        o = orig_step(*a, **k); posts.append((o[0] if isinstance(o, tuple) else o.prev_sample).detach().clone()); return o
    pipe.scheduler.step = step_wrap
    g = torch.Generator("cuda").manual_seed(seed)
    img = pipe(prompt, num_inference_steps=STEPS, guidance_scale=0.0, height=H, width=H, generator=g).images[0]
    h1.remove(); h2.remove(); pipe.scheduler.step = orig_step
    for l in mods.values(): l.on = False
    assert len(rec) == STEPS, f"expected {STEPS} transformer calls, got {len(rec)}"
    assert len(posts) == STEPS, f"expected {STEPS} scheduler steps, got {len(posts)}"
    for r, q in zip(rec, posts): r["post"] = q   # latent AFTER step i
    return img, rec

pairs = [(p, s) for p in PROMPTS for s in SEEDS]
CONDS = {"int4": set(), "adapter_all": set(range(8)), "adapter_seen": SEEN, "adapter_unseen": UNSEEN}
t0 = time.time()
# ---- phase 1: BF16 reference (BF16 weights) ----
bf = {}
for k, (p, s) in enumerate(pairs):
    img, rec = run(p, s, set(), record_inputs=True); img.save(f"{OUT}/bf16_{k}.png"); bf[k] = (img, rec)
print("phase1 done", int(time.time() - t0), "s", flush=True)
# ---- phase 2: quantized runs ----
quantize()
res = {"pairs": pairs, "lpips": {c: [] for c in CONDS}, "lat_dist": {c: [] for c in CONDS},
       "vel_bf16_states": {c: [] for c in CONDS}, "vel_own_states": {c: [] for c in CONDS}}
own = {}   # (cond,k) -> (inputs, v_out)
for c, act in CONDS.items():
    for k, (p, s) in enumerate(pairs):
        img, rec = run(p, s, act, record_inputs=(k < NSTATE)); img.save(f"{OUT}/{c}_{k}.png")
        res["lpips"][c].append(lp(to_t(bf[k][0]), to_t(img)).item())
        res["lat_dist"][c].append([rel(rec[i]["post"].float(), bf[k][1][i]["post"].float()) for i in range(STEPS)])  # latent after step i vs BF16
        if k < NSTATE: own[(c, k)] = [(r["inp"], r["v"].cpu()) for r in rec]
        del rec
    print("phase2", c, "LPIPS", float(np.mean(res["lpips"][c])), int(time.time() - t0), "s", flush=True)
# (a) BF16 states replayed through quantized model, per step
with torch.no_grad():
    for c, act in CONDS.items():
        for k in range(len(pairs)):
            row = []
            for i in range(STEPS):
                for l in mods.values(): l.on = i in act
                a, kw = to_gpu(bf[k][1][i]["inp"]); row.append(rel(vel(tr(*a, **kw)), bf[k][1][i]["v"]))
            res["vel_bf16_states"][c].append(row)
    for l in mods.values(): l.on = False
print("phase2b done", int(time.time() - t0), "s", flush=True)
def save_partial(tag):
    fn = f"{OUT}/S4_diag_partial_{tag}.json"
    with open(fn, "w") as f_: json.dump(res, f_)
    HfApi().upload_file(path_or_fileobj=fn, path_in_repo=f"{'s4_smoke' if SMOKE else 's4'}/S4_diag_partial_{tag}.json", repo_id=REPO, repo_type="dataset")
save_partial("after_phase2b")
del bf; torch.cuda.empty_cache()
import diffusers; print("diffusers", diffusers.__version__, "torch", torch.__version__, flush=True)
# ---- phase 3: BF16 teacher on each condition's own states ----
dequantize()
with torch.no_grad():
    for (c, k), items in own.items():
        row = []
        for inp_, v_ in items:
            gi = to_gpu(inp_); row.append(rel(v_.cuda(), vel(tr(*gi[0], **gi[1]))))
        res["vel_own_states"][c].append(row)
        if k == NSTATE - 1 or k == len(pairs) - 1: save_partial(f"phase3_{c}")
        print("phase3", c, k, int(time.time() - t0), "s", flush=True)
agg = {m: {c: np.mean(np.array(res[m][c]), 0).round(4).tolist() for c in CONDS if res[m][c]} for m in ("lat_dist", "vel_bf16_states", "vel_own_states")}
res["summary"] = {"lpips_mean": {c: float(np.mean(res["lpips"][c])) for c in CONDS},
                  "lpips_sem": {c: float(np.std(res["lpips"][c], ddof=1) / np.sqrt(len(pairs)) if len(pairs) > 1 else 0.0) for c in CONDS}, **agg}
print(json.dumps(res["summary"], indent=1), flush=True)
with open(f"{OUT}/S4_diag{'_smoke' if SMOKE else ''}.json", "w") as f_: json.dump(res, f_)
HfApi().upload_folder(folder_path=OUT, repo_id=REPO, repo_type="dataset", path_in_repo="s4_smoke" if SMOKE else "s4")
print("DONE")
