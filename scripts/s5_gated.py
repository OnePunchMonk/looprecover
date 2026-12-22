# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S5: gated looping vs matched residual-rescaling control (spec from Codex review).
Turbo, INT4 fake-quant (RTN g64, all Linears), no LoRA, all weights frozen. Blocks 11,12,13.
 loop    : h1=blk(h); h2=blk(h1); out = h1 + a*(h2-h1)
 rescale : h1=blk(h);               out = h1 + a*(h1-h)
 a[l,t] = 0.15*tanh(theta[l,t]), theta in R^{3x8} init 0 (FP32), t = denoise step index.
Training: BF16 teacher trajectories, 16 prompts x 1 seed x 8 steps; 4 two-step windows per trajectory;
 student starts each window from the BF16 latent and generates its own intermediate state (Euler with real sigmas);
 loss = ||x^_{t+2}-x_{t+2}||^2 / (||x_{t+2}-x_t||^2+eps); Adam lr 0.03, 64 updates per arm, grad checkpointing.
Eval: exact S4 pairs (12 prompts x 2 seeds), paired LPIPS, prompt-clustered bootstrap 95% CI.
Diagnostic: oracle scalar alpha* and cos^2 between e=B_bf16(h)-B_int4(h) and r (loop direction) / d (rescale direction)."""
import os, json, time, random, math, torch, torch.nn as nn, numpy as np, lpips
from PIL import Image
from diffusers import Krea2Pipeline
from huggingface_hub import HfApi, hf_hub_download

SMOKE = os.environ.get("SMOKE") == "1"
OUT = "/tmp/out5"; os.makedirs(OUT, exist_ok=True)
REPO = os.environ.get("RESULT_REPO", "OnePunchMonk101010/looprecover-s1")
PREFIX = "s5_smoke" if SMOKE else "s5"
G, H, STEPS, BLOCKS, AMAX = 64, 1024, 8, [11, 12, 13], 0.15
NTRAIN = 2 if SMOKE else 16
UPDATES = 4 if SMOKE else 64
NDIAG = 1 if SMOKE else 4
EVAL_PROMPTS = ["a lighthouse keeper reading a letter by candlelight, oil painting",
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
SEEDS = [0, 1]
PAIRS = [(p, s) for p in EVAL_PROMPTS for s in SEEDS]          # identical order to S4
if SMOKE: PAIRS = PAIRS[:2]
rng = random.Random(0)
SUBJ = ["an old fisherman", "a red vintage car", "a ceramic teapot", "a snow leopard", "a futuristic city skyline", "a bowl of ramen",
        "a child holding a balloon", "a medieval castle", "a robot gardener", "a field of sunflowers", "a violin on a table",
        "a sailing boat", "a street musician", "a glass greenhouse", "an astronaut on a beach"]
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

def hs_of(a, kw): return kw["hidden_states"] if "hidden_states" in kw else a[0]
def with_hs(a, kw, x):
    kw = dict(kw)
    if "hidden_states" in kw: kw["hidden_states"] = x; return a, kw
    return (x,) + tuple(a[1:]), kw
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

tl = torch.load; torch.load = lambda *a, **k: tl(*a, **{**k, "weights_only": False})
lp = lpips.LPIPS(net="alex").cuda(); torch.load = tl
def to_t(im): return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
def LP(a, b): return lp(to_t(a), to_t(b)).item()

pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); blocks = tr.transformer_blocks
orig_fwd = {i: b.forward for i, b in enumerate(blocks)}
lins = {n: m for n, m in tr.named_modules() if isinstance(m, nn.Linear)}
orig = {n: m.weight.data.cpu().clone() for n, m in lins.items()}
def quantize():
    for n, m in lins.items(): m.weight.data.copy_(fq(orig[n].cuda()))
def dequantize():
    for n, m in lins.items(): m.weight.data.copy_(orig[n].cuda())
import diffusers; print("diffusers", diffusers.__version__, "torch", torch.__version__, flush=True)
api = HfApi(); api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
def save(res, name):
    fn = f"{OUT}/{name}.json"
    with open(fn, "w") as f_: json.dump(res, f_)
    api.upload_file(path_or_fileobj=fn, path_in_repo=f"{PREFIX}/{name}.json", repo_id=REPO, repo_type="dataset")

step_hook = {"h": None, "c": 0}
def gen(prompt, seed):
    g = torch.Generator("cuda").manual_seed(seed); step_hook["c"] = 0
    return pipe(prompt, num_inference_steps=STEPS, guidance_scale=0.0, height=H, width=H, generator=g).images[0]

# ---------------- gates ----------------
state = {"t": 0}
class Gates(nn.Module):
    def __init__(s): super().__init__(); s.theta = nn.Parameter(torch.zeros(len(BLOCKS), STEPS, device="cuda", dtype=torch.float32))
    def alpha(s, bi): return AMAX * torch.tanh(s.theta[bi, state["t"]])
def install(gates, mode):
    for bi, l in enumerate(BLOCKS):
        f = orig_fwd[l]
        def nf(h, *r, f=f, bi=bi, **kw):
            h1 = f(h, *r, **kw); a = gates.alpha(bi)
            if mode == "loop": d = f(h1, *r, **kw).float() - h1.float()
            else: d = h1.float() - h.float()
            return (h1.float() + a * d).to(h1.dtype)
        blocks[l].forward = nf
def uninstall():
    for l in BLOCKS: blocks[l].forward = orig_fwd[l]
def counter_on():
    state["t"] = 0
    def pre(m, a, kw): state["t"] = min(step_hook["c"], STEPS - 1)
    def post(m, a, o): step_hook["c"] += 1
    step_hook["c"] = 0
    step_hook["h"] = (tr.register_forward_pre_hook(pre, with_kwargs=True), tr.register_forward_hook(post))
def counter_off():
    for h in step_hook["h"]: h.remove()

# ---------------- phase A: BF16 teacher trajectories + diag capture ----------------
s4j = json.load(open(hf_hub_download(REPO, "s4/S4_diag.json", repo_type="dataset")))
assert [tuple(p) for p in s4j["pairs"]][:len(PAIRS)] == PAIRS, "pair order differs from S4"
s4 = s4j["lpips"]; refs = [Image.open(hf_hub_download(REPO, f"s4/bf16_{k}.png", repo_type="dataset")).convert("RGB") for k in range(len(PAIRS))]
t0 = time.time(); traj = []; diag_rec = []
for i, p in enumerate(TRAIN):
    st = {"c": 0}; rec = []; posts = []; sig = {}
    def pre(m, a, kw): rec.append({"inp": to_cpu((a, dict(kw)))})
    def post(m, a, o): rec[-1]["v"] = vel(o).cpu(); st["c"] += 1
    dh = []
    if i < NDIAG:
        for l in BLOCKS:
            def bh(m, a, kw, o, l=l): diag_rec.append((l, st["c"], to_cpu((a, dict(kw))), to_cpu(o)))
            dh.append(blocks[l].register_forward_hook(bh, with_kwargs=True))
    h1 = tr.register_forward_pre_hook(pre, with_kwargs=True); h2 = tr.register_forward_hook(post)
    orig_step = pipe.scheduler.step
    def sw(*a, **k):
        o = orig_step(*a, **k); posts.append((o[0] if isinstance(o, tuple) else o.prev_sample).detach().float().cpu()); return o
    pipe.scheduler.step = sw
    gen(p, 1000 + i)
    pipe.scheduler.step = orig_step; h1.remove(); h2.remove(); [h.remove() for h in dh]
    sigmas = pipe.scheduler.sigmas.float().cpu().clone()
    assert len(rec) == STEPS and len(posts) == STEPS
    xs = [hs_of(*r["inp"]).float() for r in rec] + [posts[-1]]
    if i == 0:   # Euler sanity: x_{t+1} = x_t + (sigma_{t+1}-sigma_t) * v_t
        errs = [((xs[t] + (sigmas[t + 1] - sigmas[t]) * rec[t]["v"] - xs[t + 1]).norm() / xs[t + 1].norm()).item() for t in range(STEPS)]
        print("sigmas", sigmas.tolist(), "euler check rel err", [round(e, 5) for e in errs], flush=True)
        assert max(errs) < 0.05, "Euler update does not match pipeline latents"
    traj.append({"rec": rec, "xs": xs, "sigmas": sigmas})
print("phase A done", len(traj), "trajectories", int(time.time() - t0), "s; diag samples", len(diag_rec), flush=True)
res = {"train_prompts": TRAIN, "blocks": BLOCKS, "amax": AMAX, "updates": UPDATES}

# ---------------- phase B: INT4 + diagnostic ----------------
quantize()
def cos2(e, d):
    e = e.float().flatten(); d = d.float().flatten()
    dot = (e * d).sum().item(); return dot / (d.norm().item() ** 2 + 1e-12), dot ** 2 / ((e.norm().item() ** 2) * (d.norm().item() ** 2) + 1e-12)
diag = {}
with torch.no_grad():
    for (l, t, (a, kw), out_bf) in diag_rec:
        a, kw = to_gpu(a), to_gpu(kw); h = a[0] if len(a) else kw["hidden_states"]
        rest = a[1:] if len(a) else ()
        b1 = orig_fwd[l](*a, **kw); 
        a2 = (b1,) + tuple(rest) if len(a) else (); kw2 = dict(kw)
        if not len(a): kw2["hidden_states"] = b1
        b2 = orig_fwd[l](*a2, **kw2)
        e = out_bf.cuda().float() - b1.float(); r = b2.float() - b1.float(); d = b1.float() - h.float()
        al, c2 = cos2(e, r); ad, d2 = cos2(e, d)
        diag.setdefault(l, []).append({"step": t, "alpha_star_loop": al, "cos2_loop": c2, "alpha_star_rescale": ad, "cos2_rescale": d2,
                                       "rel_err_e": (e.norm() / out_bf.cuda().float().norm()).item()})
res["diag"] = {str(l): v for l, v in diag.items()}
for l, v in diag.items():
    print(f"diag block {l}: cos2 loop {np.mean([x['cos2_loop'] for x in v]):.4f} rescale {np.mean([x['cos2_rescale'] for x in v]):.4f} | alpha* loop {np.mean([x['alpha_star_loop'] for x in v]):+.3f} rescale {np.mean([x['alpha_star_rescale'] for x in v]):+.3f}", flush=True)
del diag_rec, orig; torch.cuda.empty_cache(); save(res, "S5_partial_diag")

# ---------------- phase C: train both arms ----------------
def train_arm(mode):
    gates = Gates(); install(gates, mode); tr.enable_gradient_checkpointing()
    orig_ckpt = tr._gradient_checkpointing_func
    def ckpt_with_t(func, *a, **kw):      # recompute during backward must see the same step index as forward
        t_cap = state["t"]
        def wrapped(*wa, **wkw):
            prev = state["t"]; state["t"] = t_cap
            try: return func(*wa, **wkw)
            finally: state["t"] = prev
        return torch.utils.checkpoint.checkpoint(wrapped, *a, use_reentrant=False, **kw)
    tr._gradient_checkpointing_func = ckpt_with_t
    opt = torch.optim.Adam(gates.parameters(), lr=0.03, weight_decay=0.0)
    wins = [(i, w) for i in range(len(traj)) for w in range(0, STEPS, 2)]
    random.Random(7).shuffle(wins); wins = (wins * 4)[:UPDATES]
    losses = []
    for u, (i, w) in enumerate(wins):
        T = traj[i]; sg = T["sigmas"]; x = T["xs"][w].cuda()
        for s in (w, w + 1):
            state["t"] = s; a, kw = to_gpu(T["rec"][s]["inp"]); dt = (sg[s + 1] - sg[s]).item()
            a, kw = with_hs(a, kw, x.to(hs_of(a, kw).dtype))
            x = (x + dt * vel(tr(*a, **kw))).to(torch.bfloat16).float()   # pipeline keeps latents in BF16 between steps
        tgt, x0 = T["xs"][w + 2].cuda(), T["xs"][w].cuda()
        loss = (x - tgt).pow(2).sum() / ((tgt - x0).pow(2).sum() + 1e-8)
        opt.zero_grad(set_to_none=True); loss.backward()
        if u == 0:
            gr = gates.theta.grad
            print(mode, "grad norm at init", gr.norm().item(), "| nonzero cols (steps):", [int(t_) for t_ in range(STEPS) if gr[:, t_].abs().sum() > 0], flush=True)
            assert gr[:, w].abs().sum() > 0 and gr[:, w + 1].abs().sum() > 0, "no gradient reached the gates of the two window steps"
        opt.step(); losses.append(loss.item())
        if u % 8 == 0 or u == len(wins) - 1: print(mode, "update", u, "loss", round(float(np.mean(losses[-8:])), 5), int(time.time() - t0), "s", flush=True)
    tr._gradient_checkpointing_func = orig_ckpt; tr.disable_gradient_checkpointing(); uninstall(); torch.cuda.empty_cache()
    return gates, losses
arms = {}
for mode in ("loop", "rescale"):
    g_, ls = train_arm(mode); arms[mode] = g_
    res[f"theta_{mode}"] = g_.theta.detach().cpu().tolist()
    res[f"alpha_{mode}"] = (AMAX * torch.tanh(g_.theta.detach())).cpu().tolist()
    res[f"loss_{mode}"] = ls
    print(mode, "alpha table (rows=blocks 11,12,13; cols=steps 0-7):", np.round(res[f"alpha_{mode}"], 4).tolist(), flush=True)
    save(res, f"S5_partial_trained_{mode}")

# ---------------- phase D: evaluation on S4 pairs ----------------
lpv = {"int4": [], "loop": [], "rescale": []}
for name in ("int4", "loop", "rescale"):
    if name != "int4": install(arms[name], name); counter_on()
    for k, (p, s) in enumerate(PAIRS):
        im = gen(p, s); im.save(f"{OUT}/{name}_{k}.png"); lpv[name].append(LP(refs[k], im))
    if name != "int4": counter_off(); uninstall()
    print("eval", name, "LPIPS", float(np.mean(lpv[name])), int(time.time() - t0), "s", flush=True)
repro = float(np.max(np.abs(np.array(lpv["int4"]) - np.array(s4["int4"][:len(PAIRS)]))))
print("INT4 reproduction vs S4: max |dLPIPS| =", repro, flush=True)
res["lpips"] = lpv; res["s4_lpips"] = {c: s4[c][:len(PAIRS)] for c in ("int4", "adapter_all")}; res["repro_max_abs_diff"] = repro

def boot(a, b, n=5000):   # paired a-b, resample prompts (both seeds together)
    d = (np.array(a) - np.array(b)).reshape(-1, len(SEEDS)).mean(1); r = np.random.default_rng(0)
    bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
if len(PAIRS) % len(SEEDS) == 0 and len(PAIRS) >= 4:
    cmp_ = {"loop_vs_int4": boot(lpv["loop"], lpv["int4"]), "rescale_vs_int4": boot(lpv["rescale"], lpv["int4"]),
            "loop_vs_rescale": boot(lpv["loop"], lpv["rescale"]), "loop_vs_lora": boot(lpv["loop"], s4["adapter_all"][:len(PAIRS)]),
            "lora_vs_int4": boot(s4["adapter_all"][:len(PAIRS)], s4["int4"][:len(PAIRS)])}
    res["compare_mean_lo95_hi95"] = cmp_
    for k_, v_ in cmp_.items(): print(f"{k_:18s} dLPIPS {v_[0]:+.4f}  95% CI [{v_[1]:+.4f}, {v_[2]:+.4f}]", flush=True)
    m = {c: float(np.mean(lpv[c])) for c in lpv}; li, lr, ll = cmp_["loop_vs_int4"], cmp_["loop_vs_rescale"], cmp_["loop_vs_lora"]
    amax_l = float(np.abs(np.array(res["alpha_loop"])).max())
    if amax_l < 0.005 and abs(li[0]) < 0.005: v = "REJECT: gates ~0 and LPIPS unchanged"
    elif li[1] > 0: v = "REJECT: loop significantly WORSE than INT4"
    elif li[2] < 0 and lr[2] < 0 and m["loop"] <= 0.310: v = "SUPPORT gated looping (<=0.310, beats INT4 and rescale)"
    elif li[2] < 0 and lr[2] < 0: v = "Beats INT4 and rescale but LPIPS > 0.310 (weak support)"
    elif li[2] < 0 and lr[1] > 0: v = "Rescale control significantly beats loop: extra block compute unjustified"
    elif li[2] < 0 and ll[1] > 0: v = "Beats INT4 but loses to LoRA; loop ~ rescale (partial recovery, weak contribution)"
    elif li[2] < 0: v = "Beats INT4; loop ~ rescale: gates help, extra block computation unjustified"
    else: v = "INCONCLUSIVE (no significant win over INT4)"
    res["verdict_auto"] = v; res["mean_lpips"] = m; print("VERDICT (pre-registered rule):", v, m, flush=True)
save(res, "S5_gated" + ("_smoke" if SMOKE else ""))
api.upload_folder(folder_path=OUT, repo_id=REPO, repo_type="dataset", path_in_repo=PREFIX)
print("DONE")
