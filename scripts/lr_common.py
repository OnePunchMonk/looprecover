"""Shared helpers for s6_diag.py / s7_affine.py / s8_raw24.py (Krea 2, simulated INT4 RTN g64)."""
import os, json, time, torch, torch.nn as nn, numpy as np
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download

SMOKE = os.environ.get("SMOKE") == "1"
REPO = os.environ.get("RESULT_REPO", "OnePunchMonk101010/looprecover-s1")
G, H, R = 64, 1024, 32
EVAL12 = ["a lighthouse keeper reading a letter by candlelight, oil painting",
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
PAIRS24 = [(p, s) for p in EVAL12 for s in (0, 1)]     # identical order to S4 / S5

def fq(w, bits=4, g=G):
    o, i = w.shape
    if i % g: g = i
    x = w.float().reshape(o, i // g, g); qm = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qm
    return ((x / s).round().clamp(-qm - 1, qm) * s).reshape(o, i).to(w.dtype)

class LL(nn.Module):
    """frozen base Linear + additive low-rank residual; off by default."""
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

def load_adapter(mods, path_in_repo):
    ad = torch.load(hf_hub_download(REPO, path_in_repo, repo_type="dataset"), map_location="cpu", weights_only=False)
    assert set(ad) == set(mods), "adapter keys do not match wrapped modules"
    for n, l in mods.items(): l.A.data.copy_(ad[n][0].float()); l.B.data.copy_(ad[n][1].float())

def set_adapter(mods, on):
    for l in mods.values(): l.on = bool(on)

class Quant:
    """Per-Linear INT4/BF16 switch. pred(name)->True means INT4. Names are module names (wrapped ones end with .base)."""
    def __init__(s, tr):
        s.lin = {n: m for n, m in tr.named_modules() if isinstance(m, nn.Linear)}
        s.orig = {n: m.weight.data.cpu().clone() for n, m in s.lin.items()}
        s.int4 = {n: 0 for n in s.lin}
        s.nparams = {n: m.weight.numel() for n, m in s.lin.items()}
    def set(s, pred):
        """pred(name) -> False/0 = BF16, True = INT4, or an int bit width (4 or 8)."""
        for n, m in s.lin.items():
            w_ = pred(n); bits = 4 if isinstance(w_, bool) and w_ else int(w_); assert bits in (0, 4, 8)
            if bits != s.int4[n]:
                w = s.orig[n].cuda(); m.weight.data.copy_(fq(w, bits) if bits else w); s.int4[n] = bits
    def nominal_bits(s):
        tot = sum(s.nparams.values()); return sum(s.nparams[n] * (s.int4[n] or 16) for n in s.lin) / tot
    def all_int4(s): s.set(lambda n: True)
    def all_bf16(s): s.set(lambda n: False)

def block_of(name):
    if name.startswith("transformer_blocks."): return int(name.split(".")[1])
    return -1
def type_of(name):
    n = name[:-5] if name.endswith(".base") else name
    return n.split(".", 2)[2] if n.startswith("transformer_blocks.") else n

def hs_of(a, kw): return kw["hidden_states"] if "hidden_states" in kw else a[0]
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

def make_lpips():
    import lpips
    tl = torch.load; torch.load = lambda *a, **k: tl(*a, **{**k, "weights_only": False})
    lp = lpips.LPIPS(net="alex").cuda(); torch.load = tl; return lp
def to_t(im): return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1

def gen(pipe, prompt, seed, steps, cfg):
    g = torch.Generator("cuda").manual_seed(seed)
    return pipe(prompt, num_inference_steps=steps, guidance_scale=cfg, height=H, width=H, generator=g).images[0]

def record_run(pipe, tr, prompt, seed, steps, cfg, keep_inputs=True):
    """One generation; returns image and per-transformer-call list of {'inp': cpu (a,kw), 'v': cpu fp32 output}."""
    rec = []
    def pre(m, a, kw): rec.append({"inp": to_cpu((a, dict(kw))) if keep_inputs else None})
    def post(m, a, o): rec[-1]["v"] = vel(o).cpu()
    h1 = tr.register_forward_pre_hook(pre, with_kwargs=True); h2 = tr.register_forward_hook(post)
    try: img = gen(pipe, prompt, seed, steps, cfg)
    finally: h1.remove(); h2.remove()
    return img, rec

def s4_refs(n):
    """BF16 reference PNGs + S4 LPIPS lists for the first n pairs; asserts pair order equals S4's."""
    j = json.load(open(hf_hub_download(REPO, "s4/S4_diag.json", repo_type="dataset")))
    assert [tuple(p) for p in j["pairs"]][:n] == PAIRS24[:n], "pair order differs from S4"
    refs = [Image.open(hf_hub_download(REPO, f"s4/bf16_{k}.png", repo_type="dataset")).convert("RGB") for k in range(n)]
    return refs, j["lpips"]

def boot(a, b, nseed=2, n=5000):
    """paired a-b, bootstrap over prompts (seeds of a prompt kept together); returns mean, lo95, hi95."""
    d = (np.array(a) - np.array(b)).reshape(-1, nseed).mean(1); r = np.random.default_rng(0)
    bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

class Saver:
    def __init__(s, out, prefix):
        s.out, s.prefix, s.api = out, prefix, HfApi(); os.makedirs(out, exist_ok=True); s.api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    def json(s, obj, name):
        fn = f"{s.out}/{name}.json"
        with open(fn, "w") as f: json.dump(obj, f)
        s.api.upload_file(path_or_fileobj=fn, path_in_repo=f"{s.prefix}/{name}.json", repo_id=REPO, repo_type="dataset")
    def folder(s): s.api.upload_folder(folder_path=s.out, repo_id=REPO, repo_type="dataset", path_in_repo=s.prefix)

def banner():
    import diffusers; print("diffusers", diffusers.__version__, "torch", torch.__version__, flush=True)

CAL16 = ["a fisherman mending nets on a misty pier, documentary photo",
 "a tiny robot watering a bonsai tree, soft studio light",
 "a vintage red bicycle leaning on a blue door, watercolor",
 "an astronaut eating noodles in a neon diner, cinematic",
 "a snowy village at dusk with lit windows, matte painting",
 "a hummingbird hovering at a hibiscus flower, high speed photo",
 "a chef plating a dessert with gold leaf, close-up",
 "an abandoned greenhouse overtaken by ferns, morning light",
 "a street musician playing cello in a subway station, long exposure",
 "a bowl of ramen with steam rising, top-down food photo",
 "a desert caravan under a starry sky, illustration",
 "a stack of old books with a sleeping cat, warm lamp light",
 "a glass sculpture of a whale on a pedestal, museum photo",
 "a market stall piled with colorful spices, travel photo",
 "a lone sailboat on a calm turquoise sea, aerial view",
 "a portrait of a weathered sailor with a pipe, oil on canvas"]

def check_int4_repro(pipe, Q, lp, steps=8, cfg=0.0):
    """Early guard: INT4 render of pair 0 must reproduce S4's LPIPS, else everything downstream is on a different footing."""
    refs, s4l = s4_refs(1); Q.all_int4(); p, sd = PAIRS24[0]
    img = gen(pipe, p, sd, steps, cfg)
    with torch.no_grad(): v = lp(to_t(img), to_t(refs[0])).item()
    assert abs(v - s4l["int4"][0]) < 1e-3, f"INT4 not reproducing S4: {v} vs {s4l['int4'][0]}"
    print("INT4 repro OK", v, s4l["int4"][0], flush=True)
