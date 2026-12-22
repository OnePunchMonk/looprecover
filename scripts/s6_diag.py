# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf", "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers"]
# ///
"""S6 (Job A), Turbo, simulated INT4 RTN g64. No training.
 A1 loop alignment: BF16-repeat vs INT4-repeat vs plain residual, cos^2 against the true block error e = B16(h)-B4(h).
 A2 cross-trajectory replay of the existing S3 Turbo adapter on BF16 and INT4 trajectories, per timestep.
 A3 protection: non-block Linears BF16, block 0 / 27 protected, per-type protection; output error on replay,
    then 24-pair LPIPS for fixed configs (vs S4 INT4 numbers)."""
import os, sys, json, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_common import *
from diffusers import Krea2Pipeline

OUT = "/tmp/out6"; S = Saver(OUT, "s6_smoke" if SMOKE else "s6"); banner()
NP = 2 if SMOKE else 8                     # replay prompts (seed 0)
NL = 1 if SMOKE else 4                     # prompts for loop alignment
NLP = 2 if SMOKE else 24                   # LPIPS pairs
STEPS = 8
LOOP_BLOCKS = [5, 11, 12, 13, 20, 25] if not SMOKE else [12]
LOOP_STEPS = [0, 3, 7]
res = {"smoke": SMOKE, "np": NP}
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda")
tr = pipe.transformer; tr.requires_grad_(False); mods = wrap(tr); load_adapter(mods, "s3/turbo_lora_r32.pt")
Q = Quant(tr); P = EVAL12[:NP]
lp = make_lpips(); check_int4_repro(pipe, Q, lp)
tot = sum(Q.nparams.values()); log("linears", len(Q.lin), "params", tot)
res["nonblock_linears"] = {n: Q.nparams[n] for n in Q.lin if block_of(n) < 0}
res["types"] = sorted({type_of(n) for n in Q.lin if block_of(n) >= 0})
log("non-block linears:", res["nonblock_linears"]); log("types:", res["types"])

# ---------- record BF16 trajectory (inputs + v16), capture block inputs for A1 ----------
Q.all_bf16(); set_adapter(mods, False)
bf = []            # per prompt: list of 8 {'inp','v'}
cap = {}           # (pi, step, block) -> (args, kw) cpu
blks = {b: tr.transformer_blocks[b] for b in LOOP_BLOCKS}
for pi, p in enumerate(P):
    hooks = []; st = {"c": 0}
    if pi < NL:
        for b, m in blks.items():
            def mk(b):
                def pre(m_, a, kw):
                    if st["c"] in LOOP_STEPS: cap[(pi, st["c"], b)] = to_cpu((a, dict(kw)))
                return pre
            hooks.append(m.register_forward_pre_hook(mk(b), with_kwargs=True))
    cnt = tr.register_forward_hook(lambda m, a, o: st.__setitem__("c", st["c"] + 1))
    img, rec = record_run(pipe, tr, p, 0, STEPS, 0.0)
    cnt.remove(); [h.remove() for h in hooks]
    assert len(rec) == STEPS; bf.append(rec); log("bf16 traj", pi)

# ---------- A1 loop alignment ----------
def B(blk, a, kw, h):
    a2 = (h,) + tuple(a[1:]) if a else a
    kw2 = dict(kw)
    if not a: kw2["hidden_states"] = h
    o = blk(*a2, **kw2); return (o[0] if isinstance(o, tuple) else o).float()
def cos2(x, y): return (((x * y).sum() ** 2) / ((x * x).sum() * (y * y).sum())).item()
def cos(x, y): return (((x * y).sum()) / (x.norm() * y.norm())).item()
a1 = []
for b in LOOP_BLOCKS:
    keys = [k for k in cap if k[2] == b]; out16 = {}
    Q.set(lambda n: False)
    for k in keys:
        a, kw = to_gpu(cap[k]); h = hs_of(a, kw)
        b1 = B(blks[b], a, kw, h); b2 = B(blks[b], a, kw, b1.to(h.dtype)); out16[k] = (b1.cpu(), b2.cpu())
    Q.set(lambda n, b=b: block_of(n) == b)                                   # only block b INT4
    for k in keys:
        a, kw = to_gpu(cap[k]); h = hs_of(a, kw); hf = h.float()
        b1 = B(blks[b], a, kw, h); b2 = B(blks[b], a, kw, b1.to(h.dtype))
        s1, s2 = (t.cuda() for t in out16[k])
        e = s1 - b1; r4 = b2 - b1; r16 = s2 - s1; rc = b1 - hf
        a1.append({"block": b, "pi": k[0], "step": k[1], "e_norm_rel": (e.norm() / s1.norm()).item(),
                   "cos_e_r4": cos(e, r4), "cos_e_r16": cos(e, r16), "cos_e_rc": cos(e, rc),
                   "cos2_e_r4": cos2(e, r4), "cos2_e_r16": cos2(e, r16), "cos2_e_rc": cos2(e, rc),
                   "cos_r4_r16": cos(r4, r16), "r4_over_e": (r4.norm() / e.norm()).item(), "r16_over_e": (r16.norm() / e.norm()).item(),
                   "rc_over_e": (rc.norm() / e.norm()).item()})
    log("A1 block", b, "cos2 r4/r16/rc:", np.mean([x["cos2_e_r4"] for x in a1 if x["block"] == b]), np.mean([x["cos2_e_r16"] for x in a1 if x["block"] == b]), np.mean([x["cos2_e_rc"] for x in a1 if x["block"] == b]))
res["A1"] = a1
cap.clear(); Q.set(lambda n: False)
S.json(res, "S6_partial_A1")

# ---------- A2 cross-trajectory replay ----------
def replay(inp, adapter=False):
    set_adapter(mods, adapter); a, kw = to_gpu(inp)
    with torch.no_grad(): return vel(tr(*a, **kw)).cpu()
Q.all_int4(); set_adapter(mods, False)
q_traj = []
for pi, p in enumerate(P):
    img, rec = record_run(pipe, tr, p, 0, STEPS, 0.0); q_traj.append(rec); log("int4 traj", pi)
vq_on_bf = [[replay(bf[pi][t]["inp"]) for t in range(STEPS)] for pi in range(NP)]
vqc_on_bf = [[replay(bf[pi][t]["inp"], True) for t in range(STEPS)] for pi in range(NP)]
vqc_on_q = [[replay(q_traj[pi][t]["inp"], True) for t in range(STEPS)] for pi in range(NP)]
set_adapter(mods, False); Q.all_bf16()
v16_on_q = [[replay(q_traj[pi][t]["inp"]) for t in range(STEPS)] for pi in range(NP)]
def ssq(x): return (x ** 2).sum().item()
a2 = {}
for name, v16, vq, vqc in (("bf16_traj", [[bf[pi][t]["v"] for t in range(STEPS)] for pi in range(NP)], vq_on_bf, vqc_on_bf),
                           ("int4_traj", v16_on_q, [[q_traj[pi][t]["v"] for t in range(STEPS)] for pi in range(NP)], vqc_on_q)):
    rows = []
    for t in range(STEPS):
        e_q = sum(ssq(vq[pi][t] - v16[pi][t]) for pi in range(NP)); e_c = sum(ssq(vqc[pi][t] - v16[pi][t]) for pi in range(NP))
        n16 = sum(ssq(v16[pi][t]) for pi in range(NP))
        corr = [vqc[pi][t] - vq[pi][t] for pi in range(NP)]; err = [v16[pi][t] - vq[pi][t] for pi in range(NP)]
        rows.append({"t": t, "rel_int4": (e_q / n16) ** .5, "rel_adapter": (e_c / n16) ** .5, "recovery_sq": 1 - e_c / e_q,
                     "corr_err_cos": float(np.mean([cos(c, e) for c, e in zip(corr, err)])),
                     "corr_over_err": float(np.mean([(c.norm() / e.norm()).item() for c, e in zip(corr, err)]))})
    a2[name] = rows; log("A2", name, [round(r["recovery_sq"], 3) for r in rows])
res["A2"] = a2; S.json(res, "S6_partial_A2")
del q_traj, vq_on_bf, vqc_on_bf, vqc_on_q, v16_on_q

# ---------- A3 protection: output error on replay (BF16 inputs), 4 prompts ----------
NR = min(NP, 4)
def replay_err(pred):
    Q.set(pred); set_adapter(mods, False); num = den = 0.0; per = np.zeros(STEPS)
    for pi in range(NR):
        for t in range(STEPS):
            v = replay(bf[pi][t]["inp"]); v16 = bf[pi][t]["v"]; num += ssq(v - v16); den += ssq(v16)
    return (num / den) ** .5
def frac(pred): return sum(Q.nparams[n] for n in Q.lin if pred(n)) / tot
nb = lambda n: block_of(n) < 0
CFG = {"all_int4": lambda n: True, "nonblock_bf16": lambda n: not nb(n),
       "except_block0": lambda n: block_of(n) != 0, "except_block27": lambda n: block_of(n) != 27,
       "except_blocks0_27": lambda n: block_of(n) not in (0, 27),
       "nonblock_and_block0_bf16": lambda n: (not nb(n)) and block_of(n) != 0}
for ty in res["types"]:
    CFG[f"protect_type:{ty}"] = (lambda n, ty=ty: not (block_of(n) >= 0 and type_of(n) == ty))
GROUPS = sorted({n.split(".")[0] if not n.startswith("text_fusion") else ".".join(n.split(".")[:2]) for n in res["nonblock_linears"]})
res["nonblock_groups"] = GROUPS
for g in GROUPS:
    CFG[f"nonblock_only_int4:{g}"] = (lambda m, g=g: nb(m) and (m == g or m.startswith(g + ".")))
CFG["nonblock_bf16_except_projector"] = lambda n: (not nb(n)) or n.startswith("text_fusion.projector")
CFG["projector_bf16_only"] = lambda n: not n.startswith("text_fusion.projector")
a3 = {}
for k, pr in CFG.items():
    e = replay_err(pr); a3[k] = {"rel_err": e, "int4_param_frac": frac(pr)}; log("A3", k, round(e, 4), round(frac(pr), 4))
res["A3"] = a3; S.json(res, "S6_partial_A3")

# ---------- A3 LPIPS for fixed configs (24 pairs) ----------
refs, s4l = s4_refs(NLP); del bf; pairs = PAIRS24[:NLP]
protect_cands = {k: v["rel_err"] for k, v in a3.items() if k.startswith("protect_type:")}
best_type = min(protect_cands, key=protect_cands.get) if protect_cands else None
LP_CFGS = ["all_int4", "nonblock_bf16", "projector_bf16_only", "except_block0"] + ([best_type] if best_type else [])
res["lpips_cfgs"] = LP_CFGS; L = {}
for name in LP_CFGS:
    Q.set(CFG[name]); set_adapter(mods, False); vals = []
    for i, (p, s) in enumerate(pairs):
        img = gen(pipe, p, s, STEPS, 0.0)
        with torch.no_grad(): vals.append(lp(to_t(img), to_t(refs[i])).item())
        if name == "all_int4" and i == 0: assert abs(vals[0] - s4l["int4"][0]) < 1e-3, f"INT4 not reproducing S4: {vals[0]} vs {s4l['int4'][0]}"
        if i < 2: img.resize((384, 384)).save(f"{OUT}/s6_{name.replace(':','_')}_{i}.jpg")
    L[name] = vals; log("LPIPS", name, float(np.mean(vals)))
    res["LPIPS"] = L; S.json(res, "S6_partial_lpips")
base = L["all_int4"]; res["paired_vs_int4"] = {k: dict(zip(("mean", "lo", "hi"), boot(v, base))) for k, v in L.items() if k != "all_int4"}
res["int4_matches_s4_max_abs"] = float(np.max(np.abs(np.array(base) - np.array(s4l["int4"][:NLP]))))
log("paired", res["paired_vs_int4"], "S4 max|d|", res["int4_matches_s4_max_abs"])
S.json(res, "S6_diag"); S.folder(); log("done")
