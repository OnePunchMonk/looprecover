# looprecover

Can repeating (or correcting) a quantized transformer block recover what INT4 quantization removes?
Tested on Krea 2 (12B DiT), Raw and Turbo checkpoints. Short answer: **no evidence for looping. Most of the simulated-INT4 loss sits in a few conditioning layers (5% of weights); keeping those at INT8 beats any correction we trained, and retraining the correction on that corrected baseline gains nothing measurable.**

![experiment arc](docs/diagrams/01-experiment-arc.png)

## What was tested

| Stage | Question | Result |
|---|---|---|
| S1 | Where does INT4 hurt? (per-block error `E_l`) | Error grows with depth (Turbo INT4: 0.124 at block 0, 0.641 at block 25), but it is accumulated drift |
| S2 | Does repeating blocks 21-26 help? | No. Raw LPIPS 0.195 -> 0.560 (a=1.0), 0.249 (a=0.5). Isolated per-block INT4 damage is flat |
| S3 | Does a rank-32 learned correction help? | Raw: output error 0.088 -> 0.048, LPIPS 0.195 -> 0.165. Turbo (4 prompts) looked worse, 0.297 -> 0.341 |
| S4 | Was the Turbo loss real? (24 pairs) | No. LPIPS 0.337 -> 0.326, paired delta -0.011 +- 0.010 (SEM): inside noise |
| S5 | Does a gated loop beat a matched no-loop control? | No. INT4 0.3368, loop 0.3354, rescale 0.3329; all 95% CIs cross zero |
| S6 | Why does looping fail? (BF16 control) Where is the damage? | BF16 repeat and INT4 repeat point the same way (cos 0.99), both nearly orthogonal to the block error (cos^2 < 1%). Keeping non-block Linears (5.2% of weights) in BF16: LPIPS 0.337 -> 0.226 |
| S7 | Closed-form per-timestep affine velocity calibration | Explains 2-3% of held-out squared error; LPIPS +0.0004 (scale), -0.0026 (scale+bias). No help. Channel-wise LPIPS not run |
| S8 | Raw, 24 pairs, all-INT4 baseline | Adapter LPIPS 0.317 -> 0.275 (-0.042 [-0.082, -0.005], 14/24). Guidance doubles error, adapter recovery ~30% with or without guidance |
| S9 | Which non-block group matters? Is INT8 enough? Does the old adapter still help? | Non-block INT8 (4.21 bits) LPIPS 0.234 vs BF16 0.226. Text path and timestep path carry the damage, image in/out does not. Old adapter on the corrected baseline is worse (+0.034 [+0.011, +0.054]) |
| S10 | Retrain the rank-32 correction on blocks INT4 / non-block INT8 | LPIPS 0.2341 -> 0.2303, -0.0038 [-0.028, +0.021], 13/24; replay error -4%. Below the 0.010 stop bar, so the correction line stops |
| S11 | Which non-block group matters? (replay, 4 prompts) | Restoring `text_fusion.projector` (12 weights) 0.1726 -> 0.1436, `time_embed` 0.163, `img_in` 0.164, the rest ~0.171; no single group restores the gap (all non-block BF16: 0.1239) |

![variants](docs/diagrams/02-variants.png)

## Headline numbers

Turbo, 24 prompt-seed pairs, LPIPS to the BF16 image (lower is better), single seed:

| Condition | LPIPS | Delta vs INT4 (95% CI, prompt-clustered bootstrap) |
|---|---|---|
| INT4 | 0.3368 | |
| Gated loop (24 params, blocks 11-13) | 0.3354 | -0.0014 [-0.0063, +0.0035] |
| Rescale control (no second pass) | 0.3329 | -0.0039 [-0.0100, +0.0018] |
| Rank-32 correction (from S3) | 0.3259 | -0.0109 [-0.0328, +0.0087] |

Loop vs rescale: +0.0025 [-0.0026, +0.0078]. Pre-registered rule verdict: **inconclusive**.
S5 diagnostic (oracle scalar on cached states): the loop direction explains about 0.7% of local block error (cos^2 0.007-0.008), the rescale direction 1.0-1.6%.

Raw, S3 (2 prompts for LPIPS, held-out output error):

| Condition | Output error | LPIPS |
|---|---|---|
| INT4 | 0.088 | 0.195 |
| + SVD-init correction, no training | 0.086 | 0.175 |
| + trained correction | 0.048 | 0.165 |
| INT8 (reference) | 0.009 | 0.057 |

Raw-trained correction applied to Turbo: output error 0.105, LPIPS 0.306 (no gain).

## Where the damage is (S6, S9)

Turbo, 24 pairs, LPIPS to BF16, single seed, A100 80GB (Modal). "Non-block" = every Linear outside the 28 transformer blocks (text path, timestep path, image in/out), 5.2% of the weights.

| Configuration | Nominal bits | LPIPS | Delta vs INT4 (95% CI) | Pairs improved |
|---|---|---|---|---|
| All INT4 | 4.00 | 0.337 | | |
| Blocks BF16, non-block INT4 | | 0.314 | -0.023 [-0.046, -0.001] | 14/24 |
| Blocks INT4, non-block BF16 | 4.62 | 0.226 | -0.111 [-0.152, -0.076] | 24/24 |
| Blocks INT4, non-block INT8 | 4.21 | 0.234 | -0.103 [-0.146, -0.063] | 23/24 |
| Restore text path only (BF16) | 4.37 | 0.263 | -0.074 [-0.116, -0.035] | 20/24 |
| Restore timestep path only (BF16) | 4.25 | 0.299 | -0.038 [-0.058, -0.021] | 21/24 |
| Restore image in/out only | 4.00 | 0.335 | -0.001 [-0.007, +0.004] | 14/24 |
| `text_fusion.projector` (12 weights) at INT8 | 4.00 | 0.274 | -0.063 [-0.112, -0.017] | 20/24 |
| Non-block BF16 + old S3 adapter | 4.62 | 0.260 | -0.077 vs INT4; **+0.034 [+0.011, +0.054] vs non-block BF16** | 18/24 |

Block and non-block damage is not additive in LPIPS. Retraining the correction on the corrected baseline (S10) gives -0.004 [-0.028, +0.021]. The old adapter was trained while non-block layers were INT4, so it appears to have patched that damage. Nominal bits exclude quantization metadata.

## Still to run

| Run | Question | State | Est. cost |
|---|---|---|---|
| S12 | Does the Raw/Turbo asymmetry survive a corrected baseline? (INT4 vs non-block INT8, +/- adapter, 24 pairs) | In progress | ~$2 (+$2 if Raw is retrained) |
| Stronger quantizer | Does "keep non-block layers at INT8" still matter on top of a calibrated quantizer (GPTQ-style)? | In progress | ~$3 |
| Real kernels | SVDQuant / nunchaku, real memory and speed | Not scheduled | unknown |
| Robustness | More seeds, CLIP-style metric, a second model family | Not scheduled | unknown |

Launch pattern: `SCRIPT=<script>.py modal run --detach scripts/modal_run.py` (spawn mode, survives a closed terminal). `WAIT=1` streams logs, `SMOKE=1` runs a tiny version, `RESUME=1` reuses saved partials (S8, S9, S10).

## Caveats

- INT4 is simulated (fake-quant, RTN, group size 64). No SVDQuant / ConvRot / DiTAS baseline, no real INT4 kernels, no memory or speed measurement.
- The all-INT4 baseline quantizes embedding, timestep and text-fusion layers. Real quantizers may already keep those at higher precision; we did not check, so "5% at INT8" is not shown to be new.
- Turbo and Raw (S8) conclusions use 24 pairs; Raw LPIPS in S2/S3 uses 2 prompts. Single seed throughout.
- One gate design was tested (24 parameters, scalar per block and step). It does not rule out other gates.
- The correction in S3 is an additive low-rank residual, not a recurrent block.

## Layout

```
scripts/   s1_sensitivity.py  s2_loop.py  s3_correct.py  s4_diag.py  s5_gated.py  modal_s4.py  modal_s5.py
           lr_common.py  s6_diag.py  s7_affine.py  s8_raw24.py  s9_cond.py  s10_retrain.py  modal_run.py
results/   s1..s10 JSON outputs (per-block error, LPIPS, per-timestep metrics, gate tables, CIs)
docs/diagrams/  Excalidraw sources and PNG renders
docs/samples/   small JPEG samples (BF16 / INT4 / corrected), 384 px
```

Scripts are single-file `uv` scripts (PEP 723 header). GPU runs used one A100 80GB via Hugging Face Jobs (S1-S3) and Modal (S4-S9):
`hf jobs uv run --flavor a100-large --secrets HF_TOKEN scripts/s1_sensitivity.py` or `modal run scripts/modal_s5.py`.
S4 and S5 read BF16 reference images and S3 adapters from a private HF dataset repo; point `RESULT_REPO` at your own.

## Related work

SVDQuant (low-rank branch for 4-bit diffusion models), ConvRot, DiTAS. Not reproduced or compared here.

## License note

Model weights are under the Krea 2 Community License. Check it before redistributing generated images.
