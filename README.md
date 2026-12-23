# looprecover

Can repeating (or correcting) a quantized transformer block recover what INT4 quantization removes? Tested on two open text-to-image diffusion transformers, Krea 2 (12.8B, Raw and Turbo) and Ideogram 4.6 dev (9.3B), with simulated weight-only INT4 (round-to-nearest and a GPTQ-style quantizer, group size 64), scored by LPIPS and CLIP against each model's own BF16 render. All runs on one A100 80GB.

**Short answer.**
- **Looping does not recover INT4 loss.** A naive second pass makes images worse, a trained gated loop ties plain INT4. The second-pass update is almost orthogonal to the true block quantization error.
- **Where the damage sits depends on the model.** In Krea 2 it is in the ~5% of weights outside the blocks (text fusion, timestep, input/output layers); keeping them at INT8 takes Turbo from 0.337 to 0.234 LPIPS. Real Krea quantized checkpoints already keep those layers in BF16, so this corrects our baseline rather than adding a technique. In Ideogram 4.6 dev those layers do not matter, the damage is in the blocks.
- **Corrections work where the damage is.** On Ideogram a GPTQ-style quantizer takes block LPIPS from 0.356 to 0.228 and a rank-32 adapter to 0.307; on Krea Turbo the adapter gain is noise.
- **CLIP text score does not move, LPIPS and CLIP-image fidelity do:** the loss is deviation from the BF16 image, not lost prompt alignment (consistent with earlier quantization papers).

Everything is simulated (fake-quant): no real kernels, memory or speed. Single seed except S16 (four seeds). Prior art exists for most individual pieces, see Related work. Write-up with all tables: https://claude.ai/artifact/5UHmRvWxkPHfyizuttTCQ4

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
| S12 | Raw on the corrected baseline (24 pairs, A100-80GB) | Non-block INT8 fixes Raw too: LPIPS 0.317 -> 0.230 (-0.087 [-0.124, -0.050]). Adapter on top: 0.230 -> 0.193, -0.038 [-0.086, +0.021], 15/24, not distinguishable from noise. Turbo's same test was -0.004 |
| S13 | Stronger quantizer: GPTQ-style (Hessian, W4 g64, sequential, blocks only), Turbo, 24 pairs | LPIPS 0.226 (RTN blocks) -> 0.199 (GPTQ blocks), -0.026 [-0.053, +0.002], 18/24. Replay error 0.124 -> 0.101. Simulated, not a kernel; CI touches zero |
| S14 | Second model: Ideogram 4.6 dev (9.3B DiT, 12 steps, no CFG), 24 pairs | Different from Krea. All-INT4 0.358; keeping non-block layers at BF16 or INT8 changes nothing (0.356, -0.002 [-0.025, +0.019]). Blocks BF16 + non-block INT4 gives 0.149. Damage is in the blocks, not the conditioning layers |
| S15 | Ideogram 4.6 dev: does a stronger quantizer or a rank-32 correction recover block damage? (24 pairs) | GPTQ-style blocks 0.356 -> 0.228, -0.128 [-0.200, -0.074], 22/24; replay error 0.310 -> 0.155. Adapter on RTN blocks 0.356 -> 0.307, -0.049 [-0.075, -0.028], 20/24 (replay 0.310 -> 0.195). Both help here, GPTQ far more |
| S16 | 4 seeds x 12 prompts (48 pairs), LPIPS + CLIP image/text, all-INT4 vs blocks-INT4/non-block INT8 | Turbo: LPIPS 0.325 -> 0.252, -0.073 [-0.103, -0.045], same sign in all 4 seeds (-0.035 to -0.112); CLIP-image to BF16 +0.006. Ideogram: -0.001 [-0.014, +0.011], seeds -0.016 to +0.012. CLIP text score unchanged on both (CIs cross 0): the damage is fidelity to BF16, not prompt alignment |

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

## Real quantizers, and what the checkpoints show

Safetensors headers of community Krea 2 quantized checkpoints (ModelsLab SVDQuant-Nunchaku, LAXMAYDAY ConvRot-mixed) keep every non-block layer (`img_in`, `final_layer`, `time_embed`, `text_fusion` incl. the projector) in BF16/F32; integers appear only in blocks. So "keep the ~5% non-block layers at higher precision" is standard practice, not a new result. Our S6-S9 all-INT4 baseline was an unusually harsh stress test, and the corrected baseline is blocks-INT4 / non-block high precision (LPIPS 0.226-0.234 on Turbo). We did not run the third-party nunchaku runtime.

## Still to run

| Run | Question | State | Est. cost |
|---|---|---|---|
| Real kernels | SVDQuant / nunchaku, real memory and speed | Not scheduled (third-party runtime, unreviewed) | unknown |
| Remaining | Ideogram GPTQ + adapter combined, a human/prompt-alignment study beyond CLIP, a third model family | Not scheduled | ~$4-8 |

Launch pattern: `SCRIPT=<script>.py modal run --detach scripts/modal_run.py` (spawn mode, survives a closed terminal). `WAIT=1` streams logs, `SMOKE=1` runs a tiny version, `RESUME=1` reuses saved partials (S8, S9, S10). S12-S16 have no resume, a Modal preemption restarts them.

## Caveats

- INT4 is simulated (fake-quant, RTN, group size 64). No SVDQuant / ConvRot / DiTAS baseline, no real INT4 kernels, no memory or speed measurement.
- The all-INT4 baseline quantizes embedding, timestep and text-fusion layers. Real Krea 2 quantized checkpoints keep those at BF16/F32 (headers checked), so "5% at INT8" is standard practice, not new.
- S14 contradicts the "damage is in the conditioning layers" reading as a general statement: it holds for Krea 2, not for Ideogram 4.6 dev (non-block weights are 3.2% there). Two models, single seed, plain prompts without Ideogram's magic-prompt upsampling.
- S13 and S15 are GPTQ-style simulations (48 calibration samples, fake-quant), not real quantizers or kernels. S15's adapter was trained on the RTN baseline only; GPTQ + adapter was not run.
- S16 uses 4 seeds and a CLIP ViT-L/14 text score, which is weak at detecting small prompt-alignment loss; no human preference check.
- Turbo and Raw (S8) conclusions use 24 pairs; Raw LPIPS in S2/S3 uses 2 prompts. Single seed throughout.
- One gate design was tested (24 parameters, scalar per block and step). It does not rule out other gates.
- The correction in S3 is an additive low-rank residual, not a recurrent block.

## Layout

```
scripts/   s1_sensitivity.py  s2_loop.py  s3_correct.py  s4_diag.py  s5_gated.py  modal_s4.py  modal_s5.py
           lr_common.py  s6_diag.py  s7_affine.py  s8_raw24.py  s9_cond.py  s10_retrain.py  s12_raw_corr.py  s13_gptq.py  s14_ideogram.py  s15_ideogram_fix.py  s16_seeds_clip.py  modal_run.py
results/   s1..s16 JSON outputs (per-block error, LPIPS, per-timestep metrics, gate tables, CIs)
docs/diagrams/  Excalidraw sources and PNG renders
docs/samples/   small JPEG samples (BF16 / INT4 / corrected), 384 px
```

Scripts are single-file `uv` scripts (PEP 723 header). GPU runs used one A100 80GB via Hugging Face Jobs (S1-S3) and Modal (S4-S16):
`hf jobs uv run --flavor a100-large --secrets HF_TOKEN scripts/s1_sensitivity.py` or `modal run scripts/modal_s5.py`.
S4 and S5 read BF16 reference images and S3 adapters from a private HF dataset repo; point `RESULT_REPO` at your own.

## Related work

Not reproduced or compared here; listed so claims are read in context.
- Low-rank compensation of quantized diffusion transformers: SVDQuant (2411.05007), DiTAS (2409.07756), LoRaQ (2604.18117), KroQuant (2607.21446).
- Sensitivity of timestep, conditioning and embedding layers: Qua2SeDiMo (2412.14628), TFMQ-DM (2311.16503), MixDQ (2405.17873), ViDiT-Q (2406.02540), ConvRot (2512.03673).
- Looping and quantization: LoopBit (2612.15928), LoopQ (2605.16343), Quantizing Looped Transformers (2609.30820) quantize models that are already looped; Training-Free Looped Transformers (2605.23872) loops a frozen LLM block and finds naive reapplication usually degrades; TinyLoop (2612.10823) loops DiT blocks to recover pruned depth. We found no study of post-hoc looping to recover quantization loss in a non-looped DiT.
- CLIP versus fidelity under quantization: QLIP (2507.10340), BitsFusion, DGQ (2501.04304), and the Ideogram 4.0 quantization report (2606.12280), which shows CLIP parity with LPIPS separation on a closely related model. Our CLIP result is a replication.

A literature search was done with web search tools in December 2026 (abstracts and snippets, not full papers); absence of a paper is not proof it does not exist.

## License note

Model weights are under the Krea 2 Community License. Check it before redistributing generated images.
