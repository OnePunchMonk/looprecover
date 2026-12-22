# looprecover

Can repeating (or correcting) a quantized transformer block recover what INT4 quantization removes?
Tested on Krea 2 (12B DiT), Raw and Turbo checkpoints. Short answer: **no evidence for looping; a plain learned correction helps on Raw.**

![experiment arc](docs/diagrams/01-experiment-arc.png)

## What was tested

| Stage | Question | Result |
|---|---|---|
| S1 | Where does INT4 hurt? (per-block error `E_l`) | Error grows with depth (Turbo INT4: 0.124 at block 0, 0.641 at block 25), but it is accumulated drift |
| S2 | Does repeating blocks 21-26 help? | No. Raw LPIPS 0.195 -> 0.560 (a=1.0), 0.249 (a=0.5). Isolated per-block INT4 damage is flat |
| S3 | Does a rank-32 learned correction help? | Raw: output error 0.088 -> 0.048, LPIPS 0.195 -> 0.165. Turbo (4 prompts) looked worse, 0.297 -> 0.341 |
| S4 | Was the Turbo loss real? (24 pairs) | No. LPIPS 0.337 -> 0.326, paired delta -0.011 +- 0.010 (SEM): inside noise |
| S5 | Does a gated loop beat a matched no-loop control? | No. INT4 0.3368, loop 0.3354, rescale 0.3329; all 95% CIs cross zero |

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

## Caveats

- INT4 is simulated (fake-quant, RTN, group size 64). No SVDQuant / ConvRot / DiTAS baseline, no real INT4 kernels, no memory or speed measurement.
- Turbo conclusions use 24 pairs; Raw LPIPS uses 2 prompts. Single seed throughout.
- One gate design was tested (24 parameters, scalar per block and step). It does not rule out other gates.
- The correction in S3 is an additive low-rank residual, not a recurrent block.

## Layout

```
scripts/   s1_sensitivity.py  s2_loop.py  s3_correct.py  s4_diag.py  s5_gated.py  modal_s4.py  modal_s5.py
results/   s1..s5 JSON outputs (per-block error, LPIPS, per-timestep metrics, gate tables, CIs)
docs/diagrams/  Excalidraw sources and PNG renders
docs/samples/   small JPEG samples (BF16 / INT4 / corrected), 384 px
```

Scripts are single-file `uv` scripts (PEP 723 header). GPU runs used one A100 80GB via Hugging Face Jobs (S1-S3) and Modal (S4-S5):
`hf jobs uv run --flavor a100-large --secrets HF_TOKEN scripts/s1_sensitivity.py` or `modal run scripts/modal_s5.py`.
S4 and S5 read BF16 reference images and S3 adapters from a private HF dataset repo; point `RESULT_REPO` at your own.

## Related work

SVDQuant (low-rank branch for 4-bit diffusion models), ConvRot, DiTAS. Not reproduced or compared here.

## License note

Model weights are under the Krea 2 Community License. Check it before redistributing generated images.
