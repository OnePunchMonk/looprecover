"""Generic Modal launcher for s6_diag.py / s7_affine.py / s8_raw24.py (A100-80GB).
    SCRIPT=s6_diag.py modal run modal_run.py          # full
    SMOKE=1 SCRIPT=s6_diag.py modal run modal_run.py  # tiny smoke"""
import os, subprocess
from pathlib import Path
import modal

SCRIPT = os.environ.get("SCRIPT", "s6_diag.py")
app = modal.App("looprecover-" + SCRIPT.split("_")[0])
hf_cache = modal.Volume.from_name("looprecover-hf-cache", create_if_missing=True)
here = Path(__file__).parent
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("git")
    .pip_install("torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf",
                 "huggingface_hub", "pillow", "lpips", "numpy", "diffusers @ git+https://github.com/huggingface/diffusers")
    .env({"HF_HOME": "/hf"})
    .add_local_file(str(here / "lr_common.py"), "/root/lr_common.py")
    .add_local_file(str(here / SCRIPT), f"/root/{SCRIPT}")
)

@app.function(image=image, gpu="A100-80GB", memory=98304, timeout=10800,
              volumes={"/hf": hf_cache}, secrets=[modal.Secret.from_name("huggingface")])
def run(script: str, smoke: bool = False, resume: bool = False):
    env = dict(os.environ)
    tok = env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN") or env.get("HUGGINGFACE_TOKEN")
    assert tok, "no HF token in the 'huggingface' Modal secret"
    env["HF_TOKEN"] = tok
    if smoke: env["SMOKE"] = "1"
    if resume: env["RESUME"] = "1"
    try: subprocess.run(["python", f"/root/{script}"], check=True, env=env)
    finally: hf_cache.commit()

@app.local_entrypoint()
def main():
    if os.environ.get("WAIT") == "1":
        run.remote(SCRIPT, smoke=os.environ.get("SMOKE") == "1", resume=os.environ.get("RESUME") == "1"); return
    c = run.spawn(SCRIPT, smoke=os.environ.get("SMOKE") == "1", resume=os.environ.get("RESUME") == "1")
    print("spawned", c.object_id, flush=True)
