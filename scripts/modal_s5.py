"""Run the S5 gated looping (s5_gated.py) on Modal. GPU spend: ~25-30 min A100-80GB.
    modal run modal_s5.py            # full run (24 pairs)
    SMOKE=1 modal run modal_s5.py    # 2-prompt smoke
Results upload to HF dataset repo (partial JSON after phase 2b, final after phase 3)."""
import os, subprocess
from pathlib import Path
import modal

app = modal.App("looprecover-s5")
hf_cache = modal.Volume.from_name("looprecover-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch", "torchvision", "transformers", "accelerate", "sentencepiece", "protobuf",
                 "huggingface_hub", "pillow", "lpips", "numpy",
                 "diffusers @ git+https://github.com/huggingface/diffusers")
    .env({"HF_HOME": "/hf"})
    .add_local_file(str(Path(__file__).parent / "s5_gated.py"), "/root/s5_gated.py")
)

@app.function(image=image, gpu="A100-80GB", memory=98304, timeout=7200,
              volumes={"/hf": hf_cache}, secrets=[modal.Secret.from_name("huggingface")])
def run(smoke: bool = False):
    env = dict(os.environ)
    tok = env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN") or env.get("HUGGINGFACE_TOKEN")
    assert tok, "no HF token in the 'huggingface' Modal secret"
    env["HF_TOKEN"] = tok
    if smoke: env["SMOKE"] = "1"
    try:
        subprocess.run(["python", "/root/s5_gated.py"], check=True, env=env)
    finally:
        hf_cache.commit()

@app.local_entrypoint()
def main():
    run.remote(smoke=os.environ.get("SMOKE") == "1")
