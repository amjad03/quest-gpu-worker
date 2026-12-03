#!/usr/bin/env bash
# One-time volume upgrade (D44): remove LTX-2 (+ its Gemma encoder) and Animagine, add Qwen-Image-Edit-2509 (GGUF Q5) + Lightning,
# Wan 2.2 I2V A14B (GGUF Q5, high+low) + lightx2v 4-step LoRAs, and the anime upscaler. Files are picked by pattern and saved
# under fixed names where workflows hard-code them. Stops downloading (does not fail) if the 80 GB volume would overflow.
set -euo pipefail
exec > /runpod-volume/setup.log 2>&1
trap 'echo "FAILED line $LINENO" > /runpod-volume/setup-failed.txt' ERR
M=/runpod-volume/models
mkdir -p $M/{diffusion_models,text_encoders,vae,loras,upscale_models}
echo "== before"; du -sh $M/* || true
rm -fv $M/checkpoints/ltx-2-19b-distilled-fp8.safetensors $M/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors $M/checkpoints/animagine-xl-4.0-opt.safetensors
rm -fv $M/latent_upscale_models/*ltx* 2>/dev/null || true
pip install -q -U "huggingface_hub[hf_transfer]"
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 - <<'PY'
import os, shutil, subprocess, urllib.request
from huggingface_hub import HfApi, hf_hub_download
M = "/runpod-volume/models"; QUOTA = 80e9; api = HfApi()
def used(): return int(subprocess.check_output(["du", "-sb", "/runpod-volume"]).split()[0])
def fetch(repo, pats, sub, name=None):
    files = [f for f in api.list_repo_tree(repo, recursive=True) if hasattr(f, "size") and all(p.lower() in f.path.lower() for p in pats)]
    if not files: print("NOT FOUND", repo, pats); return
    f = sorted(files, key=lambda x: len(x.path))[0]
    dest = os.path.join(M, sub, name or os.path.basename(f.path))
    if os.path.exists(dest): print("skip", dest); return
    free = QUOTA - used()
    if f.size > free - 1.5e9: print(f"NO SPACE for {f.path} ({f.size/1e9:.1f} GB, free {free/1e9:.1f} GB)"); return
    p = hf_hub_download(repo, f.path, local_dir="/runpod-volume/.hf", token=os.environ.get("HF_TOKEN") or None)
    shutil.move(p, dest); print(f"ok {dest} {f.size/1e9:.2f} GB")
fetch("Comfy-Org/Qwen-Image_ComfyUI", ["text_encoders/qwen_2.5_vl_7b_fp8_scaled"], "text_encoders")
fetch("Comfy-Org/Qwen-Image_ComfyUI", ["vae/qwen_image_vae"], "vae")
fetch("QuantStack/Qwen-Image-Edit-2509-GGUF", ["Q5_K_M", ".gguf"], "diffusion_models")
fetch("lightx2v/Qwen-Image-Lightning", ["edit-2509", "4steps", "bf16", ".safetensors"], "loras")
dst = f"{M}/upscale_models/RealESRGAN_x4plus_anime_6B.pth"
if not os.path.exists(dst): urllib.request.urlretrieve("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", dst); print("ok", dst)
dst2 = f"{M}/upscale_models/RealESRGAN_x2plus.pth"
if not os.path.exists(dst2): urllib.request.urlretrieve("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth", dst2); print("ok", dst2)
fetch("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", ["text_encoders/umt5_xxl_fp8_e4m3fn_scaled"], "text_encoders")
fetch("Comfy-Org/Wan_2.1_ComfyUI_repackaged", ["vae/wan_2.1_vae.safetensors"], "vae")
fetch("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", ["i2v_lightx2v_4steps", "high_noise"], "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors")
fetch("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", ["i2v_lightx2v_4steps", "low_noise"], "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors")
fetch("QuantStack/Wan2.2-I2V-A14B-GGUF", ["highnoise", "q5_k_m", ".gguf"], "diffusion_models")
fetch("QuantStack/Wan2.2-I2V-A14B-GGUF", ["lownoise", "q5_k_m", ".gguf"], "diffusion_models")
PY
rm -rf /runpod-volume/.hf
echo "== after"; du -sh $M/* /runpod-volume; ls -la $M/diffusion_models $M/loras $M/text_encoders $M/vae $M/upscale_models
date > /runpod-volume/setup-done.txt
