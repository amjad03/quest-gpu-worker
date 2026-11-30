#!/usr/bin/env bash
# Run ONCE on a cheap temporary Runpod pod with the network volume mounted at /runpod-volume.
# Budget set (~70 GB): LTX-2 distilled fp8 (video, t2v/i2v/a2v) + Gemma 3 12B fp8 text encoder + FLUX.1-dev fp8 all-in-one (keyframes).
# Wan 2.2 fallback is optional (set WITH_WAN=1, adds ~22 GB).
set -euo pipefail
trap 'echo "FAILED line $LINENO" > /runpod-volume/setup-failed.txt' ERR
M=/runpod-volume/models
mkdir -p $M/{checkpoints,diffusion_models,text_encoders,vae,loras,upscale_models,latent_upscale_models} /runpod-volume/{inbox,outbox,workflows}
pip install -q -U "huggingface_hub[hf_transfer]"
export HF_HUB_ENABLE_HF_TRANSFER=1
: "${HF_TOKEN:?export HF_TOKEN first (FLUX.1-dev is gated: accept its license on Hugging Face)}"
get() { python3 - "$@" <<'PY'
import os, shutil, sys
from huggingface_hub import hf_hub_download
repo, path, dest = sys.argv[1], sys.argv[2], sys.argv[3]
target = os.path.join(dest, os.path.basename(path))
if os.path.exists(target): print("skip", target); sys.exit(0)
p = hf_hub_download(repo, path, token=os.environ["HF_TOKEN"], local_dir="/runpod-volume/.hf")
os.makedirs(dest, exist_ok=True); shutil.move(p, target); print("ok", target)
PY
}
get Lightricks/LTX-2 ltx-2-19b-distilled-fp8.safetensors $M/checkpoints
get Comfy-Org/ltx-2 split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors $M/text_encoders
get Comfy-Org/flux1-dev flux1-dev-fp8.safetensors $M/checkpoints
# FLUX.1 Kontext (reference-image editing): character master -> views + storyboard frames. Reuses FLUX dev's CLIP/T5/VAE.
# Animagine XL 4.0 (SDXL anime): anime frames + base for per-character anime LoRAs.
get cagliostrolab/animagine-xl-4.0 animagine-xl-4.0-opt.safetensors $M/checkpoints
get Comfy-Org/Flux-1-Kontext-Dev split_files/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors $M/diffusion_models
if [ "${WITH_WAN:-0}" = "1" ]; then
  get Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors $M/diffusion_models
  get Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors $M/text_encoders
  get Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/vae/wan2.2_vae.safetensors $M/vae
fi
rm -rf /runpod-volume/.hf
rm -f /runpod-volume/setup-failed.txt
du -sh $M/* /runpod-volume
date > /runpod-volume/setup-done.txt
echo "Volume ready. Terminate this pod now."
