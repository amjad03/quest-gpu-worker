# RTX 5090 (Blackwell) needs CUDA 12.8+ builds of PyTorch.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI /comfyui && pip install --no-cache-dir -r /comfyui/requirements.txt
# Custom nodes: LTX video, Wan, video helper (output mp4)
RUN cd /comfyui/custom_nodes && \
    git clone --depth 1 https://github.com/Lightricks/ComfyUI-LTXVideo && \
    git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite && \
    git clone --depth 1 https://github.com/city96/ComfyUI-GGUF && \
    git clone --depth 1 https://github.com/Fannovel16/ComfyUI-Frame-Interpolation && \
    pip install --no-cache-dir -r ComfyUI-Frame-Interpolation/requirements-no-cupy.txt && \
    for d in */; do [ -f "$d/requirements.txt" ] && pip install --no-cache-dir -r "$d/requirements.txt" || true; done
RUN pip install --no-cache-dir runpod && pip uninstall -y triton  # comfy_kitchen triton backend crashes with torch 2.7; ComfyUI falls back without it
WORKDIR /worker
COPY handler.py extra_model_paths.yaml ./
COPY workflows ./workflows
# Weights live on the network volume (/runpod-volume/models). Never downloaded at boot.
CMD ["python", "-u", "handler.py"]
