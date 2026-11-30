FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 https://github.com/ostris/ai-toolkit /ai-toolkit && cd /ai-toolkit && git submodule update --init --recursive && pip install --no-cache-dir -r requirements.txt
WORKDIR /worker
COPY train.py .
# Base Flux weights come from the network volume (setup_volume.sh). Pod exits after one run.
CMD ["python", "-u", "train.py"]
