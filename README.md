# gpu-worker (RunPod Serverless)

One image, job `type` + `workflow` pick the ComfyUI workflow. Contract: see `handler.py` docstring and `packages/providers/src/runpod.ts` (`WorkerOutput`).

## Local test (CPU, no GPU)
    DRY_RUN=1 python3 test_handler.py

## Build + push
    docker build --platform linux/amd64 -t <dockerhub-user>/quest-gpu-worker:0.1 .
    docker push <dockerhub-user>/quest-gpu-worker:0.1

## RunPod setup
1. Storage > Network Volume (e.g. 150 GB) in a datacenter that has RTX 5090. Note volume id + datacenter.
2. Start a cheap pod with that volume, run `scripts/setup_volume.sh`, terminate the pod.
3. Export workflows (see `workflows/README.md`), rebuild image.
4. Serverless > New Endpoint: your image, GPU RTX 5090 (H100 optional), Active workers 0, Max workers 3, Flex, attach the network volume, idle timeout 5s, execution timeout 900s.
5. Settings > S3 API Keys: create key. S3 endpoint is `https://s3api-<datacenter>.runpod.io`.
6. Fill `.env`: RUNPOD_API_KEY, RUNPOD_ENDPOINT_ID, RUNPOD_VOLUME_ID, RUNPOD_VOLUME_S3_ENDPOINT, RUNPOD_VOLUME_S3_ACCESS_KEY, RUNPOD_VOLUME_S3_SECRET.
