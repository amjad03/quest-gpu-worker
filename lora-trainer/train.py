"""Quest Studio LoRA trainer - runs on a RunPod Pod (not serverless).

Env: CHARACTER_ID, TRIGGER, STEPS, MAX_MINUTES, RUNPOD_API_KEY (to self-terminate), RUNPOD_POD_ID (set by RunPod).
Dataset: /runpod-volume/inbox/lora/<CHARACTER_ID>/{n.png, n.txt captions}
Output:  /runpod-volume/models/loras/<CHARACTER_ID>.safetensors
Status:  /runpod-volume/lora-status/<CHARACTER_ID>.json  {state, progress, step, error}
Uses ostris/ai-toolkit. ARCH=sdxl (default: anime LoRA on Animagine XL 4.0) or ARCH=flux. DRY_RUN=1 simulates training on CPU.
The app also terminates the pod and enforces the hard timeout; self-terminate is belt and braces.
"""
import json, os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

VOL = Path(os.environ.get("VOLUME_DIR", "/runpod-volume"))
CID = os.environ["CHARACTER_ID"]
TRIGGER = os.environ.get("TRIGGER", "qs_char")
STEPS = int(os.environ.get("STEPS", "1500"))
MAX_MIN = int(os.environ.get("MAX_MINUTES", "60"))
DRY = os.environ.get("DRY_RUN") == "1"
DATA = VOL / "inbox" / "lora" / CID
OUT = VOL / "models" / "loras" / f"{CID}.safetensors"
STATUS = VOL / "lora-status" / f"{CID}.json"
LOG = VOL / "lora-status" / f"{CID}.log"
ARCH = os.environ.get("ARCH", "sdxl")
BASE_MODEL = os.environ.get("BASE_MODEL", str(VOL / "models" / "checkpoints" / ("animagine-xl-4.0-opt.safetensors" if ARCH == "sdxl" else "flux1-dev-fp8.safetensors")))


def status(state, progress=0.0, step=0, error=None):
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps({"state": state, "progress": round(progress, 4), "step": step, **({"error": error} if error else {})}))
    tmp.replace(STATUS)


def self_terminate():
    pod, key = os.environ.get("RUNPOD_POD_ID"), os.environ.get("RUNPOD_API_KEY")
    if not pod or not key or DRY:
        return
    req = urllib.request.Request(f"https://api.runpod.io/v2/pods/{pod}", method="DELETE", headers={"Authorization": f"Bearer {key}"})
    try:
        urllib.request.urlopen(req, timeout=30)
    except Exception as e:  # app-side killer will catch it
        print("self-terminate failed", e, file=sys.stderr)


def config(work):
    xl = ARCH == "sdxl"
    sched = "ddpm" if xl else "flowmatch"
    return {"job": "extension", "config": {"name": CID, "process": [{
        "type": "sd_trainer", "training_folder": str(work), "device": "cuda:0", "trigger_word": TRIGGER,
        "network": {"type": "lora", "linear": 32 if xl else 16, "linear_alpha": 16},
        "save": {"dtype": "float16", "save_every": STEPS, "max_step_saves_to_keep": 1},
        "datasets": [{"folder_path": str(DATA), "caption_ext": "txt", "caption_dropout_rate": 0.05, "resolution": [768, 1024] if xl else [512, 768, 1024], "cache_latents_to_disk": True}],
        "train": {"batch_size": 1, "steps": STEPS, "gradient_accumulation_steps": 1, "train_unet": True, "train_text_encoder": False, "gradient_checkpointing": True, "noise_scheduler": sched, "optimizer": "adamw8bit", "lr": 1e-4, "dtype": "bf16"},
        "model": {"name_or_path": BASE_MODEL, "is_xl": True} if xl else {"name_or_path": BASE_MODEL, "is_flux": True, "quantize": True},
        "sample": {"sampler": sched, "sample_every": STEPS + 1, "prompts": [], "width": 1024, "height": 1024, "neg": "", "seed": 42, "walk_seed": False, "guidance_scale": 6 if xl else 4, "sample_steps": 20},
    }]}}


def train():
    imgs = [p for p in DATA.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")] if DATA.exists() else []
    if not DRY and len(imgs) < 3:
        raise RuntimeError(f"need at least 3 images, found {len(imgs)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if DRY:
        for i in range(1, 6):
            time.sleep(0.2); status("training", i / 5, int(STEPS * i / 5))
        OUT.write_bytes(b"dry-run lora")
        return
    work = Path("/workspace/lora-out"); work.mkdir(parents=True, exist_ok=True)
    cfg = work / "config.json"; cfg.write_text(json.dumps(config(work)))
    p = subprocess.Popen([sys.executable, "/ai-toolkit/run.py", str(cfg)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    deadline = time.time() + MAX_MIN * 60
    pat = re.compile(r"(\d+)/" + str(STEPS))
    last = 0.0
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG, "w")
    tail = []
    for line in p.stdout:  # type: ignore[union-attr]
        sys.stdout.write(line); log.write(line); log.flush()
        tail = (tail + [line])[-40:]
        m = pat.search(line)
        if m and time.time() - last > 10:
            last = time.time(); step = int(m.group(1)); status("training", step / STEPS, step)
        if time.time() > deadline:
            p.kill(); raise RuntimeError(f"hard timeout {MAX_MIN} min")
    if p.wait() != 0:
        raise RuntimeError(f"ai-toolkit exited {p.returncode}: " + "".join(tail)[-1200:])
    found = sorted(work.rglob("*.safetensors"), key=lambda f: f.stat().st_mtime)
    if not found:
        raise RuntimeError("no LoRA file produced")
    shutil.copy(found[-1], OUT)


if __name__ == "__main__":
    status("starting")
    try:
        train(); status("done", 1.0, STEPS)
    except Exception as e:
        status("failed", error=str(e)[-500:])
    finally:
        self_terminate()
