"""Quest Studio GPU worker - RunPod Serverless handler driving headless ComfyUI.

Input  (job["input"]): type video|image, workflow (ltx-fast, flux, anime = Animagine XL + up to 2 LoRAs, kontext = 1 reference in start_image, kontext2 = + end_image, anime-ref = Animagine + LoRAs redrawing start_image at denoise, qwen-edit = Qwen-Image-Edit-2509 with start_image (scene) + end_image/image3 (character sheets), wan = Wan 2.2 I2V A14B), prompt, negative_prompt, duration, resolution, fps, seed,
                       start_image, end_image, audio (paths under /runpod-volume/inbox), loras, width, height.
Output: media, outbox_path (or b64 when small and no volume), size, duration, seed, thumb_b64, gen_seconds.
DRY_RUN=1 renders a test clip with ffmpeg instead of ComfyUI (CPU, for local handler tests).
"""
import base64, json, os, random, shutil, subprocess, time, urllib.request, uuid
from pathlib import Path

VOLUME = Path(os.environ.get("VOLUME_DIR", "/runpod-volume"))
COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
COMFY_OUT = Path(os.environ.get("COMFY_OUTPUT_DIR", "/comfyui/output"))
# Workflows on the volume override the baked-in copies, so exporting new ones needs no image rebuild.
_VOL_WF = Path(os.environ.get("VOLUME_DIR", "/runpod-volume")) / "workflows"
WORKFLOWS = _VOL_WF if _VOL_WF.is_dir() and any(_VOL_WF.glob("*.json")) else Path(__file__).parent / "workflows"
DRY_RUN = os.environ.get("DRY_RUN") == "1"
B64_LIMIT = int(os.environ.get("B64_LIMIT_BYTES", str(8 * 1024 * 1024)))  # stay under RunPod result size limit
RES = {"540p": (960, 544), "720p": (1280, 704), "1080p": (1920, 1088)}  # LTX needs multiples of 32
COMFY_IN = Path(os.environ.get("COMFY_INPUT_DIR", "/comfyui/input"))


def _req(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(f"{COMFY}{path}", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:  # surface ComfyUI's node_errors instead of a bare "400"
        raise RuntimeError(f"ComfyUI {e.code} on {path}: {e.read().decode(errors='replace')[:1500]}") from None


def wait_comfy(timeout=300, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited with code {proc.returncode}")
        try:
            _req("/system_stats"); return
        except Exception:
            time.sleep(1)
    raise RuntimeError("ComfyUI did not start")


def fill(template, values):
    """Replace "{{KEY}}" placeholders in an exported ComfyUI API-format workflow."""
    s = json.dumps(template)
    for k, v in values.items():
        token = "{{" + k + "}}"
        s = s.replace(f'"{token}"', json.dumps(v)).replace(token, str(v).replace('"', '\\"'))
    return json.loads(s)


def bypass_unused_loras(graph):
    """Drop LoRA loader nodes whose lora is 'none.safetensors', rewiring their consumers to the loader inputs."""
    passthrough = {"LoraLoader": {0: "model", 1: "clip"}, "LoraLoaderModelOnly": {0: "model"}}
    dead = {nid: n for nid, n in graph.items() if n.get("class_type") in passthrough and str(n["inputs"].get("lora_name", "")).startswith("none")}
    changed = True
    while changed:  # resolve chains of bypassed loaders
        changed = False
        for n in graph.values():
            for k, v in n.get("inputs", {}).items():
                if isinstance(v, list) and len(v) == 2 and str(v[0]) in dead:
                    src = dead[str(v[0])]
                    n["inputs"][k] = src["inputs"][passthrough[src["class_type"]][v[1]]]
                    changed = True
    for nid in dead:
        graph.pop(nid, None)
    return graph


def build_values(inp, job_id):
    w, h = (inp.get("width"), inp.get("height")) if inp.get("type") == "image" else RES.get(inp.get("resolution", "720p"), RES["720p"])
    fps = int(inp.get("fps", 24))
    frames = int(round(float(inp.get("duration", 5)) * fps / 8) * 8 + 1)  # LTX/Wan want 8n+1 frames
    loras = inp.get("loras") or []
    def to_input(src):  # LoadImage only reads ComfyUI's input dir
        if not src or not Path(src).is_file():
            return src or ""
        COMFY_IN.mkdir(parents=True, exist_ok=True)
        dst = COMFY_IN / f"{job_id}_{Path(src).parent.name}_{Path(src).name}"
        shutil.copy(src, dst)
        return dst.name
    start, end, img3 = to_input(inp.get("start_image")), to_input(inp.get("end_image")), to_input(inp.get("image3"))
    wan_w, wan_h = {"480p": (832, 480), "540p": (960, 544), "720p": (1280, 720)}.get(inp.get("resolution", "480p"), (832, 480))
    return {
        "PROMPT": inp.get("prompt", ""), "NEGATIVE": inp.get("negative_prompt", ""), "SEED": int(inp.get("seed") or random.randint(0, 2**31)),
        "WIDTH": w, "HEIGHT": h, "FPS": fps, "FRAMES": frames, "START_IMAGE": start, "END_IMAGE": end,
        "AUDIO": inp.get("audio") or "", "LORA": loras[0]["path"] if loras else "none.safetensors", "LORA_WEIGHT": loras[0]["weight"] if loras else 0.0,
        "LORA2": loras[1]["path"] if len(loras) > 1 else "none.safetensors", "LORA2_WEIGHT": loras[1]["weight"] if len(loras) > 1 else 0.0,
        # Two-character frames (anime2): per-character prompts; each side's repaint mask covers ~56% of the width.
        "PROMPT_A": inp.get("prompt_a") or inp.get("prompt", ""), "PROMPT_B": inp.get("prompt_b") or inp.get("prompt", ""),
        "MASK_W": int(round((w or 0) * 0.56 / 8) * 8), "MASK_X": int((w or 0) - round((w or 0) * 0.56 / 8) * 8),
        "DENOISE": float(inp.get("denoise") if inp.get("denoise") is not None else 0.6),
        "IMAGE3": img3, "WAN_W": wan_w, "WAN_H": wan_h, "OUT_W": 1920 if wan_h >= 720 else wan_w * 2, "OUT_H": 1080 if wan_h >= 720 else wan_h * 2, "WAN_FRAMES": int(round(float(inp.get("duration", 5)) * 16 / 4) * 4 + 1),
        "QWEN_EDIT_UNET": model_file("diffusion_models", "qwen", "edit", "2509"), "QWEN_LIGHTNING": model_file("loras", "qwen", "edit", "lightning"),
        "WAN_HIGH": model_file("diffusion_models", "i2v", "high"), "WAN_LOW": model_file("diffusion_models", "i2v", "low"),
        "PREFIX": f"qs_{job_id}",
    }


def find_workflow(name):
    """Volume copy first (hot fixes without a rebuild), then the baked-in one."""
    for d in (_VOL_WF, Path(__file__).parent / "workflows"):
        if (d / f"{name}.json").is_file():
            return d / f"{name}.json"
    return None


def model_file(sub, *patterns):
    """First model file under /runpod-volume/models/<sub> matching all patterns (case-insensitive), so exact upstream names don't matter."""
    d = VOLUME / "models" / sub
    for f in sorted(d.glob("*")) if d.is_dir() else []:
        if all(p.lower() in f.name.lower() for p in patterns):
            return f.name
    return ""


def run_comfy(inp, job_id):
    wf = inp.get("workflow", "ltx-fast")
    if wf == "qwen-edit":  # one variant per number of reference images (start_image + end_image + image3)
        name = f"qwen-edit{1 + bool(inp.get('end_image')) + bool(inp.get('image3'))}"
    else:
        name = wf + ("-" + inp["mode"] if inp.get("type") == "video" and inp.get("mode") in ("i2v", "a2v") else "")
    path = find_workflow(name) or find_workflow(wf)
    if not path:
        raise FileNotFoundError(f"workflow {path.name} missing - export it from ComfyUI (see workflows/README.md)")
    vals = build_values(inp, job_id)
    prompt_id = _req("/prompt", {"prompt": bypass_unused_loras(fill(json.loads(path.read_text()), vals))})["prompt_id"]
    while True:
        hist = _req(f"/history/{prompt_id}").get(prompt_id)
        if hist and hist.get("status", {}).get("completed"):
            break
        if hist and hist.get("status", {}).get("status_str") == "error":
            raise RuntimeError(json.dumps(hist["status"].get("messages", []))[-500:])
        time.sleep(1)
    files = [f for node in hist["outputs"].values() for key in ("gifs", "videos", "images") for f in node.get(key, [])]
    if not files:
        raise RuntimeError("workflow produced no output")
    f = files[-1]
    return COMFY_OUT / f.get("subfolder", "") / f["filename"], vals["SEED"]


def run_dry(inp, job_id, tmp):
    seed = int(inp.get("seed") or 1)
    if inp.get("type") == "image":
        out = tmp / f"{job_id}.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={inp.get('width', 1280)}x{inp.get('height', 720)}", "-frames:v", "1", str(out)], check=True)
    else:
        out = tmp / f"{job_id}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24", "-t", str(inp.get("duration", 2)), "-pix_fmt", "yuv420p", str(out)], check=True)
    return out, seed


def thumb_b64(path, media):
    t = path.with_suffix(".thumb.jpg")
    args = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-vf", "scale=320:-2", "-frames:v", "1", str(t)]
    if subprocess.run(args).returncode != 0:
        return None
    data = base64.b64encode(t.read_bytes()).decode(); t.unlink(missing_ok=True)
    return data


def probe_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def handler(job):
    inp = job["input"]; job_id = job.get("id") or uuid.uuid4().hex
    t0 = time.time()
    tmp = Path(os.environ.get("TMP_DIR", "/tmp")); tmp.mkdir(parents=True, exist_ok=True)
    out, seed = run_dry(inp, job_id, tmp) if DRY_RUN else run_comfy(inp, job_id)
    media = "image" if out.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else "video"
    result = {"media": media, "seed": seed, "size": out.stat().st_size, "duration": probe_duration(out) if media == "video" else 0,
              "thumb_b64": thumb_b64(out, media), "gen_seconds": round(time.time() - t0, 2)}
    outbox = VOLUME / "outbox"
    if VOLUME.exists() and os.access(VOLUME, os.W_OK):
        outbox.mkdir(parents=True, exist_ok=True)
        dest = outbox / f"{job_id}{out.suffix}"
        shutil.move(str(out), dest)
        result["outbox_path"] = str(dest)
    elif result["size"] <= B64_LIMIT:
        result["b64"] = base64.b64encode(out.read_bytes()).decode()
    else:
        raise RuntimeError("output too large for base64 and no volume mounted")
    return result


COMFY_LOG = Path("/tmp/comfy.log")
COMFY_ERR = None  # set when ComfyUI fails to boot; every job then fails fast with the log tail


def start_comfy():
    global COMFY_ERR
    log = open(COMFY_LOG, "w")
    proc = subprocess.Popen(["python", "/comfyui/main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-auto-launch", "--extra-model-paths-config", "/worker/extra_model_paths.yaml"], stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_comfy(timeout=420, proc=proc)
    except RuntimeError as e:
        COMFY_ERR = f"{e}: " + COMFY_LOG.read_text(errors="replace")[-3000:]
        print(COMFY_ERR, flush=True)


def guarded(job):
    if COMFY_ERR:
        raise RuntimeError(COMFY_ERR)
    return handler(job)


if __name__ == "__main__":
    import runpod  # only needed in the container
    if not DRY_RUN:
        start_comfy()
    runpod.serverless.start({"handler": guarded})
