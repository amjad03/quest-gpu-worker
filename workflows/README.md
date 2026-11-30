# Workflows

The handler loads `<workflow>.json` (or `<workflow>-i2v.json` / `<workflow>-a2v.json` for those modes) from this folder.
Files are ComfyUI **API format** exports with placeholder strings the handler fills:

`{{PROMPT}} {{NEGATIVE}} {{SEED}} {{WIDTH}} {{HEIGHT}} {{FPS}} {{FRAMES}} {{START_IMAGE}} {{END_IMAGE}} {{AUDIO}} {{LORA}} {{LORA_WEIGHT}} {{PREFIX}}`

Needed files: `ltx-fast.json`, `ltx-fast-i2v.json`, `ltx-fast-a2v.json`, `ltx-pro.json` (optional), `wan22.json`, `wan22-i2v.json`, `flux.json`, `qwen-image.json` (optional).

How to make one:
1. Start a RunPod pod from this image (or local ComfyUI) with the volume mounted.
2. Open the official template workflow for the model (ComfyUI menu: Workflow > Browse Templates, e.g. LTX-2 image to video).
3. Type the placeholders into the matching widgets (prompt text, seed, width, height, length/frames, frame rate, LoadImage path, LoRA name, save filename prefix).
4. Workflow > Export (API). Save here with the right name. Rebuild + push the image.

Node graphs change with every model release, so they are exported from the live ComfyUI rather than hand-written.
