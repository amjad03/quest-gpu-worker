"""CPU dry-run test: DRY_RUN=1 VOLUME_DIR=/tmp/qs-vol python3 test_handler.py"""
import os, tempfile
os.environ.setdefault("DRY_RUN", "1")
os.environ.setdefault("VOLUME_DIR", tempfile.mkdtemp())
from handler import fill, handler, build_values, bypass_unused_loras
import json
g = bypass_unused_loras(fill(json.load(open("workflows/flux.json")), build_values({"type": "image", "width": 64, "height": 64}, "x")))
assert "2" not in g and g["3"]["inputs"]["clip"] == ["1", 1] and g["7"]["inputs"]["model"] == ["1", 0] and g["6"]["inputs"]["width"] == 64, g

assert fill({"a": "{{SEED}}", "b": "x {{PROMPT}}"}, {"SEED": 5, "PROMPT": 'say "hi"'}) == {"a": 5, "b": 'x say "hi"'}
assert build_values({"type": "video", "duration": 5, "fps": 24}, "j")["FRAMES"] == 121
v = handler({"id": "t1", "input": {"type": "video", "duration": 2, "seed": 7}})
assert v["media"] == "video" and v["seed"] == 7 and v["outbox_path"].endswith("t1.mp4") and v["thumb_b64"] and abs(v["duration"] - 2) < 0.2, v
i = handler({"id": "t2", "input": {"type": "image", "width": 320, "height": 180}})
assert i["media"] == "image" and i["outbox_path"].endswith(".png")
print("handler dry-run OK")
