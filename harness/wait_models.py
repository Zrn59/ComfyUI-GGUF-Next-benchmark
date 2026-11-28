"""Blocks until every model file referenced by the given suite exists (downloads run in parallel)."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from run_suite import model_paths, MODELS
suite = json.loads(Path(sys.argv[1]).read_text())
need = set()
for j in suite["jobs"]:
    for k in ("unet", "te", "vae", "clip_l", "lora"):
        v = j["params"].get(k)
        if v:
            need.add(v)
while True:
    missing = [v for v in need if not any((MODELS / d / v).exists() for d in ("diffusion_models", "text_encoders", "vae", "loras"))]
    if not missing:
        break
    print("waiting for", missing, flush=True)
    time.sleep(60)
