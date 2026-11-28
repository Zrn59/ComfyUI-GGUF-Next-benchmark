#!/usr/bin/env python3
"""
Dequantization kernel micro-benchmark (supplementary; the main results are end-to-end ComfyUI runs).

For one pack (dequant module taken from git at the pinned SHA) and every quant type found in the
given GGUF files, the largest 2-D tensor of that type is dequantized on CUDA to fp16 and fp32:
  * median time over N runs (cuda synchronized), after warm-up
  * exactness vs gguf-py's numpy reference (fp32 output): bit-identical? max abs diff
Usage: python microbench_dequant.py <pack_id> <out.json> [--compile]
"""
import argparse, importlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
import torch
import gguf

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
ROOT = Path(CFG["bench_root"])
M = ROOT / "models"
FILES = [
    M / "diffusion_models/anima-turbo-v1.1-Q8_0.gguf",
    M / "diffusion_models/anima-turbo-v1.1-Q6_K.gguf",
    M / "diffusion_models/anima-turbo-v1.1-Q5_K_M.gguf",
    M / "diffusion_models/anima-turbo-v1.1-Q5_0.gguf",
    M / "diffusion_models/anima-turbo-v1.1-Q4_K_M.gguf",
    M / "diffusion_models/anima-turbo-v1.1-Q4_0.gguf",
    M / "diffusion_models/anima-turbo-v1.1-Q3_K_M.gguf",
    M / "diffusion_models/anima-turbo-v1.1-Q2_K-city96tools.gguf",
    M / "diffusion_models/anima-turbo-v1.1-IQ4_XS-synthetic.gguf",
    M / "diffusion_models/anima-turbo-v1.1-IQ4_NL-synthetic.gguf",
    M / "diffusion_models/anima-turbo-v1.1-IQ3_M-synthetic.gguf",
    M / "diffusion_models/anima-turbo-v1.1-IQ3_XXS-synthetic.gguf",
    M / "text_encoders/Qwen3-4B-UD-IQ2_M.gguf",
    M / "text_encoders/Qwen3-4B-UD-IQ2_XXS.gguf",
    M / "text_encoders/Qwen3-4B-UD-IQ1_S.gguf",
    M / "text_encoders/Qwen3-4B-UD-IQ1_M.gguf",
    M / "diffusion_models/flux1-schnell-Q4_K_S.gguf",
]
EXTRA_FILES = {"blepping_opt": ["dequant_triton.py"], "blepping_fix": ["dequant_triton.py"], "laksjdjf_triton": ["triton_dequant.py"],
               "nif00": [], "molbal": ["kquant_backend.py", "kquant_triton_backend.py", "q1_cr_triton_backend.py", "quant_ops.py", "patch_state.py"]}


def pick_tensors():
    """Largest 2-D tensor per quant type (<= 40M elements), across FILES."""
    best = {}
    for f in FILES:
        if not f.exists():
            continue
        r = gguf.GGUFReader(str(f))
        for t in r.tensors:
            q = t.tensor_type
            if q in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
                continue
            shape = [int(x) for x in reversed(t.shape.tolist())]
            n = int(np.prod(shape))
            if len(shape) != 2 or n > 40_000_000:
                continue
            if q not in best or n > best[q][2]:
                best[q] = (str(f), t.name, n, shape)
    return best


def load_pack(pack_id):
    pack = CFG["packs"][pack_id]
    src = ROOT / "src" / pack["src"]
    d = Path(tempfile.mkdtemp(prefix=f"mb_{pack_id}_")) / f"mb_{pack_id}"
    d.mkdir()
    (d / "__init__.py").write_text("")
    for fn in ["dequant.py"] + EXTRA_FILES.get(pack_id, []):
        try:
            txt = subprocess.run(["git", "show", f"{pack['sha']}:{fn}"], cwd=src, capture_output=True, text=True, check=True).stdout
            (d / fn).write_text(txt)
        except subprocess.CalledProcessError:
            pass
    sys.path.insert(0, str(d.parent))
    sys.path.insert(0, CFG["comfy_src"])
    return importlib.import_module(f"mb_{pack_id}.dequant")


def bench(fn, n):
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("out")
    ap.add_argument("--compile", action="store_true", help="GGUF-Next compile_dequant / blepping triton handlers")
    a = ap.parse_args()
    dq = load_pack(a.pack)
    handlers = None
    if a.compile:
        if hasattr(dq, "set_compile_dequant"):
            dq.set_compile_dequant(True)
        elif getattr(dq, "dequant_triton", None) is not None:
            handlers = dq.dequant_triton.dequantize_functions
    dev = torch.device("cuda")
    res = {"pack": a.pack, "sha": CFG["packs"][a.pack]["sha"], "compile": a.compile, "torch": torch.__version__,
           "gguf": getattr(gguf, "__version__", None), "gpu": torch.cuda.get_device_name(0), "results": []}
    for q, (f, name, n, shape) in sorted(pick_tensors().items(), key=lambda kv: kv[0].name):
        r = gguf.GGUFReader(f)
        t = next(x for x in r.tensors if x.name == name)
        raw_np = np.array(t.data)
        raw = torch.from_numpy(raw_np.view(np.uint8).copy()).to(dev)
        row = {"qtype": q.name, "file": Path(f).name, "tensor": name, "shape": shape, "numel": n}

        def run(dtype):
            if handlers is not None and q in handlers:
                bs, ts = gguf.GGML_QUANT_SIZES[q]
                blocks = raw.reshape(-1, ts)
                return handlers[q](blocks, bs, ts, dtype=dtype).reshape(shape)
            if q not in getattr(dq, "dequantize_functions", {q: None}):
                # the pack's own fallback for types without a torch kernel (city96 dequantize_tensor): numpy on CPU, then to GPU
                return torch.from_numpy(gguf.quants.dequantize(raw.cpu().numpy(), q)).to(dev, dtype=dtype).reshape(shape)
            return dq.dequantize(raw, q, shape, dtype=dtype)
        try:
            ref = gguf.quants.dequantize(raw_np, q).reshape(shape).astype(np.float32)
            out32 = run(torch.float32).float().cpu().numpy()
            row["exact_fp32"] = bool(np.array_equal(out32, ref, equal_nan=True))
            row["max_abs_fp32"] = float(np.nanmax(np.abs(out32 - ref)))
            slow = q.name.startswith(("IQ", "TQ")) and not hasattr(dq, "supported_qtypes")
            warm, iters = (1, 3) if slow else (5, 30)
            for dt, key in ((torch.float16, "fp16"), (torch.float32, "fp32")):
                for _ in range(warm):
                    run(dt)
                med, ts = bench(lambda: run(dt), iters)
                row[f"ms_{key}"] = med * 1000
            row["path"] = "torch" if q in getattr(dq, "dequantize_functions", {}) else "numpy-fallback"
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        print(json.dumps(row), flush=True)
        res["results"].append(row)
        del raw
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
