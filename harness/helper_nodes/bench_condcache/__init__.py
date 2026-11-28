"""
Benchmark helper (NOT part of any tested pack). Saves / loads a CONDITIONING to a file so that the
diffusion model of packs that cannot load a given GGUF text encoder (e.g. city96 + Gemma 4 / Qwen3-VL-32B)
can still be compared on exactly the same conditioning. Installed only in the "__h" instances.
"""
import os, hashlib, torch

CACHE = "/mnt/nvme-data/gguf-bench/condcache"


class BenchSaveConditioning:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"conditioning": ("CONDITIONING",), "name": ("STRING", {"default": "cond"})}}
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "bench"

    def save(self, conditioning, name):
        os.makedirs(CACHE, exist_ok=True)
        path = os.path.join(CACHE, name + ".pt")
        cpu = [[c[0].detach().cpu(), {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in c[1].items()}] for c in conditioning]
        torch.save(cpu, path)
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        print(f"[bench_condcache] saved {path} sha256={h}")
        return {"ui": {"text": [h]}}


class BenchLoadConditioning:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"name": ("STRING", {"default": "cond"})}}
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"
    CATEGORY = "bench"

    def load(self, name):
        path = os.path.join(CACHE, name + ".pt")
        return (torch.load(path, weights_only=False),)

    @classmethod
    def IS_CHANGED(s, name):
        path = os.path.join(CACHE, name + ".pt")
        return os.path.getmtime(path) if os.path.exists(path) else name


class BenchSaveLatentAny:
    """torch.save of any LATENT, including ComfyUI NestedTensor AV latents (SaveLatent cannot store those)."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"samples": ("LATENT",), "name": ("STRING", {"default": "latent"})}}
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "bench"

    def save(self, samples, name):
        os.makedirs(CACHE, exist_ok=True)
        x = samples["samples"]
        parts = [t.detach().cpu() for t in x.tensors] if hasattr(x, "tensors") else [x.detach().cpu()]
        path = os.path.join(CACHE, name + ".latent.pt")
        torch.save(parts, path)
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        print(f"[bench_condcache] saved {path} sha256={h} shapes={[tuple(p.shape) for p in parts]}")
        return {"ui": {"text": [h]}}


class BenchMiniMaxEmptyLatent:
    """The empty AV latent that MiniMaxH3ImageToVideo returns for text-to-video (same function), without a text encoder."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"width": ("INT", {"default": 608}), "height": ("INT", {"default": 352}), "length": ("INT", {"default": 22})}}
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "make"
    CATEGORY = "bench"

    def make(self, width, height, length):
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent
        latent, _ = _empty_av_latent(width, height, length)
        return (latent,)


class BenchLoadLatentFile:
    """Loads a latent saved by SaveLatent (.latent, same logic as LoadLatent) or by BenchSaveLatentAny (.latent.pt,
    a list of tensors -> NestedTensor for AV latents), from an absolute path."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"path": ("STRING", {"default": ""})}}
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "bench"

    def load(self, path):
        if path.endswith(".latent"):
            import safetensors.torch
            lat = safetensors.torch.load_file(path, device="cpu")
            mult = 1.0 if "latent_format_version_0" in lat else 1.0 / 0.18215
            return ({"samples": lat["latent_tensor"].float() * mult},)
        parts = torch.load(path, weights_only=True)
        if len(parts) == 1:
            return ({"samples": parts[0]},)
        from comfy.nested_tensor import NestedTensor
        return ({"samples": NestedTensor(parts)},)


NODE_CLASS_MAPPINGS = {"BenchLoadLatentFile": BenchLoadLatentFile, "BenchSaveConditioning": BenchSaveConditioning, "BenchLoadConditioning": BenchLoadConditioning,
                       "BenchSaveLatentAny": BenchSaveLatentAny, "BenchMiniMaxEmptyLatent": BenchMiniMaxEmptyLatent}
