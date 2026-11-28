"""
API-format workflow builders. Each builder mirrors an official ComfyUI template
(comfyui_workflow_templates 0.11.89) with the model loader swapped for the GGUF
loader, exactly what a user does by hand. Every resolved prompt is stored next to
its result, so a run can be replayed by POSTing that JSON to /prompt.

Node IDs that the runner / analysis look for:
  "save_image"  SaveImage   (filename_prefix is set by the runner)
  "save_latent" SaveLatent  (final latent, lossless, used for exact comparisons)
  "sampler"     KSampler
"""
import copy

NEG_ANIMA = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"


def _unet(p):
    """Diffusion model loader: GGUF loader (pack-specific mapping happens in the runner) or stock."""
    if p.get("unet_loader", "gguf") == "stock":
        return {"class_type": "UNETLoader", "inputs": {"unet_name": p["unet"], "weight_dtype": p.get("weight_dtype", "default")}}
    if p.get("unet_loader") == "gguf_adv":
        inp = {"unet_name": p["unet"], "dequant_dtype": p.get("dequant_dtype", "default"),
               "patch_dtype": p.get("patch_dtype", "default"), "patch_on_device": p.get("patch_on_device", False)}
        if "compile_dequant" in p:
            inp["compile_dequant"] = p["compile_dequant"]
        return {"class_type": "UnetLoaderGGUFAdvanced", "inputs": inp}
    return {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": p["unet"]}}


def _clip(p, clip_type):
    name = p["te"]
    if p.get("te_loader", "stock") == "gguf":
        return {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": name, "type": clip_type}}
    return {"class_type": "CLIPLoader", "inputs": {"clip_name": name, "type": clip_type, "device": "default"}}


def _finish(wf, decode_from, vae_ref):
    wf["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": decode_from, "vae": vae_ref}}
    wf["save_image"] = {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": "img"}}
    wf["save_latent"] = {"class_type": "SaveLatent", "inputs": {"samples": decode_from, "filename_prefix": "latent"}}
    return wf


def anima_t2i(p):
    """image_anima_base_v1 template. Turbo: 8 steps / cfg 1 (template's turbo switch). Base: 30 steps / cfg 4."""
    wf = {
        "unet": _unet(p),
        "clip": _clip(p, "stable_diffusion"),
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": p.get("vae", "qwen_image_vae.safetensors")}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": p["prompt"], "clip": ["clip", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": p.get("negative", NEG_ANIMA), "clip": ["clip", 0]}},
        "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": p["width"], "height": p["height"], "batch_size": p.get("batch", 1)}},
    }
    model_ref = ["unet", 0]
    if p.get("lora"):
        wf["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": p["lora"], "strength_model": p.get("lora_strength", 1.0)}}
        model_ref = ["lora", 0]
    wf["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": p["seed"], "steps": p["steps"], "cfg": p["cfg"], "sampler_name": p.get("sampler", "euler"),
        "scheduler": p.get("scheduler", "simple"), "denoise": 1.0}}
    return _finish(wf, ["sampler", 0], ["vae", 0])


def zimage_t2i(p):
    """image_z_image_turbo template: lumina2 CLIP, ModelSamplingAuraFlow(3), ConditioningZeroOut negative, 8 steps res_multistep."""
    wf = {
        "unet": _unet(p),
        "clip": _clip(p, "lumina2"),
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": p.get("vae", "ae.safetensors")}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": p["prompt"], "clip": ["clip", 0]}},
        "neg": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}},
        "latent": {"class_type": "EmptySD3LatentImage", "inputs": {"width": p["width"], "height": p["height"], "batch_size": 1}},
        "msamp": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["unet", 0], "shift": p.get("shift", 3)}},
    }
    wf["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": ["msamp", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": p["seed"], "steps": p.get("steps", 8), "cfg": p.get("cfg", 1.0), "sampler_name": p.get("sampler", "res_multistep"),
        "scheduler": p.get("scheduler", "simple"), "denoise": 1.0}}
    return _finish(wf, ["sampler", 0], ["vae", 0])


def flux_schnell_t2i(p):
    """flux_schnell template (4 steps, cfg 1, euler/simple, empty negative) with GGUF unet and GGUF T5."""
    if p.get("te_loader", "gguf") == "gguf":
        clip = {"class_type": "DualCLIPLoaderGGUF", "inputs": {"clip_name1": p.get("clip_l", "clip_l.safetensors"), "clip_name2": p["te"], "type": "flux"}}
    else:
        clip = {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": p.get("clip_l", "clip_l.safetensors"), "clip_name2": p["te"], "type": "flux", "device": "default"}}
    wf = {
        "unet": _unet(p),
        "clip": clip,
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": p.get("vae", "ae.safetensors")}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": p["prompt"], "clip": ["clip", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["clip", 0]}},
        "latent": {"class_type": "EmptySD3LatentImage", "inputs": {"width": p["width"], "height": p["height"], "batch_size": 1}},
    }
    wf["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": ["unet", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": p["seed"], "steps": p.get("steps", 4), "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    return _finish(wf, ["sampler", 0], ["vae", 0])


def wan5b_t2v(p):
    """Wan 2.2 TI2V 5B text-to-video (ComfyUI example: ModelSamplingSD3 8, uni_pc/simple, cfg 5, Wan22ImageToVideoLatent)."""
    wf = {
        "unet": _unet(p),
        "clip": _clip(p, "wan"),
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": p.get("vae", "wan2.2_vae.safetensors")}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": p["prompt"], "clip": ["clip", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": p.get("negative", WAN_NEG), "clip": ["clip", 0]}},
        "latent": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["vae", 0], "width": p["width"], "height": p["height"], "length": p["frames"], "batch_size": 1}},
        "msamp": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["unet", 0], "shift": 8}},
    }
    wf["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": ["msamp", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": p["seed"], "steps": p.get("steps", 20), "cfg": p.get("cfg", 5.0), "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0}}
    return _finish(wf, ["sampler", 0], ["vae", 0])


# Negative prompt from the official Wan templates (Chinese original).
WAN_NEG = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

BUILDERS = {"anima_t2i": anima_t2i, "zimage_t2i": zimage_t2i, "flux_schnell_t2i": flux_schnell_t2i, "wan5b_t2v": wan5b_t2v}


def build(name, params, node_map=None):
    wf = BUILDERS[name](params)
    if node_map:
        wf = remap(wf, node_map)
    return wf


def remap(wf, node_map):
    """Rename node classes / inputs for packs with different node IDs (e.g. calcuis/gguf)."""
    wf = copy.deepcopy(wf)
    for node in wf.values():
        m = node_map.get(node["class_type"])
        if m:
            new_cls, renames = m
            node["class_type"] = new_cls
            node["inputs"] = {renames.get(k, k): v for k, v in node["inputs"].items()}
    return wf
