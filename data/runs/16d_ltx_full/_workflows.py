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
        if "optimize" in p:  # blepping feat_optimized_dequant: none / triton / ...
            inp["optimize"] = p["optimize"]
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


# ----------------------------------------------------------------------------- LTX-2.5 (big model, > RAM)
LTX_STAGE1_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"  # video_ltx2_5_t2v template, stage 1
LTX_NEG = "pc game, console game, video game, cartoon, childish, ugly"  # template negative


def ltx_encode(p):
    """Encodes the prompt with the GGUF Gemma 4 (needs a pack that loads it) and stores the conditioning
    with the bench helper, so every pack's transformer can run on exactly the same conditioning."""
    wf = {
        "clip": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": p["te"], "type": "ltxv"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": p["prompt"], "clip": ["clip", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": p.get("negative", LTX_NEG), "clip": ["clip", 0]}},
        "save_pos": {"class_type": "BenchSaveConditioning", "inputs": {"conditioning": ["pos", 0], "name": p["cond_name"] + "_pos"}},
        "save_neg": {"class_type": "BenchSaveConditioning", "inputs": {"conditioning": ["neg", 0], "name": p["cond_name"] + "_neg"}},
    }
    return wf


def ltx25_stage1(p):
    """Stage 1 of the official LTX-2.5 t2v template (8 distilled sigmas, euler_ancestral, LTXVDualCFGGuider 1/1),
    at the stage-1 resolution (half of the target), audio + video latent, then decode."""
    wf = {
        "unet": _unet(p),
        "cpos": {"class_type": "BenchLoadConditioning", "inputs": {"name": p["cond_name"] + "_pos"}},
        "cneg": {"class_type": "BenchLoadConditioning", "inputs": {"name": p["cond_name"] + "_neg"}},
        "cond": {"class_type": "LTXVConditioning", "inputs": {"positive": ["cpos", 0], "negative": ["cneg", 0], "frame_rate": p.get("fps", 24)}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": p.get("vae", "ltx-2.5-video-vae-bf16.safetensors")}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": p.get("audio_vae", "ltx-2.5-audio-vae-bf16.safetensors")}},
        "vlat": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": p["width"], "height": p["height"], "length": p["frames"], "batch_size": 1}},
        "alat": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"frames_number": p["frames"], "frame_rate": p.get("fps", 24), "batch_size": 1, "audio_vae": ["avae", 0]}},
        "av": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["vlat", 0], "audio_latent": ["alat", 0]}},
        "guider": {"class_type": "LTXVDualCFGGuider", "inputs": {"model": ["unet", 0], "positive": ["cond", 0], "negative": ["cond", 1], "video_cfg": 1.0, "audio_cfg": 1.0}},
        "ksel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": p["seed"]}},
        "sigmas": {"class_type": "ManualSigmas", "inputs": {"sigmas": p.get("sigmas", LTX_STAGE1_SIGMAS)}},
        "sampler": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["ksel", 0], "sigmas": ["sigmas", 0], "latent_image": ["av", 0]}},
        # SaveLatent cannot store the combined AV NestedTensor -> split first, save video and audio latents separately
        "sep": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["sampler", 0]}},
        "save_latent": {"class_type": "SaveLatent", "inputs": {"samples": ["sep", 0], "filename_prefix": "latent"}},
        "save_alatent": {"class_type": "SaveLatent", "inputs": {"samples": ["sep", 1], "filename_prefix": "alatent"}},
    }
    if p.get("decode", True):
        wf["decode"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["sep", 0], "vae": ["vae", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}}
        wf["adecode"] = {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["sep", 1], "audio_vae": ["avae", 0]}}
        wf["video"] = {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "audio": ["adecode", 0], "fps": p.get("fps", 24)}}
        wf["save_video"] = {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": "video", "format": "auto", "codec": "auto"}}
    return wf


BUILDERS.update({"ltx_encode": ltx_encode, "ltx25_stage1": ltx25_stage1})


def minimax_encode(p):
    """video_minimax_h3_t2v template, text-encoder half: CLIPLoader(GGUF) type minimax -> MiniMaxH3ImageToVideo (t2v: no frames).
    The conditioning is saved per pack (compat + bit-identity of the Qwen3-VL-32B encoding)."""
    return {
        "clip": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": p["te"], "type": "minimax"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": p.get("vae", "minimax_h3_video_vae_fp16.safetensors")}},
        "i2v": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": p["prompt"],
                                                               "width": p["width"], "height": p["height"], "length": p["frames"]}},
        "save_cond": {"class_type": "BenchSaveConditioning", "inputs": {"conditioning": ["i2v", 0], "name": p["cond_name"]}},
    }


def minimax_sample(p):
    """video_minimax_h3_t2v template, sampling half (no turbo LoRA): BasicGuider, BasicScheduler simple, res_multistep,
    on a saved conditioning and the same empty AV latent the template node makes. Output AV latent saved per pack."""
    return {
        "unet": _unet(p),
        "cond": {"class_type": "BenchLoadConditioning", "inputs": {"name": p["cond_name"]}},
        "lat": {"class_type": "BenchMiniMaxEmptyLatent", "inputs": {"width": p["width"], "height": p["height"], "length": p["frames"]}},
        "guider": {"class_type": "BasicGuider", "inputs": {"model": ["unet", 0], "conditioning": ["cond", 0]}},
        "sched": {"class_type": "BasicScheduler", "inputs": {"model": ["unet", 0], "scheduler": "simple", "steps": p["steps"], "denoise": 1.0}},
        "ksel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": p["seed"]}},
        "sampler": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["ksel", 0],
                                                                    "sigmas": ["sched", 0], "latent_image": ["lat", 0]}},
        "save_lat": {"class_type": "BenchSaveLatentAny", "inputs": {"samples": ["sampler", 0], "name": p["out_name"]}},
    }


def qwenvl_encode(p):
    """Qwen2.5-VL-7B as the Qwen-Image text encoder (image_qwen_image template: CLIPLoader type qwen_image + CLIPTextEncode)."""
    return {
        "clip": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": p["te"], "type": "qwen_image"}},
        "enc": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": p["prompt"]}},
        "save_cond": {"class_type": "BenchSaveConditioning", "inputs": {"conditioning": ["enc", 0], "name": p["cond_name"]}},
    }


BUILDERS.update({"minimax_encode": minimax_encode, "minimax_sample": minimax_sample, "qwenvl_encode": qwenvl_encode})


def ltx_decode(p):
    """Decode of saved LTX-2.5 stage-1 latents (video VAE tiled as in the template, audio VAE), in a process without the 22B model."""
    wf = {
        "vlat": {"class_type": "BenchLoadLatentFile", "inputs": {"path": p["video_latent"]}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-video-vae-bf16.safetensors"}},
        "decode": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["vlat", 0], "vae": ["vae", 0], "tile_size": p.get("tile", 512), "overlap": p.get("overlap", 64), "temporal_size": p.get("ttile", 64), "temporal_overlap": p.get("toverlap", 16)}},
    }
    if p.get("audio_latent"):
        wf["alat"] = {"class_type": "BenchLoadLatentFile", "inputs": {"path": p["audio_latent"]}}
        wf["avae"] = {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-audio-vae-bf16.safetensors"}}
        wf["adecode"] = {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["alat", 0], "audio_vae": ["avae", 0]}}
        wf["video"] = {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "audio": ["adecode", 0], "fps": 24}}
    else:
        wf["video"] = {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "fps": 24}}
    wf["save_video"] = {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": "video", "format": "auto", "codec": "auto"}}
    return wf


def minimax_decode(p):
    """Decode of a saved MiniMax H3 AV latent, as the template does: VAEDecode (video VAE) + VAEDecodeAudio (audio VAE), CreateVideo 24 fps."""
    return {
        "lat": {"class_type": "BenchLoadLatentFile", "inputs": {"path": p["latent"]}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["lat", 0], "vae": ["vae", 0]}},
        "adecode": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["lat", 0], "vae": ["avae", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "audio": ["adecode", 0], "fps": 24}},
        "save_video": {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": "video", "format": "auto", "codec": "auto"}},
    }


BUILDERS.update({"ltx_decode": ltx_decode, "minimax_decode": minimax_decode})


def minimax_full(p):
    """video_minimax_h3_t2v template end to end in one graph, as a user runs it with "Enable Lightning LoRA" on:
    CLIPLoader(GGUF) minimax -> MiniMaxH3ImageToVideo (cond + empty AV latent), UNet(GGUF) -> LoraLoaderModelOnly (turbo 8-step, 1.0),
    BasicGuider, BasicScheduler simple 8 steps, res_multistep, RandomNoise, SamplerCustomAdvanced,
    VAEDecode + VAEDecodeAudio, CreateVideo 24 fps, SaveVideo. The AV latent is also saved (re-decode if the decode fails)."""
    wf = {
        "clip": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": p["te"], "type": "minimax"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": p.get("vae", "minimax_h3_video_vae_fp16.safetensors")}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "i2v": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": p["prompt"],
                                                               "width": p["width"], "height": p["height"], "length": p["frames"]}},
        "unet": _unet(p),
    }
    model = ["unet", 0]
    if p.get("lora"):
        wf["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": p["lora"], "strength_model": p.get("lora_strength", 1.0)}}
        model = ["lora", 0]
    wf.update({
        "guider": {"class_type": "BasicGuider", "inputs": {"model": model, "conditioning": ["i2v", 0]}},
        "sched": {"class_type": "BasicScheduler", "inputs": {"model": model, "scheduler": "simple", "steps": p["steps"], "denoise": 1.0}},
        "ksel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": p["seed"]}},
        "sampler": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["ksel", 0],
                                                                    "sigmas": ["sched", 0], "latent_image": ["i2v", 1]}},
        "save_lat": {"class_type": "BenchSaveLatentAny", "inputs": {"samples": ["sampler", 0], "name": p["out_name"]}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["vae", 0]}},
        "adecode": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sampler", 0], "vae": ["avae", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "audio": ["adecode", 0], "fps": 24}},
        "save_video": {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": "video", "format": "auto", "codec": "auto"}},
    })
    return wf


BUILDERS.update({"minimax_full": minimax_full})


# ============================================================================= suites 16-20: more models, built from the official templates
# (comfyui_workflow_templates 0.11.89; template name in each job's params["template"]). Loaders swapped for the GGUF ones.
CLIP_NODES = {"single": ("CLIPLoaderGGUF", "CLIPLoader"), "dual": ("DualCLIPLoaderGGUF", "DualCLIPLoader"),
              "triple": ("TripleCLIPLoaderGGUF", "TripleCLIPLoader"), "quad": ("QuadrupleCLIPLoaderGGUF", "QuadrupleCLIPLoader")}


def _clip2(c):
    """c = {"kind": single|dual|triple|quad, "names": [...], "type": ..., "loader": gguf|stock}"""
    gguf_cls, stock_cls = CLIP_NODES[c["kind"]]
    stock = c.get("loader", "gguf") == "stock"
    inp = {}
    if c["kind"] == "single":
        inp["clip_name"] = c["names"][0]
    else:
        for i, n in enumerate(c["names"], 1):
            inp[f"clip_name{i}"] = n
    if c.get("type"):
        inp["type"] = c["type"]
    if stock and c["kind"] in ("single", "dual"):
        inp["device"] = "default"
    return {"class_type": stock_cls if stock else gguf_cls, "inputs": inp}


def _loras(wf, model, loras, prefix="lora"):
    for i, (name, s) in enumerate(loras or []):
        nid = f"{prefix}{i}"
        wf[nid] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": name, "strength_model": s}}
        model = [nid, 0]
    return model


def gen(p):
    """Generic text-to-image / text-to-video graph that covers the single-model templates:
    loaders -> [LoRAs] -> [ModelSampling*] -> encode -> KSampler | SamplerCustomAdvanced -> VAEDecode -> SaveImage/SaveVideo + SaveLatent."""
    wf = {"unet": _unet(p), "clip": _clip2(p["clip"]),
          "vae": {"class_type": "VAELoader", "inputs": {"vae_name": p["vae"]}}}
    clip = ["clip", 0]
    if p.get("t5opts"):
        wf["t5opts"] = {"class_type": "T5TokenizerOptions", "inputs": {"clip": clip, "min_padding": 0, "min_length": 0}}
        clip = ["t5opts", 0]
    model = _loras(wf, ["unet", 0], p.get("loras"))
    if p.get("msamp"):
        kind, shift = p["msamp"]
        wf["msamp"] = {"class_type": f"ModelSampling{kind}", "inputs": {"model": model, "shift": shift}}
        model = ["msamp", 0]
    if p.get("enc") == "qwen21":
        wf["enc"] = {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": clip, "prompt": p["prompt"], "negative_prompt": p.get("negative", ""), "resolution": p.get("enc_res", 1024)}}
        pos, neg = ["enc", 0], ["enc", 1]
    else:
        wf["pos"] = {"class_type": "CLIPTextEncode", "inputs": {"text": p["prompt"], "clip": clip}}
        pos = ["pos", 0]
        if p.get("negative") is None:
            wf["neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": pos}}
        else:
            wf["neg"] = {"class_type": "CLIPTextEncode", "inputs": {"text": p["negative"], "clip": clip}}
        neg = ["neg", 0]
    if p.get("qwen21_cache"):
        wf["qcache"] = {"class_type": "QwenImage21Cache", "inputs": {"model": model, "device": "auto", "dtype": "default"}}
        model = ["qcache", 0]
    lat = dict(p["latent"])
    cls = lat.pop("class")
    lat.setdefault("batch_size", 1)
    wf["latent"] = {"class_type": cls, "inputs": lat}
    s = p["sampling"]
    if s["mode"] == "ksampler":
        wf["sampler"] = {"class_type": "KSampler", "inputs": {
            "model": model, "positive": pos, "negative": neg, "latent_image": ["latent", 0], "seed": p["seed"], "steps": s["steps"],
            "cfg": s["cfg"], "sampler_name": s["sampler"], "scheduler": s["scheduler"], "denoise": 1.0}}
    else:
        g = s["guider"]
        if g == "basic":
            wf["guider"] = {"class_type": "BasicGuider", "inputs": {"model": model, "conditioning": pos}}
        else:
            wf["guider"] = {"class_type": "CFGGuider", "inputs": {"model": model, "positive": pos, "negative": neg, "cfg": g}}
        sg = s["sigmas"]
        if sg["type"] == "basic":
            wf["sigmas"] = {"class_type": "BasicScheduler", "inputs": {"model": model, "scheduler": sg["scheduler"], "steps": sg["steps"], "denoise": 1.0}}
        elif sg["type"] == "flux2":
            wf["sigmas"] = {"class_type": "Flux2Scheduler", "inputs": {"steps": sg["steps"], "width": lat["width"], "height": lat["height"]}}
        else:
            wf["sigmas"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": sg["sigmas"]}}
        wf["ksel"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": s["sampler"]}}
        wf["noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": p["seed"]}}
        wf["sampler"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["ksel", 0],
                                                                         "sigmas": ["sigmas", 0], "latent_image": ["latent", 0]}}
    return _out(wf, ["sampler", 0], p)


def _out(wf, samples, p):
    wf["save_latent"] = {"class_type": "SaveLatent", "inputs": {"samples": samples, "filename_prefix": "latent"}}
    if p.get("decode", True):
        if p.get("tiled"):
            t = p["tiled"]
            wf["decode"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": samples, "vae": ["vae", 0], "tile_size": t[0], "overlap": t[1], "temporal_size": t[2], "temporal_overlap": t[3]}}
        else:
            wf["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": samples, "vae": ["vae", 0]}}
        if p.get("fps"):
            wf["video"] = {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "fps": p["fps"]}}
            wf["save_video"] = {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": "video", "format": "auto", "codec": "auto"}}
        else:
            wf["save_image"] = {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": "img"}}
    return wf


def ideogram4(p):
    """image_ideogram4_t2i ("Default" preset): conditional + unconditional transformer, CFGOverride(3, 0.7..1) on the conditional one,
    DualModelGuider cfg 7 (negative = zeroed prompt on the unconditional model), Ideogram4Scheduler(20, mu 0, std 1.75), euler."""
    q = dict(p)
    wf = {"unet": _unet(q), "unet_u": _unet(dict(q, unet=q["unet_uncond"])), "clip": _clip2(q["clip"]),
          "vae": {"class_type": "VAELoader", "inputs": {"vae_name": q["vae"]}},
          "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": q["prompt"], "clip": ["clip", 0]}},
          "neg": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}},
          "cfgo": {"class_type": "CFGOverride", "inputs": {"model": ["unet", 0], "cfg": 3.0, "start_percent": 0.7, "end_percent": 1.0}},
          "guider": {"class_type": "DualModelGuider", "inputs": {"model": ["cfgo", 0], "model_negative": ["unet_u", 0], "positive": ["pos", 0], "negative": ["neg", 0], "cfg": q.get("cfg", 7.0)}},
          "sigmas": {"class_type": "Ideogram4Scheduler", "inputs": {"steps": q["steps"], "width": q["width"], "height": q["height"], "mu": q.get("mu", 0.0), "std": q.get("std", 1.75)}},
          "ksel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
          "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": q["seed"]}},
          "latent": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": q["width"], "height": q["height"], "batch_size": 1}}}
    wf["sampler"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["ksel", 0], "sigmas": ["sigmas", 0], "latent_image": ["latent", 0]}}
    return _out(wf, ["sampler", 0], q)


def wan14b_t2v(p):
    """video_wan2_2_14B_t2v (lightx2v 4-step path, the template default): high-noise and low-noise 14B GGUFs, each with its
    lightx2v LoRA and ModelSamplingSD3(5); KSamplerAdvanced steps 0-2 on high noise (leftover noise on), 2-4 on low noise; euler/simple, cfg 1."""
    wf = {"unet": _unet(dict(p, unet=p["unet_high"])), "unet_lo": _unet(dict(p, unet=p["unet_low"])),
          "clip": _clip2(p["clip"]), "vae": {"class_type": "VAELoader", "inputs": {"vae_name": p.get("vae", "wan_2.1_vae.safetensors")}},
          "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": p["prompt"], "clip": ["clip", 0]}},
          "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": p.get("negative", WAN_NEG + "，裸露，NSFW"), "clip": ["clip", 0]}},
          "latent": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": p["width"], "height": p["height"], "length": p["frames"], "batch_size": 1}}}
    hi = _loras(wf, ["unet", 0], p.get("loras_high"), "lora_hi")
    lo = _loras(wf, ["unet_lo", 0], p.get("loras_low"), "lora_lo")
    wf["ms_hi"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": hi, "shift": p.get("shift", 5.0)}}
    wf["ms_lo"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": lo, "shift": p.get("shift", 5.0)}}
    st, sw, cfg = p.get("steps", 4), p.get("switch", 2), p.get("cfg", 1.0)
    wf["sampler_hi"] = {"class_type": "KSamplerAdvanced", "inputs": {"model": ["ms_hi", 0], "add_noise": "enable", "noise_seed": p["seed"], "steps": st, "cfg": cfg,
        "sampler_name": "euler", "scheduler": "simple", "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "start_at_step": 0, "end_at_step": sw, "return_with_leftover_noise": "enable"}}
    wf["sampler"] = {"class_type": "KSamplerAdvanced", "inputs": {"model": ["ms_lo", 0], "add_noise": "disable", "noise_seed": 0, "steps": st, "cfg": cfg,
        "sampler_name": "euler", "scheduler": "simple", "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["sampler_hi", 0],
        "start_at_step": sw, "end_at_step": 10000, "return_with_leftover_noise": "disable"}}
    return _out(wf, ["sampler", 0], dict(p, fps=p.get("fps", 16)))


LTX_STAGE2_SIGMAS = "0.85, 0.7250, 0.4219, 0.0"


def ltx25_full(p):
    """video_ltx2_5_t2v end to end after the text encoder (conditioning from BenchLoadConditioning, encoded by Gemma 4 GGUF in Next):
    stage 1 at half resolution, LTXVLatentUpsampler x2, stage 2 (template sigmas, noise seed 42), VAEDecodeTiled(512,64,64,16) + audio decode."""
    wf = ltx25_stage1(dict(p, decode=False))
    for k in ("save_latent", "save_alatent"):
        wf.pop(k)
    wf.update({
        "upm": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": p.get("upscaler", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")}},
        "ups": {"class_type": "LTXVLatentUpsampler", "inputs": {"samples": ["sep", 0], "upscale_model": ["upm", 0], "vae": ["vae", 0]}},
        "av2": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["ups", 0], "audio_latent": ["sep", 1]}},
        "noise2": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
        "sigmas2": {"class_type": "ManualSigmas", "inputs": {"sigmas": LTX_STAGE2_SIGMAS}},
        "sampler2": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise2", 0], "guider": ["guider", 0], "sampler": ["ksel", 0], "sigmas": ["sigmas2", 0], "latent_image": ["av2", 0]}},
        "sep2": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["sampler2", 0]}},
        "save_latent": {"class_type": "SaveLatent", "inputs": {"samples": ["sep2", 0], "filename_prefix": "latent"}},
        "save_alatent": {"class_type": "SaveLatent", "inputs": {"samples": ["sep2", 1], "filename_prefix": "alatent"}},
        "decode": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["sep2", 0], "vae": ["vae", 0], "tile_size": p.get("tile", 512), "overlap": p.get("overlap", 64), "temporal_size": p.get("ttile", 64), "temporal_overlap": p.get("toverlap", 16)}},
        "adecode": {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["sep2", 1], "audio_vae": ["avae", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "audio": ["adecode", 0], "fps": p.get("fps", 24)}},
        "save_video": {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": "video", "format": "auto", "codec": "auto"}},
    })
    return wf


def encode_only(p):
    """Text-encoder timing / identity: loader -> CLIPTextEncode -> BenchSaveConditioning (per pack)."""
    return {"clip": _clip2(p["clip"]),
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": p["prompt"], "clip": ["clip", 0]}},
            "save_cond": {"class_type": "BenchSaveConditioning", "inputs": {"conditioning": ["pos", 0], "name": p["cond_name"]}}}


BUILDERS.update({"gen": gen, "ideogram4": ideogram4, "wan14b_t2v": wan14b_t2v, "ltx25_full": ltx25_full, "encode_only": encode_only})
