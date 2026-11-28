#!/usr/bin/env python3
"""Generates suites/*.json. Every suite is plain data: re-running a suite JSON reproduces it."""
import json, itertools
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "prompts.json").read_text())
SEEDS = P["seeds"]
OUT = HERE / "suites"
OUT.mkdir(exist_ok=True)

ANIMA_TURBO = dict(steps=8, cfg=1.0, sampler="euler", scheduler="simple", te="qwen_3_06b_base.safetensors", vae="qwen_image_vae.safetensors")
ANIMA_BF16 = "anima-turbo-v1.1.safetensors"


def anima_job(jid, unet, prompt_id, seed, w, h, loader="gguf", **kw):
    p = dict(ANIMA_TURBO, unet=unet, unet_loader=loader, prompt=P["anima"][prompt_id], prompt_id=prompt_id, seed=seed, width=w, height=h)
    p.update(kw)
    return {"id": jid, "workflow": "anima_t2i", "params": p}


BLEP_EXTRA = [  # blepping feat_optimized_dequant crashes on bias-less layers (UnboundLocalError) -> 1-line-fixed copy, default and triton
    {"id": "blepping_fix", "pack": "blepping_fix"},
    {"id": "blepping_tri", "pack": "blepping_fix", "unet_override": {"unet_loader": "gguf_adv", "optimize": "triton"}},
]


def write(name, suite):
    suite["name"] = name
    ids = [j["id"] for j in suite["jobs"]]
    assert len(ids) == len(set(ids)), f"{name}: duplicate job ids {sorted({i for i in ids if ids.count(i) > 1})}"
    gids = [g["id"] for g in suite["groups"]]
    if "blepping_opt" in gids:
        i = gids.index("blepping_opt") + 1
        suite["groups"][i:i] = [dict(g, **({"helpers": True} if suite["groups"][i - 1].get("helpers") else {})) for g in BLEP_EXTRA]
        for j in suite["jobs"]:
            if j.get("groups") and "blepping_opt" in j["groups"]:
                j["groups"] = list(j["groups"]) + [g["id"] for g in BLEP_EXTRA]
    (OUT / f"{name}.json").write_text(json.dumps(suite, indent=1, ensure_ascii=False))
    print("wrote", name, len(suite["jobs"]), "jobs x", len(suite["groups"]), "groups")


# ---------------------------------------------------------------- 00 smoke
jobs = []
for unet, tag in [("anima-turbo-v1.1-Q4_K_M.gguf", "q4km")]:
    jobs.append(anima_job(f"anima_{tag}_A1_s42_1024", unet, "A1", 42, 1024, 1024))
    jobs.append(anima_job(f"anima_{tag}_A3_s1234_832x1216", unet, "A3", 1234, 832, 1216))
ref = [anima_job("anima_bf16_A1_s42_1024", ANIMA_BF16, "A1", 42, 1024, 1024, loader="stock", groups=None),
       anima_job("anima_bf16_A3_s1234_832x1216", ANIMA_BF16, "A3", 1234, 832, 1216, loader="stock")]
for j in ref:
    j["groups"] = ["stock"]
for j in jobs:
    j["groups"] = ["city96", "next"]
write("00_smoke", {
    "description": "Smoke test: Anima turbo v1.1 Q4_K_M with city96 and GGUF-Next, bf16 safetensors with the stock loader as reference.",
    "env": "E1", "comfy_args": [], "rounds": 1,
    "groups": [{"id": "stock", "pack": "stock"}, {"id": "city96", "pack": "city96"}, {"id": "next", "pack": "next"}],
    "jobs": ref + jobs})


# ---------------------------------------------------------------- 01 anima quality / equivalence, all packs
MOLBAL_NOKQ = {"id": "molbal_nokq", "pack": "molbal", "env_vars": {"COMFYUI_GGUF_KQUANT_BACKEND": "none"}}  # molbal with its Triton/CUDA K-quant backend off
ALL_PACKS = ["city96", "next", "leejet", "molbal", "nif00", "rebel", "vantage", "blepping_opt", "laksjdjf_triton", "chriscole", "calcuis"]
AQ = ["Q8_0", "Q6_K", "Q5_K_M", "Q5_0", "Q4_K_M", "Q4_0", "Q3_K_M"]
APROMPTS = ["A1", "A2", "A3", "A4", "A5"]
jobs, ref = {}, {}


def add(q, pid, seed, w, h, groups):
    jid = f"anima_{q}_{pid}_s{seed}_{w}x{h}"
    if jid in jobs:
        jobs[jid]["groups"] = sorted(set(jobs[jid]["groups"]) | set(groups))
    else:
        j = anima_job(jid, f"anima-turbo-v1.1-{q}.gguf", pid, seed, w, h)
        j["groups"] = list(groups); j["params"]["quant"] = q
        jobs[jid] = j
    rid = f"anima_bf16_{pid}_s{seed}_{w}x{h}"
    if rid not in ref:
        r = anima_job(rid, ANIMA_BF16, pid, seed, w, h, loader="stock")
        r["groups"] = ["stock"]; r["params"]["quant"] = "bf16"
        ref[rid] = r


for q in AQ:                                    # core matrix: city96 + next
    for pid in APROMPTS:
        for seed in (42, 1234):
            add(q, pid, seed, 1024, 1024, ["city96", "next"])
for q in ("Q8_0", "Q4_K_M", "Q3_K_M"):           # every pack
    for pid in ("A1", "A3", "A5"):
        for seed in (42, 1234):
            add(q, pid, seed, 1024, 1024, ALL_PACKS)
for q in ("Q8_0", "Q4_K_M"):                     # resolutions: city96 + next
    for (w, h) in ((512, 512), (832, 1216), (1344, 768), (1536, 1536)):
        for pid in ("A3", "A4"):
            add(q, pid, 42, w, h, ["city96", "next"])
# order: bf16 refs, then by quant so every pack loads each model once, in the same order
order = sorted(jobs.values(), key=lambda j: (AQ.index(j["params"]["quant"]), j["id"]))
write("01_anima_quality", {
    "description": "Anima turbo v1.1 (vanes430 GGUF quants Q8_0..Q3_K_M) in every pack vs the bf16 safetensors with the stock loader. 8 steps, cfg 1, euler/simple (template turbo settings). Same job ids across packs -> pixel/latent comparisons.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 1800,
    "groups": [{"id": "stock", "pack": "stock"}] + [{"id": p, "pack": p} for p in ALL_PACKS] + [MOLBAL_NOKQ],
    "jobs": list(ref.values()) + [dict(j, groups=j["groups"] + (["molbal_nokq"] if "molbal" in j["groups"] else [])) for j in order]})

# ---------------------------------------------------------------- 02 anima speed, alternating rounds
sj = []
for q, (w, h), seeds in [("Q4_K_M", (512, 512), (11, 12, 13, 14)), ("Q4_K_M", (1024, 1024), (21, 22, 23)),
                         ("Q8_0", (1024, 1024), (31, 32, 33)), ("Q3_K_M", (1024, 1024), (41, 42, 43))]:
    for s in seeds:
        j = anima_job(f"speed_{q}_{w}x{h}_s{s}", f"anima-turbo-v1.1-{q}.gguf", "A3", s, w, h)
        j["params"]["quant"] = q
        sj.append(j)
write("02_anima_speed", {
    "description": "Speed: Anima turbo, 8 steps. Per config the first job after a model switch includes loading; the later ones are warm. 3 rounds, packs interleaved (ABAB...) to spread thermal drift.",
    "env": "E1", "comfy_args": [], "rounds": 3, "timeout": 1800,
    "groups": [{"id": p, "pack": p} for p in ["city96", "next", "blepping_opt", "nif00", "molbal", "leejet"]] + [MOLBAL_NOKQ],
    "jobs": sj})


# ---------------------------------------------------------------- 03 anima: IQ (synthetic), loader options, LoRA, GGUF text encoder
FORKS_STD = ["city96", "next", "leejet", "molbal", "nif00", "rebel", "blepping_opt", "chriscole", "calcuis"]
oj = []
for q in ("IQ4_XS", "IQ4_NL", "IQ3_M", "IQ3_XXS"):
    for pid in ("A1", "A3"):
        j = anima_job(f"iq_{q}_{pid}_s42_1024", f"anima-turbo-v1.1-{q}-synthetic.gguf", pid, 42, 1024, 1024)
        j["params"]["quant"] = q + " (synthetic)"
        j["groups"] = FORKS_STD
        oj.append(j)
for pid in ("A1", "A3"):
    j = anima_job(f"q2k_{pid}_s42_1024", "anima-turbo-v1.1-Q2_K-city96tools.gguf", pid, 42, 1024, 1024)
    j["params"]["quant"] = "Q2_K (city96 tools)"; j["groups"] = FORKS_STD; oj.append(j)
# Advanced loader options (same for both packs) + Next-only compile_dequant
for dd in ("default", "target", "float32", "float16", "bfloat16"):
    j = anima_job(f"adv_dq-{dd}_A3_s42_1024", "anima-turbo-v1.1-Q4_K_M.gguf", "A3", 42, 1024, 1024, loader="gguf_adv", dequant_dtype=dd, patch_dtype="default")
    j["groups"] = ["city96", "next", "nif00", "blepping_opt"]; oj.append(j)
for s in (42, 1234, 2026):
    j = anima_job(f"compile_A3_s{s}_1024", "anima-turbo-v1.1-Q4_K_M.gguf", "A3", s, 1024, 1024, loader="gguf_adv", compile_dequant=True)
    j["groups"] = ["next"]; oj.append(j)
# LoRA: template's turbo path (anima-base + anima-turbo-lora-v0.2, 8 steps cfg 1) and base 30 steps cfg 4 without LoRA
for q in ("Q8_0", "Q4_K_M"):
    for pid in ("A1", "A3"):
        j = anima_job(f"lora_base-{q}_{pid}_s42_1024", f"anima-base-v1.0-{q}.gguf", pid, 42, 1024, 1024, lora="anima-turbo-lora-v0.2.safetensors", lora_strength=1.0)
        j["params"]["quant"] = q; j["groups"] = FORKS_STD; oj.append(j)
        j = anima_job(f"base30-{q}_{pid}_s42_1024", f"anima-base-v1.0-{q}.gguf", pid, 42, 1024, 1024, steps=30, cfg=4.0)
        j["params"]["quant"] = q; j["groups"] = ["city96", "next"]; oj.append(j)
for pid in ("A1", "A3"):
    j = anima_job(f"lora_base-bf16_{pid}_s42_1024", "anima-base-v1.0.safetensors", pid, 42, 1024, 1024, loader="stock", lora="anima-turbo-lora-v0.2.safetensors", lora_strength=1.0)
    j["groups"] = ["stock"]; oj.append(j)
    j = anima_job(f"base30-bf16_{pid}_s42_1024", "anima-base-v1.0.safetensors", pid, 42, 1024, 1024, loader="stock", steps=30, cfg=4.0)
    j["groups"] = ["stock"]; oj.append(j)
# GGUF text encoder (Qwen3-0.6B-Base, mradermacher) incl. IQ4_XS, unet Q8_0
for te in ("Qwen3-0.6B-Base.Q8_0.gguf", "Qwen3-0.6B-Base.Q4_K_M.gguf", "Qwen3-0.6B-Base.IQ4_XS.gguf"):
    for pid in ("A1", "A3"):
        tag = te.rsplit(".", 2)[1]  # Q8_0 / Q4_K_M / IQ4_XS (split(".") broke on "0.6B")
        j = anima_job(f"te-{tag}_{pid}_s42_1024", "anima-turbo-v1.1-Q8_0.gguf", pid, 42, 1024, 1024, te=te, te_loader="gguf")
        j["groups"] = FORKS_STD; oj.append(j)
for pid in ("A1", "A3"):
    j = anima_job(f"te-safetensors_{pid}_s42_1024", "anima-turbo-v1.1-Q8_0.gguf", pid, 42, 1024, 1024)
    j["groups"] = FORKS_STD; oj.append(j)
# control: BF16 GGUF (same weights as the safetensors, no quantization) through the GGUF loaders
for pid, seed in (("A1", 42), ("A3", 42), ("A4", 1234), ("A1", 1234)):
    j = anima_job(f"bf16gguf_{pid}_s{seed}_1024", "anima-turbo-v1.1-BF16-city96convert.gguf", pid, seed, 1024, 1024)
    j["params"]["quant"] = "BF16 (gguf)"; j["groups"] = ["city96", "next", "nif00", "molbal"]; oj.append(j)
    if (pid, seed) == ("A1", 1234):
        r = anima_job(f"anima_bf16_{pid}_s{seed}_1024x1024", ANIMA_BF16, pid, seed, 1024, 1024, loader="stock")
        r["groups"] = ["stock"]; oj.append(r)
write("03_anima_options", {
    "description": "Anima: synthetic IQ UNets (IQ4_XS/IQ4_NL/IQ3_S/IQ3_XXS, made with city96 tools with the IQ exclusion removed), Q2_K, Advanced loader dequant_dtype, Next compile_dequant, LoRA (anima-base + turbo LoRA, template path), base 30 steps cfg 4, GGUF text encoder incl. IQ4_XS.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": "stock", "pack": "stock"}] + [{"id": p, "pack": p} for p in FORKS_STD],
    "jobs": oj})

# ---------------------------------------------------------------- 04 Z-Image Turbo
ZPACKS = FORKS_STD
ZQ = ["Q8_0", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"]
zj = []


def z_job(jid, unet, pid, seed, w, h, loader="gguf", te="qwen_3_4b.safetensors", te_loader="stock", groups=None, **kw):
    p = dict(unet=unet, unet_loader=loader, te=te, te_loader=te_loader, vae="ae.safetensors", prompt=P["zimage"][pid], prompt_id=pid, seed=seed, width=w, height=h)
    p.update(kw)
    return {"id": jid, "workflow": "zimage_t2i", "params": p, "groups": groups}


for pid in ("Z1", "Z2", "Z3", "Z4"):
    zj.append(z_job(f"z_bf16_{pid}_s42_1024", "z_image_turbo_bf16.safetensors", pid, 42, 1024, 1024, loader="stock", groups=["stock"], quant="bf16"))
for q in ZQ:
    for pid in ("Z1", "Z2", "Z3", "Z4"):
        g = ZPACKS if (q in ("Q8_0", "Q4_K_M", "Q2_K") and pid in ("Z1", "Z2")) else ["city96", "next"]
        zj.append(z_job(f"z_{q}_{pid}_s42_1024", f"z-image-turbo-{q}.gguf", pid, 42, 1024, 1024, groups=g, quant=q))
for (w, h) in ((512, 512), (768, 1344), (1344, 768)):
    zj.append(z_job(f"z_bf16_Z3_s42_{w}x{h}", "z_image_turbo_bf16.safetensors", "Z3", 42, w, h, loader="stock", groups=["stock"], quant="bf16"))
    zj.append(z_job(f"z_Q4_K_M_Z3_s42_{w}x{h}", "z-image-turbo-Q4_K_M.gguf", "Z3", 42, w, h, groups=["city96", "next"], quant="Q4_K_M"))
# GGUF text encoders (Unsloth Qwen3-4B, incl. UD IQ files): unet Q4_K_M, every job re-encodes (prompt differs)
for te in ("Q8_0", "Q4_K_M", "UD-Q4_K_XL", "IQ4_XS", "UD-IQ3_XXS", "UD-IQ2_M", "UD-IQ2_XXS", "UD-IQ1_M", "UD-IQ1_S"):
    for pid in ("Z1", "Z2"):
        zj.append(z_job(f"zte-{te}_{pid}_s42_1024", "z-image-turbo-Q4_K_M.gguf", pid, 42, 1024, 1024, te=f"Qwen3-4B-{te}.gguf", te_loader="gguf", groups=ZPACKS, quant="Q4_K_M", te_quant=te))
write("04_zimage", {
    "description": "Z-Image Turbo (template: 8 steps, res_multistep/simple, cfg 1, AuraFlow shift 3): Unsloth GGUF quants vs bf16 safetensors; Unsloth Qwen3-4B GGUF text encoders incl. UD IQ1/IQ2/IQ3.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": "stock", "pack": "stock"}] + [{"id": p, "pack": p} for p in ZPACKS],
    "jobs": zj})

# ---------------------------------------------------------------- 05 FLUX.1 schnell (city96 GGUF), big file vs RAM
fj = []
for q in ("Q2_K", "Q4_K_S", "Q8_0"):
    for pid in ("F1", "F2", "F3"):
        g = ["city96", "next", "leejet", "molbal", "nif00", "blepping_opt"] if q != "Q8_0" or pid == "F1" else ["city96", "next"]
        p = dict(unet=f"flux1-schnell-{q}.gguf", te="t5-v1_1-xxl-encoder-Q8_0.gguf", prompt=P["flux"][pid], prompt_id=pid, seed=42, width=1024, height=1024, quant=q)
        fj.append({"id": f"flux_{q}_{pid}_s42_1024", "workflow": "flux_schnell_t2i", "params": p, "groups": g})
p = dict(unet="flux1-schnell-Q4_K_S.gguf", te="t5-v1_1-xxl-encoder-Q4_K_M.gguf", prompt=P["flux"]["F1"], prompt_id="F1", seed=42, width=1024, height=1024, quant="Q4_K_S")
fj.append({"id": "flux_Q4_K_S_t5Q4KM_F1_s42_1024", "workflow": "flux_schnell_t2i", "params": p, "groups": ["city96", "next"]})
write("05_flux", {
    "description": "FLUX.1 schnell (city96 GGUFs, template: 4 steps euler/simple cfg 1) with T5 GGUF. Q8_0 (12.7 GB) is close to RAM size: tests the 'keep mmap' behaviour.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": p, "pack": p} for p in ["city96", "next", "leejet", "molbal", "nif00", "blepping_opt"]],
    "jobs": fj})

# ---------------------------------------------------------------- 06 Wan 2.2 TI2V 5B
wj = []
for q in ("Q8_0", "Q4_K_M", "Q3_K_S"):
    g = ["city96", "next", "leejet", "molbal", "nif00", "blepping_opt"] if q == "Q4_K_M" else ["city96", "next"]
    p = dict(unet=f"Wan2.2-TI2V-5B-{q}.gguf", te="umt5-xxl-encoder-Q8_0.gguf", te_loader="gguf", prompt=P["wan"]["W1"], prompt_id="W1", seed=42, width=832, height=480, frames=33, steps=20, cfg=5.0, quant=q)
    wj.append({"id": f"wan_{q}_W1_s42_832x480x33", "workflow": "wan5b_t2v", "params": p, "groups": g})
p = dict(unet="wan2.2_ti2v_5B_fp16.safetensors", unet_loader="stock", te="umt5-xxl-encoder-Q8_0.gguf", te_loader="gguf", prompt=P["wan"]["W1"], prompt_id="W1", seed=42, width=832, height=480, frames=33, steps=20, cfg=5.0, quant="fp16")
wj.append({"id": "wan_fp16_W1_s42_832x480x33", "workflow": "wan5b_t2v", "params": p, "groups": ["next"]})
p = dict(unet="Wan2.2-TI2V-5B-Q4_K_M.gguf", te="umt5-xxl-encoder-Q4_K_M.gguf", te_loader="gguf", prompt=P["wan"]["W2"], prompt_id="W2", seed=42, width=832, height=480, frames=33, steps=20, cfg=5.0, quant="Q4_K_M")
wj.append({"id": "wan_Q4_K_M_umt5Q4KM_W2_s42_832x480x33", "workflow": "wan5b_t2v", "params": p, "groups": ["city96", "next"]})
write("06_wan5b", {
    "description": "Wan 2.2 TI2V 5B text-to-video (20 steps, cfg 5, uni_pc/simple, shift 8), 832x480, 33 frames. UMT5 GGUF text encoder. fp16 reference: stock UNETLoader inside the Next instance (UMT5 GGUF needs a GGUF pack).",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": p, "pack": p} for p in ["city96", "next", "leejet", "molbal", "nif00", "blepping_opt"]],
    "jobs": wj})


# ---------------------------------------------------------------- 07 LTX-2.5 22B Q4_K_M (15.7 GB file > 15 GB RAM)
FOX = "A red fox walks through a snowy pine forest at sunrise, golden light between the trees, snowflakes drifting in the air, cinematic tracking shot. Snow crunches under its paws, a soft wind moves through the pines."
enc = {"id": "ltx_encode_fox", "workflow": "ltx_encode", "timeout": 7200,
       "params": dict(te="gemma4-12b-with-proj-ltx-2.5-Q5_K_M.gguf", prompt=FOX, prompt_id="FOX", cond_name="ltx_fox")}
write("07a_ltx_encode", {
    "description": "Encodes the LTX-2.5 prompt with the GGUF Gemma 4 12B in every pack that can (compat), keeps GGUF-Next's conditioning for 07b. --novram: the 12B encoder does not fit 4 GB VRAM.",
    "env": "E1", "comfy_args": ["--novram"], "rounds": 1, "timeout": 7200,
    "groups": [{"id": p + "_h", "pack": p, "helpers": True} for p in ["city96", "leejet", "molbal", "nif00", "next"]],
    "jobs": [enc]})
lj = [{"id": "ltx_Q4_K_M_fox_s42_640x352x97", "workflow": "ltx25_stage1", "timeout": 14400,
       "params": dict(unet="LTX-2.5-Distilled-Q4_K_M.gguf", cond_name="ltx_fox", width=640, height=352, frames=97, seed=42, quant="Q4_K_M")}]
write("07b_ltx_stage1", {
    "description": "LTX-2.5 22B distilled Q4_K_M, stage 1 of the official t2v template (8 sigmas, 640x352, 97 frames, audio+video), default memory mode, identical conditioning (from 07a, GGUF-Next encoding). 2 rounds, packs alternated.",
    "env": "E1", "comfy_args": [], "rounds": 2, "timeout": 14400,
    "groups": [{"id": p + "_h", "pack": p, "helpers": True} for p in ["city96", "next"]],
    "jobs": lj})


# ---------------------------------------------------------------- 08 older environment (torch 2.9.1 cu128, gguf 0.13.0, numpy 1.26, transformers 4.57)
ej = []
for q in ("Q8_0", "Q4_K_M", "Q3_K_M"):
    for pid in ("A1", "A3"):
        j = anima_job(f"anima_{q}_{pid}_s42_1024x1024", f"anima-turbo-v1.1-{q}.gguf", pid, 42, 1024, 1024); j["params"]["quant"] = q; ej.append(j)
for q in ("IQ4_XS", "IQ3_XXS"):
    j = anima_job(f"iq_{q}_A1_s42_1024", f"anima-turbo-v1.1-{q}-synthetic.gguf", "A1", 42, 1024, 1024); j["params"]["quant"] = q + " (synthetic)"; ej.append(j)
for s in (11, 12, 13):
    j = anima_job(f"speed_Q4_K_M_512x512_s{s}", "anima-turbo-v1.1-Q4_K_M.gguf", "A3", s, 512, 512); j["params"]["quant"] = "Q4_K_M"; ej.append(j)
for te in ("Q4_K_M", "UD-IQ2_XXS"):
    ej.append(z_job(f"zte-{te}_Z1_s42_1024", "z-image-turbo-Q4_K_M.gguf", "Z1", 42, 1024, 1024, te=f"Qwen3-4B-{te}.gguf", te_loader="gguf", quant="Q4_K_M", te_quant=te))
for j in ej:
    j["groups"] = [g for g in ["city96", "next", "nif00", "blepping_opt"]]
for pid, seed in (("A1", 42), ("A3", 42), ("A4", 1234)):   # noise floor: bf16 reference in another torch version
    r = anima_job(f"anima_bf16_{pid}_s{seed}_1024x1024", ANIMA_BF16, pid, seed, 1024, 1024, loader="stock")
    r["groups"] = ["stock"]; r["params"]["quant"] = "bf16"; ej.append(r)
write("08_env_E2", {
    "description": "Same jobs as in 01/03/04 in an older environment: torch 2.9.1+cu128, gguf 0.13.0 (the minimum both packs allow), numpy 1.26.4, transformers 4.57.3. Checks the packs still agree and how the speed changes.",
    "env": "E2", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": "stock", "pack": "stock"}] + [{"id": p, "pack": p} for p in ["city96", "next", "nif00", "blepping_opt"]],
    "jobs": ej})

# ---------------------------------------------------------------- 09 launch flags
fl = []
for s in (11, 12, 13):
    j = anima_job(f"speed_Q4_K_M_1024_s{s}", "anima-turbo-v1.1-Q4_K_M.gguf", "A3", s, 1024, 1024); j["params"]["quant"] = "Q4_K_M"; fl.append(j)
for s in (11, 12):
    fl.append(z_job(f"z_Q4_K_M_Z1_s{s}_1024", "z-image-turbo-Q4_K_M.gguf", "Z1", s, 1024, 1024, quant="Q4_K_M"))
FLAGSETS = {
    "default": [],
    "nodyn": ["--disable-dynamic-vram"],
    "lowvram": ["--disable-dynamic-vram", "--lowvram"],
    "novram": ["--novram"],
    "userflags": ["--cuda-malloc", "--fast", "--dont-upcast-attention", "--async-offload", "6"],
    "fastdisk": ["--fast-disk"],
}
groups = []
for fid, fa in FLAGSETS.items():
    for p in ("city96", "next", "nif00", "molbal"):
        groups.append({"id": f"{p}__{fid}", "pack": p, "comfy_args": fa})
write("09_flags", {
    "description": "ComfyUI launch flags: default (dynamic VRAM), --disable-dynamic-vram, --lowvram (legacy), --novram, the user's own flags (minus flash/sage attention, not installed in E1), --fast-disk. Anima Q4_K_M 1024 and Z-Image Q4_K_M 1024.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": groups, "jobs": fl})


# ---------------------------------------------------------------- 10 newer ComfyUI (v0.46.0)
nj = []
for q in ("Q8_0", "Q4_K_M", "Q3_K_M"):
    for pid in ("A1", "A3"):
        j = anima_job(f"anima_{q}_{pid}_s42_1024x1024", f"anima-turbo-v1.1-{q}.gguf", pid, 42, 1024, 1024); j["params"]["quant"] = q; nj.append(j)
for s in (11, 12, 13):
    j = anima_job(f"speed_Q4_K_M_512x512_s{s}", "anima-turbo-v1.1-Q4_K_M.gguf", "A3", s, 512, 512); j["params"]["quant"] = "Q4_K_M"; nj.append(j)
for q in ("Q8_0", "Q4_K_M"):
    nj.append(z_job(f"z_{q}_Z1_s42_1024", f"z-image-turbo-{q}.gguf", "Z1", 42, 1024, 1024, quant=q))
for te in ("Q4_K_M", "UD-IQ2_XXS"):
    nj.append(z_job(f"zte-{te}_Z2_s42_1024", "z-image-turbo-Q4_K_M.gguf", "Z2", 42, 1024, 1024, te=f"Qwen3-4B-{te}.gguf", te_loader="gguf", quant="Q4_K_M", te_quant=te))
for j in nj:
    j["groups"] = None
for pid, seed in (("A1", 42), ("A3", 42)):
    r = anima_job(f"anima_bf16_{pid}_s{seed}_1024x1024", ANIMA_BF16, pid, seed, 1024, 1024, loader="stock")
    r["groups"] = ["stock"]; r["params"]["quant"] = "bf16"; nj.append(r)
for j in nj:
    if j["groups"] is None:
        j["groups"] = ["city96", "next", "leejet", "molbal", "nif00", "blepping_opt", "rebel"]
write("10_comfy046", {
    "description": "ComfyUI v0.46.0 (newer than the 0.42.1 used elsewhere), same torch: do the packs still work and agree?",
    "env": "E3", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": "stock", "pack": "stock"}] + [{"id": p, "pack": p} for p in ["city96", "next", "leejet", "molbal", "nif00", "blepping_opt", "rebel"]],
    "jobs": nj})

write("07c_ltx_stage1_forks", {
    "description": "Same as 07b for the forks with their own loading paths (Nif00 and molbal use ComfyUI's dynamic VRAM), 1 round.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 14400,
    "groups": [{"id": p + "_h", "pack": p, "helpers": True} for p in ["nif00", "molbal", "leejet"]]
              + [{"id": "next_relmmap_h", "pack": "next", "helpers": True, "env_vars": {"GGUF_RELEASE_MMAP": "1"}}],  # control: Next forced to copy weights out of the mmap like city96
    "jobs": lj})

# ---------------------------------------------------------------- 11 determinism: identical job repeated in one server, city96 vs next
dj = []
for rep in (1, 2, 3):
    dj.append(z_job(f"z_Q8_0_Z4_s42_1024__rep{rep}", "z-image-turbo-Q8_0.gguf", "Z4", 42, 1024, 1024, quant="Q8_0", groups=None))
    dj.append(z_job(f"z_Q8_0_Z1_s42_1024__rep{rep}", "z-image-turbo-Q8_0.gguf", "Z1", 42, 1024, 1024, quant="Q8_0", groups=None))
    j = anima_job(f"anima_Q4_K_M_A3_s42_1024x1024__rep{rep}", "anima-turbo-v1.1-Q4_K_M.gguf", "A3", 42, 1024, 1024); j["params"]["quant"] = "Q4_K_M"; dj.append(j)
for j in dj:
    j["groups"] = None
write("11_determinism", {
    "description": "Run-to-run determinism: the same Z-Image Q8_0 and Anima Q4_K_M jobs 3x in one server (city96, next, stock-free). Checks whether the single Next != city96 Z-Image Q8_0 Z4 case is non-determinism.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": p, "pack": p} for p in ["city96", "next"]],
    "jobs": dj})

# ---------------------------------------------------------------- 12 README compat rows: Qwen2.5-VL-7B, Qwen3-VL-32B (MiniMax H3 encoder), MiniMax H3
QVL = "Qwen2.5-VL-7B-Instruct-abliterated/Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf"
Q3VL = "qwen3vl_32b_obres/Qwen3-VL-32B-Instruct-MiniMax-H3-L0-49-UD-Q2_K_XL.gguf"
ENC_PACKS = ["city96", "next", "leejet", "molbal", "nif00", "chriscole", "calcuis", "rebel"]
qj = [{"id": f"qwen25vl_{pid}", "workflow": "qwenvl_encode", "timeout": 3600,
       "params": dict(te=QVL, prompt=P["flux"][pid], prompt_id=pid, cond_name=f"qwen25vl_{pid}")} for pid in ("F1", "F2")]
write("12a_qwen25vl_encode", {
    "description": "Qwen2.5-VL-7B Q4_K_M (+ mmproj in the folder) as the Qwen-Image text encoder (CLIPLoader(GGUF) type qwen_image), default memory mode. Conditioning saved per pack -> compat + bit identity.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 3600,
    "groups": [{"id": p + "_h", "pack": p, "helpers": True, "params_suffix": p} for p in ENC_PACKS],
    "jobs": qj})
mj = [{"id": "mm_encode_fox_608x352x22", "workflow": "minimax_encode", "timeout": 7200,
       "params": dict(te=Q3VL, prompt=FOX, prompt_id="FOX", width=608, height=352, frames=22, cond_name="mm_fox")}]
mgroups = []
for p in ["city96", "next", "leejet", "molbal", "nif00", "chriscole", "calcuis"]:
    mgroups.append({"id": p + "_h", "pack": p, "helpers": True, "params_suffix": p})
    mgroups.append({"id": p + "_h__novram", "pack": p, "helpers": True, "comfy_args": ["--novram"], "params_suffix": p + "__novram"})
write("12b_minimax_encode", {
    "description": "MiniMax H3 text encoder Qwen3-VL-32B UD-Q2_K_XL (+ BF16 mmproj), video_minimax_h3_t2v template node MiniMaxH3ImageToVideo, default mode and --novram. Conditioning saved per pack.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200, "groups": mgroups, "jobs": mj})
sj2 = [{"id": "mm_sample_fox_s42_608x352x22_8st", "workflow": "minimax_sample", "timeout": 14400,
        "params": dict(unet="minimax_h3_fl2va_pruned-Q4_K.gguf", cond_name="mm_fox__next__novram", width=608, height=352, frames=22, steps=8, seed=42, out_name="mm_out", quant="Q4_K")}]
write("12c_minimax_sample", {
    "description": "MiniMax H3 pruned Q4_K (sd.cpp GGUF, 11.4 GB) sampling half of video_minimax_h3_t2v (no turbo LoRA, 8 steps to keep it short), identical conditioning (Next, --novram) and empty AV latent. Output latent saved per pack.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 14400,
    "groups": [{"id": p + "_h", "pack": p, "helpers": True, "params_suffix": p} for p in ["city96", "next", "leejet", "molbal", "nif00", "chriscole", "calcuis"]]
              + [{"id": "next_relmmap_h", "pack": "next", "helpers": True, "env_vars": {"GGUF_RELEASE_MMAP": "1"}, "params_suffix": "next_relmmap"}],
    "jobs": sj2})

# ---------------------------------------------------------------- 12d Qwen3-VL-32B with the long prompt of the official video_minimax_h3_t2v template (OOM depends on prompt length?)
MM_TEMPLATE_PROMPT = "Realistic live-action cinematic look, action movie trailer: practical film photography style, a post-rain dusk metropolis, anamorphic lens, shallow depth of field, film grain, city volumetric fog, flying-car traffic between the towers, restrained grading for a premium feel, powerful natural movement.\n\nScene overview: at dusk on a cluster of skyscrapers, the protagonist is being chased, sprinting and leaping across rooftops, jumping from one building's roof to the next with pursuers closing in behind. This is the escape sequence of an action movie trailer: every leap is life-or-death, thrilling and fluid.\n\nStoryboard (each shot a separate scene, rapid cuts, all landing on the musical beats):\n[0s-1.5s] Shot 1: high side angle: the protagonist sprinting at the roof edge, pursuers appearing in the rooftop doorway behind him, wind catching his coat.\n[1s-2.5s] Shot 2: the protagonist leaps across the gap between buildings, body stretching mid-air, towers and flying-car light trails behind him, a slight slow-motion feel.\n[2.5s-4s] Shot 3: he lands, rolls and rises, low-angle shot, tower shadows and fog behind him, he keeps running.\n[4s-5s] Shot 4: freeze: the instant he hits the edge of the next roof and launches into the jump, silhouette, holding.\n\nCamera: each shot its own angle, cuts clean and hard, no dissolves, a slight frame jitter on the jumps.\n\nAudio: wind, rapid footsteps, city ambience, low score underneath, an accent hit on each leap, the score bursting at 4s, closing the last 1s.\n\nNo text, subtitles, logos or watermarks of any kind, no animation or cartoon rendering, no overly-CG look, keep the live-action texture."
write("12d_minimax_encode_long", {
    "description": "As 12b, default memory mode, with the official template's long prompt (several hundred tokens) instead of the short fox prompt.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": p + "_h", "pack": p, "helpers": True, "params_suffix": p} for p in ["next", "molbal", "nif00"]],
    "jobs": [{"id": "mm_encode_template_608x352x22", "workflow": "minimax_encode", "timeout": 7200,
              "params": dict(te=Q3VL, prompt=MM_TEMPLATE_PROMPT, prompt_id="MM_TEMPLATE", width=608, height=352, frames=22, cond_name="mm_tpl")}]})

# ---------------------------------------------------------------- 13 decode saved video latents (no diffusion model in memory)
R = "/mnt/nvme-data/gguf-bench/runs"
L = "ltx_Q4_K_M_fox_s42_640x352x97"
dj = [
    {"id": "dec_ltx__city96_next_leejet_molbal", "workflow": "ltx_decode", "timeout": 3600,
     "params": dict(video_latent=f"{R}/07b_ltx_stage1/next_h__r0/outputs/{L}/latent_00001_.latent", audio_latent=f"{R}/07b_ltx_stage1/next_h__r0/outputs/{L}/save_alatent_00001_.latent", tile=256, overlap=32, ttile=32, toverlap=8)},
    {"id": "dec_ltx__nif00", "workflow": "ltx_decode", "timeout": 3600,
     "params": dict(video_latent=f"{R}/07c_ltx_stage1_forks/nif00_h/outputs/{L}/latent_00001_.latent", audio_latent=f"{R}/07c_ltx_stage1_forks/nif00_h/outputs/{L}/save_alatent_00001_.latent", tile=256, overlap=32, ttile=32, toverlap=8)},
    {"id": "dec_minimax__next_leejet_molbal_chriscole_calcuis", "workflow": "minimax_decode", "timeout": 3600,
     "params": dict(latent="/mnt/nvme-data/gguf-bench/condcache/mm_out__next.latent.pt")},
]
write("13_decode", {
    "description": "VAE decode of the saved LTX-2.5 stage-1 and MiniMax H3 latents into MP4 with sound, in a ComfyUI process without the diffusion model (the in-workflow decode ran out of 4 GB VRAM). Identical latents are decoded once.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 3600, "evict_cache": False,
    "groups": [{"id": "decode_h", "pack": "next", "helpers": True}],
    "jobs": dj})

# ---------------------------------------------------------------- 14 MiniMax H3 full template run (turbo LoRA)
write("14_minimax_full", {
    "description": "Official video_minimax_h3_t2v template end to end in one graph with 'Enable Lightning LoRA' on: template prompt and seed, "
                   "0.4 MP 16:9 = 864x480, 5 s = 124 frames, turbo 8-step LoRA at 1.0, 8 steps. UNet Q4_K GGUF, Qwen3-VL-32B UD-Q2_K_XL GGUF.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 14400, "evict_cache": True,
    "groups": [{"id": "next_h", "pack": "next", "helpers": True, "params_suffix": "next"}],
    "jobs": [{"id": "mm_full_template_lora8_864x480x124", "workflow": "minimax_full", "timeout": 14400,
              "params": dict(te=Q3VL, unet="minimax_h3_fl2va_pruned-Q4_K.gguf", prompt=MM_TEMPLATE_PROMPT, prompt_id="MM_TEMPLATE",
                             width=864, height=480, frames=124, steps=8, seed=757358688076805,
                             lora="minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", lora_strength=1.0,
                             out_name="mm_full")}]})

# ---------------------------------------------------------------- 15 models on a slow disk (2.5" 5400 rpm HDD, ~90 MB/s, sda3 /run/media/zrn59/MyFiles)
# Same jobs as the NVMe suites (04/05/07b/12c), only the diffusion model is read from the HDD (models/diffusion_models/hdd -> HDD dir).
# One server per (model, pack), page cache of the model file evicted before each: every group starts cold from the HDD.
HDD = "hdd/"
HPACKS = [("city96", "city96", {}), ("next", "next", {}), ("nif00", "nif00", {}), ("next_relmmap", "next", {"GGUF_RELEASE_MMAP": "1"})]
hj, hg = [], []
for m, jl in (("z", [z_job("z_Q8_0_Z1_s42_1024", HDD + "z-image-turbo-Q8_0.gguf", "Z1", 42, 1024, 1024, quant="Q8_0"),
                     z_job("z_Q8_0_Z2_s42_1024", HDD + "z-image-turbo-Q8_0.gguf", "Z2", 42, 1024, 1024, quant="Q8_0")]),
              ("flux", [{"id": f"flux_Q8_0_{pid}_s42_1024", "workflow": "flux_schnell_t2i",
                         "params": dict(unet=HDD + "flux1-schnell-Q8_0.gguf", te="t5-v1_1-xxl-encoder-Q8_0.gguf", prompt=P["flux"][pid], prompt_id=pid,
                                        seed=42, width=1024, height=1024, quant="Q8_0")} for pid in ("F1", "F2")])):
    for gid, pack, ev in HPACKS:
        hg.append({"id": f"{gid}__{m}", "pack": pack, **({"env_vars": ev} if ev else {})})
    for j in jl:
        j["groups"] = [f"{gid}__{m}" for gid, _, _ in HPACKS]
        hj.append(j)
write("15a_hdd_image", {
    "description": "Z-Image Turbo Q8_0 (7.2 GB, fits in RAM) and FLUX.1 schnell Q8_0 (12.7 GB, close to RAM) read from a 5400 rpm HDD. "
                   "Per (model, pack): job 1 = cold load from the HDD, job 2 = warm. 2 rounds, packs alternated.",
    "env": "E1", "comfy_args": [], "rounds": 2, "timeout": 7200, "groups": hg, "jobs": hj})

vj, vg = [], []
LTXP = dict(unet=HDD + "LTX-2.5-Distilled-Q4_K_M.gguf", cond_name="ltx_fox", width=640, height=352, frames=97, seed=42, quant="Q4_K_M")
vj.append({"id": "ltx_Q4_K_M_fox_s42_640x352x97", "workflow": "ltx25_stage1", "timeout": 14400, "params": LTXP,
           "groups": [f"{g}__ltx" for g in ("city96", "next", "nif00", "next_relmmap")]})
vj.append({"id": "mm_sample_fox_s42_608x352x22_8st", "workflow": "minimax_sample", "timeout": 14400,
           "params": dict(unet=HDD + "minimax_h3_fl2va_pruned-Q4_K.gguf", cond_name="mm_fox__next__novram", width=608, height=352, frames=22,
                          steps=8, seed=42, out_name="mm_out_hdd", quant="Q4_K"),
           "groups": [f"{g}__mm" for g in ("leejet", "next", "molbal", "next_relmmap")]})
for g, pack, ev in [("city96", "city96", {}), ("next", "next", {}), ("nif00", "nif00", {}), ("next_relmmap", "next", {"GGUF_RELEASE_MMAP": "1"})]:
    vg.append({"id": f"{g}__ltx", "pack": pack, "helpers": True, **({"env_vars": ev} if ev else {})})
for g, pack, ev in [("leejet", "leejet", {}), ("next", "next", {}), ("molbal", "molbal", {}), ("next_relmmap", "next", {"GGUF_RELEASE_MMAP": "1"})]:
    vg.append({"id": f"{g}__mm", "pack": pack, "helpers": True, "params_suffix": g, **({"env_vars": ev} if ev else {})})
write("15b_hdd_video", {
    "description": "LTX-2.5 22B Q4_K_M (15.7 GB) and MiniMax H3 Q4_K (11.4 GB), both larger than free RAM, read from a 5400 rpm HDD; same jobs as 07b/07c and 12c. "
                   "city96 cannot load MiniMax H3 (unknown arch): leejet stands in as the 'copy into RAM' loader there. 1 round.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 14400, "groups": vg, "jobs": vj})

# ---------------------------------------------------------------- 15c NVMe twin of 15a (same groups/jobs, model from the NVMe) for a matched baseline
nj = json.loads(json.dumps(hj))
for j in nj:
    j["params"]["unet"] = j["params"]["unet"].replace(HDD, "")
write("15c_nvme_image", {
    "description": "Twin of 15a with the diffusion model read from the NVMe (Samsung PM991a): matched cold/warm baseline for the HDD test.",
    "env": "E1", "comfy_args": [], "rounds": 2, "timeout": 7200, "groups": json.loads(json.dumps(hg)), "jobs": nj})


# ================================================================ suites 16-20 (2026-11-27): everything the first report did not cover
P2 = json.loads((HERE / "prompts2.json").read_text())
MAIN5 = ["city96", "next", "leejet", "molbal", "nif00"]
QVL25 = "Qwen2.5-VL-7B-Instruct-abliterated/Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf"
QVL8 = "qwen3vl_8b/Qwen3-VL-8B-Instruct-Q4_K_M.gguf"
QVL4 = "qwen3vl_4b/Qwen3-VL-4B-Instruct-Q4_K_M.gguf"
T5Q8 = "t5-v1_1-xxl-encoder-Q8_0.gguf"
F2_ = dict(cls="EmptyFlux2LatentImage")


def lat(cls, w, h, **kw):
    return dict({"class": cls, "width": w, "height": h}, **kw)


def ks(steps, cfg, sampler="euler", scheduler="simple"):
    return {"mode": "ksampler", "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": scheduler}


def custom(guider, sigmas, sampler="euler"):
    return {"mode": "custom", "guider": guider, "sigmas": sigmas, "sampler": sampler}


# model id -> (template, base params, [(prompt, negative|None, seed)], heavy)
MODELS16 = {
    "ernie_turbo": ("image_ernie_image_turbo", dict(unet="ernie-image-turbo-Q4_K_M.gguf", quant="Q4_K_M", clip=dict(kind="single", names=["Ministral-3-3B-Base-2512.Q8_0.gguf"], type="flux2"),
                    vae="flux2-vae.safetensors", latent=lat("EmptyFlux2LatentImage", 1024, 1024), sampling=ks(8, 1.0), negative=None),
                    [(P2["ernie"], 42), (P["zimage"]["Z2"], 1234)], False),
    "neta_lumina": ("image_netayume_lumina_t2i", dict(unet="NetaYumev2plus_unet_q4_k_m.gguf", quant="Q4_K_M", clip=dict(kind="single", names=["gemma-2-2b-it-Q8_0.gguf"], type="lumina2"),
                    vae="ae.safetensors", msamp=["AuraFlow", 4], latent=lat("EmptySD3LatentImage", 1024, 1024), sampling=ks(30, 4.0, "res_multistep"), negative=P2["neta_neg"]),
                    [(P2["neta"], 42)], False),
    "newbie": ("image_newbieimage_exp0_1-t2i", dict(unet="NewBie-Image-Exp0.1-bf16.safetensors", unet_loader="stock", quant="bf16 (stock loader)",
                    clip=dict(kind="dual", names=["gemma-3-4b-it-Q8_0.gguf", "jina_clip_v2_bf16.safetensors"], type="newbie"),
                    vae="ae.safetensors", msamp=["AuraFlow", 6], latent=lat("EmptySD3LatentImage", 1024, 1536), sampling=ks(20, 5.5, "res_multistep"), negative=P2["newbie_neg"]),
                    [(P2["newbie"], 42)], True),
    "hidream_fast": ("hidream_i1_fast", dict(unet="hidream-i1-fast-Q3_K_M.gguf", quant="Q3_K_M",
                    clip=dict(kind="quad", names=["clip_l_hidream.safetensors", "clip_g_hidream.safetensors", T5Q8, "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"]),
                    vae="ae.safetensors", msamp=["SD3", 3], latent=lat("EmptySD3LatentImage", 1024, 1024), sampling=ks(16, 1.0, "lcm", "normal"), negative=P2["hidream_neg"]),
                    [(P2["hidream"], 42)], True),
    "sd35_medium": ("sd3.5_simple_example", dict(unet="sd3.5_medium-Q4_K_M.gguf", quant="Q4_K_M", clip=dict(kind="triple", names=["clip_l.safetensors", "clip_g.safetensors", T5Q8], type="sd3"),
                    vae="sd35_vae.safetensors", latent=lat("EmptySD3LatentImage", 1024, 1024), sampling=ks(20, 4.01, "euler", "sgm_uniform"), negative=""),
                    [(P2["sd35"], 42), (P["flux"]["F2"], 1234)], False),
    "sd35_large_turbo": ("sd3.5_simple_example", dict(unet="sd3.5_large_turbo-Q4_0.gguf", quant="Q4_0", clip=dict(kind="triple", names=["clip_l.safetensors", "clip_g.safetensors", T5Q8], type="sd3"),
                    vae="sd35_vae.safetensors", latent=lat("EmptySD3LatentImage", 1024, 1024), sampling=ks(4, 1.0, "euler", "sgm_uniform"), negative=""),
                    [(P2["sd35"], 42), (P["flux"]["F2"], 1234)], False),
    "chroma_hd": ("image_chroma_text_to_image", dict(unet="Chroma1-HD-Q4_K_M.gguf", quant="Q4_K_M", clip=dict(kind="single", names=[T5Q8], type="chroma"), t5opts=True,
                    vae="ae.safetensors", msamp=["AuraFlow", 1], latent=lat("EmptySD3LatentImage", 1024, 1024),
                    sampling=custom(3.5, {"type": "basic", "scheduler": "beta", "steps": 26}), negative=P2["chroma_neg"]),
                    [(P2["chroma"], 42)], False),
    "flux_dev": ("flux_dev_full_text_to_image", dict(unet="flux1-dev-Q4_K_S.gguf", quant="Q4_K_S", clip=dict(kind="dual", names=["clip_l.safetensors", T5Q8], type="flux"),
                    vae="ae.safetensors", latent=lat("EmptySD3LatentImage", 1024, 1024), sampling=ks(20, 1.0), negative=None),
                    [(P2["flux_dev"], 42), (P["flux"]["F1"], 1234)], False),
    "flux2_klein4b": ("image_flux2_klein_text_to_image", dict(unet="flux-2-klein-4b-Q4_0.gguf", quant="Q4_0 (sd.cpp file)", clip=dict(kind="single", names=["Qwen3-4B-Q8_0.gguf"], type="flux2"),
                    vae="flux2-vae.safetensors", latent=lat("EmptyFlux2LatentImage", 1024, 1024), sampling=custom(1.0, {"type": "flux2", "steps": 4}), negative=None),
                    [(P2["flux2_klein"], 42), (P["zimage"]["Z2"], 1234)], False),
    "flux3_klein": ("image_flux3_klein_distilled_t2i", dict(unet="flux3-image-klein-Q4_0.gguf", quant="Q4_0 (sd.cpp file)", clip=dict(kind="single", names=[QVL4], type="flux3"),
                    vae="flux2-vae.safetensors", latent=lat("EmptyFlux2LatentImage", 1024, 1024), sampling=ks(16, 1.0), negative=""),
                    [(P2["flux3"], 42), (P["zimage"]["Z2"], 1234)], False),
    "krea2_turbo": ("image_krea2_turbo_t2i", dict(unet="Krea-2-Turbo-Q4_K_M.gguf", quant="Q4_K_M", clip=dict(kind="single", names=[QVL4], type="krea2"),
                    vae="qwen_image_vae.safetensors", latent=lat("EmptyLatentImage", 1024, 1024), sampling=ks(8, 1.0), negative=None),
                    [(P2["krea2"], 42), (P2["krea2"] + ", muted minimalist sketch style", 42, [["krea2_darkbrush.safetensors", 0.8]])], False),
    "ideogram4": ("image_ideogram4_t2i", dict(unet="ideogram4-Q4_0.gguf", unet_uncond="ideogram4_uncond-Q4_0.gguf", quant="Q4_0 (sd.cpp files)",
                    clip=dict(kind="single", names=[QVL8], type="ideogram4"), vae="flux2-vae.safetensors", width=1024, height=1024, steps=20),
                    [(P2["ideogram4"], 42)], True),
    "qwen_image21_turbo": ("image_qwen_image_2_1_turbo_t2i", dict(unet="qwen-image-2.1-turbo-Q4_K_M.gguf", quant="Q4_K_M", clip=dict(kind="single", names=[QVL8], type="qwen_image"),
                    vae="qwen_image_2.1_vae_bf16.safetensors", enc="qwen21", qwen21_cache=True, latent=lat("EmptyLatentImage", 1024, 1024),
                    sampling=custom(1.0, {"type": "manual", "sigmas": "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"}), negative=""),
                    [(P2["qwen21"], 42), (P["zimage"]["Z2"], 1234)], False),
    "qwen_image21_sdcpp": ("image_qwen_image_2_1_t2i", dict(unet="qwen_image_2.1-Q4_0.gguf", quant="Q4_0 (sd.cpp file)", clip=dict(kind="single", names=[QVL8], type="qwen_image"),
                    vae="qwen_image_2.1_vae_bf16.safetensors", enc="qwen21", qwen21_cache=True, latent=lat("EmptyLatentImage", 1024, 1024), sampling=ks(25, 1.0), negative=""),
                    [(P2["qwen21"], 42)], False),
    "qwen_image": ("image_qwen_image", dict(unet="Qwen_Image-Q3_K_M.gguf", quant="Q3_K_M", clip=dict(kind="single", names=[QVL25], type="qwen_image"),
                    vae="qwen_image_vae.safetensors", loras=[["Qwen-Image-Lightning-8steps-V1.0.safetensors", 1.0]], msamp=["AuraFlow", 3.1],
                    latent=lat("EmptySD3LatentImage", 1328, 1328), sampling=ks(8, 1.0), negative=""),
                    [(P2["qwen_image"], 42)], True),
    # lightx2v 4-step LoRA is distilled from the plain 480p_t2v (not cfg_distilled); lightx2v card: 4 steps, cfg 1, shift 9
    "hv15_480p": ("video_hunyuan_video_1.5_720p_t2v", dict(unet="hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf", quant="Q4_K_M",
                    clip=dict(kind="dual", names=[QVL25, "byt5_small_glyphxl_fp16.safetensors"], type="hunyuan_video_15"),
                    vae="hunyuanvideo15_vae_fp16.safetensors", loras=[["hunyuanvideo1.5_t2v_480p_lightx2v_4step_lora_rank_32_bf16.safetensors", 1.0]], msamp=["SD3", 9],
                    latent=lat("EmptyHunyuanVideo15Latent", 848, 480, length=61), sampling=custom(1.0, {"type": "basic", "scheduler": "simple", "steps": 4}), negative="", fps=24),
                    [(P2["hv15"], 42)], True),
}
mj, mg = [], []
for mid, (tpl, base, prompts, heavy) in MODELS16.items():
    for pk in MAIN5:
        mg.append({"id": f"{pk}__{mid}", "pack": pk})
    for i, pr in enumerate(prompts):
        text, seed = pr[0], pr[1]
        prm = dict(base, prompt=text, seed=seed, template=tpl, model=mid)
        if len(pr) > 2:
            prm["loras"] = pr[2]
        wfname = "ideogram4" if mid == "ideogram4" else "gen"
        tag = "lora" if len(pr) > 2 else f"p{i + 1}"
        mj.append({"id": f"{mid}_{tag}_s{seed}", "workflow": wfname, "params": prm, "groups": [f"{pk}__{mid}" for pk in MAIN5], "timeout": 7200 if heavy else 3600})
write("16a_models", {
    "description": "Models and text encoders the first report did not cover, each with the settings of its official template; one server per (pack, model), "
                   "page cache evicted first (job 1 = cold). Covers the README claims for llama / mistral3 / gemma2 / gemma3 / qwen2vl / qwen3vl GGUF encoders, "
                   "Triple/Quadruple CLIP loaders, sd.cpp fingerprints (FLUX.2 klein, FLUX.3 klein, Ideogram 4, Qwen-Image 2.1) and LoRAs on new models.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 3600, "groups": mg, "jobs": mj})

# ---------------------------------------------------------------- 16b synthetic TQ / low IQ UNets, Advanced loader options with a LoRA
qj = []
QPACKS = ["city96", "next", "leejet", "molbal", "nif00", "rebel", "chriscole", "calcuis"]
for q in ("TQ1_0", "TQ2_0", "IQ2_XS", "IQ2_XXS", "IQ1_S"):
    for pid in ("A1", "A3"):
        j = anima_job(f"lowq_{q}_{pid}_s42_1024", f"anima-turbo-v1.1-{q}-synthetic.gguf", pid, 42, 1024, 1024)
        j["params"]["quant"] = q + " (synthetic, uniform imatrix)"; j["groups"] = QPACKS; qj.append(j)
for pod in (False, True):
    for pdt in ("default", "float16", "bfloat16", "float32"):
        j = anima_job(f"adv_pod-{int(pod)}_pd-{pdt}_lora_A3_s42_1024", "anima-base-v1.0-Q8_0.gguf", "A3", 42, 1024, 1024, loader="gguf_adv",
                      dequant_dtype="default", patch_dtype=pdt, patch_on_device=pod, lora="anima-turbo-lora-v0.2.safetensors", lora_strength=1.0)
        j["groups"] = ["city96", "next"]; qj.append(j)
write("16b_quants_opts", {
    "description": "Synthetic Anima UNets in TQ1_0/TQ2_0 and IQ2_XS/IQ2_XXS/IQ1_S (llama.cpp b3962 + city96 patch, IQ exclusion removed, uniform importance matrix), "
                   "and the Advanced loader's patch_on_device / patch_dtype with a LoRA (anima-base Q8_0 + turbo LoRA).",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": p, "pack": p} for p in QPACKS], "jobs": qj})

# ---------------------------------------------------------------- 16c gguf-py 0.17.1 and master (PYTHONPATH overlay over E1's 0.19.0)
OV = "/home/zrn59/gguf-bench-venvs/gguf-overlays"
gj = []
for jid, unet, pid in (("anima_Q4_K_M_A1_s42_1024", "anima-turbo-v1.1-Q4_K_M.gguf", "A1"), ("anima_IQ3_XXS_A1_s42_1024", "anima-turbo-v1.1-IQ3_XXS-synthetic.gguf", "A1"),
                       ("anima_TQ1_0_A1_s42_1024", "anima-turbo-v1.1-TQ1_0-synthetic.gguf", "A1"), ("anima_IQ2_XS_A1_s42_1024", "anima-turbo-v1.1-IQ2_XS-synthetic.gguf", "A1")):
    j = anima_job(jid, unet, pid, 42, 1024, 1024); j["groups"] = None; gj.append(j)
for te in ("UD-IQ1_S", "UD-IQ2_M"):
    gj.append(z_job(f"zte-{te}_Z1_s42_1024", "z-image-turbo-Q4_K_M.gguf", "Z1", 42, 1024, 1024, te=f"Qwen3-4B-{te}.gguf", te_loader="gguf", quant="Q4_K_M", te_quant=te))
gj.append({"id": "flux_Q4_K_S_F1_s42_1024", "workflow": "flux_schnell_t2i",
           "params": dict(unet="flux1-schnell-Q4_K_S.gguf", te=T5Q8, prompt=P["flux"]["F1"], prompt_id="F1", seed=42, width=1024, height=1024, quant="Q4_K_S")})
ggroups = []
for ver in ("0.19.0", "0.17.1", "master"):
    for pk in ("city96", "next"):
        g = {"id": f"{pk}__gguf-{ver}", "pack": pk}
        if ver != "0.19.0":
            g["env_vars"] = {"PYTHONPATH": f"{OV}/gguf-{ver}"}
        ggroups.append(g)
for j in gj:
    j["groups"] = [g["id"] for g in ggroups]
write("16c_gguf_versions", {
    "description": "gguf-py versions: E1 (0.19.0) vs 0.17.1 and llama.cpp master (ed2153e, 2026-11-26) put first on PYTHONPATH. Same jobs, outputs must not change.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 3600, "groups": ggroups, "jobs": gj})

# ---------------------------------------------------------------- 16d LTX-2.5 full two-stage template (README video: 1280x704, 97 frames, 25 min)
write("16d_ltx_full", {
    "description": "Official video_ltx2_5_t2v end to end after the text encoder: stage 1 640x352, latent upsampler x2, stage 2 1280x704, 97 frames, "
                   "VAEDecodeTiled + audio decode. Conditioning = Gemma 4 GGUF encoding by Next (07a, ltx_fox), so city96 can run the transformer too.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 21600,
    "groups": [{"id": "next_h", "pack": "next", "helpers": True}, {"id": "city96_h", "pack": "city96", "helpers": True}],
    "jobs": [{"id": "ltx_full_Q4_K_M_fox_s42_1280x704x97", "workflow": "ltx25_full", "timeout": 21600,
              "params": dict(unet="LTX-2.5-Distilled-Q4_K_M.gguf", cond_name="ltx_fox", width=640, height=352, frames=97, seed=42, quant="Q4_K_M")},
             # 512/64/64/16 (template tiling) runs out of VRAM in the decode on 4 GB at 1280x704 -> smaller tiles
             {"id": "ltx_full_Q4_K_M_fox_s42_1280x704x97_tile256", "workflow": "ltx25_full", "timeout": 21600,
              "params": dict(unet="LTX-2.5-Distilled-Q4_K_M.gguf", cond_name="ltx_fox", width=640, height=352, frames=97, seed=42, quant="Q4_K_M",
                             tile=256, overlap=32, ttile=32, toverlap=8)}]})

# ---------------------------------------------------------------- 17a Wan 2.2 T2V A14B: two 9.6 GB models (14.3 GB together, more than free RAM)
write("17a_wan14b", {
    "description": "Official video_wan2_2_14B_t2v (lightx2v 4-step LoRAs, the template default): high- and low-noise A14B Q3_K_M GGUFs (QuantStack, 7.2 GB each), "
                   "640x640, 81 frames, 2+2 steps, UMT5 Q8_0 GGUF. Both models together (14.3 GB) do not fit in free RAM (about 9.5 GB).",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 14400,
    "groups": [{"id": "city96", "pack": "city96"}, {"id": "next", "pack": "next"}, {"id": "next_relmmap", "pack": "next", "env_vars": {"GGUF_RELEASE_MMAP": "1"}},
               {"id": "molbal", "pack": "molbal"}, {"id": "nif00", "pack": "nif00"}],
    "jobs": [{"id": "wan14b_Q3_K_M_s42_640x640x81", "workflow": "wan14b_t2v", "timeout": 14400,
              "params": dict(unet_high="Wan2.2-T2V-A14B-HighNoise-Q3_K_M.gguf", unet_low="Wan2.2-T2V-A14B-LowNoise-Q3_K_M.gguf", quant="Q3_K_M",
                             clip=dict(kind="single", names=["umt5-xxl-encoder-Q8_0.gguf"], type="wan"), vae="wan_2.1_vae.safetensors",
                             loras_high=[["wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors", 1.0]],
                             loras_low=[["wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors", 1.0]],
                             prompt=P2["wan14b"], negative=P2["wan14b_neg"], seed=42, width=640, height=640, frames=81, template="video_wan2_2_14B_t2v")},
             # 81 frames: the FFN activation alone (886 MiB) does not fit on 4 GB in any pack -> 33 frames at the template resolution
             {"id": "wan14b_Q3_K_M_s42_640x640x33", "workflow": "wan14b_t2v", "timeout": 14400,
              "params": dict(unet_high="Wan2.2-T2V-A14B-HighNoise-Q3_K_M.gguf", unet_low="Wan2.2-T2V-A14B-LowNoise-Q3_K_M.gguf", quant="Q3_K_M",
                             clip=dict(kind="single", names=["umt5-xxl-encoder-Q8_0.gguf"], type="wan"), vae="wan_2.1_vae.safetensors",
                             loras_high=[["wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors", 1.0]],
                             loras_low=[["wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors", 1.0]],
                             prompt=P2["wan14b"], negative=P2["wan14b_neg"], seed=42, width=640, height=640, frames=33, template="video_wan2_2_14B_t2v")}]})

# ---------------------------------------------------------------- 17b switching models in one server (sum of models > RAM)
def flux_gen(jid, unet, pid, seed=42, loras=None, te=T5Q8, steps=4, quant=None):
    return {"id": jid, "workflow": "gen", "params": dict(unet=unet, quant=quant, clip=dict(kind="dual", names=["clip_l.safetensors", te], type="flux"), vae="ae.safetensors",
            latent=lat("EmptySD3LatentImage", 1024, 1024), sampling=ks(steps, 1.0), negative="", prompt=P["flux"][pid], prompt_id=pid, seed=seed,
            loras=loras, template="flux_schnell")}


def z_gen(jid, unet, pid, seed=42, loras=None, quant=None):
    return {"id": jid, "workflow": "gen", "params": dict(unet=unet, quant=quant, clip=dict(kind="single", names=["qwen_3_4b.safetensors"], type="lumina2", loader="stock"),
            vae="ae.safetensors", msamp=["AuraFlow", 3], latent=lat("EmptySD3LatentImage", 1024, 1024), sampling=ks(8, 1.0, "res_multistep"), negative=None,
            prompt=P["zimage"][pid], prompt_id=pid, seed=seed, loras=loras, template="image_z_image_turbo")}


sw = [flux_gen("s1_flux_Q8_0_F1", "flux1-schnell-Q8_0.gguf", "F1", quant="Q8_0"),
      z_gen("s2_z_Q8_0_Z1", "z-image-turbo-Q8_0.gguf", "Z1", quant="Q8_0"),
      flux_gen("s3_fluxdev_Q4_K_S_F2", "flux1-dev-Q4_K_S.gguf", "F2", steps=20, quant="Q4_K_S"),
      flux_gen("s4_flux_Q8_0_F2", "flux1-schnell-Q8_0.gguf", "F2", quant="Q8_0"),
      z_gen("s5_z_Q8_0_Z2", "z-image-turbo-Q8_0.gguf", "Z2", quant="Q8_0"),
      flux_gen("s6_flux_Q8_0_F3", "flux1-schnell-Q8_0.gguf", "F3", quant="Q8_0")]
write("17b_switch", {
    "description": "A user switching workflows in one ComfyUI session: FLUX schnell Q8_0 -> Z-Image Q8_0 -> FLUX dev Q4_K_S -> FLUX schnell Q8_0 -> Z-Image Q8_0 -> FLUX schnell Q8_0 "
                   "(26.7 GB of distinct models, more than RAM). Every switch time and RAM/swap use is recorded.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200,
    "groups": [{"id": "city96", "pack": "city96"}, {"id": "next", "pack": "next"}, {"id": "next_relmmap", "pack": "next", "env_vars": {"GGUF_RELEASE_MMAP": "1"}},
               {"id": "nif00", "pack": "nif00"}],
    "jobs": sw})

# ---------------------------------------------------------------- 17c smaller-RAM machine: cgroup memory.max (systemd-run --user --scope)
LIM = {"ram8_swap": ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=8G"],
       "ram8_noswap": ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0"]}
sr = [z_gen("z_Q8_0_Z1", "z-image-turbo-Q8_0.gguf", "Z1", quant="Q8_0"), z_gen("z_Q8_0_Z2", "z-image-turbo-Q8_0.gguf", "Z2", quant="Q8_0")]
fr = [flux_gen("flux_Q8_0_F1", "flux1-schnell-Q8_0.gguf", "F1", quant="Q8_0"), flux_gen("flux_Q8_0_F2", "flux1-schnell-Q8_0.gguf", "F2", quant="Q8_0")]
cg, cj = [], []
for lid, pre in LIM.items():
    for pk, ev in (("city96", {}), ("next", {}), ("next_relmmap", {"GGUF_RELEASE_MMAP": "1"})):
        for m in ("z", "flux"):
            cg.append({"id": f"{pk}__{lid}__{m}", "pack": "next" if pk == "next_relmmap" else pk, "cmd_prefix": pre, **({"env_vars": ev} if ev else {})})
for j in sr:
    j["groups"] = [g["id"] for g in cg if g["id"].endswith("__z")]; cj.append(j)
for j in fr:
    j["groups"] = [g["id"] for g in cg if g["id"].endswith("__flux")]; cj.append(j)
write("17c_small_ram", {
    "description": "An 8 GB RAM machine, emulated with a cgroup limit on the ComfyUI process (memory.max=8G; page cache counts too), with swap allowed and with swap off (memory.swap.max=0). "
                   "Z-Image Q8_0 (7.2 GB) and FLUX schnell Q8_0 (12.7 GB).",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200, "groups": cg, "jobs": cj})

# ---------------------------------------------------------------- 17d HDD again with the slow-disk check in Next (local branch next_fs)
hj2 = json.loads(json.dumps(hj))
hg2 = []
for m in ("z", "flux"):
    hg2.append({"id": f"next_fs__{m}", "pack": "next_fs"})
for j in hj2:
    m = "z" if j["id"].startswith("z_") else "flux"
    j["groups"] = [f"next_fs__{m}"]
vj2 = json.loads(json.dumps(vj))
vj2[0]["groups"] = ["next_fs__ltx"]
vj2[1]["groups"] = ["next_fs__mm"]
hg2 += [{"id": "next_fs__ltx", "pack": "next_fs", "helpers": True}, {"id": "next_fs__mm", "pack": "next_fs", "helpers": True, "params_suffix": "next_fs"}]
nvj = json.loads(json.dumps(hj2[2:]))  # NVMe control: on an undetectable (btrfs) NVMe next_fs must behave like next
for j in nvj:
    j["id"] = j["id"] + "__nvme"; j["params"]["unet"] = j["params"]["unet"].replace(HDD, ""); j["groups"] = ["next_fs__flux_nvme"]
hg2.append({"id": "next_fs__flux_nvme", "pack": "next_fs"})
write("17d_hdd_fs_image", {
    "description": "15a jobs on the HDD with next_fs = Next + 'copy to RAM when comfy.storage.fast_storage(path) is False' (local branch bench-fast-storage, 46811d6), 2 rounds like 15a; "
                   "plus the FLUX Q8_0 jobs from the NVMe as a no-regression control (btrfs NVMe: fast_storage is None, next_fs must behave like next).",
    "env": "E1", "comfy_args": [], "rounds": 2, "timeout": 7200,
    "groups": [g for g in hg2 if g["id"] in ("next_fs__z", "next_fs__flux", "next_fs__flux_nvme")], "jobs": hj2 + nvj})
write("17e_hdd_fs_video", {
    "description": "15b jobs (LTX-2.5 stage 1, MiniMax H3 sampling) on the HDD with next_fs, 1 round.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 14400,
    "groups": [g for g in hg2 if g["id"] in ("next_fs__ltx", "next_fs__mm")], "jobs": vj2})

# ---------------------------------------------------------------- 18a LoRA on FLUX and Z-Image (one and two LoRAs), with no-LoRA twins in the same server
lj2 = []
for q in ("Q8_0", "Q4_K_S"):
    u = f"flux1-schnell-{q}.gguf"
    lj2.append(flux_gen(f"flux_{q}_nolora_F1", u, "F1", quant=q))
    lj2.append(flux_gen(f"flux_{q}_realism_F1", u, "F1", loras=[["flux_xlabs_realism_lora.safetensors", 1.0]], quant=q))
    lj2.append(flux_gen(f"flux_{q}_realism+details_F1", u, "F1", loras=[["flux_xlabs_realism_lora.safetensors", 0.8], ["FLUX-dev-lora-add_details.safetensors", 0.8]], quant=q))
lj2.append(flux_gen("fluxdev_Q4_K_S_details_F2", "flux1-dev-Q4_K_S.gguf", "F2", steps=20, loras=[["FLUX-dev-lora-add_details.safetensors", 1.0]], quant="Q4_K_S"))
for q in ("Q8_0", "Q4_K_M"):
    u = f"z-image-turbo-{q}.gguf"
    lj2.append(z_gen(f"z_{q}_nolora_Z1", u, "Z1", quant=q))
    lj2.append(z_gen(f"z_{q}_pixel_Z1", u, "Z1", loras=[["pixel_art_style_z_image_turbo.safetensors", 1.0]], quant=q))
    lj2.append(z_gen(f"z_{q}_pixel+painting_Z1", u, "Z1", loras=[["pixel_art_style_z_image_turbo.safetensors", 0.7], ["Classic_Painting_Z_Image_Turbo_v1.safetensors", 0.7]], quant=q))
lg2 = []
for pk in MAIN5:
    lg2 += [{"id": f"{pk}__flux", "pack": pk}, {"id": f"{pk}__z", "pack": pk}]
for j in lj2:
    j["groups"] = [f"{pk}__{'flux' if 'flux' in j['id'] else 'z'}" for pk in MAIN5]
write("18a_lora", {
    "description": "LoRAs beyond Anima: FLUX schnell Q8_0/Q4_K_S with the XLabs realism LoRA and realism + add-details (two LoRAs), FLUX dev Q4_K_S + add-details, "
                   "Z-Image Q8_0/Q4_K_M with a pixel-art LoRA and pixel-art + classic-painting. Each with its no-LoRA twin in the same server (speed cost of the LoRA).",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 3600, "groups": lg2, "jobs": lj2})

# ---------------------------------------------------------------- 18b MiniMax full template on molbal and Next with the forced copy
write("18b_minimax_full_forks", {
    "description": "Same job as suite 14 (official MiniMax H3 template with turbo LoRA, 864x480x124) on molbal (the only other pack that loads both the 32B encoder and the "
                   "transformer) and on Next with GGUF_RELEASE_MMAP=1.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 14400, "evict_cache": True,
    "groups": [{"id": "molbal_h", "pack": "molbal", "helpers": True, "params_suffix": "molbal"},
               {"id": "next_relmmap_h", "pack": "next", "helpers": True, "params_suffix": "next_relmmap", "env_vars": {"GGUF_RELEASE_MMAP": "1"}}],
    "jobs": json.loads(json.dumps(json.loads((OUT / "14_minimax_full.json").read_text())["jobs"]))})

# ---------------------------------------------------------------- 20a speed with alternating rounds (FLUX, Z-Image, Wan 5B)
sj = [{"id": "flux_Q8_0_F1_s42_1024", "workflow": "flux_schnell_t2i", "params": dict(unet="flux1-schnell-Q8_0.gguf", te=T5Q8, prompt=P["flux"]["F1"], prompt_id="F1", seed=42, width=1024, height=1024, quant="Q8_0")},
      {"id": "flux_Q4_K_S_F1_s42_1024", "workflow": "flux_schnell_t2i", "params": dict(unet="flux1-schnell-Q4_K_S.gguf", te=T5Q8, prompt=P["flux"]["F1"], prompt_id="F1", seed=42, width=1024, height=1024, quant="Q4_K_S")},
      z_job("z_Q8_0_Z1_s42_1024", "z-image-turbo-Q8_0.gguf", "Z1", 42, 1024, 1024, quant="Q8_0"),
      z_job("z_Q4_K_M_Z1_s42_1024", "z-image-turbo-Q4_K_M.gguf", "Z1", 42, 1024, 1024, quant="Q4_K_M"),
      {"id": "wan_Q4_K_M_W1_s42_832x480x33", "workflow": "wan5b_t2v", "params": dict(unet="Wan2.2-TI2V-5B-Q4_K_M.gguf", te="umt5-xxl-encoder-Q8_0.gguf", te_loader="gguf",
            prompt=P["wan"]["W1"], prompt_id="W1", seed=42, width=832, height=480, frames=33, steps=20, cfg=5.0, quant="Q4_K_M")}]
spg = []
for m, ids in (("flux8", ["flux_Q8_0_F1_s42_1024"]), ("flux4", ["flux_Q4_K_S_F1_s42_1024"]), ("z", ["z_Q8_0_Z1_s42_1024", "z_Q4_K_M_Z1_s42_1024"]), ("wan", ["wan_Q4_K_M_W1_s42_832x480x33"])):
    for pk in ("city96", "next"):
        spg.append({"id": f"{pk}__{m}", "pack": pk})
    for j in sj:
        if j["id"] in ids:
            j["groups"] = [f"{pk}__{m}" for pk in ("city96", "next")]
write("20a_speed_rounds", {
    "description": "Speed with 3 alternating rounds (city96, next, city96, next ...) for the models that had a single run in suites 04-06: FLUX schnell Q8_0 and Q4_K_S, Z-Image Q8_0/Q4_K_M, Wan 5B Q4_K_M.",
    "env": "E1", "comfy_args": [], "rounds": 3, "timeout": 7200, "groups": spg, "jobs": sj})

# ---------------------------------------------------------------- 20b FLUX schnell bf16 reference (quality of the GGUF quants)
rj = []
for pid in ("F1", "F2", "F3"):
    rj.append({"id": f"flux_bf16_{pid}_s42_1024", "workflow": "flux_schnell_t2i",
               "params": dict(unet="flux1-schnell-bf16.safetensors", unet_loader="stock", te=T5Q8, prompt=P["flux"][pid], prompt_id=pid, seed=42, width=1024, height=1024, quant="bf16")})
write("20b_flux_ref", {
    "description": "FLUX.1 schnell bf16 (official 23.8 GB safetensors, stock UNETLoader, read from the HDD) with the same T5 Q8_0 GGUF as suite 05: reference for the quality of the FLUX GGUF quants.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 7200, "groups": [{"id": "next", "pack": "next"}], "jobs": rj})

# ---------------------------------------------------------------- 20c Nif00 determinism with and without dynamic VRAM
nd = []
for rep in (1, 2, 3):
    nd.append({"id": f"flux_Q4_K_S_F1_s42_1024__rep{rep}", "workflow": "flux_schnell_t2i",
               "params": dict(unet="flux1-schnell-Q4_K_S.gguf", te=T5Q8, prompt=P["flux"]["F1"], prompt_id="F1", seed=42, width=1024, height=1024, quant="Q4_K_S")})
    j = anima_job(f"anima_Q4_K_M_A3_s42_1024__rep{rep}", "anima-turbo-v1.1-Q4_K_M.gguf", "A3", 42, 1024, 1024); j["params"]["quant"] = "Q4_K_M"; nd.append(j)
write("20c_nif00_determinism", {
    "description": "Nif00 run-to-run determinism: FLUX Q4_K_S and Anima Q4_K_M 3x in one server, default (dynamic VRAM) and --disable-dynamic-vram; city96 default as control.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 3600,
    "groups": [{"id": "nif00__default", "pack": "nif00"}, {"id": "nif00__nodyn", "pack": "nif00", "comfy_args": ["--disable-dynamic-vram"]},
               {"id": "city96__default", "pack": "city96"}], "jobs": nd})

# ---------------------------------------------------------------- 20d text encoders: load + encode time, encoding identity
ENC = [("t5_Q8_0", T5Q8, "sd3"), ("umt5_Q8_0", "umt5-xxl-encoder-Q8_0.gguf", "wan"), ("qwen3_4b_Q8_0", "Qwen3-4B-Q8_0.gguf", "lumina2"),
       ("qwen3_4b_UD-IQ2_XXS", "Qwen3-4B-UD-IQ2_XXS.gguf", "lumina2"), ("qwen3_4b_UD-IQ1_S", "Qwen3-4B-UD-IQ1_S.gguf", "lumina2"),
       ("qwen25vl_7b_Q4_K_M", QVL25, "qwen_image"), ("llama31_8b_Q4_K_M", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "hidream"),
       ("gemma2_2b_Q8_0", "gemma-2-2b-it-Q8_0.gguf", "lumina2"), ("ministral3_3b_Q8_0", "Ministral-3-3B-Base-2512.Q8_0.gguf", "flux2"),
       ("qwen3vl_4b_Q4_K_M", QVL4, "krea2"), ("qwen3vl_8b_Q4_K_M", QVL8, "ideogram4")]
ej = []
for eid, f, t in ENC:
    for k, pid in enumerate(("F1", "F2")):
        ej.append({"id": f"enc_{eid}_{pid}", "workflow": "encode_only",
                   "params": dict(clip=dict(kind="single", names=[f], type=t), prompt=P["flux"][pid], prompt_id=pid, cond_name=f"enc_{eid}_{pid}", te=f)})
write("20d_encoders", {
    "description": "GGUF text encoders alone: CLIPLoader(GGUF) + CLIPTextEncode, prompt 1 (cold: includes loading) and prompt 2 (warm), conditioning saved per pack for identity.",
    "env": "E1", "comfy_args": [], "rounds": 1, "timeout": 3600,
    "groups": [{"id": f"{pk}_h", "pack": pk, "helpers": True, "params_suffix": pk} for pk in MAIN5], "jobs": ej})

# ---------------------------------------------------------------- 20e CPU only (--cpu)
cj2 = []
for q in ("Q4_K_M", "Q8_0"):
    j = anima_job(f"cpu_anima_{q}_A1_s42_512", f"anima-turbo-v1.1-{q}.gguf", "A1", 42, 512, 512); j["params"]["quant"] = q; j["groups"] = ["city96", "next", "leejet"]; cj2.append(j)
j = anima_job("cpu_anima_IQ3_XXS_A1_s42_512", "anima-turbo-v1.1-IQ3_XXS-synthetic.gguf", "A1", 42, 512, 512); j["groups"] = ["city96", "next", "leejet"]; cj2.append(j)
j = anima_job("cpu_anima_bf16_A1_s42_512", ANIMA_BF16, "A1", 42, 512, 512, loader="stock"); j["groups"] = ["stock"]; cj2.append(j)
write("20e_cpu", {
    "description": "CPU only (--cpu): Anima turbo Q4_K_M, Q8_0 and synthetic IQ3_XXS at 512x512, 8 steps; bf16 safetensors with the stock loader as reference.",
    "env": "E1", "comfy_args": ["--cpu"], "rounds": 1, "timeout": 7200,
    "groups": [{"id": "stock", "pack": "stock"}, {"id": "city96", "pack": "city96"}, {"id": "next", "pack": "next"}, {"id": "leejet", "pack": "leejet"}], "jobs": cj2})
