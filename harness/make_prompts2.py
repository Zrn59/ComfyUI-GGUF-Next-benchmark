#!/usr/bin/env python3
"""prompts2.json: the positive/negative prompts of the official templates used by suites 16-20, read from
comfyui_workflow_templates_json 0.11.89 (prompt-enhancer LLM nodes are not used; their input prompt is taken as is)."""
import json
from pathlib import Path
T = Path("/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/lib/python3.12/site-packages/comfyui_workflow_templates_json/templates")


def nodes(name):
    d = json.loads((T / f"{name}.json").read_text())
    yield from d.get("nodes", [])
    for sg in (d.get("definitions") or {}).get("subgraphs", []):
        yield from sg.get("nodes", [])


def texts(name, types=("CLIPTextEncode", "PrimitiveStringMultiline")):
    return [v for n in nodes(name) if n["type"] in types for v in (n.get("widgets_values") or []) if isinstance(v, str) and len(v) > 30]


def longest(name, types=("CLIPTextEncode",)):
    return max(texts(name, types), key=len)


P = {}
P["qwen_image"] = longest("image_qwen_image")
P["krea2"] = longest("image_krea2_turbo_t2i")
P["ideogram4"] = longest("image_ideogram4_t2i")
P["hv15"] = longest("video_hunyuan_video_1.5_720p_t2v")
P["sd35"] = longest("sd3.5_simple_example")
P["hidream"] = [t for t in texts("hidream_i1_fast", ("CLIPTextEncode",)) if "tree" in t][0]
P["hidream_neg"] = "bad ugly jpeg artifacts"
ch = texts("image_chroma_text_to_image", ("CLIPTextEncode",))
P["chroma"] = [t for t in ch if "tiger" in t][0]
P["chroma_neg"] = [t for t in ch if "low quality greyscale" in t][0]
P["flux_dev"] = longest("flux_dev_full_text_to_image")
neta = texts("image_netayume_lumina_t2i", ("PrimitiveStringMultiline",))
sys_pos = [t for t in neta if t.startswith("You are an assistant designed to generate high quality")][0]
P["neta"] = sys_pos + [t for t in neta if t.startswith("@comfyanonymous")][0]
P["neta_neg"] = longest("image_netayume_lumina_t2i", ("CLIPTextEncode",))
P["flux3"] = [t for t in texts("image_flux3_klein_distilled_t2i", ("CLIPTextEncode",)) if "fox" in t][0]
nb = texts("image_newbieimage_exp0_1-t2i", ("PrimitiveStringMultiline",))
tpl = [t for t in nb if "{user_prompt}" in t][0]
cap = [t for t in nb if t.startswith("An extremely detailed")][0]
tags = [t for t in nb if t.startswith("<character_1>")][0]
P["newbie"] = tpl.replace("{caption}", cap).replace("{user_prompt}", tags)
P["newbie_neg"] = longest("image_newbieimage_exp0_1-t2i", ("CLIPTextEncode",))
wan = texts("video_wan2_2_14B_t2v", ("CLIPTextEncode",))
P["wan14b"] = [t for t in wan if t.startswith("Beautiful")][0]
P["wan14b_neg"] = [t for t in wan if "NSFW" in t][0]
P["ernie"] = longest("image_ernie_image_turbo", ("PrimitiveStringMultiline",))
P["flux2_klein"] = [t for t in texts("image_flux2_klein_text_to_image", ("PrimitiveStringMultiline",)) if "hedgehog" in t][0]
d = json.loads((T / "image_qwen_image_2_1_turbo_t2i.json").read_text())
P["qwen21"] = [v for n in d["nodes"] for v in (n.get("widgets_values") or []) if isinstance(v, str) and v.startswith("Underground techno")][0]
(Path(__file__).parent / "prompts2.json").write_text(json.dumps(P, indent=1, ensure_ascii=False))
for k, v in P.items():
    print(f"{k:14s} {len(v):5d} {v[:70]!r}")
