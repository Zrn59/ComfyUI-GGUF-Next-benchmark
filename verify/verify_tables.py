#!/usr/bin/env python3
"""Audit of the timing / memory tables of RESULTS.md against the raw per-job result.json files.

Every check recomputes a value from data/runs/**/result.json and compares it with the number printed in the
report (copied here as a string, with the RESULTS.md section). Standard library only.

    python verify/verify_tables.py            # failures and near-misses only, plus a summary
    python verify/verify_tables.py --all      # every check

Verdicts:  ok   = equal after rounding to the printed precision
           ~    = off by at most one unit of the last printed digit (rounding / mean-vs-median of a few samples)
           FAIL = anything else

Definitions (METHODOLOGY.md, "Метрики"), the same for every suite:
  warm step = mean of the sampler steps without the first one (result.json sampler.steady_mean_s), i.e. the warm
              sampling time divided by the number of warm steps. Several jobs or rounds -> median of those values.
  wall      = result.json wall_s;  sampling = sampler.sampling_s
  memory    = GiB (2^30 bytes): mem.rss_anon_peak_mib / 1024, mem.gpu_mem_peak_mib / 1024,
              mem.vm_swap_peak_mib / 1024, swap-in = mem.swap_in_pages * 4096 / 2^30
"""
import glob, json, re, statistics as st, sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "data" / "runs"
SHOW_ALL = "--all" in sys.argv
_cache = {}


def R(p):
    if p not in _cache:
        f = RUNS / p / "result.json"
        _cache[p] = json.loads(f.read_text()) if f.exists() else None
    return _cache[p]


def G(pattern):
    return sorted(str(Path(f).parent.relative_to(RUNS)) for f in glob.glob(str(RUNS / pattern / "result.json")))


def ok(p):
    r = R(p)
    return r is not None and r.get("status") == "ok"


def sm(p):
    return R(p)["sampler"]["steady_mean_s"]


def md(p):  # same warm-step definition everywhere
    return sm(p)


def med_sm(pattern):
    v = [sm(p) for p in G(pattern) if R(p).get("sampler") and R(p)["sampler"].get("steady_mean_s")]
    return st.median(v)


def wall(p):
    return R(p)["wall_s"]


def sampling(p):
    return R(p)["sampler"]["sampling_s"]


def mem(p, k):
    return R(p)["mem"][k]


GIB = 2 ** 30
def gb_pages(n):
    return n * 4096 / GIB


# ----------------------------------------------------------------------------- comparison
NUM = re.compile(r"-?\d+(?:\.\d+)?")
results = []


def unit(s):
    return 10 ** -len(s.split(".")[1]) if "." in s else 1.0


def check(section, label, computed, expected):
    """computed: number or list; expected: printed string. '–' = range (all computed inside), '/' or ',' = sequence."""
    vals = computed if isinstance(computed, (list, tuple)) else [computed]
    exp = expected.replace("−", "-")
    nums = NUM.findall(exp.replace("–", " – "))
    verdict = "FAIL"
    try:
        if "–" in exp and len(nums) == 2:
            lo, hi = float(nums[0]), float(nums[1]); u = max(unit(nums[0]), unit(nums[1]))
            if all(lo - u / 2 - 1e-9 <= v <= hi + u / 2 + 1e-9 for v in vals):
                verdict = "ok"
            elif all(lo - u - 1e-9 <= v <= hi + u + 1e-9 for v in vals):
                verdict = "~"
        else:
            if len(nums) == len(vals):
                d = [abs(v - float(n)) / unit(n) for v, n in zip(vals, nums)]
                verdict = "ok" if max(d) <= 0.5 + 1e-6 else ("~" if max(d) <= 1 + 1e-6 else "FAIL")
    except Exception:
        verdict = "FAIL"
    shown = " / ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in vals)
    results.append((section, label, shown, expected, verdict))


# ============================================================================= §3.1 Anima speed (suite 02, 3 rounds)
COLS = ["city96", "next", "leejet", "molbal", "molbal_nokq", "nif00", "blepping_tri"]
ROWS = {"Q4_K_M_512x512": "0.683 0.617 0.685 0.691 0.683 0.416 0.421",
        "Q4_K_M_1024x1024": "1.750 1.691 1.751 1.891 1.885 1.626 1.495",
        "Q3_K_M_1024x1024": "1.857 1.736 1.853 1.679 1.997 1.601 1.490",
        "Q8_0_1024x1024": "1.503 1.503 1.503 1.631 1.631 1.600 1.494"}
for row, exp in ROWS.items():
    for pk, e in zip(COLS, exp.split()):
        check("3.1", f"Anima {row} {pk}", med_sm(f"02_anima_speed/{pk}__r*/speed_{row}_*"), e)
vr = {pk: max(mem(p, "gpu_mem_peak_mib") for p in G(f"02_anima_speed/{pk}__r*/speed_*")) for pk in ("city96", "next", "nif00")}
check("3.1", "peak VRAM next <= city96 (MiB)", [vr["next"]], f"{vr['city96']:.0f}" if vr["next"] <= vr["city96"] else "violated")
check("3.1", "peak VRAM nif00 max (MiB)", vr["nif00"], "3716")

# ============================================================================= §3.2 other models
for pk, e in (("city96", "5.38"), ("next", "5.35"), ("molbal", "5.59"), ("nif00", "4.11")):
    check("3.2", f"Z-Image Q4_K_M 1024 warm {pk}", med_sm(f"04_zimage/{pk}/z_Q4_K_M_Z*_s42_1024"), e)
for q, row in (("Q2_K", {"city96": "7.07–7.10", "next": "7.06–7.14", "leejet": "7.06–7.10", "molbal": "6.91–6.98", "nif00": "4.56–4.72"}),
               ("Q4_K_S", {"city96": "7.54–7.61", "next": "7.58–11.85", "leejet": "7.55–7.57", "molbal": "8.15", "nif00": "4.74–4.80"}),
               ("Q8_0", {"city96": "7.53–7.57", "next": "10.3–21.5", "leejet": "7.56", "molbal": "7.40", "nif00": "6.29"})):
    for pk, e in row.items():
        ps = [p for p in G(f"05_flux/{pk}/flux_{q}_F*_s42_1024") if ok(p) and "t5Q4KM" not in p]
        if ps:
            check("3.2", f"FLUX {q} warm per job {pk}", [sm(p) for p in ps] if "–" in e else [st.median(sm(p) for p in ps)], e)
for q, row in (("Q4_K_S", {"city96": "244", "next": "134", "leejet": "259", "molbal": "209", "nif00": "89"}), ("Q8_0", {"city96": "618", "next": "241"})):
    for pk, e in row.items():
        ps = [p for p in G(f"05_flux/{pk}/flux_{q}_F*_s42_1024") if "t5Q4KM" not in p]
        check("3.2", f"FLUX {q} total wall of 3 jobs {pk}", sum(wall(p) for p in ps), e)
for pk, ew, ewall in (("city96", "6.34", "193"), ("next", "6.31", "177"), ("leejet", "6.31", "221"), ("molbal", "6.49", "226"), ("nif00", "5.68", "178")):
    p = G(f"06_wan5b/{pk}/wan_Q4_K_M_*")[0]
    check("3.2", f"Wan Q4_K_M warm {pk}", sm(p), ew)
    check("3.2", f"Wan Q4_K_M wall {pk}", wall(p), ewall)

# ============================================================================= §3.3 LTX stage 1
L = "ltx_Q4_K_M_fox_s42_640x352x97"
for p, es, eram, eswap in (("07b_ltx_stage1/city96_h__r0", "482", "10.6", "22.8"), ("07b_ltx_stage1/city96_h__r1", "435", None, None),
                           ("07b_ltx_stage1/next_h__r0", "129", "5.2", "0.3–0.5"), ("07b_ltx_stage1/next_h__r1", "229", None, None),
                           ("07c_ltx_stage1_forks/next_relmmap_h", "554", "10.6", "30.2"), ("07c_ltx_stage1_forks/leejet_h", "600", "10.1", "31.0"),
                           ("07c_ltx_stage1_forks/molbal_h", "451", "11.0", "22.7"), ("07c_ltx_stage1_forks/nif00_h", "80", "11.3", "1.2")):
    check("3.3", f"LTX sampling {p}", sampling(f"{p}/{L}"), es)
    if eram:
        check("3.3", f"LTX RssAnon peak GiB {p}", mem(f"{p}/{L}", "rss_anon_peak_mib") / 1024, eram)
        sw = [gb_pages(mem(f"{q}/{L}", "swap_in_pages")) for q in ([p, p.replace("__r0", "__r1")] if "__r0" in p else [p])]
        check("3.3", f"LTX swap-in GB {p}", sw if "–" in eswap else sw[0], eswap)
for p, e in (("07b_ltx_stage1/city96_h__r0", "115, 72, 62, 53, 50, 43, 43, 43"), ("07b_ltx_stage1/next_h__r0", "21, 22, 14, 14, 15, 15, 15, 14")):
    check("3.3", f"LTX per-step s {p}", R(f"{p}/{L}")["sampler"]["steps_s"], e)

# ============================================================================= §3.4 IQ in full generation (job A1)
IQ = {"city96": "2.08 1.94 46.8 49.7 1.80", "leejet": "1.92 1.80 33.7 35.1 1.67", "rebel": "1.93 1.80 37.7 42.5 1.67",
      "calcuis": "1.96 1.88 3.55 3.51 1.70", "chriscole": "1.76 1.76 3.06 3.11 1.65", "molbal": "2.04 1.93 3.20 3.27 1.81",
      "next": "1.78 1.76 1.94 2.03 1.65", "nif00": "1.63 1.64 1.64 1.67 1.60"}
for pk, exp in IQ.items():
    for job, e in zip(("iq_IQ4_XS", "iq_IQ4_NL", "iq_IQ3_M", "iq_IQ3_XXS", "q2k"), exp.split()):
        p = f"03_anima_options/{pk}/{job}_A1_s42_1024"
        check("3.4", f"{job} A1 {pk}", sm(p) if ok(p) else float("nan"), e)

# ============================================================================= §3.5 flags (suite 09, Anima Q4_K_M 1024)
FL = {"default": "1.745 1.686 1.622 1.884", "nodyn": "1.739 1.680 1.738 1.880", "lowvram": "1.741 1.684 1.740 1.883",
      "novram": "2.015 2.007 2.006 2.388", "userflags": "1.522 1.456 1.264 1.528", "fastdisk": "1.746 1.682 1.612 1.884"}
ZF = {"default": "5.36 5.37 4.13", "nodyn": "5.35 5.35 5.36", "lowvram": "5.36 5.36 5.35", "novram": "5.69 5.68 5.67", "userflags": "4.26 4.25 3.06", "fastdisk": "5.36 5.34 4.10"}
for fl, exp in ZF.items():
    for pk, e in zip(("city96", "next", "nif00"), exp.split()):
        check("3.5", f"flags Z-Image {fl} {pk}", med_sm(f"09_flags/{pk}__{fl}/z_*"), e)
for fl, exp in FL.items():
    for pk, e in zip(("city96", "next", "nif00", "molbal"), exp.split()):
        check("3.5", f"flags {fl} {pk}", med_sm(f"09_flags/{pk}__{fl}/speed_*"), e)

# ============================================================================= §4 compile_dequant
check("4", "compile_dequant warm s/step (3 seeds)", [sm(p) for p in G("03_anima_options/next/compile_A3_*")], "1.679–1.691")
check("4", "compile first step of first job s", R(G("03_anima_options/next/compile_A3_*")[0] if False else "03_anima_options/next/compile_A3_s42_1024")["sampler"]["first_step_s"], "13.5")

# ============================================================================= §6.1 MiniMax / Qwen3-VL
for pk, e, ev, er in (("next", "20", "1.8", "3.6"), ("molbal", "101", "2.7", "11.5"), ("nif00", "50", "3.0", "6.8")):
    p = G(f"12b_minimax_encode/{pk}_h/*")[0]
    check("6.1", f"Qwen3-VL-32B encode wall {pk}", wall(p), e)
    check("6.1", f"Qwen3-VL-32B VRAM GB {pk}", mem(p, "gpu_mem_peak_mib") / 1024, ev)
    check("6.1", f"Qwen3-VL-32B RAM GB {pk}", mem(p, "rss_anon_peak_mib") / 1024, er)
for pk, e in (("next", "110"), ("molbal", "101"), ("nif00", "89")):
    check("6.1", f"Qwen3-VL-32B --novram wall {pk}", wall(G(f"12b_minimax_encode/{pk}_h__novram/*")[0]), e)
MM = "mm_sample_fox_s42_608x352x22_8st"
for pk, ew, et, er in (("next", "9.3", "78", "1.2"), ("next_relmmap", "8.8", "85", "9.8"), ("leejet", "8.8", "82", "9.8"),
                       ("chriscole", "8.8", "81", "10.0"), ("calcuis", "8.8", "84", "9.6"), ("molbal", "10.2", "94", "9.5")):
    p = f"12c_minimax_sample/{pk}_h/{MM}"
    check("6.1", f"MiniMax sample warm {pk}", sm(p), ew)
    check("6.1", f"MiniMax sample sampling s {pk}", sampling(p), et)
    check("6.1", f"MiniMax sample RAM GB {pk}", mem(p, "rss_anon_peak_mib") / 1024, er)

# ============================================================================= §6.2 / §8.13 full MiniMax template
p = G("14_minimax_full/next_h/*")[0]
check("6.2", "MiniMax full: sampling s", sampling(p), "662")
check("6.2", "MiniMax full: step range", [min(R(p)["sampler"]["steps_s"][1:]), max(R(p)["sampler"]["steps_s"][1:])], "81.8 / 84.0")
check("6.2", "MiniMax full: total wall", wall(p), "783")
check("6.2", "MiniMax full: VRAM GiB", mem(p, "gpu_mem_peak_mib") / 1024, "3.4")
check("6.2", "MiniMax full: RAM GiB", mem(p, "rss_anon_peak_mib") / 1024, "6.2")
for pk, e, es in (("molbal", "986", "94"), ("next_relmmap", "922", "87")):
    q = G(f"18b_minimax_full_forks/{pk}_h/*")[0]
    check("8.13", f"MiniMax full wall {pk}", wall(q), e)
    check("8.13", f"MiniMax full step {pk}", sm(q), es)

# ============================================================================= §8.1 16a (wall of first prompt / warm step)
T16 = {  # model: {pack: "wall / step"}
    "neta_lumina": {"next": "160 / 4.37"},
    "newbie": {"city96": "261 / 9.12", "next": "219 / 9.15", "leejet": "256 / 8.98", "molbal": "269 / 8.98", "nif00": "196 / 8.73"},
    "hidream_fast": {"city96": "274 / 10.56", "next": "217 / 10.50", "leejet": "293 / 10.55", "molbal": "254 / 8.55", "nif00": "162 / 6.77"},
    "sd35_medium": {"city96": "61 / 2.11", "next": "60 / 2.09", "leejet": "60 / 2.12", "molbal": "63 / 2.11", "nif00": "53 / 1.84"},
    "sd35_large_turbo": {"city96": "61 / 3.66", "next": "35 / 3.66", "leejet": "38 / 3.67", "molbal": "53 / 3.66", "nif00": "28 / 2.41"},
    "chroma_hd": {"city96": "376 / 13.72", "next": "373 / 13.69", "leejet": "376 / 13.74", "molbal": "405 / 14.61", "nif00": "303 / 10.97"},
    "flux_dev": {"city96": "176 / 7.61", "next": "169 / 7.62", "leejet": "173 / 7.59", "molbal": "187 / 8.16", "nif00": "131 / 5.72"},
    "flux2_klein4b": {"city96": "31 / 3.13", "next": "32 / 3.12", "leejet": "31 / 3.13", "molbal": "37 / 3.11", "nif00": "24 / 1.87"},
    "flux3_klein": {"next": "81 / 3.82", "molbal": "90 / 3.79"},
    "krea2_turbo": {"next": "109 / 11.37", "molbal": "124 / 11.88", "nif00": "88 / 8.62"},
    "ideogram4": {"molbal": "461 / 18.82", "nif00": "376 / 17.61"},
    "qwen_image21_turbo": {"nif00": "58 / 4.31"},
    "qwen_image": {"city96": "193 / 17.81", "next": "225 / 24.96", "leejet": "195 / 17.76", "molbal": "195 / 16.97", "nif00": "124 / 12.56"},
    "hv15_480p": {"city96": "310 / 36.6", "next": "380 / 46.9", "leejet": "386 / 36.5", "molbal": "360 / 36.7", "nif00": "283 / 35.4"},
}
for model, row in T16.items():
    for pk, e in row.items():
        ps = [p for p in G(f"16a_models/{pk}__{model}/*") if ok(p)]
        first = [p for p in ps if p.endswith("_p1_s42")] or ps[:1]
        check("8.1", f"16a {model} {pk}", [wall(first[0]), md(first[0])], e)
for model, pk, e in (("qwen_image21_turbo", "next", "58 / 5.95"),):
    p = f"16a_models/{pk}__{model}/qwen_image21_turbo_p2_s1234"
    if ok(p):
        check("8.1", f"16a {model} warm job {pk}", [wall(p), md(p)], e)
for p, e in (("20f_tekken_fix/next_tk__ernie_turbo/ernie_turbo_p1_s42", "94 / 7.25"), ("20f_tekken_fix/next_rv__ideogram4/ideogram4_p1_s42", "419 / 19.20"),
             ("20f_tekken_fix/next_rv__qwen_image21_turbo/qwen_image21_turbo_p1_s42", "74 / 6.10"),
             ("20f_tekken_fix/next_rv__qwen_image21_sdcpp/qwen_image21_sdcpp_p1_s42", "176 / 5.99")):
    check("8.1/8.3/8.4", f"20f {p.split('/')[1]}", [wall(p), md(p)], e)
fails16 = {pk: sorted({Path(p).parts[1].split('__', 1)[1] for p in G(f"16a_models/{pk}__*/*")} - {Path(p).parts[1].split('__', 1)[1] for p in G(f"16a_models/{pk}__*/*") if ok(p)})
           for pk in ("city96", "next", "leejet", "molbal", "nif00")}
for pk, e in (("city96", "7"), ("leejet", "7"), ("nif00", "4"), ("molbal", "3")):
    check("8.1", f"16a models that never ran ok in {pk}: {', '.join(fails16[pk])}", len(fails16[pk]), e)

# ============================================================================= §8.2 encoder speed
for pk, j, e in (("next", "UD-IQ1_S", "10.8"), ("city96", "UD-IQ1_S", "43.8"), ("next", "UD-IQ2_XXS", "11.7"), ("city96", "UD-IQ2_XXS", "63.2")):
    check("8.2", f"encode {j} cold wall {pk}", wall(f"20d_encoders/{pk}_h/enc_qwen3_4b_{j}_F1"), e)

# ============================================================================= §8.5 TQ / IQ low quants (suite 16b)
LQ = {"TQ1_0": {"city96": "13.8", "next": "1.88", "leejet": "14.2–16.6", "rebel": "21.7–31.2", "chriscole": "15.2–21.1", "calcuis": "1.64", "molbal": "15.6", "nif00": "11.3–20.1"},
      "TQ2_0": {"city96": "10.4–11.1", "next": "1.59", "leejet": "13.5–31.5", "rebel": "19.9–34.4", "chriscole": "13.3", "calcuis": "1.58", "molbal": "15.5–16.2", "nif00": "14.7–18.9"},
      "IQ2_XS": {"city96": "32.9", "next": "2.53", "leejet": "31.0–33.3", "rebel": "31.7–33.4", "chriscole": "31.3–32.6", "calcuis": "3.01", "molbal": "2.74", "nif00": "1.58–1.62"},
      "IQ2_XXS": {"city96": "30.7", "next": "2.51", "leejet": "32.6–43.3", "rebel": "31.5–33.8", "chriscole": "2.55", "calcuis": "3.08", "molbal": "2.80", "nif00": "1.67"},
      "IQ1_S": {"city96": "20.7–22.3", "next": "2.16", "leejet": "22.5–29.0", "rebel": "21.5–24.9", "chriscole": "2.30", "calcuis": "2.32", "molbal": "25.0–26.4", "nif00": "1.64"}}
for q, row in LQ.items():
    for pk, e in row.items():
        ps = G(f"16b_quants_opts/{pk}/lowq_{q}_*")
        check("8.5", f"16b {q} warm {pk}", [md(p) for p in ps] if "–" in e else st.mean(md(p) for p in ps), e)
check("8.6", "16b patch_* 8 combos warm", [md(p) for p in G("16b_quants_opts/next/adv_pod-*")], "1.65–1.80")

# ============================================================================= §8.7 gguf versions
for v, e in (("0.17.1", "11.4"), ("0.19.0", "14.1"), ("master", "14.5")):
    check("8.7", f"city96 TQ1_0 gguf {v}", md(f"16c_gguf_versions/city96__gguf-{v}/anima_TQ1_0_A1_s42_1024"), e)
check("8.7", "next IQ2_XS all gguf versions", [md(p) for p in G("16c_gguf_versions/next__gguf-*/anima_IQ2_XS_*")], "2.5–2.6")
check("8.7", "next TQ1_0 all gguf versions", [md(p) for p in G("16c_gguf_versions/next__gguf-*/anima_TQ1_0_*")], "1.85–1.95")

# ============================================================================= §8.8 Wan 14B
W14 = "wan14b_Q3_K_M_s42_640x640x33"
for pk, e in (("city96", "299 / 43.7 / 611"), ("next", "257 / 46.1 / 54"), ("next_relmmap", "276 / 44.0 / 100"), ("molbal", "307 / 43.7 / 222"), ("nif00", "210 / 40.5 / 57")):
    p = f"17a_wan14b/{pk}/{W14}"
    check("8.8", f"Wan14B wall/step/swap-in(k pages) {pk}", [wall(p), md(p), mem(p, "swap_in_pages") / 1000], e)
check("8.8", "Wan14B 81 frames: all packs failed", sum(ok(p) for p in G("17a_wan14b/*/wan14b_Q3_K_M_s42_640x640x81")), "0")

# ============================================================================= §8.9 switch
SW = {"city96": "126 61 177 127 79 137 18.7", "next": "73 61 177 56 61 67 7.1", "next_relmmap": "78 60 173 124 81 144 18.0", "nif00": "45 53 131 34 53 41 2.2"}
for pk, exp in SW.items():
    ps = G(f"17b_switch/{pk}/s*")
    e = exp.split()
    check("8.9", f"17b per-job walls {pk}", [wall(p) for p in ps], " / ".join(e[:6]))
    check("8.9", f"17b peak swap GB {pk}", max(mem(p, "vm_swap_peak_mib") for p in ps) / 1024, e[6])

# ============================================================================= §8.10 8 GB RAM
for g, e in (("city96__ram8_swap__z", "77 / 61"), ("next__ram8_swap__z", "83 / 59"), ("next_relmmap__ram8_swap__z", "73 / 62"),
             ("city96__ram8_swap__flux", "609 / 615"), ("next__ram8_swap__flux", "303 / 371"), ("next_relmmap__ram8_swap__flux", "642 / 628"),
             ("city96__ram8_noswap__z", "59 / 57"), ("next__ram8_noswap__z", "58 / 57"), ("next_relmmap__ram8_noswap__z", "58 / 57"),
             ("next__ram8_noswap__flux", "65 / 63")):
    check("8.10", f"17c {g}", [wall(p) for p in G(f"17c_small_ram/{g}/*")], e)
check("8.10", "17c next noswap flux warm step", md("17c_small_ram/next__ram8_noswap__flux/flux_Q8_0_F2"), "11.8")
check("8.10", "17c swap flux steps city96 / next (range of medians)", [md(p) for p in G("17c_small_ram/city96__ram8_swap__flux/*")], "107–122")
check("8.10", "17c swap flux steps next", [md(p) for p in G("17c_small_ram/next__ram8_swap__flux/*")], "71–76")
for g in ("city96__ram8_noswap__flux", "next_relmmap__ram8_noswap__flux"):
    check("8.10", f"17c {g}: no job finished (OOM killer)", sum(ok(p) for p in G(f"17c_small_ram/{g}/*")), "0")

# ============================================================================= §7.1 / §8.11 HDD (cold / warm, rounds)
for g, e in (("17d_hdd_fs_image/next_fs__z__r0", "171 / 53"), ("17d_hdd_fs_image/next_fs__flux__r0", "291 / 418"), ("17d_hdd_fs_image/next_fs__flux__r1", "295 / 407"),
             ("15a_hdd_image/city96__z__r0", "170 / 50"), ("15a_hdd_image/city96__flux__r0", "294 / 404"), ("15a_hdd_image/next__flux__r0", "598 / 560"),
             ("15a_hdd_image/next_relmmap__flux__r0", "297 / 401"), ("15a_hdd_image/next__z__r0", "170 / 52"), ("15a_hdd_image/next_relmmap__z__r0", "172 / 51")):
    check("8.11", f"HDD {g}", [wall(p) for p in G(f"{g}/*")], e)
check("8.11", "next_fs NVMe control flux cold", wall(G("17d_hdd_fs_image/next_fs__flux_nvme__r0/*")[0]), "69")
check("8.11", "next_fs HDD flux warm step", md("17d_hdd_fs_image/next_fs__flux__r0/flux_Q8_0_F2_s42_1024"), "7.5")
check("8.11", "MiniMax HDD next_fs wall", wall(G("17e_hdd_fs_video/next_fs__mm/*")[0]), "330")
check("8.11", "LTX HDD next_fs full job wall", wall(G("17e_hdd_fs_video/next_fs__ltx/*")[0]), "885")
for g, e in (("city96__ltx", "785"), ("next__ltx", "1719"), ("next_relmmap__ltx", "894"), ("nif00__ltx", "931")):
    check("7.1", f"HDD LTX full job wall {g}", wall(G(f"15b_hdd_video/{g}/*")[0]), e)
for g, e in (("leejet__mm", "331"), ("molbal__mm", "340"), ("next__mm", "1066"), ("next_relmmap__mm", "422")):
    check("7.1", f"HDD MiniMax wall {g}", wall(G(f"15b_hdd_video/{g}/*")[0]), e)

# ============================================================================= §8.12 LoRA (suite 18a)
LORA_FLUX = {"Q8_0": ("103 78 96 98 46", "159 46 141 139 28", "189 55 162 143 40"), "Q4_K_S": ("132 39 134 128 28", "67 33 63 35 25", "85 41 91 40 29")}
packs5 = ("city96", "next", "leejet", "molbal", "nif00")
for q, rows in LORA_FLUX.items():
    for k, exp in zip(("nolora", "realism_", "realism+details"), rows):
        for pk, e in zip(packs5, exp.split()):
            ps = [p for p in G(f"18a_lora/{pk}__flux/*{q}*") if "dev" not in p]
            ps = sorted(ps, key=lambda p: R(p)["t_submit"])
            idx = {"nolora": 0, "realism_": 1, "realism+details": 2}[k]
            check("8.12", f"LoRA flux {q} job#{idx + 1} {pk}", wall(ps[idx]), e)

# ============================================================================= §8.14 speed rounds (suite 20a)
for g, ec, en, sc, sn in (("flux8", "101.3 ± 17.8", "71.0 ± 1.5", "7.60", "13.83"), ("flux4", "52.3 ± 1.4", "51.2 ± 3.4", "7.52", "7.61"),
                          ("z", None, None, None, None), ("wan", "227.0 ± 4.6", "222.3 ± 5.1", "6.32", "6.31")):
    if not ec:
        continue
    for pk, e, es in (("city96", ec, sc), ("next", en, sn)):
        ps = G(f"20a_speed_rounds/{pk}__{g}__r*/*")
        w = [wall(p) for p in ps]
        check("8.14", f"20a {g} wall mean ± sd {pk}", [st.mean(w), st.stdev(w)], e)
        check("8.14", f"20a {g} warm step {pk}", st.median(md(p) for p in ps), es)
for pk, e8, e4 in (("city96", "57.5 ± 0.5", "48.1 ± 0.1"), ("next", "56.7 ± 0.1", "48.0 ± 0.1")):
    for q, e in (("Q8_0", e8), ("Q4_K_M", e4)):
        w = [wall(p) for p in G(f"20a_speed_rounds/{pk}__z__r*/*{q}*")]
        check("8.14", f"20a Z-Image {q} wall mean ± sd {pk}", [st.mean(w), st.stdev(w)], e)

# ============================================================================= §8.17 CPU
for q, e in (("Q8_0", "10.34 10.33 10.12"), ("Q4_K_M", "11.33 11.25 11.20"), ("IQ3_XXS", "37.41 14.10 39.99")):
    for pk, v in zip(("city96", "next", "leejet"), e.split()):
        check("8.17", f"CPU {q} {pk}", md(G(f"20e_cpu/{pk}/cpu_anima_{q}_*")[0]), v)
check("8.17", "CPU bf16 stock", md(G("20e_cpu/stock/*")[0]), "8.44")

# ============================================================================= §8.18 LTX full
for pk, e in (("city96", "960 / 46.4 / 9.7"), ("next", "339 / 15.2 / 0.16")):
    p = f"16d_ltx_full/{pk}_h/ltx_full_Q4_K_M_fox_s42_1280x704x97_tile256"
    check("8.18", f"LTX full wall / step / swap-in M pages {pk}", [wall(p), md(p), mem(p, "swap_in_pages") / 1e6], e)



# ============================================================================= §5 dequant microbenchmark (data/reports/microbench)
MB = RUNS.parent / "reports" / "microbench"
def mb(name):
    d = json.loads((MB / f"{name}.json").read_text())
    return {r["qtype"]: r for r in d["results"]}
mbs = {k: mb(f"E1_{k}") for k in ("city96", "next", "next_compile", "molbal", "nif00", "blepping_fix_compile", "blepping_fix")}
MBT = {"Q8_0": "1.07 1.07 0.82 1.07 1.07 0.59", "Q6_K": "5.91 5.21 2.08 5.23 5.23 0.59", "Q5_K": "5.27 5.25 0.81 5.27 5.27 0.55",
       "Q4_K": "4.37 3.90 1.10 3.90 4.45 0.58", "Q3_K": "5.72 5.67 0.62 5.71 5.71 0.49", "Q2_K": "3.82 3.32 0.89 3.81 3.81 0.47",
       "IQ4_XS": "6.29 5.78 0.60 6.31 6.30 6.29", "IQ4_NL": "5.86 5.43 0.66 5.44 5.46 5.86", "IQ3_XXS": "888 10.5 3.09 7.1 7.2 721",
       "IQ3_S": "862 9.0 2.72 6.7 6.7 706", "IQ2_XXS": "505 14.1 1.72 15.5 15.2 416", "IQ2_S": "572 11.9 1.73 14.5 13.8 425",
       "IQ1_M": "411 9.9 1.21 362 11.8 521", "IQ1_S": "426 11.4 0.39 316 11.1 378"}
for qt, exp in MBT.items():
    for col, e in zip(("city96", "next", "next_compile", "molbal", "nif00", "blepping"), exp.split()):
        if col == "blepping":  # Triton build has no IQ kernels (KeyError) -> the table shows the non-Triton (numpy) time
            r = mbs["blepping_fix_compile"].get(qt)
            if not r or "ms_fp16" not in r:
                r = mbs["blepping_fix"][qt]
        else:
            r = mbs[col][qt]
        check("5", f"dequant {qt} ms {col}", r["ms_fp16"], e)
check("5", "exact fp32 vs gguf-py in every measured kernel of every pack (count of non-exact)",
      sum(1 for k, d in mbs.items() for r in d.values() if "ms_fp16" in r and not r.get("exact_fp32")), "0")

# ============================================================================= extra: 8.14 Z steps, 7.1 HDD step column, 8.12 LoRA steps
for q, ec, en in (("Q8_0", "5.29", "5.28"), ("Q4_K_M", "5.37", "5.36")):
    for pk, e in (("city96", ec), ("next", en)):
        check("8.14", f"20a Z-Image {q} warm step {pk}", st.median(md(p) for p in G(f"20a_speed_rounds/{pk}__z__r*/*{q}*")), e)
for g, e in (("city96__z", "5.3"), ("next__z", "5.3"), ("next_relmmap__z", "5.3"), ("nif00__z", "7.3"), ("city96__flux", "7.5"), ("next__flux", "138"), ("next_relmmap__flux", "7.5")):
    check("7.1", f"HDD warm step (median over jobs) {g}", st.median(md(p) for p in G(f"15a_hdd_image/{g}__r*/*")), e)
check("7.1", "HDD warm step nif00 flux (range over jobs)", [md(p) for p in G("15a_hdd_image/nif00__flux__r*/*")], "12–24")
for g, e in (("city96__ltx", "54"), ("next__ltx", "205"), ("next_relmmap__ltx", "70"), ("nif00__ltx", "73"), ("leejet__mm", "8.8"), ("molbal__mm", "10.2"), ("next__mm", "123"), ("next_relmmap__mm", "8.8")):
    check("7.1", f"HDD warm step {g}", md(G(f"15b_hdd_video/{g}/*")[0]), e)
check("8.12", "LoRA Flux Q8_0 warm steps next", [md(p) for p in G("18a_lora/next__flux/*Q8_0*")], "10.7–12.5")
check("8.12", "LoRA Flux Q8_0 warm steps city96", [md(p) for p in G("18a_lora/city96__flux/*Q8_0*")], "7.7–10.1")
check("8.1", "HV1.5 next per-step", R("16a_models/next__hv15_480p/hv15_480p_p1_s42")["sampler"]["steps_s"], "95.6, 67.5, 36.6, 36.6")
check("6.1", "MiniMax 12c next per-step", R("12c_minimax_sample/next_h/mm_sample_fox_s42_608x352x22_8st")["sampler"]["steps_s"][1:3], "11.7, 9.0")

# ----------------------------------------------------------------------------- report
bad = [r for r in results if r[4] != "ok"]
w = max(len(r[1]) for r in results)
for r in (results if SHOW_ALL else bad):
    print(f"§{r[0]:6} {r[1]:{w}}  computed {r[2]:>26}  printed {r[3]:>22}  {r[4]}")
n = {v: sum(r[4] == v for r in results) for v in ("ok", "~", "FAIL")}
print(f"\n{len(results)} checks: ok {n['ok']}, ~ {n['~']}, FAIL {n['FAIL']}")
sys.exit(1 if n["FAIL"] else 0)
