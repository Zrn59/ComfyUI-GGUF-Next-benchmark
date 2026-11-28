#!/usr/bin/env python3
"""Recomputes the key numbers of README.md ("Ключевые цифры") straight from the per-job result.json files
(timings recorded by run_suite.py during the run) and compares them with the values printed in the report.
Standard library only.

    python verify/verify_numbers.py

Definitions (same as METHODOLOGY.md, "Метрики"):
  wall      = full job time, result.json "wall_s"
  sampling  = result.json sampler.sampling_s
  warm      = per job the mean of the sampler steps without the first one (sampler.steady_mean_s);
              several jobs or rounds -> median of those values. The same rule for every suite.
"""
import json, statistics as st, sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "data" / "runs"


def res(path):
    f = RUNS / path / "result.json"
    return json.loads(f.read_text()) if f.exists() else None


def jobs(suite, group_glob, job_glob):
    return [json.loads(f.read_text()) for f in sorted(RUNS.glob(f"{suite}/{group_glob}/{job_glob}/result.json"))]


def warm_r1(rs):
    v = [r["sampler"]["steady_mean_s"] for r in rs if r.get("status") == "ok" and (r.get("sampler") or {}).get("steady_mean_s")]
    return st.median(v) if v else None


def wall(path):
    r = res(path)
    return r["wall_s"] if r and r.get("status") == "ok" else None


def total_wall(suite, group):
    rs = jobs(suite, group, "*")
    return sum(r["wall_s"] for r in rs) if rs and all(r.get("status") == "ok" for r in rs) else None


def mean_sd(vals):
    return f"{st.mean(vals):.1f} ± {st.stdev(vals):.1f}"


C = []  # (label, computed, reported)
def add(label, value, reported, fmt="{:.3g}"):
    C.append((label, value if isinstance(value, str) else ("—" if value is None else fmt.format(value)), reported))


for pk in ("city96", "next"):
    add(f"Anima Q4_K_M 512², warm s/step, {pk} (02, 3 rounds)", warm_r1(jobs("02_anima_speed", f"{pk}__r*", "speed_Q4_K_M_512x512_*")), {"city96": "0.683", "next": "0.617"}[pk])
    add(f"Anima Q4_K_M 1024², warm s/step, {pk} (02)", warm_r1(jobs("02_anima_speed", f"{pk}__r*", "speed_Q4_K_M_1024x1024_*")), {"city96": "1.750", "next": "1.691"}[pk], "{:.4g}")
    add(f"Anima IQ3_XXS synth. A1, warm s/step, {pk} (03)", warm_r1(jobs("03_anima_options", pk, "iq_IQ3_XXS_A1_*")), {"city96": "49.7", "next": "2.03"}[pk])
    for j in ("A1", "A3"):
        add(f"Anima TQ1_0 synth. {j}, warm s/step, {pk} (16b)", warm_r1(jobs("16b_quants_opts", pk, f"lowq_TQ1_0_{j}_*")), {"city96": "13.7–13.9", "next": "1.87–1.88"}[pk])
    add(f"Qwen3-4B UD-IQ1_S encode, cold (F1), wall s, {pk} (20d)", wall(f"20d_encoders/{pk}_h/enc_qwen3_4b_UD-IQ1_S_F1"), {"city96": "43.8", "next": "10.8"}[pk])
    for rnd in (0, 1):
        r = res(f"07b_ltx_stage1/{pk}_h__r{rnd}/ltx_Q4_K_M_fox_s42_640x352x97")
        add(f"LTX-2.5 stage 1, sampling s, {pk} round {rnd + 1} (07b)", r and r["sampler"]["sampling_s"], {"city96": "482 / 435", "next": "129 / 229"}[pk], "{:.0f}")
    add(f"LTX-2.5 two-stage 1280×704×97, wall s, {pk} (16d)", wall(f"16d_ltx_full/{pk}_h/ltx_full_Q4_K_M_fox_s42_1280x704x97_tile256"), {"city96": "960", "next": "339"}[pk], "{:.0f}")
    add(f"FLUX schnell Q8_0, wall s, mean ± sd of 3 rounds, {pk} (20a)", mean_sd([r["wall_s"] for r in jobs("20a_speed_rounds", f"{pk}__flux8__r*", "*")]), {"city96": "101.3 ± 17.8", "next": "71.0 ± 1.5"}[pk])
    add(f"Wan 2.2 14B 640×640×33, wall s, {pk} (17a)", wall(f"17a_wan14b/{pk}/wan14b_Q3_K_M_s42_640x640x33"), {"city96": "299", "next": "257"}[pk], "{:.0f}")
    for j in ("F1", "F2"):
        add(f"8 GB RAM no swap, Flux Q8_0 {j}, wall s, {pk} (17c)", wall(f"17c_small_ram/{pk}__ram8_noswap__flux/flux_Q8_0_{j}") or ("killed (" + str((res(f"17c_small_ram/{pk}__ram8_noswap__flux/flux_Q8_0_{j}") or {}).get("status", "not run after kill")) + ")"),
            {"city96": "OOM killer", "next": "65 / 63"}[pk], "{:.0f}")
        add(f"8 GB RAM + swap, Flux Q8_0 {j}, wall s, {pk} (17c)", wall(f"17c_small_ram/{pk}__ram8_swap__flux/flux_Q8_0_{j}"), {"city96": "609 / 615", "next": "303 / 371"}[pk], "{:.0f}")
    add(f"Qwen-Image 20B Q3_K_M 1328², wall s, {pk} (16a)", wall(f"16a_models/{pk}__qwen_image/qwen_image_p1_s42"), {"city96": "193", "next": "225"}[pk], "{:.0f}")
    add(f"Qwen-Image 20B Q3_K_M 1328², warm s/step, {pk} (16a)", warm_r1(jobs("16a_models", f"{pk}__qwen_image", "*")), {"city96": "17.81", "next": "24.96"}[pk], "{:.4g}")
for pk, rep in (("city96", "310"), ("next", "380")):
    add(f"HunyuanVideo 1.5 480p 4 steps, wall s, {pk} (16a)", wall(f"16a_models/{pk}__hv15_480p/hv15_480p_p1_s42"), rep, "{:.0f}")
for pk, rep in (("city96", "707"), ("next", "495"), ("next_relmmap", "661"), ("nif00", "358")):
    add(f"6 model switches in one server, total wall s, {pk} (17b)", total_wall("17b_switch", pk), rep, "{:.0f}")
for pk, grp, rep in (("city96", "15a_hdd_image/city96__flux__r{}", "294 / 304"), ("next", "15a_hdd_image/next__flux__r{}", "598 / 597"),
                     ("next GGUF_RELEASE_MMAP=1", "15a_hdd_image/next_relmmap__flux__r{}", "297 / 290"),
                     ("next + patch 0001", "17d_hdd_fs_image/next_fs__flux__r{}", "291 / 295")):
    add(f"HDD, FLUX schnell Q8_0 cold, wall s, rounds 1 / 2, {pk}", " / ".join(f"{wall(grp.format(r) + '/flux_Q8_0_F1_s42_1024'):.0f}" for r in (0, 1)), rep)

w = max(len(c[0]) for c in C)
def agrees(comp, rep):
    if "killed" in comp:
        return "OOM" in rep
    try:
        c = [float(x) for x in comp.replace("±", "/").split("/")]
        nums = [float(x) for x in rep.replace("±", "/").replace("–", "/").split("/") if x.strip()]
        return any(all(abs(a - b) <= max(0.006 * abs(b), 0.0051 if b < 10 else 0.51) for a, b in zip(c, nums[i:i + len(c)])) for i in range(len(nums)))
    except ValueError:
        return False


print(f"{'number':{w}}  {'recomputed':>22}  {'reported':>14}  ok")
bad = 0
for label, comp, rep in C:
    ok = agrees(comp, rep)
    bad += not ok
    print(f"{label:{w}}  {comp:>22}  {rep:>14}  {'✓' if ok else '✗'}")
print("all numbers agree" if not bad else f"{bad} numbers differ")
sys.exit(1 if bad else 0)
