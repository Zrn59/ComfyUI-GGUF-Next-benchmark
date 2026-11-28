#!/usr/bin/env python3
"""Audit of the image-quality numbers of RESULTS.md (quants against the bf16/fp16 original).

PSNR is recomputed here from the PNG pixels (numpy + Pillow), independently of the bench's analysis code.
SSIM and LPIPS (AlexNet) need torch / lpips, so they are taken from data/reports/compare_*.csv and
data/reports/s16_20.json, which the analysis scripts produced from the same images; for every image pair the
script also checks that its own PSNR equals the PSNR stored in those tables.

    pip install numpy pillow
    python verify/verify_quality.py [--all]

Image pairs: each job's first PNG (sorted by name) against the first PNG of its reference job; the reference job
of every row is the `ref_job` column of compare_<suite>.csv (bf16 / fp16 run through the stock loaders).
"""
import csv, json, math, re, statistics as st, sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RUNS, REP = ROOT / "data" / "runs", ROOT / "data" / "reports"
SHOW_ALL = "--all" in sys.argv
_px = {}


def first_png(path):
    d = RUNS / path.split("/")[0] / path.split("/")[1] / "outputs" / path.split("/")[2]
    pngs = sorted(d.glob("img_*.png")) or sorted(d.glob("*.png"))
    return pngs[0] if pngs else None


def pixels(p):
    if p not in _px:
        with Image.open(p) as im:
            _px[p] = np.asarray(im.convert("RGB"), dtype=np.float64)
    return _px[p]


def psnr(a, b):
    mse = float(np.mean((pixels(a) - pixels(b)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


rows = {}
for f in REP.glob("compare_*.csv"):
    for r in csv.DictReader(open(f)):
        rows[(r["suite"], r["group"], r["job"])] = r

csv_mismatch = []


def q(suite, group, job):
    """(psnr recomputed, ssim from csv, lpips from csv) vs the row's reference job"""
    r = rows[(suite, group, job)]
    a, b = first_png(f"{suite}/{group}/{job}"), first_png(r["ref_job"])
    p = psnr(a, b)
    if r["vs_ref_psnr"] and abs(p - float(r["vs_ref_psnr"])) > 1e-3:
        csv_mismatch.append((suite, group, job, p, r["vs_ref_psnr"]))
    f = lambda k: float(r[k]) if r.get(k) else float("nan")
    return p, f("vs_ref_ssim"), f("vs_ref_lpips")


def jobs(suite, group, pattern):
    rx = re.compile(pattern)
    return sorted(j for (s, g, j) in rows if s == suite and g == group and rx.fullmatch(j))


results = []
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def unit(s):
    return 10 ** -len(s.split(".")[1]) if "." in s else 1.0


def check(section, label, vals, expected):
    vals = vals if isinstance(vals, list) else [vals]
    nums = NUM.findall(expected)
    if "–" in expected and len(nums) == 2:
        lo, hi = map(float, nums); u = max(unit(nums[0]), unit(nums[1]))
        good = all(lo - u / 2 - 1e-9 <= v <= hi + u / 2 + 1e-9 for v in vals)
        near = all(lo - u - 1e-9 <= v <= hi + u + 1e-9 for v in vals)
    else:
        d = [abs(v - float(n)) / unit(n) for v, n in zip(vals, nums)] if len(nums) == len(vals) else [99]
        good, near = max(d) <= 0.5 + 1e-6, max(d) <= 1 + 1e-6
    results.append((section, label, " / ".join(f"{v:.4g}" for v in vals), expected, "ok" if good else ("~" if near else "FAIL")))


def med3(section, label, suite, group, pattern, exp_psnr, exp_ssim=None, exp_lpips=None):
    m = [q(suite, group, j) for j in jobs(suite, group, pattern)]
    if not m:
        results.append((section, label, "no rows", exp_psnr, "FAIL")); return
    check(section, f"{label} PSNR (n={len(m)})", st.median(x[0] for x in m), exp_psnr)
    if exp_ssim:
        check(section, f"{label} SSIM", st.median(x[1] for x in m), exp_ssim)
    if exp_lpips:
        check(section, f"{label} LPIPS", st.median(x[2] for x in m), exp_lpips)


# ---------------------------------------------------------------- §2 Anima turbo, 1024², 5 prompts × 2 seeds
for qn, p_, s_, l_ in (("Q8_0", "18.9", "0.80", "0.11"), ("Q6_K", "16.4", "0.66", "0.23"), ("Q5_K_M", "13.7", "0.53", "0.35"), ("Q5_0", "13.5", "0.53", "0.38"),
                       ("Q4_K_M", "13.2", "0.46", "0.47"), ("Q4_0", "11.8", "0.38", "0.52"), ("Q3_K_M", "10.0", "0.34", "0.67")):
    med3("2", f"Anima {qn}", "01_anima_quality", "city96", rf"anima_{qn}_A\d_s\d+_1024x1024", p_, s_, l_)
m = [q("03_anima_options", "city96", j) for j in jobs("03_anima_options", "city96", r"q2k_A\d_s42_1024")]
check("2", "Anima Q2_K city96tools PSNR range", [x[0] for x in m], "5.4–7.9")
check("2", "Anima Q2_K SSIM range", [x[1] for x in m], "0.04–0.07")
m = [q("03_anima_options", "city96", j) for j in jobs("03_anima_options", "city96", r"base30-Q8_0_A\d_s42_1024")]
check("2", "Anima base Q8_0 30 steps PSNR range", [x[0] for x in m], "20.9–22.1")
check("2", "Anima base Q8_0 LPIPS range", [x[2] for x in m], "0.07–0.10")
m = [q("03_anima_options", "city96", j) for j in jobs("03_anima_options", "city96", r"lora_base-Q8_0_A\d_s42_1024")]
check("2", "Anima base Q8_0 + LoRA PSNR range", [x[0] for x in m], "20.7–24.4")

# ---------------------------------------------------------------- §2 Z-Image, 1024², 4 prompts
for qn, p_, s_, l_ in (("Q8_0", "24.0", "0.90", "0.08"), ("Q5_K_M", "21.3", "0.81", "0.12"), ("Q4_K_M", "18.2", "0.70", "0.21"),
                       ("Q3_K_M", "15.3", "0.56", "0.33"), ("Q4_0", "14.1", "0.54", "0.34"), ("Q2_K", "13.8", "0.48", "0.45")):
    med3("2", f"Z-Image {qn}", "04_zimage", "city96", rf"z_{qn}_Z\d_s42_1024", p_, s_, l_)
for te, p_, l_ in (("Q8_0", "21.5", "0.15"), ("Q4_K_M", "19.5", "0.20"), ("UD-Q4_K_XL", "19.2", "0.21"), ("IQ4_XS", "18.9", "0.22"), ("UD-IQ3_XXS", "16.6", "0.32"),
                   ("UD-IQ2_M", "15.5", "0.38"), ("UD-IQ2_XXS", "14.0", "0.46"), ("UD-IQ1_M", "12.3", "0.54"), ("UD-IQ1_S", "11.0", "0.68")):
    med3("2", f"Z-Image encoder {te}", "04_zimage", "city96", rf"zte-{te}_Z\d_s42_1024", p_, None, l_)

# ---------------------------------------------------------------- §2 Wan 2.2 5B vs fp16 (first frame)
for qn, p_, l_ in (("Q8_0", "20.6", "0.17"), ("Q4_K_M", "16.9", "0.31"), ("Q3_K_S", "14.6", "0.39")):
    med3("2", f"Wan 5B {qn}", "06_wan5b", "city96", rf"wan_{qn}_W1_s42_832x480x33", p_, None, l_)

# ---------------------------------------------------------------- §1.2 IQ: distance of each path to bf16
for pk, exp in (("city96", ("4.21", "10.64", "5.87", "8.33")), ("next", ("4.19", "10.60", "6.02", "8.28"))):
    for (qn, pr), e in zip((("IQ3_M", "A1"), ("IQ3_M", "A3"), ("IQ3_XXS", "A1"), ("IQ3_XXS", "A3")), exp):
        check("1.2", f"{pk} {qn} {pr} PSNR to bf16", q("03_anima_options", pk, f"iq_{qn}_{pr}_s42_1024")[0], e)
    for te, e in zip(("UD-IQ2_M", "UD-IQ1_S", "UD-IQ3_XXS"), {"city96": ("15.55", "11.02", "16.64"), "next": ("15.33", "11.02", "16.62")}[pk]):
        check("1.2", f"{pk} encoder {te} PSNR to bf16 (median Z1,Z2)", st.median(q("04_zimage", pk, j)[0] for j in jobs("04_zimage", pk, rf"zte-{te}_Z\d_s42_1024")), e)

# ---------------------------------------------------------------- §8.15 FLUX schnell quants vs bf16 (suite 20b reference, suite 05 GGUF runs)
s20 = json.loads((REP / "s16_20.json").read_text())["compare"]["20b_flux_ref"]
for qn, ep, el in (("Q8_0", "23.8–28.7", "0.034–0.056"), ("Q4_K_S", "15.3–18.5", "0.17–0.34"), ("Q2_K", "11.9–15.4", "0.45–0.63")):
    for pk in ("city96", "next"):
        xs = [x for x in s20 if x["group"] == pk and f"_{qn}_" in x["job"]]
        ps = [psnr(first_png(f"05_flux/{pk}/{x['job']}"), first_png(f"20b_flux_ref/next/{x['ref']}")) for x in xs]
        check("8.15", f"FLUX {qn} PSNR to bf16, {pk} (n={len(ps)})", ps, ep)
        check("8.15", f"FLUX {qn} LPIPS to bf16, {pk}", [x["lpips"] for x in xs], el)
for pk in ("leejet", "molbal", "nif00"):
    xs = [x for x in s20 if x["group"] == pk and ("_Q4_K_S_" in x["job"] or "_Q2_K_" in x["job"])]
    ps = [psnr(first_png(f"05_flux/{pk}/{x['job']}"), first_png(f"20b_flux_ref/next/{x['ref']}")) for x in xs]
    check("8.15", f"FLUX Q4_K_S/Q2_K PSNR to bf16, {pk} (n={len(ps)})", ps, "11.8–18.5")

# ---------------------------------------------------------------- report
bad = [r for r in results if r[4] != "ok"]
w = max(len(r[1]) for r in results)
for r in (results if SHOW_ALL else bad):
    print(f"§{r[0]:5} {r[1]:{w}}  computed {r[2]:>28}  printed {r[3]:>14}  {r[4]}")
print(f"\nPSNR recomputed from pixels differs from the analysis tables in {len(csv_mismatch)} image pairs")
for m in csv_mismatch[:10]:
    print("   ", m)
n = {v: sum(r[4] == v for r in results) for v in ("ok", "~", "FAIL")}
print(f"{len(results)} checks: ok {n['ok']}, ~ {n['~']}, FAIL {n['FAIL']}")
sys.exit(1 if n["FAIL"] or csv_mismatch else 0)
