#!/usr/bin/env python3
"""Identity claims about the forks, determinism and the HDD runs, recomputed from the raw outputs
(PNG pixels, .latent tensors; same comparison as verify_claims.py). Needs Pillow.

    python verify/verify_forks.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_claims import RUNS, outputs, same  # noqa: E402

results = []


def pair(sa, ga, ja, sb, gb, jb=None):
    fa, fb = outputs(RUNS / sa / ga, ja), outputs(RUNS / sb / gb, jb or ja)
    return None if not (fa and fb) else same(fa, fb)


def count(suite, pack, base="city96", exclude=()):
    """identical / total over all jobs of `pack` vs `base` in groups with the same suffix"""
    n = k = 0
    for g in sorted((RUNS / suite).iterdir()):
        if not g.is_dir() or g.name.startswith("_") or not (g.name == pack or g.name.startswith(pack + "__") or g.name.startswith(pack + "_h")):
            continue
        if g.name.startswith(pack + "_") and not (g.name.startswith(pack + "__") or g.name.startswith(pack + "_h")):
            continue
        bg = base + g.name[len(pack):]
        for j in sorted(p.name for p in g.iterdir() if (p / "job.json").exists()):
            if any(x in j for x in exclude):
                continue
            r = pair(suite, g.name, j, suite, bg)
            if r is not None:
                n += 1; k += r
    return k, n


def claim(section, text, ok, detail=""):
    results.append((section, text, "ok" if ok else "FAIL", detail))


Q1 = ["01_anima_quality", "03_anima_options", "04_zimage", "05_flux", "06_wan5b", "08_env_E2", "10_comfy046"]  # quality suites (RESULTS §6)
R1 = ["01_anima_quality", "02_anima_speed", "03_anima_options", "04_zimage", "05_flux", "06_wan5b", "07b_ltx_stage1", "08_env_E2", "09_flags", "10_comfy046", "11_determinism"]


def total(pack, suites):
    k = n = 0
    for s in suites:
        if (RUNS / s).exists():
            a, b = count(s, pack); k += a; n += b
    return k, n


# ---- round 1: forks vs city96 (RESULTS §6 table)
for pack, exp in (("leejet", "85 / 85"), ("rebel", "77 / 77"), ("vantage", "18 / 18"), ("molbal", "5 / 89"), ("nif00", "4 / 107"), ("blepping_fix", "50 / 50"), ("blepping_tri", "10 / 67")):
    k, n = total(pack, Q1)
    claim("6", f"{pack} identical to city96 in quality suites 01, 03-06, 08, 10: printed {exp}", f"{k} / {n}" == exp, f"{k} / {n}")

# ---- §8.1 16a
IDENT = ["hidream_fast", "qwen_image", "sd35_medium", "sd35_large_turbo", "flux3_klein", "qwen_image21_turbo", "hv15_480p"]
DIFF = ["chroma_hd", "flux_dev", "flux2_klein4b", "krea2_turbo"]
for m in IDENT + DIFF:
    jobs = sorted(p.name for p in (RUNS / "16a_models" / f"molbal__{m}").iterdir() if (p / "job.json").exists())
    rs = [pair("16a_models", f"molbal__{m}", j, "16a_models", f"next__{m}") for j in jobs]
    rs = [r for r in rs if r is not None]
    want = m in IDENT
    claim("8.1", f"16a molbal {'==' if want else '!='} Next on {m}", bool(rs) and all(r == want for r in rs), f"{rs}")
nif = []
for g in sorted((RUNS / "16a_models").glob("nif00__*")):
    m = g.name.split("__", 1)[1]
    for j in sorted(p.name for p in g.iterdir() if (p / "job.json").exists()):
        for base in (f"next__{m}", f"city96__{m}"):
            r = pair("16a_models", g.name, j, "16a_models", base)
            if r is not None:
                nif.append(r)
claim("8.1", "16a Nif00 never identical to Next or city96", nif and not any(nif), f"{sum(nif)} identical of {len(nif)}")
lj = []
for g in sorted((RUNS / "16a_models").glob("leejet__*")):
    m = g.name.split("__", 1)[1]
    if m == "newbie":
        continue
    for j in sorted(p.name for p in g.iterdir() if (p / "job.json").exists()):
        r = pair("16a_models", g.name, j, "16a_models", f"city96__{m}")
        if r is not None:
            lj.append(r)
claim("8.1", "16a leejet == city96 wherever both ran (without NewBie)", lj and all(lj), f"{sum(lj)} / {len(lj)}")
nb = [pair("16a_models", f"{pk}__newbie", "newbie_p1_s42", "20g_newbie_det", pk, "newbie_p1_s42__rep1") for pk in ("city96", "next")]
claim("8.1", "NewBie: the same job in a new server (20g) differs from 16a, in city96 and in Next", nb == [False, False], f"{nb}")

# ---- §8.12 LoRA: city96 == Next == leejet on all 13; molbal / nif00 differ
for pk, want in (("next", True), ("leejet", True), ("molbal", False), ("nif00", False)):
    k, n = count("18a_lora", pk)
    claim("8.12", f"18a {pk} {'==' if want else '!='} city96 on all jobs", n == 13 and (k == 13 if want else k == 0), f"{k} / {n}")

# ---- §8.9 switch, §8.10 small RAM
for pk, want in (("next", True), ("next_relmmap", True), ("nif00", False)):
    k, n = count("17b_switch", pk)
    claim("8.9", f"17b {pk} {'==' if want else '!='} city96 on all 6 jobs", n == 6 and (k == 6 if want else k == 0), f"{k} / {n}")
k, n = count("17c_small_ram", "next"); k2, n2 = count("17c_small_ram", "next_relmmap")
claim("8.10", "17c every finished job identical to city96 (Next and RELEASE_MMAP)", k + k2 == n + n2, f"{k + k2} / {n + n2}")

# ---- §8.16 Nif00 determinism (20c)
for g in ("nif00__default", "nif00__nodyn"):
    for base in ("flux_Q4_K_S_F1_s42_1024", "anima_Q4_K_M_A3_s42_1024"):
        rs = [pair("20c_nif00_determinism", g, f"{base}__rep{i}", "20c_nif00_determinism", g, f"{base}__rep1") for i in (2, 3)]
        claim("8.16", f"20c {g} {base}: 3 repeats identical", rs == [True, True], f"{rs}")
claim("8.16", "20c Nif00 Flux Q4_K_S equals the Nif00 run in another server (18a)",
      pair("20c_nif00_determinism", "nif00__default", "flux_Q4_K_S_F1_s42_1024__rep1", "18a_lora", "nif00__flux", "flux_Q4_K_S_nolora_F1") is True)
claim("8.16", "20c Nif00 --disable-dynamic-vram: Anima == city96",
      pair("20c_nif00_determinism", "nif00__nodyn", "anima_Q4_K_M_A3_s42_1024__rep1", "20c_nif00_determinism", "city96__default", "anima_Q4_K_M_A3_s42_1024__rep1") is True)
claim("8.16", "20c Nif00 --disable-dynamic-vram: Flux != city96",
      pair("20c_nif00_determinism", "nif00__nodyn", "flux_Q4_K_S_F1_s42_1024__rep1", "20c_nif00_determinism", "city96__default", "flux_Q4_K_S_F1_s42_1024__rep1") is False)

# ---- §7 HDD == NVMe, §8.11 patch output unchanged
for pk in ("city96", "next", "next_relmmap", "nif00"):
    rs = []
    for m in ("z", "flux"):
        for r in (0, 1):
            g = f"{pk}__{m}__r{r}"
            for j in sorted(p.name for p in (RUNS / "15a_hdd_image" / g).iterdir() if (p / "job.json").exists()):
                x = pair("15a_hdd_image", g, j, "15c_nvme_image", g)
                if x is not None:
                    rs.append(x)
    want = pk != "nif00"
    claim("7", f"HDD (15a) {'==' if want else 'not always =='} NVMe (15c) for {pk}", rs and (all(rs) if want else not all(rs)), f"{sum(rs)} / {len(rs)}")
rs = []
for m in ("z", "flux"):
    for r in (0, 1):
        for j in sorted(p.name for p in (RUNS / "17d_hdd_fs_image" / f"next_fs__{m}__r{r}").iterdir() if (p / "job.json").exists()):
            x = pair("17d_hdd_fs_image", f"next_fs__{m}__r{r}", j, "15a_hdd_image", f"next__{m}__r{r}")
            if x is not None:
                rs.append(x)
claim("8.11", "patch 0001 (next_fs) on HDD == Next on HDD, all image jobs", rs and all(rs), f"{sum(rs)} / {len(rs)}")

for r in results:
    print(f"§{r[0]:5} {r[2]:4}  {r[1]}  {r[3]}")
bad = sum(r[2] != "ok" for r in results)
print(f"\n{len(results)} claims: ok {len(results) - bad}, FAIL {bad}")
sys.exit(1 if bad else 0)
