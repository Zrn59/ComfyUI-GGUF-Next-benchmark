#!/usr/bin/env python3
"""Independent re-check of the headline claim "Next gives the same result as city96, bit for bit".

Works only on the raw outputs in data/runs (PNG pixels and .latent tensors), not on the report's tables
or the bench's own analysis code. Needs Python 3.9+ and Pillow; nothing else.

Pairing: within one suite, a Next group and a city96 group with the same suffix (e.g. `next__r1` and
`city96__r1`, `next_h` and `city96_h`, `next__flux` and `city96__flux`), and the same job id. A pair is
"identical" when every PNG has the same pixels (embedded PNG metadata is ignored, since it contains the
pack's own node names) and every .latent has byte-identical tensors (header metadata ignored).

    python verify/verify_claims.py            # summary per suite
    python verify/verify_claims.py --list     # every pair with its verdict
"""
import argparse, json, re, struct, sys
from collections import defaultdict
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("needs Pillow: pip install pillow")

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "runs"
NEXT_VARIANTS = ("next", "next_relmmap")  # next_relmmap = Next with GGUF_RELEASE_MMAP=1
ROUND1 = ["01_anima_quality", "02_anima_speed", "03_anima_options", "04_zimage", "05_flux", "06_wan5b", "07b_ltx_stage1",
          "08_env_E2", "09_flags", "10_comfy046", "11_determinism"]
ROUND2 = ["16a_models", "16b_quants_opts", "16c_gguf_versions", "16d_ltx_full", "17a_wan14b", "17b_switch", "17c_small_ram",
          "18a_lora", "20a_speed_rounds", "20e_cpu", "20f_tekken_fix", "20g_newbie_det"]
LOW_IQ = re.compile(r"IQ[123]_")  # IQ1/IQ2/IQ3 - expected to differ by rounding (see RESULTS.md 1.2)


def split_group(g):
    """'next_relmmap_h__r0' -> ('next_relmmap', '_h__r0'); 'city96_rv__x' -> ('city96', '_rv__x')."""
    for pack in ("next_relmmap", "next_fs", "next_tk", "next", "city96"):
        if g == pack or g.startswith(pack + "_"):
            return pack, g[len(pack):]
    return None, None


def png_pixels(p):
    with Image.open(p) as im:
        return im.mode, im.size, im.tobytes()


def latent_tensors(p):
    """safetensors without dependencies: {name: (dtype, shape, raw bytes)}; the __metadata__ entry is ignored."""
    b = p.read_bytes()
    n = struct.unpack("<Q", b[:8])[0]
    hdr = json.loads(b[8:8 + n])
    base = 8 + n
    return {k: (v["dtype"], tuple(v["shape"]), b[base + v["data_offsets"][0]: base + v["data_offsets"][1]])
            for k, v in hdr.items() if k != "__metadata__"}


def outputs(gdir, job):
    d = gdir / "outputs" / job
    if not d.is_dir():
        return None
    files = sorted(f for f in d.iterdir() if f.suffix in (".png", ".latent"))
    return files or None


def same(fa, fb):
    if [f.name for f in fa] != [f.name for f in fb]:
        return False
    for a, b in zip(fa, fb):
        if a.suffix == ".png" and png_pixels(a) != png_pixels(b):
            return False
        if a.suffix == ".latent" and latent_tensors(a) != latent_tensors(b):
            return False
    return True


def pairs(suite):
    sdir = RUNS / suite
    groups = defaultdict(dict)
    for g in sdir.iterdir():
        if not g.is_dir() or g.name.startswith("_"):
            continue
        pack, suffix = split_group(g.name)
        if pack:
            groups[suffix][pack] = g
    for suffix, by in sorted(groups.items()):
        if "city96" not in by:
            continue
        base = by["city96"]
        for pk in NEXT_VARIANTS:
            if pk not in by:
                continue
            for jdir in sorted(p for p in by[pk].iterdir() if (p / "job.json").exists()):
                fa, fb = outputs(by[pk], jdir.name), outputs(base, jdir.name)
                if fa and fb:
                    yield pk + suffix, "city96" + suffix, jdir.name, same(fa, fb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    totals = {}
    for title, suites, exclude in (("Round 1 (suites 01-11)", ROUND1, None), ("Round 2 (suites 16-20)", ROUND2, "newbie")):
        print(f"\n== {title}: Next vs city96")
        print(f"{'suite':24} {'identical':>10} {'pairs':>6}   {'w/o IQ1-3':>10}   differing pairs")
        T = [0, 0, 0, 0]
        for s in suites:
            if not (RUNS / s).exists():
                continue
            rows = [r for r in pairs(s) if not (exclude and exclude in r[2])]
            if not rows:
                continue
            ok = sum(r[3] for r in rows)
            nonq = [r for r in rows if not LOW_IQ.search(r[2])]
            okq = sum(r[3] for r in nonq)
            diff = [f"{r[0]}/{r[2]}" for r in rows if not r[3]]
            print(f"{s:24} {ok:>10} {len(rows):>6}   {okq:>4} / {len(nonq):<4}   {', '.join(diff)[:150]}")
            T = [T[0] + ok, T[1] + len(rows), T[2] + okq, T[3] + len(nonq)]
            if a.list:
                for r in rows:
                    print(f"    {'==' if r[3] else '!='}  {r[0]:28} {r[1]:28} {r[2]}")
        print(f"{'TOTAL':24} {T[0]:>10} {T[1]:>6}   {T[2]:>4} / {T[3]:<4}")
        totals[title] = T
    return totals


if __name__ == "__main__":
    main()
