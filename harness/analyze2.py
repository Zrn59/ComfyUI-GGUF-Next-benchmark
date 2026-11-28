#!/usr/bin/env python3
"""Analysis of suites 16-20 -> reports/s16_20.json + reports/s16_20.md (tables per suite).
Run with the analysis venv: python analyze2.py"""
import json, glob, statistics, sys
import os
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa
from condload import load as load_pt  # noqa

B = Path(os.environ.get("GGUF_BENCH_ROOT", "/mnt/nvme-data/gguf-bench"))  # package: GGUF_BENCH_ROOT=<package>/data
OUT = Path(os.environ.get("GGUF_BENCH_REPORTS") or B / "reports")  # package: output dir override
R = B / "runs"
CC = B / "condcache"
SUITES = ["16a_models", "16b_quants_opts", "16c_gguf_versions", "16d_ltx_full", "17a_wan14b", "17b_switch", "17c_small_ram",
          "17d_hdd_fs_image", "17e_hdd_fs_video", "18a_lora", "18b_minimax_full_forks", "20a_speed_rounds", "20b_flux_ref",
          "20c_nif00_determinism", "20d_encoders", "20e_cpu", "20f_tekken_fix"]


def first(gdir, job, kind):
    h = sorted(glob.glob(str(gdir / "outputs" / job / f"{kind}_*")))
    return h[0] if h else None


def rows_of(suite):
    out = []
    for jf in sorted((R / suite).glob("*/*/job.json")):
        if jf.parent.parent.name.startswith("_"):  # archived runs (e.g. _old_next__hv15_480p_cfgdistilled_shift7)
            continue
        j = json.loads(jf.read_text())
        rf = jf.parent / "result.json"
        r = json.loads(rf.read_text()) if rf.exists() else {"status": "not_finished"}
        g = jf.parent.parent
        gname, rnd = (g.name.rsplit("__r", 1) + ["0"])[:2] if "__r" in g.name and g.name.rsplit("__r", 1)[1].isdigit() else (g.name, "0")
        s, m = r.get("sampler") or {}, r.get("mem") or {}
        steps = s.get("steps_s") or []
        err = r.get("error")
        if isinstance(err, dict):
            err = f"{err.get('exception_type', '')}: {err.get('exception_message', '')}".strip()
        out.append(dict(suite=suite, group=gname, round=int(rnd), pack=j["pack_id"], job=j["job"], idx=j["index_in_group"],
                        status=r.get("status"), error=(str(err) if err else "")[:400], wall=r.get("wall_s"), sampling=s.get("sampling_s"),
                        first=steps[0] if steps else None, rest_med=statistics.median(steps[1:]) if len(steps) > 1 else None, n_steps=len(steps),
                        vram=m.get("gpu_mem_peak_mib"), anon=m.get("rss_anon_peak_mib"), file=m.get("rss_file_peak_mib"), swap=m.get("vm_swap_peak_mib"),
                        swapin=m.get("swap_in_pages"), majflt=m.get("major_faults"), avail_min=m.get("sys_avail_min_mib"),
                        node_s=r.get("node_s") or {}, img=first(g, j["job"], "img"), latent=first(g, j["job"], "latent"),
                        video=first(g, j["job"], "video"), params=j["params"], gdir=str(g)))
    return out


def variant(group):
    """'city96__flux' -> ('city96', 'flux'); 'next_h' -> ('next', ''); 'next_relmmap' -> ('next_relmmap', '')."""
    if "__" in group:
        a, b = group.split("__", 1)
        return a, b
    return (group[:-2] if group.endswith("_h") else group), ""


def cmp(a, b):
    """image + latent comparison; latent only for video jobs."""
    if a.get("img") and b.get("img"):
        c = metrics.compare(a["img"], b["img"], a.get("latent"), b.get("latent"))
        if not c.get("pixel_identical"):
            try:
                c["lpips"] = metrics.lpips(a["img"], b["img"])
            except Exception:
                pass
        return c
    if a.get("latent") and b.get("latent"):
        return metrics.latent_stats(metrics.load_latent(a["latent"]), metrics.load_latent(b["latent"]))
    return None


def pairwise(rows, base_packs=("city96", "next")):
    """each ok row vs the same job/variant/round in the base pack groups."""
    idx = {(variant(r["group"])[1], r["job"], r["round"], variant(r["group"])[0]): r for r in rows if r["status"] == "ok"}
    res = []
    for r in rows:
        if r["status"] != "ok":
            continue
        pk, var = variant(r["group"])
        for bp in base_packs:
            if bp == pk:
                continue
            b = idx.get((var, r["job"], r["round"], bp))
            if b:
                c = cmp(r, b)
                if c:
                    res.append(dict(suite=r["suite"], group=r["group"], job=r["job"], round=r["round"], vs=bp, **c))
    return res


def identical(c):
    return bool(c.get("pixel_identical", c.get("latent_identical")) and c.get("latent_identical", True))


out = {"rows": {}, "compare": {}, "extra": {}}
for s in SUITES:
    if not (R / s).exists():
        continue
    rows = rows_of(s)
    out["rows"][s] = rows
    if s in ("16a_models", "16b_quants_opts", "17a_wan14b", "17b_switch", "18a_lora", "20e_cpu", "20a_speed_rounds", "18b_minimax_full_forks", "16d_ltx_full", "17c_small_ram"):
        out["compare"][s] = pairwise(rows)

# 20f: --reserve-vram reruns, Next vs city96; ERNIE / Ministral only in next_tk
if "20f_tekken_fix" in out["rows"]:
    out["compare"]["20f_tekken_fix"] = pairwise(out["rows"]["20f_tekken_fix"], base_packs=("city96_rv",))

# 16c: each gguf version vs 0.19.0 of the same pack
if "16c_gguf_versions" in out["rows"]:
    rows = out["rows"]["16c_gguf_versions"]
    base = {(r["pack"], r["job"]): r for r in rows if r["group"].endswith("0.19.0") and r["status"] == "ok"}
    out["compare"]["16c_gguf_versions"] = [dict(group=r["group"], job=r["job"], vs="0.19.0", **cmp(r, base[(r["pack"], r["job"])]))
                                           for r in rows if r["status"] == "ok" and not r["group"].endswith("0.19.0") and (r["pack"], r["job"]) in base]

# 20b: FLUX GGUF quants (suite 05) vs bf16
if "20b_flux_ref" in out["rows"]:
    refs = {r["job"].replace("flux_bf16_", ""): r for r in out["rows"]["20b_flux_ref"] if r["status"] == "ok"}
    q = []
    for jf in sorted((R / "05_flux").glob("*/*/job.json")):
        j = json.loads(jf.read_text())
        key = j["job"].split("_", 2)[2] if j["job"].count("_") >= 2 else None  # flux_Q8_0_F1_s42_1024 -> 0_F1... (fixed below)
        for k, ref in refs.items():
            if j["job"].endswith(k) and "t5Q4KM" not in j["job"]:
                g = jf.parent.parent
                a = dict(img=first(g, j["job"], "img"), latent=first(g, j["job"], "latent"))
                if a["img"]:
                    q.append(dict(group=g.name, job=j["job"], quant=j["params"].get("quant"), ref=ref["job"], **cmp(a, ref)))
    out["compare"]["20b_flux_ref"] = q

# 20c / repeated jobs: identity among reps in the same group
if "20c_nif00_determinism" in out["rows"]:
    rows = [r for r in out["rows"]["20c_nif00_determinism"] if r["status"] == "ok"]
    det = []
    for g in sorted({r["group"] for r in rows}):
        for base in sorted({r["job"].split("__rep")[0] for r in rows if r["group"] == g}):
            reps = [r for r in rows if r["group"] == g and r["job"].startswith(base + "__rep")]
            for r in reps[1:]:
                det.append(dict(group=g, job=r["job"], vs=reps[0]["job"], **cmp(r, reps[0])))
    out["compare"]["20c_nif00_determinism"] = det

# 17d/17e: next_fs on the HDD vs the 15a/15b outputs of next (content identity) and the timing table
if "17d_hdd_fs_image" in out["rows"]:
    base = {}
    for jf in (R / "15a_hdd_image").glob("next__*__r0/*/job.json"):
        g = jf.parent.parent; j = json.loads(jf.read_text())
        base[j["job"]] = dict(img=first(g, j["job"], "img"), latent=first(g, j["job"], "latent"))
    out["compare"]["17d_hdd_fs_image"] = [dict(group=r["group"], job=r["job"], round=r["round"], vs="15a next", **cmp(r, base[r["job"].replace("__nvme", "")]))
                                          for r in out["rows"]["17d_hdd_fs_image"] if r["status"] == "ok" and r["job"].replace("__nvme", "") in base and r["img"]]
if "17e_hdd_fs_video" in out["rows"]:
    e = []
    a, b = CC / "mm_out_hdd__next_fs.latent.pt", CC / "mm_out__next.latent.pt"
    if a.exists() and b.exists():
        e.append(dict(job="mm", vs="12c next", identical=all(torch.equal(x, y) for x, y in zip(load_pt(a), load_pt(b)))))
    out["compare"]["17e_hdd_fs_video"] = e

# 20d: conditioning identity between packs (per encoder, prompt)
if "20d_encoders" in out["rows"]:
    enc = []
    for r in out["rows"]["20d_encoders"]:
        if r["status"] != "ok" or r["pack"] == "city96":
            continue
        name = r["params"]["cond_name"].rsplit("__", 1)[0]  # job params carry the per-pack suffix already
        a, b = CC / f"{name}__{r['pack']}.pt", CC / f"{name}__city96.pt"
        base = "city96"
        if not b.exists():
            b, base = CC / f"{name}__next.pt", "next"
        if r["pack"] == base or not (a.exists() and b.exists()):
            continue
        ta, tb = load_pt(a), load_pt(b)
        ca, cb = ta[0][0].float(), tb[0][0].float()
        same = ca.shape == cb.shape and torch.equal(ca, cb)
        rel = float((ca - cb).norm() / (cb.norm() + 1e-12)) if ca.shape == cb.shape else None
        enc.append(dict(job=r["job"], pack=r["pack"], vs=base, identical=same, rel_l2=rel))
    out["compare"]["20d_encoders"] = enc


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if k not in ("params",)}
    if isinstance(o, list):
        return [clean(x) for x in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return str(o)
    return o


OUT.mkdir(parents=True, exist_ok=True)
(OUT / "s16_20.json").write_text(json.dumps(clean(out), indent=1, ensure_ascii=False, default=str))


def f(v, nd=1):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


md = ["# Suites 16-20 (auto-generated by bench/analyze2.py)", ""]
for s, rows in out["rows"].items():
    md += [f"## {s}", "", "| group | rnd | job | status | wall s | sampling s | 1st step | median step | VRAM MiB | anon MiB | file MiB | swap MiB | swap-in | error |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['group']} | {r['round']} | {r['job']} | {r['status']} | {f(r['wall'])} | {f(r['sampling'])} | {f(r['first'])} | {f(r['rest_med'], 2)} | "
                  f"{f(r['vram'], 0)} | {f(r['anon'], 0)} | {f(r['file'], 0)} | {f(r['swap'], 0)} | {f(r['swapin'])} | {r['error'][:160].replace('|', '/').replace(chr(10), ' ')} |")
    c = out["compare"].get(s)
    if c:
        md += ["", f"### {s}: comparisons", "", "| group | job | rnd | vs | identical | PSNR | LPIPS | latent rel L2 |", "|---|---|---|---|---|---|---|---|"]
        for x in c:
            ident = x.get("identical", identical(x) if ("pixel_identical" in x or "latent_identical" in x) else None)
            md.append(f"| {x.get('group', x.get('pack', ''))} | {x['job']} | {x.get('round', '')} | {x.get('vs', '')} | {ident} | {f(x.get('psnr'), 2)} | {f(x.get('lpips'), 4)} | {f(x.get('latent_rel_l2', x.get('rel_l2')), 6)} |")
    md.append("")
(OUT / "s16_20.md").write_text("\n".join(md) + "\n")
print("\n".join(md)[:6000])
