#!/usr/bin/env python3
"""
Collects every job of every suite into tables and computes image/latent comparisons.

  python analyze.py collect            -> reports/jobs.csv (one row per job run)
  python analyze.py compare <suite>    -> reports/compare_<suite>.csv (each pack vs city96 and vs the bf16/fp16 reference)
Run with the analysis venv (pandas, lpips).
"""
import json, os, sys, glob, re
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa

ROOT = Path(os.environ.get("GGUF_BENCH_ROOT") or json.loads((HERE / "config.json").read_text())["bench_root"])  # package: GGUF_BENCH_ROOT=<package>/data
RUNS = ROOT / "runs"
REP = Path(os.environ.get("GGUF_BENCH_REPORTS") or ROOT / "reports")  # package: output dir override
REP.mkdir(exist_ok=True)


def _out(gdir, job, kind):
    """kind 'img' / 'latent' -> first matching output file of that job."""
    hits = sorted(glob.glob(str(gdir / "outputs" / job / f"{kind}_*")))
    return hits[0] if hits else None


def collect():
    rows = []
    for jf in sorted(RUNS.glob("*/*/*/job.json")):
        jdir = jf.parent
        gdir = jdir.parent
        rf = jdir / "result.json"
        j = json.loads(jf.read_text())
        r = json.loads(rf.read_text()) if rf.exists() else {"status": "not_finished"}
        p = j["params"]
        m = r.get("mem", {}) or {}
        s = r.get("sampler", {}) or {}
        ns = r.get("node_s", {}) or {}
        gm = re.match(r"(.*?)(?:__r(\d+))?$", gdir.name)
        rows.append({
            "suite": j["suite"], "group": gm.group(1), "round": int(gm.group(2) or 0), "pack": j["pack_id"], "env": j["env_id"],
            "args": " ".join(j.get("comfy_args", [])), "env_vars": json.dumps(j.get("env_vars", {})) if j.get("env_vars") else "",
            "job": j["job"], "idx": j["index_in_group"], "cold": j["cold"], "workflow": j["workflow"],
            "unet": p.get("unet"), "quant": p.get("quant"), "loader": p.get("unet_loader", "gguf"), "te": p.get("te"),
            "te_loader": p.get("te_loader"), "te_quant": p.get("te_quant"), "prompt_id": p.get("prompt_id"), "seed": p.get("seed"),
            "w": p.get("width"), "h": p.get("height"), "frames": p.get("frames"), "steps": p.get("steps"), "cfg": p.get("cfg"),
            "lora": p.get("lora"), "dequant_dtype": p.get("dequant_dtype"), "compile_dequant": p.get("compile_dequant"),
            "status": r.get("status"), "error": (r.get("error") or {}).get("exception_message", "")[:300] if isinstance(r.get("error"), dict) else str(r.get("error", ""))[:300],
            "error_type": (r.get("error") or {}).get("exception_type") if isinstance(r.get("error"), dict) else None,
            "wall_s": r.get("wall_s"), "sampling_s": s.get("sampling_s"), "first_step_s": s.get("first_step_s"),
            "steady_s_it": s.get("steady_mean_s"), "n_steps": s.get("n_progress"),
            "t_unet_load": ns.get("unet"), "t_clip_load": ns.get("clip"), "t_pos_encode": ns.get("pos"), "t_neg_encode": ns.get("neg"),
            "t_sampler_node": ns.get("sampler"), "t_decode": ns.get("decode"),
            "cached": ",".join(r.get("cached_nodes", []) or []),
            "vram_peak_mib": m.get("gpu_mem_peak_mib"), "rss_anon_peak_mib": m.get("rss_anon_peak_mib"), "rss_file_peak_mib": m.get("rss_file_peak_mib"),
            "proc_swap_peak_mib": m.get("vm_swap_peak_mib"), "sys_avail_min_mib": m.get("sys_avail_min_mib"),
            "swap_in_pages": m.get("swap_in_pages"), "swap_out_pages": m.get("swap_out_pages"), "major_faults": m.get("major_faults"),
            "temp_max": m.get("temp_max"), "sm_clock_mean": m.get("sm_clock_mean"),
            "img": _out(gdir, j["job"], "img"), "latent": _out(gdir, j["job"], "latent"),
            "gdir": str(gdir),
        })
    df = pd.DataFrame(rows)
    df.to_csv(REP / "jobs.csv", index=False)
    print("jobs:", len(df), "->", REP / "jobs.csv")
    return df


_A = r"(A\d)_s(\d+)_(\d+)(?:x(\d+))?"
_Z = r"(Z\d)_s(\d+)_(\d+)(?:x(\d+))?"


def _res(m, i):
    w = m[i]; h = m[i + 1] or w
    return f"{w}x{h}"


REF_RULES = [  # job id pattern -> reference job id (bf16 / fp16 run with the stock loader, any suite, same env preferred)
    (re.compile(r"^(?:anima_Q\w+?|iq_\w+?|q2k|adv_dq-\w+?|compile|te-[\w-]+?|bf16gguf)_" + _A + "$"), lambda m: f"anima_bf16_{m[1]}_s{m[2]}_{_res(m, 3)}"),
    (re.compile(r"^speed_Q\w+?_(\d+x\d+)_s(\d+)$"), lambda m: None),
    (re.compile(r"^(?:z_Q\w+?|zte-[\w-]+?)_" + _Z + "$"), lambda m: f"z_bf16_{m[1]}_s{m[2]}_{_res(m, 3)}"),
    (re.compile(r"^lora_base-Q\w+?_(A\d)_s(\d+)_(\d+)$"), lambda m: f"lora_base-bf16_{m[1]}_s{m[2]}_{m[3]}"),
    (re.compile(r"^base30-Q\w+?_(A\d)_s(\d+)_(\d+)$"), lambda m: f"base30-bf16_{m[1]}_s{m[2]}_{m[3]}"),
    (re.compile(r"^wan_Q\w+?_W1_s42_832x480x33$"), lambda m: "wan_fp16_W1_s42_832x480x33"),
]


def _norm(job):
    """anima_bf16_A1_s42_1024 and anima_bf16_A1_s42_1024x1024 are the same job (ids differ between suites)."""
    return re.sub(r"_(\d+)$", lambda m: f"_{m[1]}x{m[1]}", job)


def ref_job(job):
    for rx, f in REF_RULES:
        m = rx.match(job)
        if m:
            return f(m)
    return None


def compare(suite, base_pack="city96", do_lpips=True):
    df = collect()
    d = df[(df.suite == suite) & (df.status == "ok") & df.img.notna()]
    # one output per (group, job): take round 0
    d = d.sort_values("round").drop_duplicates(["group", "job"])
    by = {(r.group, r.job): r for r in d.itertuples()}
    refs = df[(df.status == "ok") & df.img.notna() & df.loader.eq("stock")].copy()
    refs["jn"] = refs.job.map(_norm)
    out = []
    for r in d.itertuples():
        row = {"suite": suite, "group": r.group, "pack": r.pack, "env": r.env, "job": r.job, "quant": r.quant, "te_quant": r.te_quant}
        b = by.get((base_pack, r.job))
        if b is not None and r.group != base_pack:
            c = metrics.compare(r.img, b.img, r.latent, b.latent)
            row.update({f"vs_{base_pack}_{k}": v for k, v in c.items()})
            if do_lpips and not c.get("pixel_identical"):
                row[f"vs_{base_pack}_lpips"] = metrics.lpips(r.img, b.img)
            elif do_lpips:
                row[f"vs_{base_pack}_lpips"] = 0.0
        rj = ref_job(r.job)
        ref = None
        if rj:
            cands = refs[refs.jn == _norm(rj)]
            if len(cands):
                same = cands[cands.env == r.env]
                ref = (same if len(same) else cands).sort_values("suite").iloc[0]
        if ref is not None:
            c = metrics.compare(r.img, ref.img, r.latent, ref.latent)
            row.update({f"vs_ref_{k}": v for k, v in c.items()})
            row["ref_job"] = f"{ref.suite}/{ref.group}/{ref.job}"
            if do_lpips:
                row["vs_ref_lpips"] = 0.0 if c.get("pixel_identical") else metrics.lpips(r.img, ref.img)
        out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(REP / f"compare_{suite}.csv", index=False)
    print("compare rows:", len(res), "->", REP / f"compare_{suite}.csv")
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "collect":
        collect()
    elif cmd == "compare":
        compare(sys.argv[2], *(sys.argv[3:4] or []))
