#!/usr/bin/env python3
"""Integrity check of the raw data. Standard library only.

1. Every output file listed in a job's result.json (written by run_suite.py right after the job finished)
   exists in data/runs/<suite>/<group>/outputs/ and still has the sha256 recorded at run time.
2. Every job.json has a matching exported workflow in workflows/ with the same API prompt.
3. Optionally (--checksums) every file of the package matches CHECKSUMS.sha256.

    python verify/verify_outputs.py [--checksums]
"""
import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checksums", action="store_true", help="also verify CHECKSUMS.sha256 (reads all ~6 GB)")
    a = ap.parse_args()
    bad, n_files, n_jobs, n_wf = [], 0, 0, 0
    for rf in sorted((ROOT / "data" / "runs").glob("*/*/*/result.json")):
        r = json.loads(rf.read_text())
        gdir = rf.parent.parent
        n_jobs += 1
        for f in r.get("files") or []:
            p = gdir / "outputs" / f["path"]
            n_files += 1
            if not p.exists():
                bad.append(f"missing  {p.relative_to(ROOT)}")
            elif sha256(p) != f["sha256"]:
                bad.append(f"changed  {p.relative_to(ROOT)}")
    for jf in sorted((ROOT / "data" / "runs").glob("*/*/*/job.json")):
        s, g, j = jf.parts[-4:-1]
        wf = ROOT / "workflows" / s / g / f"{j}.json"
        n_wf += 1
        if not wf.exists() or json.loads(wf.read_text()) != json.loads(jf.read_text())["api_prompt"]:
            bad.append(f"workflow {wf.relative_to(ROOT)}")
    print(f"result.json checked: {n_jobs}; output files checked: {n_files}; workflows checked: {n_wf}")
    if a.checksums:
        n = 0
        for line in (ROOT / "CHECKSUMS.sha256").read_text().splitlines():
            h, rel = line.split("  ", 1)
            p = ROOT / rel
            n += 1
            if not p.exists() or sha256(p) != h:
                bad.append(f"checksum {rel}")
        print(f"CHECKSUMS.sha256 entries checked: {n}")
    for b in bad[:50]:
        print(b)
    if sum(x.startswith("missing") for x in bad) > 100:
        print("binary outputs are missing: this is a GitHub checkout; run  bash verify/fetch_data.sh  to get them from Hugging Face")
    print("OK" if not bad else f"FAILED: {len(bad)} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
