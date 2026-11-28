"""Download manifest2.tsv in order with 3 workers; files land in <root>/<repo>/... and get symlinked as models/<subdir>/<local_name>."""
import os, sys, time, hashlib, concurrent.futures as cf
from pathlib import Path
from huggingface_hub import hf_hub_download
ROOTS = {"nvme": Path("/mnt/nvme-data/gguf-bench/models2"), "home": Path("/home/zrn59/gguf-bench-models2"), "hdd": Path("/run/media/zrn59/MyFiles/gguf-bench-hdd/refs")}
M = Path("/mnt/nvme-data/gguf-bench/models")
rows = [l.rstrip("\n").split("\t") for l in open(Path(__file__).parent / (sys.argv[1] if len(sys.argv) > 1 else "manifest2.tsv")) if l.strip() and not l.startswith("#")]
def one(r):
    repo, f, sub, name, root = r
    link = M / sub / name
    if link.exists():
        return f"skip {name}"
    for a in range(5):
        try:
            p = hf_hub_download(repo, f, local_dir=str(ROOTS[root] / repo.replace("/", "__")))
            break
        except Exception as e:
            print(f"retry {a} {name}: {e!r}"[:300], flush=True); time.sleep(30)
    else:
        return f"FAILED {name}"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(p)
    return f"ok {name} {os.path.getsize(p)/1e9:.2f} GB {time.strftime('%T')}"
with cf.ThreadPoolExecutor(2) as ex:
    for res in ex.map(one, rows):
        print(res, flush=True)
print("ALL DONE", flush=True)
