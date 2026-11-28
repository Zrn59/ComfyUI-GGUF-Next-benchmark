#!/usr/bin/env python3
"""
Runs a benchmark suite against real ComfyUI servers, the way a user runs them:
`python main.py`, one GGUF node pack in custom_nodes, workflows queued over the
HTTP API (what the "Queue" button does).

Per group (= one env + one pack + one set of CLI flags/env vars):
  * an isolated instance dir (custom_nodes with ONLY that pack, checked out at a pinned SHA)
  * model files are evicted from the page cache first (posix_fadvise DONTNEED), so the
    first job of a group is a true cold start for every pack
  * the server is started, jobs run in order (first job = cold, rest = warm), server stopped
  * GPU / process RAM / swap are sampled every 250 ms during the whole group

Everything needed to reproduce a job is written next to its result:
  runs/<suite>/<group>/<job>/job.json     resolved API prompt + all params + pack/env/flags
  runs/<suite>/<group>/<job>/result.json  timings, per-step times, memory peaks, outputs + sha256
  runs/<suite>/<group>/server.log         full ComfyUI log
  runs/<suite>/<group>/monitor.csv        time series
"""
import argparse, asyncio, csv, hashlib, json, os, shutil, signal, socket, subprocess, sys, threading, time, uuid
from pathlib import Path

import aiohttp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import workflows  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text())
ROOT = Path(CFG["bench_root"])
MODELS = Path(CFG["models_root"])
COMFY = Path(CFG["comfy_src"])
INSTANCES = ROOT / "instances"
RUNS = ROOT / "runs"


# ----------------------------------------------------------------------------- helpers
def sha256(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def comfy_src(env_id):
    return Path(CFG["envs"][env_id].get("comfy_src", CFG["comfy_src"]))


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def env_info(env_id):
    """Versions of everything in the venv that can change the result. Cached per env."""
    out = ROOT / "envs" / f"{env_id}.json"
    if out.exists():
        return json.loads(out.read_text())
    venv = Path(CFG["envs"][env_id]["venv"])
    py = venv / "bin" / "python"
    code = r"""
import json, sys, platform, importlib.metadata as m
d = {"python": sys.version, "platform": platform.platform()}
for pkg in ["torch","torchvision","torchaudio","numpy","gguf","transformers","tokenizers","safetensors","triton",
            "comfy-kitchen","comfy-aimdo","sentencepiece","protobuf","einops","Pillow","scipy","av","xformers","sageattention","flash_attn"]:
    try: d[pkg] = m.version(pkg)
    except Exception: d[pkg] = None
import torch
d["cuda"] = torch.version.cuda; d["cudnn"] = torch.backends.cudnn.version()
d["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
d["gpu_total_mib"] = torch.cuda.get_device_properties(0).total_memory // 2**20 if torch.cuda.is_available() else None
print(json.dumps(d))
"""
    d = json.loads(subprocess.run([str(py), "-c", code], capture_output=True, text=True, check=True).stdout)
    d["env_id"] = env_id
    d["desc"] = CFG["envs"][env_id]["desc"]
    d["venv"] = str(venv)
    d["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    out.parent.mkdir(parents=True, exist_ok=True)
    freeze = subprocess.run(["uv", "pip", "freeze", "--python", str(py)], capture_output=True, text=True).stdout
    (out.parent / f"{env_id}.freeze.txt").write_text(freeze)
    out.write_text(json.dumps(d, indent=2))
    return d


def ensure_instance(env_id, pack_id, helpers=False):
    """instances/<env>__<pack>/custom_nodes/<pack dir> at the pinned SHA, nothing else installed.
    helpers=True -> separate instance "<env>__<pack>__h" that also has bench/helper_nodes (conditioning cache)."""
    pack = CFG["packs"][pack_id]
    inst = INSTANCES / (f"{env_id}__{pack_id}" + ("__h" if helpers else ""))
    cn = inst / "custom_nodes"
    for d in ("custom_nodes", "input", "temp", "user", "models"):
        (inst / d).mkdir(parents=True, exist_ok=True)
    if pack["src"]:
        dst = cn / pack["dirname"]
        if not dst.exists():
            src = ROOT / "src" / pack["src"]
            git("clone", "-q", "--shared", "--no-checkout", str(src), str(dst))
            git("checkout", "-q", "--detach", pack["sha"], cwd=dst)
        head = git("rev-parse", "HEAD", cwd=dst)
        assert head == pack["sha"], (pack_id, head)
        dirty = git("status", "--porcelain", "--untracked-files=no", cwd=dst)
        assert not dirty, f"{pack_id} instance is modified: {dirty}"
    if helpers:
        for h in (HERE / "helper_nodes").iterdir():
            if not (cn / h.name).exists():
                (cn / h.name).symlink_to(h)
    yaml = inst / "extra_model_paths.yaml"
    yaml.write_text(
        "bench:\n"
        f"  base_path: {MODELS}\n"
        "  diffusion_models: diffusion_models\n"
        "  unet: diffusion_models\n"
        "  text_encoders: text_encoders\n"
        "  clip: text_encoders\n"
        "  vae: vae\n"
        "  loras: loras\n"
        "  latent_upscale_models: latent_upscale_models\n"
        "  upscale_models: upscale_models\n")
    return inst


def model_paths(params):
    keys = ("unet", "te", "vae", "clip_l", "lora", "unet_high", "unet_low", "unet_uncond")
    names = [params.get(k) for k in keys]
    names += list((params.get("clip") or {}).get("names", []))
    for k in ("loras", "loras_high", "loras_low"):
        names += [n for n, _ in (params.get(k) or [])]
    out = []
    for v in names:
        if not v:
            continue
        for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
            p = MODELS / sub / v
            if p.exists():
                out.append(p.resolve())
                break
    return out


def evict(paths):
    """Drop files from the page cache (works without root for files we can read)."""
    res = {}
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
            r = subprocess.run(["fincore", "-b", "-n", "-o", "RES,SIZE", str(p)], capture_output=True, text=True).stdout.split()
            res[str(p)] = {"resident_bytes_after_evict": int(r[0]) if r else None}
        except Exception as e:  # noqa
            res[str(p)] = {"error": repr(e)}
    return res


# ----------------------------------------------------------------------------- monitor
class Monitor:
    """Samples GPU memory/clock/temp (nvidia-smi), server-process RSS (anon/file) + swap, system memory, swap traffic."""

    FIELDS = ["t", "gpu_mem_mib", "gpu_util", "sm_clock", "temp", "power_w", "rss_anon_mib", "rss_file_mib", "vm_swap_mib",
              "sys_avail_mib", "sys_swap_used_mib", "pswpin", "pswpout", "pgmajfault"]

    def __init__(self, path, pid):
        self.path, self.pid = path, pid
        self.rows = []
        self._stop = threading.Event()
        self._gpu = {}
        self._smi = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw",
                                      "--format=csv,noheader,nounits", "-lms", "250"], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read_smi, daemon=True).start()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _read_smi(self):
        for line in self._smi.stdout:
            try:
                v = [x.strip() for x in line.split(",")]
                self._gpu = {"gpu_mem_mib": float(v[0]), "gpu_util": float(v[1]), "sm_clock": float(v[2]), "temp": float(v[3]),
                             "power_w": float(v[4]) if v[4] not in ("[N/A]", "N/A") else None}
            except Exception:
                pass

    @staticmethod
    def _kv(path):
        d = {}
        try:
            for line in open(path):
                k, _, v = line.partition(":") if ":" in line else line.partition(" ")
                d[k.strip()] = v.strip()
        except Exception:
            pass
        return d

    def sample(self):
        st = self._kv(f"/proc/{self.pid}/status")
        mi = self._kv("/proc/meminfo")
        vm = {}
        try:
            for line in open("/proc/vmstat"):
                k, v = line.split()
                if k in ("pswpin", "pswpout", "pgmajfault"):
                    vm[k] = int(v)
        except Exception:
            pass

        def kb(d, k):
            try:
                return int(d[k].split()[0]) / 1024
            except Exception:
                return None
        row = {"t": time.time(), **self._gpu,
               "rss_anon_mib": kb(st, "RssAnon"), "rss_file_mib": kb(st, "RssFile"), "vm_swap_mib": kb(st, "VmSwap"),
               "sys_avail_mib": kb(mi, "MemAvailable"),
               "sys_swap_used_mib": (kb(mi, "SwapTotal") or 0) - (kb(mi, "SwapFree") or 0), **vm}
        return row

    def _loop(self):
        while not self._stop.is_set():
            self.rows.append(self.sample())
            time.sleep(0.25)

    def window(self, t0, t1):
        rows = [r for r in self.rows if t0 <= r["t"] <= t1]
        if not rows:
            return {}

        def mx(k):
            v = [r[k] for r in rows if r.get(k) is not None]
            return max(v) if v else None

        def mn(k):
            v = [r[k] for r in rows if r.get(k) is not None]
            return min(v) if v else None

        def delta(k):
            v = [r[k] for r in rows if r.get(k) is not None]
            return (v[-1] - v[0]) if len(v) > 1 else None
        clocks = [r["sm_clock"] for r in rows if r.get("sm_clock")]
        return {"gpu_mem_peak_mib": mx("gpu_mem_mib"), "rss_anon_peak_mib": mx("rss_anon_mib"), "rss_file_peak_mib": mx("rss_file_mib"),
                "vm_swap_peak_mib": mx("vm_swap_mib"), "sys_avail_min_mib": mn("sys_avail_mib"),
                "sys_swap_used_max_mib": mx("sys_swap_used_mib"),
                "swap_in_pages": delta("pswpin"), "swap_out_pages": delta("pswpout"), "major_faults": delta("pgmajfault"),
                "temp_max": mx("temp"), "sm_clock_mean": (sum(clocks) / len(clocks)) if clocks else None, "samples": len(rows)}

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2)
        self._smi.terminate()
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in self.rows:
                w.writerow(r)


# ----------------------------------------------------------------------------- server
class Server:
    def __init__(self, env_id, pack_id, inst, outdir, comfy_args, env_vars, log_path, cmd_prefix=None):
        self.port = free_port()
        venv = Path(CFG["envs"][env_id]["venv"])
        # cmd_prefix: e.g. systemd-run --user --scope -p MemoryMax=8G (cgroup memory limit = smaller-RAM machine)
        self.cmd = list(cmd_prefix or []) + [str(venv / "bin" / "python"), "main.py", "--base-directory", str(inst), "--output-directory", str(outdir),
                    "--extra-model-paths-config", str(inst / "extra_model_paths.yaml"), "--listen", "127.0.0.1",
                    "--port", str(self.port), *comfy_args]
        env = dict(os.environ)
        for k in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
            env.pop(k, None)
        env["PATH"] = f"{venv}/bin:" + env["PATH"]
        env["PYTHONUNBUFFERED"] = "1"
        env.update(env_vars or {})
        self.env_vars = env_vars or {}
        self.log = open(log_path, "ab")
        self.log.write(f"\n===== START {time.strftime('%F %T')} cmd: {' '.join(self.cmd)} env+: {self.env_vars}\n".encode())
        self.log.flush()
        self.proc = subprocess.Popen(self.cmd, cwd=str(comfy_src(env_id)), stdout=self.log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        self.base = f"http://127.0.0.1:{self.port}"
        self.t_start = time.time()

    async def wait_ready(self, session, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode}")
            try:
                async with session.get(self.base + "/system_stats") as r:
                    if r.status == 200:
                        self.ready_s = time.time() - self.t_start
                        return await r.json()
            except Exception:
                pass
            await asyncio.sleep(1)
        raise TimeoutError("server not ready")

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(10)
        self.log.write(f"===== STOP {time.strftime('%F %T')} rc={self.proc.returncode}\n".encode())
        self.log.close()


# ----------------------------------------------------------------------------- job execution
async def run_job(session, server, wf, job_dir, timeout):
    cid = uuid.uuid4().hex
    ev = {"node_start": {}, "progress": [], "cached": [], "events": []}
    res = {"status": "unknown"}
    async with session.ws_connect(f"ws://127.0.0.1:{server.port}/ws?clientId={cid}", max_msg_size=0, heartbeat=30) as ws:
        t_submit = time.time()
        async with session.post(server.base + "/prompt", json={"prompt": wf, "client_id": cid}) as r:
            body = await r.json()
            if r.status != 200 or "prompt_id" not in body:
                return {"status": "rejected", "error": body, "t_submit": t_submit, "t_end": time.time()}
        pid = body["prompt_id"]
        cur = None
        deadline = time.time() + timeout
        while True:
            if server.proc.poll() is not None:
                res = {"status": "server_died", "returncode": server.proc.returncode}
                break
            try:
                msg = await ws.receive(timeout=max(1, min(30, deadline - time.time())))
            except asyncio.TimeoutError:
                if time.time() > deadline:
                    res = {"status": "timeout"}
                    break
                continue
            now = time.time()
            if msg.type == aiohttp.WSMsgType.BINARY:
                continue
            if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                res = {"status": "ws_closed"}
                break
            m = json.loads(msg.data)
            typ, data = m.get("type"), m.get("data", {})
            if data.get("prompt_id") not in (None, pid):
                continue
            if typ == "execution_start":
                ev["t_exec_start"] = now
            elif typ == "execution_cached":
                ev["cached"] = data.get("nodes", [])
            elif typ == "executing":
                node = data.get("node")
                if cur is not None:
                    ev["node_start"][cur]["end"] = now
                if node is None:
                    cur = None
                else:
                    ev["node_start"][node] = {"start": now}
                    cur = node
            elif typ == "progress":
                ev["progress"].append({"t": now, "value": data.get("value"), "max": data.get("max"), "node": data.get("node")})
            elif typ == "execution_success":
                res = {"status": "ok"}
                break
            elif typ == "execution_error":
                res = {"status": "error", "error": {k: data.get(k) for k in ("node_id", "node_type", "exception_type", "exception_message")},
                       "traceback": data.get("traceback")}
                break
            elif typ == "execution_interrupted":
                res = {"status": "interrupted"}
                break
        t_end = time.time()
        if cur is not None:
            ev["node_start"][cur]["end"] = t_end
    res.update({"prompt_id": pid, "t_submit": t_submit, "t_exec_start": ev.get("t_exec_start"), "t_end": t_end,
                "wall_s": t_end - t_submit, "cached_nodes": ev["cached"]})
    res["node_s"] = {k: (v.get("end", t_end) - v["start"]) for k, v in ev["node_start"].items()}
    # per-step timing of the sampler (progress messages of the "sampler" node)
    prog = [p for p in ev["progress"] if p["node"] == "sampler"]
    if prog and "sampler" in ev["node_start"]:
        t0 = ev["node_start"]["sampler"]["start"]
        ts = [t0] + [p["t"] for p in prog]
        steps = [b - a for a, b in zip(ts, ts[1:])]
        res["sampler"] = {"n_progress": len(prog), "max": prog[-1]["max"], "first_step_s": steps[0],
                          "steps_s": steps, "steady_mean_s": (sum(steps[1:]) / len(steps[1:])) if len(steps) > 1 else None,
                          "steady_median_s": sorted(steps[1:])[len(steps[1:]) // 2] if len(steps) > 1 else None,
                          "sampling_s": prog[-1]["t"] - t0}
    # outputs
    if res["status"] == "ok":
        async with session.get(server.base + f"/history/{pid}") as r:
            hist = (await r.json()).get(pid, {})
        res["outputs"] = []
        for node_id, out in hist.get("outputs", {}).items():
            for kind in ("images", "latents", "gifs", "videos"):
                for item in out.get(kind, []) or []:
                    res["outputs"].append({"node": node_id, "kind": kind, **item})
    return res


def collect_outputs(job_dir, outdir, job_id):
    """Files ComfyUI wrote under <outdir>/<job_id>/ -> recorded with sha256 (left in place)."""
    files = []
    d = outdir / job_id
    if d.exists():
        for p in sorted(d.rglob("*")):
            if p.is_file():
                files.append({"path": str(p.relative_to(outdir)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    return files


async def run_group(suite, group, rnd, args):
    pack_id = group["pack"]
    pack = CFG["packs"][pack_id]
    env_id = group.get("env") or pack.get("env_override") or suite.get("env", "E1")
    comfy_args = list(suite.get("comfy_args", [])) + list(group.get("comfy_args", []))
    env_vars = {**suite.get("env_vars", {}), **group.get("env_vars", {})}
    gid = group["id"] + (f"__r{rnd}" if suite.get("rounds", 1) > 1 else "")
    gdir = RUNS / suite["name"] / gid
    jobs = [j for j in suite["jobs"] if not j.get("groups") or group["id"] in j["groups"]]
    if args.only_jobs:
        jobs = [j for j in jobs if j["id"] in args.only_jobs]
    todo = [j for j in jobs if args.force or not (gdir / j["id"] / "result.json").exists()]
    if not todo:
        print(f"[{gid}] nothing to do")
        return
    gdir.mkdir(parents=True, exist_ok=True)
    outdir = gdir / "outputs"
    outdir.mkdir(exist_ok=True)
    inst = ensure_instance(env_id, pack_id, group.get("helpers", False))
    einfo = env_info(env_id)
    comfy_sha = git("rev-parse", "HEAD", cwd=comfy_src(env_id))
    assert comfy_sha == CFG["envs"][env_id]["comfy_ref"], comfy_sha
    paths = sorted({p for j in todo for p in model_paths(j["params"])})
    evicted = evict(paths) if suite.get("evict_cache", True) else {}
    ginfo = {"suite": suite["name"], "group": gid, "round": rnd, "pack_id": pack_id, "pack": pack, "env": einfo,
             "comfy_sha": comfy_sha, "comfy_args": comfy_args, "env_vars": env_vars, "cmd_prefix": group.get("cmd_prefix"), "evicted": evicted, "helpers": group.get("helpers", False),
             "started": time.strftime("%F %T"), "host_mem": open("/proc/meminfo").read().split("\n")[:3]}
    print(f"[{gid}] pack={pack_id} env={env_id} jobs={len(todo)} args={comfy_args} env={env_vars}", flush=True)

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        server = Server(env_id, pack_id, inst, outdir, comfy_args, env_vars, gdir / "server.log", group.get("cmd_prefix"))
        mon = Monitor(gdir / "monitor.csv", server.proc.pid)
        try:
            stats = await server.wait_ready(session)
            ginfo["server_ready_s"] = server.ready_s
            ginfo["system_stats"] = stats
            async with session.get(server.base + "/object_info") as r:
                oi = await r.json()
            ginfo["gguf_nodes"] = sorted(k for k in oi if "gguf" in k.lower())
            (gdir / "group.json").write_text(json.dumps(ginfo, indent=2))
            for i, job in enumerate(todo):
                jdir = gdir / job["id"]
                if jdir.exists():
                    shutil.rmtree(jdir)
                jdir.mkdir(parents=True)
                if job["id"] in [p.name for p in outdir.iterdir()]:
                    shutil.rmtree(outdir / job["id"])
                params = dict(job["params"])
                params.update(group.get("params", {}))  # per-group parameters
                if group.get("params_suffix"):  # per-pack names for saved conditioning / latents
                    for k in ("cond_name", "out_name"):
                        if k in params and not (k == "cond_name" and job["workflow"] == "minimax_sample"):
                            params[k] = f"{params[k]}__{group['params_suffix']}"
                if group.get("unet_override") and params.get("unet_loader", "gguf") in ("gguf", "gguf_adv"):
                    params.update(group["unet_override"])  # e.g. blepping optimize=triton via the Advanced loader
                wf = workflows.build(job["workflow"], params, pack.get("node_map"))
                for nid, node in wf.items():
                    if "filename_prefix" in node["inputs"]:
                        node["inputs"]["filename_prefix"] = f"{job['id']}/" + {"save_image": "img", "save_latent": "latent"}.get(nid, nid)
                missing = sorted({n["class_type"] for n in wf.values() if n["class_type"] not in oi})
                jrec = {"suite": suite["name"], "group": gid, "job": job["id"], "index_in_group": i, "workflow": job["workflow"],
                        "params": params, "api_prompt": wf, "pack_id": pack_id, "pack_sha": pack["sha"], "pack_repo": pack["repo"],
                        "env_id": env_id, "comfy_sha": comfy_sha, "comfy_args": comfy_args, "env_vars": env_vars,
                        "cold": i == 0}
                (jdir / "job.json").write_text(json.dumps(jrec, indent=2, ensure_ascii=False))
                if missing:
                    res = {"status": "missing_nodes", "missing": missing}
                    print(f"  [{job['id']}] missing nodes {missing}", flush=True)
                else:
                    res = await run_job(session, server, wf, jdir, job.get("timeout", suite.get("timeout", 3600)))
                    res["files"] = collect_outputs(jdir, outdir, job["id"])
                    res["mem"] = mon.window(res["t_submit"], res["t_end"])
                    s = res.get("sampler", {})
                    print(f"  [{job['id']}] {res['status']} wall={res['wall_s']:.1f}s "
                          f"steady={s.get('steady_mean_s') or 0:.3f}s/it vram={res['mem'].get('gpu_mem_peak_mib')} "
                          f"swapin={res['mem'].get('swap_in_pages')}", flush=True)
                (jdir / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
                if res["status"] in ("server_died", "timeout"):
                    # restart so the remaining jobs still run (and are marked cold)
                    mon.stop(); server.stop()
                    server = Server(env_id, pack_id, inst, outdir, comfy_args, env_vars, gdir / "server.log", group.get("cmd_prefix"))
                    mon = Monitor(gdir / f"monitor_{i}.csv", server.proc.pid)
                    await server.wait_ready(session)
        except Exception as e:
            ginfo["fatal"] = repr(e)
            print(f"[{gid}] FATAL {e!r}", flush=True)
        finally:
            mon.stop()
            server.stop()
            ginfo["finished"] = time.strftime("%F %T")
            (gdir / "group.json").write_text(json.dumps(ginfo, indent=2))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("--only-groups", nargs="*")
    ap.add_argument("--only-jobs", nargs="*")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    suite = json.loads(Path(args.suite).read_text())
    sdir = RUNS / suite["name"]
    sdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.suite, sdir / "suite.json")
    for f in ("workflows.py", "run_suite.py", "config.json"):
        shutil.copy(HERE / f, sdir / f"_{f}")
    for rnd in range(suite.get("rounds", 1)):
        for group in suite["groups"]:
            if args.only_groups and group["id"] not in args.only_groups:
                continue
            await run_group(suite, group, rnd, args)
    print("SUITE DONE", suite["name"], flush=True)


if __name__ == "__main__":
    asyncio.run(main())
