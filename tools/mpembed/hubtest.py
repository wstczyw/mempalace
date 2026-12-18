"""Start an isolated mempalace HTTP hub on a palace COPY, measure memory/latency. Never touches ~/.mempalace or :8765.
usage: hubtest.py <local|remote> <palace_copy> <port> [--no-write] [--fp32]
Env: MPEMBED_KEY_FILE for remote. Output: JSON lines + summary.  Queries/writes are synthetic.
"""
import ctypes, ctypes.wintypes as wt, json, os, statistics, subprocess, sys, time, urllib.request

mode, palace, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
write = "--no-write" not in sys.argv
ROOT = "D:/Temp/mpembed-20261218"
cfg = f"{ROOT}/data/cfg-{mode}-{port}"
os.makedirs(cfg, exist_ok=True)
conf = {"backend": "sqlite_exact", "palace_path": palace, "hooks": {"auto_save": False, "daemon": False}}
env = dict(os.environ, MEMPALACE_CONFIG_DIR=cfg, MEMPALACE_MCP_HTTP_TOKEN="test"+"token", HF_HUB_OFFLINE="1",
           PYTHONDONTWRITEBYTECODE="1", MEMPALACE_HUB_FORWARD="0")
if mode == "local":
    conf.update(embedding_model="embeddinggemma", embedding_threads=2)
else:
    conf.update(embedding_model="openai-compat", embedding_api_url="http://100.113.227.68:8794",
                embedding_api_model="embeddinggemma-300m-q8-384")
    env["MEMPALACE_EMBEDDING_API_KEY"] = open(f"{ROOT}/data/test.key").read().strip()
if "--fp32" in sys.argv:
    env["MEMPALACE_SQLITE_EXACT_CACHE"] = "fp32"
json.dump(conf, open(f"{cfg}/config.json", "w"))
for extra in sys.argv:
    if extra.startswith("--env="):
        k, v = extra[6:].split("=", 1); env[k] = v
PY = "C:/Users/wstcz/AppData/Roaming/uv/tools/mempalace/Scripts/python.exe"
wt_src = os.environ.get("MP_SRC")  # worktree source to shadow the editable install
if wt_src:
    env["PYTHONPATH"] = wt_src
log = open(f"{ROOT}/data/hub-{mode}-{port}.log", "wb")
proc = subprocess.Popen([PY, "-m", "mempalace.mcp_server", "--transport", "http", "--host", "127.0.0.1", "--port", str(port),
                         "--palace", palace, "--backend", "sqlite_exact"], env=env, stdout=log, stderr=log, cwd=ROOT)

class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t),
                ("d", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]

def listen_pid(port):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue | select -First 1).OwningProcess"], capture_output=True, text=True)
    return int(r.stdout.strip())

def mem(pid):
    pid = listen_pid(port)
    k = ctypes.WinDLL("kernel32"); p = ctypes.WinDLL("psapi")
    k.OpenProcess.restype = wt.HANDLE
    p.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
    h = k.OpenProcess(0x1000 | 0x0010, False, pid)
    c = PMC(); c.cb = ctypes.sizeof(c); p.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb); k.CloseHandle(h)
    return dict(private_mb=round(c.PrivateUsage / 2**20, 1), ws_mb=round(c.WorkingSetSize / 2**20, 1), peak_commit_mb=round(c.PeakPagefileUsage / 2**20, 1))

def rpc(name, args, timeout=300):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/mcp", data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer testtoken"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
    except Exception as e:
        return (time.perf_counter() - t) * 1000, {"transport_error": repr(e)[:200]}
    return (time.perf_counter() - t) * 1000, d

def txt(d):
    try:
        return json.loads(d["result"]["content"][0]["text"])
    except Exception:
        return {"raw": str(d)[:300]}

def pct(a, p):
    a = sorted(a); return a[min(len(a) - 1, int(round(p * (len(a) - 1))))]

out = {"mode": mode, "port": port}
try:
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2).read(); break
        except Exception:
            if proc.poll() is not None: raise SystemExit("server exited: see " + log.name)
            time.sleep(1)
    out["mem_after_start"] = mem(proc.pid)
    queries = ["tuning a guitar by ear", "how to bake sourdough bread", "rules of chess", "migrating birds in autumn",
               "a python function that sorts a list", "repairing a bicycle chain", "history of the printing press",
               "why the sky is blue", "lentil soup with cumin", "quiet mountain lake weather"] * 3
    ms, d = rpc("mempalace_search", {"query": queries[0], "limit": 5})
    out["first_search_ms"] = round(ms, 1); out["first_search_keys"] = list(txt(d).keys())[:6] if isinstance(txt(d), dict) else None
    out["first_search_err"] = (txt(d).get("error") if isinstance(txt(d), dict) else None)
    out["mem_after_first_search"] = mem(proc.pid)
    ts = []
    for q in queries:
        ms, d = rpc("mempalace_search", {"query": q, "limit": 5}); ts.append(ms)
    out["search_ms"] = dict(n=len(ts), median=round(statistics.median(ts), 1), p95=round(pct(ts, .95), 1), min=round(min(ts), 1))
    out["mem_after_30_searches"] = mem(proc.pid)
    if write:
        wts = []
        res = []
        for i in range(10):
            ms, d = rpc("mempalace_add_drawer", {"wing": "embed_offload_test", "room": "synthetic",
                                                 "content": f"Synthetic test note {i} about tuning guitars and baking bread; unrelated to any business matter. nonce {time.time()}"})
            wts.append(ms); res.append(str(txt(d))[:120])
        out["write_ms"] = dict(median=round(statistics.median(wts), 1), p95=round(pct(wts, .95), 1), max=round(max(wts), 1))
        out["write_sample"] = res[:2]
        ts2 = []
        for q in queries[:10]:
            ms, d = rpc("mempalace_search", {"query": q, "limit": 5}); ts2.append(ms)
        out["search_after_10_writes_ms"] = dict(median=round(statistics.median(ts2), 1), p95=round(pct(ts2, .95), 1), max=round(max(ts2), 1), first=round(ts2[0], 1))
        ms, d = rpc("mempalace_search", {"query": "Synthetic test note about tuning guitars and baking bread", "wing": "embed_offload_test", "limit": 3})
        out["find_new_notes"] = str(txt(d))[:200]
        out["mem_after_writes"] = mem(proc.pid)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
finally:
    if "--keep" not in sys.argv:
        proc.terminate()
        try: proc.wait(20)
        except Exception: proc.kill()
