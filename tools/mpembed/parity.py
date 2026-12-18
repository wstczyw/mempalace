"""Compare local CPU EmbeddinggemmaONNX vectors with the PC2080 service; latency + throughput.
usage: parity.py <url> <keyfile>   (run with the uv tool python of mempalace; HF_HUB_OFFLINE=1)
Sentences are synthetic and unrelated to any business data.
"""
import json, statistics, sys, time, urllib.request
import numpy as np

url, keyfile = sys.argv[1], sys.argv[2]
key = open(keyfile).read().strip()

topics = ["the weather on a quiet mountain lake", "how to bake sourdough bread at home", "a python function that sorts a list",
          "migrating birds cross the sea in autumn", "the history of the printing press", "tuning a guitar by ear",
          "why the sky looks blue at noon", "a recipe for lentil soup with cumin", "repairing a bicycle chain",
          "the rules of chess for beginners"]
shapes = ["{}", "Notes about {}, written in a hurry.", "Question: what should I know regarding {}?",
          "{} 关于这个主题的一些简短说明。", "Ein kurzer Satz über {}.", ("{} " * 25).strip().replace("{} {}", "{}") if False else "{} and again {} and once more {}"]
sents = [s.replace("{}", t) for t in topics for s in shapes]  # 60
sents += ["x", "", " leading and trailing spaces ", "tabs\tand\nnewlines in one sentence", "emoji 🙂 and ünïcödé"]
sents += ["long " + ("paragraph about nothing in particular. " * 120)]  # ~ >1000 tokens

def call(texts):
    req = urllib.request.Request(url, data=json.dumps({"model": "m", "input": texts, "encoding_format": "float"}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read())
    return np.asarray([x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])], dtype=np.float32), d

from mempalace.embedding import get_embedding_function
ef = get_embedding_function(model="embeddinggemma")
loc = np.asarray(ef(sents), dtype=np.float32)
rem, d = call(sents)
cos = (loc * rem).sum(1) / (np.linalg.norm(loc, axis=1) * np.linalg.norm(rem, axis=1))
print(f"n={len(sents)} dim={rem.shape[1]} cos min={cos.min():.6f} mean={cos.mean():.7f} worst idx={int(cos.argmin())}"
      f" local_norm_dev={abs(np.linalg.norm(loc,axis=1)-1).max():.2e} remote_norm_dev={abs(np.linalg.norm(rem,axis=1)-1).max():.2e}")
print("cos<0.9999:", int((cos < 0.9999).sum()), " cos<0.99999:", int((cos < 0.99999).sum()))

# single sentence round trip, 30x each
def pct(a, p): a = sorted(a); return a[min(len(a) - 1, int(round(p * (len(a) - 1))))]
for label, fn in (("remote RTT (PC1->PC2080)", lambda s: call([s])),
                  ("local CPU ONNX (2 thr)", lambda s: ef([s]))):
    fn("warm"); fn("warm 2")
    ts = []
    for i in range(30):
        s = sents[i * 2 % len(sents)]
        t = time.perf_counter(); fn(s); ts.append((time.perf_counter() - t) * 1000)
    print(f"{label:28s} median={statistics.median(ts):7.1f} ms  p95={pct(ts, .95):7.1f} ms  min={min(ts):.1f}")
srv = []
for i in range(30):
    _, dd = call([sents[i]]); srv.append(dd["usage"]["server_ms"])
print(f"server-side compute (1 sentence): median={statistics.median(srv):.1f} ms p95={pct(srv,.95):.1f} ms")
# batch throughput
for bs in (8, 32, 64):
    texts = (sents * 3)[:bs]
    call(texts)
    ts = []
    for _ in range(5):
        t = time.perf_counter(); call(texts); ts.append(time.perf_counter() - t)
    m = statistics.median(ts)
    print(f"remote batch {bs:3d}: {m*1000:7.1f} ms  -> {bs/m:6.1f} docs/s")
t = time.perf_counter(); ef(sents[:32]); m = time.perf_counter() - t
print(f"local CPU batch  32: {m*1000:7.1f} ms  -> {32/m:6.1f} docs/s")
