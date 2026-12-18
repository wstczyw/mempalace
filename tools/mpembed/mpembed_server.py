"""Minimal OpenAI-compatible /v1/embeddings server for EmbeddingGemma-300m (q8 ONNX), 384-dim MRL.

Mirrors mempalace.embedding.EmbeddinggemmaONNX so vectors are interchangeable with the palace's:
  prefix "task: sentence similarity | query: ", tokenizer padding + truncation(2048),
  gather-before-dequantize graph patch, sentence_embedding[:, :384], L2-normalised.
Transient only: nothing is written to disk and request text is never logged.
Run:  python mpembed_server.py --host 100.113.227.68 --port 8794 --provider cuda
Auth: set MPEMBED_API_KEY to require "Authorization: Bearer <key>" on /v1/*.
"""
import argparse, hmac, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pylib"))  # tokenizers==0.23.2 (same as PC1)

PREFIX = "task: sentence similarity | query: "
DIM = 384
MAX_LEN = 2048
BATCH = 32
MAX_BODY = 8 * 1024 * 1024
MAX_INPUTS = 256
MODEL_NAME = "embeddinggemma-300m-q8-384"


class Embedder:
    def __init__(self, model_dir, provider, gpu_mem_mb, threads=4):
        self.threads = threads
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from onnx_graph import gather_before_dequantize

        self.np = np
        self.lock = threading.Lock()
        path = os.path.join(model_dir, "onnx", "model_quantized.onnx")
        patch = gather_before_dequantize(path)
        tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        tok.enable_padding()
        tok.enable_truncation(max_length=MAX_LEN)
        self.tok = tok
        self.vocab = tok.get_vocab_size(with_added_tokens=False)
        self.unk = tok.token_to_id("<unk>")
        self.sessions = {}
        self.ort = ort
        self.model_dir, self.patch, self.path = model_dir, patch, path
        self.gpu_mem_mb = gpu_mem_mb
        self.provider = provider
        self.session = self._session(provider)
        self.out_idx = self._out_idx(self.session)
        # witness: accelerated session must prove itself (OpenVINO/Arc returned all-zero vectors)
        v = self._run(["mempalace embedding provider health check"])
        if not (np.isfinite(v).all() and np.abs(v).sum() > 0):
            if provider != "cpu":
                print("witness failed on", provider, "-> cpu", flush=True)
                self.provider = "cpu"
                self.session = self._session("cpu")
                v = self._run(["mempalace embedding provider health check"])
            if not (np.isfinite(v).all() and np.abs(v).sum() > 0):
                raise RuntimeError("degenerate vector on every provider; refusing to serve")

    def _out_idx(self, s):
        names = [o.name for o in s.get_outputs()]
        return names.index("sentence_embedding") if "sentence_embedding" in names else 1

    def _session(self, provider):
        ort = self.ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.enable_cpu_mem_arena = False
        if provider == "cpu":
            so.intra_op_num_threads = self.threads
            provs = ["CPUExecutionProvider"]
        else:
            provs = [("CUDAExecutionProvider", {"device_id": 0, "gpu_mem_limit": self.gpu_mem_mb << 20,
                                                "arena_extend_strategy": "kSameAsRequested"}),
                     "CPUExecutionProvider"]
        if self.patch is not None:
            if self.patch.external_data_dir is not None:
                so.add_session_config_entry("session.model_external_initializers_file_folder_path",
                                            self.patch.external_data_dir)
            return ort.InferenceSession(self.patch.model_bytes, sess_options=so, providers=provs)
        return ort.InferenceSession(self.path, sess_options=so, providers=provs)

    def _run(self, texts):
        np = self.np
        encs = self.tok.encode_batch([PREFIX + t for t in texts])
        ids = np.asarray([e.ids for e in encs], dtype=np.int64)
        bad = (ids < 0) | (ids >= self.vocab)
        if bad.any():
            ids = ids.copy(); ids[bad] = self.unk
        mask = np.asarray([e.attention_mask for e in encs], dtype=np.int64)
        out = self.session.run(None, {"input_ids": ids, "attention_mask": mask})
        return out[self.out_idx][:, :DIM]

    def embed(self, texts):
        np = self.np
        n = len(texts)
        order = range(n)
        if n > BATCH:
            order = sorted(range(n), key=lambda i: len(texts[i].encode("utf-8")))
        rows = [None] * n
        with self.lock:
            for s in range(0, n, BATCH):
                idxs = list(order[s:s + BATCH])
                v = self._run_safe([texts[i] for i in idxs])
                v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
                for i, r in zip(idxs, v):
                    rows[i] = r
        return np.asarray(rows, dtype=np.float32)

    def _run_safe(self, texts):
        try:
            return self._run(texts)
        except Exception:
            if len(texts) == 1:
                raise
            h = len(texts) // 2  # GPU OOM on a long batch: split
            return self.np.concatenate([self._run_safe(texts[:h]), self._run_safe(texts[h:])])


class Handler(BaseHTTPRequestHandler):
    server_version = "mpembed/1"
    protocol_version = "HTTP/1.1"
    wbufsize = 65536  # headers+body leave in one send (no Nagle/delayed-ACK stall)

    def setup(self):
        super().setup()
        import socket
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def log_message(self, *a):  # never log request lines/bodies
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
        self.wfile.flush()

    def _authed(self):
        key = self.server.api_key
        if not key:
            return True
        got = self.headers.get("Authorization", "")
        return hmac.compare_digest(got.encode(), ("Bearer " + key).encode())

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True, "provider": self.server.emb.provider, "model": MODEL_NAME,
                                    "dim": DIM, "requests": self.server.count})
        if not self._authed():
            return self._send(401, {"error": {"message": "unauthorized"}})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})
        self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/embeddings":
            return self._send(404, {"error": {"message": "not found"}})
        if not self._authed():
            return self._send(401, {"error": {"message": "unauthorized"}})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": {"message": "bad size"}})
            req = json.loads(self.rfile.read(n))
            inp = req.get("input")
            texts = [inp] if isinstance(inp, str) else inp
            if not isinstance(texts, list) or not texts or len(texts) > MAX_INPUTS or not all(isinstance(t, str) for t in texts):
                return self._send(400, {"error": {"message": "input must be a non-empty list of <=%d strings" % MAX_INPUTS}})
            t0 = time.perf_counter()
            vecs = self.server.emb.embed(texts)
            self.server.count += 1
            ms = (time.perf_counter() - t0) * 1000
            self._send(200, {"object": "list", "model": MODEL_NAME,
                             "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vecs)],
                             "usage": {"prompt_tokens": 0, "total_tokens": 0, "server_ms": round(ms, 2)}})
        except Exception as e:  # message carries no request text
            self._send(500, {"error": {"message": type(e).__name__}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8794)
    ap.add_argument("--provider", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--model-dir", default=os.path.join(os.path.dirname(HERE), "model"))
    ap.add_argument("--gpu-mem-mb", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    emb = Embedder(a.model_dir, a.provider, a.gpu_mem_mb, a.threads)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.emb, srv.api_key, srv.count = emb, os.environ.get("MPEMBED_API_KEY", ""), 0
    print(f"mpembed ready on {a.host}:{a.port} provider={emb.provider} auth={'on' if srv.api_key else 'off'} pid={os.getpid()}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
