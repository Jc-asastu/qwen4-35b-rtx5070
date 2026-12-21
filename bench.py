"""Decode speed bench for llama-server, the same protocol used for every number in the README.

Usage:
    python bench.py --server path/to/llama-server --model path/to/model.gguf [--reps 3] -- [extra llama-server args]

It starts llama-server with the base args below (extra args are appended), does one warm-up, then generates
512 tokens for each of three fixed prompts (code, explanation in Spanish, JSON) with seed 1234 and the
recommended Qwen sampling. Prints the median decode t/s per prompt and a hash of the generated text, so
two configurations can be checked for byte-identical output.
"""
import argparse, hashlib, json, statistics, subprocess, sys, time, urllib.request

PORT = 8091
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0, "repeat_penalty": 1.0, "seed": 1234}
PROMPTS = {
    "code": "Write a complete Python module that implements an LRU cache with TTL expiration, thread safety and unit tests.\n\n```python\n",
    "explanation": "Explicá en detalle, paso a paso, cómo funciona la memoria virtual en un sistema operativo moderno, con ejemplos.\n\n",
    "json": 'Generate a JSON array of 40 fictional products, each with id, name, category, price, stock, tags and a short description.\n\n[\n',
}
N_GEN = 512


def call(path, body=None, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(prompt, n):
    return call("/completion", {"prompt": prompt, "n_predict": n, "cache_prompt": False, **SAMPLING})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reps", type=int, default=3)
    a, extra = ap.parse_known_args()
    extra = [x for x in extra if x != "--"]
    cmd = [a.server, "--model", a.model, "--host", "127.0.0.1", "--port", str(PORT), "--parallel", "1"] + extra
    srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            try:
                if call("/health", timeout=3).get("status") == "ok":
                    break
            except Exception:
                pass
            if srv.poll() is not None:
                sys.exit("llama-server exited while loading")
            time.sleep(1)
        gen(PROMPTS["code"], 128)  # warm-up
        tps = {k: [] for k in PROMPTS}
        texts = []
        for _ in range(a.reps):
            for k, p in PROMPTS.items():
                r = gen(p, N_GEN)
                t = r["timings"]
                tps[k].append(t["predicted_per_second"])
                texts.append(r.get("content", ""))
                acc = f"{t['draft_n_accepted']}/{t['draft_n']}" if t.get("draft_n") else "-"
                print(f"{k:12s} {t['predicted_per_second']:7.1f} t/s  drafts accepted {acc}", flush=True)
        print("median t/s  " + " / ".join(f"{k} {statistics.median(v):.1f}" for k, v in tps.items()))
        print("text hash   " + hashlib.sha256("".join(texts[:len(PROMPTS)]).encode()).hexdigest()[:8])
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()


if __name__ == "__main__":
    main()
