# Qwen4-35B-A3B on a 12 GB RTX 5070: 212 t/s peak on code

My local setup for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a mid-range gaming PC (RTX 5070 12 GB, Ryzen 7 9800X3D, 32 GB DDR5-6000).

Measured with my build: **212.4 t/s peak on code** and 163.3 t/s in real chat with reasoning. The output is byte-identical to stock llama.cpp.

## Links

- Model: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ3_XXS`)
- Engine: [llama.cpp](https://github.com/ggml-org/llama.cpp) at commit `6a56d78`, plus my patch: [`patches/experimental-6a56d78.diff`](patches/experimental-6a56d78.diff)
- Bench script used for every number: [`bench.py`](bench.py)

## Command

```
set LLAMA_MTP_DRAFT_QTYPE=q2_K
llama-server -m Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf --ctx-size 65536 --parallel 1 ^
  -ngl 99 --n-cpu-moe 40 --moe-cache-mib 6700 -lm none -ot per_layer_token_embd=CPU --lazy-mode on ^
  --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --batch-size 2048 --ubatch-size 1024 --threads 8 ^
  --jinja --spec-type draft-mtp --spec-draft-n-max 3 -bs --spec-draft-sampling probabilistic
```
