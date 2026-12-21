# Qwen4-35B-A3B: up to 212 t/s on code with a 12 GB RTX 5070

A 35B MoE model running locally on a mid-range gaming PC with llama.cpp.
No extra GPU, no cloud. These are measured numbers, with the exact command to reproduce them.

## The short version

| What | Result |
|---|---|
| **Peak: code, 512 tokens, experimental patch** | **212.4 t/s** (details below) |
| Synthetic decode, 512 tokens (code / explanation / JSON), stock llama.cpp | **195 / 123 / 174 t/s** |
| Real chat with reasoning (4 seeds × 3 prompts) | **~153 t/s** |
| Long real session (18 min, 148k tokens, agent gateway) | **147 t/s average** |
| Build a full HTML arcade game from one prompt | **154 s**, 21,585 tokens, 140.7 t/s |

## Hardware

- GPU: NVIDIA RTX 5070, 12 GB (672 GB/s)
- CPU: AMD Ryzen 7 9800X3D
- RAM: 32 GB DDR5-6000
- OS: Windows 11

## Model and engine

- Model: `Qwen4-35B-A3B`, Unsloth `UD-IQ3_XXS` GGUF (2 files, ~28.7 GB on disk). 35B total, ~3B active per token.
- Engine: upstream [llama.cpp](https://github.com/ggml-org/llama.cpp) at commit `6a56d78`, built with CUDA. Every number is stock llama.cpp except the 212 t/s peak.

The model does not fit in 12 GB. Most experts stay in system RAM, and a GPU cache keeps the hot ones on the card.

## The command

```
llama-server -m Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf --ctx-size 65536 --parallel 1 ^
  -ngl 99 --n-cpu-moe 40 --moe-cache-mib 7000 -lm none -ot per_layer_token_embd=CPU --lazy-mode on ^
  --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --batch-size 2048 --ubatch-size 1024 --threads 8 ^
  --jinja --spec-type draft-mtp --spec-draft-n-max 3 -bs --spec-draft-sampling probabilistic
```

Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.

## What made the difference

| Step | t/s (code / explanation / JSON) |
|---|---|
| Default loading (`-lm mmap`) | 132 / 91 / 120 |
| `-lm auto`, typical day with browsers open | ~100 / 74 / 88 |
| `-lm auto`, more free RAM | 139 / 103 / 144 |
| **`-lm none` (experts fully loaded in RAM)** | **195 / 123 / 174** |

1. **Keep the experts fully in RAM (`-lm none`).** This was the biggest win, +30% over the best `auto` run. With memory mapping, part of the experts are read from disk on cache misses. Cost: it needs ~18 GB of free RAM when loading.
2. **MTP drafting with 3 steps (`--spec-type draft-mtp --spec-draft-n-max 3`).** The model's own multi-token head. 60–83% of drafts accepted, depending on the task.
3. **GPU expert cache of 7 GB (`--moe-cache-mib 7000`).** 94% cache hits while generating.
4. Every configuration above gives **byte-identical output** (same text hash). The speed-up costs no quality.

## The 212 t/s peak

Measured with an experimental patch on top of the same commit: [`patches/experimental-6a56d78.diff`](patches/experimental-6a56d78.diff).

The MTP draft head (the part that guesses the next tokens) gets its own lighter copy of the output weights, requantized to Q2_K when the model loads. The main model still checks every guess with the full weights, so **the text is byte-identical** to stock.

| Draft head | t/s (code / explanation / JSON) | Reps |
|---|---|---|
| Q6_K (stock) | 200.2 / 124.4 / 176.5 | 6 |
| **Q2_K (`LLAMA_MTP_DRAFT_QTYPE=q2_K`)** | **212.4 / 132.0 / 179.5** | 6 |

Both rows use `--moe-cache-mib 6700`, to make room for the extra copy.

Be aware:
- **It is a benchmark result.** In real chat with reasoning the gain did not hold, so my daily setup runs stock.
- The diff also has other experiments. Each one is off unless you set its environment variable (`LLAMA_MTP_*`, `LLAMA_MMVQ_*`, `LLAMA_CACHE_FILL_BLOCKS`, `LLAMA_CUDA_GRAPH_KEY_BY_SIZE`).
- Apply it with `git apply` on commit `6a56d78`. Not tested on other commits.

## Full tasks (seed 7, max 49,152 tokens)

| Task | Time | Tokens | t/s | Drafts accepted |
|---|---|---|---|---|
| Solar system simulator (HTML) | 125 s | 15,956 | 131.4 | 61% |
| Arcade game (HTML) | 154 s | 21,585 | 140.7 | 69% |
| Personal finance app (HTML) | 77 s | 11,720 | 154.1 | 83% |

## Same PC, other models

| Model | Setup | Speed | Arcade game |
|---|---|---|---|
| **Qwen4-35B-A3B** | this repo | **~140 t/s** on tasks | **154 s** |
| NemoChonk Nano 95B-A7B (IQ2_XXS) | Magnitude, no drafter, short "plan first" system prompt | ~60 t/s | 461 s, the best-playing game of the three |
| Muse Glimmer 1.5 30B, dense (IQ3_XXS) | llama.cpp, fully on GPU | ~47 t/s | 475 s |

Takeaway: Qwen4 for speed, Nano for quality. A dense 30B can't keep up on this card, because it reads all its weights for every token.

## Reproduce

```
python bench.py --server path/to/llama-server --model path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf -- <args from "The command">
```

It does one warm-up, then 512 tokens per prompt, 3 reps, seed 1234. It prints the median t/s and a hash of the text, so you can check that a change keeps the output identical.

Notes:
- Repetitions vary by ±3 t/s. Close the browser and other heavy apps first: free RAM changes the result a lot.
- t/s here is decode speed from llama-server's own timings. Prompt processing runs at ~1,700 t/s.
- The 512-token bench drafts greedily (no `-bs --spec-draft-sampling probabilistic`); the chat, session and task numbers use the full command.
