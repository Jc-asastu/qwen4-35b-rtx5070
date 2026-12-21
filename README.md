# Qwen4-35B-A3B on a 12 GB RTX 5070: 212 t/s peak on code

My local setup: a 35B MoE model on a mid-range gaming PC, with llama.cpp plus my own patch.
No extra GPU, no cloud. These are measured numbers, with the exact build and command to reproduce them.

## The short version (my build)

| What | Result |
|---|---|
| **Peak decode, code, 512 tokens** | **212.4 t/s** |
| Decode, 512 tokens (code / explanation / JSON) | 212.4 / 132.0 / 179.5 t/s (median of 6 reps) |
| Real chat with reasoning (14 seeds × 3 prompts, 1,500 tokens) | 163.3 t/s |

The patch never changes the text: the output is byte-identical to stock llama.cpp.

## Hardware

- GPU: NVIDIA RTX 5070, 12 GB (672 GB/s)
- CPU: AMD Ryzen 7 9800X3D
- RAM: 32 GB DDR5-6000
- OS: Windows 11

## Model and build

- Model: `Qwen4-35B-A3B`, Unsloth `UD-IQ3_XXS` GGUF (2 files, ~28.7 GB on disk). 35B total, ~3B active per token.
- Build: [llama.cpp](https://github.com/ggml-org/llama.cpp) at commit `6a56d78` + [`patches/experimental-6a56d78.diff`](patches/experimental-6a56d78.diff), built with CUDA.

The model does not fit in 12 GB. Most experts stay in system RAM, and a GPU cache keeps the hot ones on the card.

## The command

```
set LLAMA_MTP_DRAFT_QTYPE=q2_K
llama-server -m Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf --ctx-size 65536 --parallel 1 ^
  -ngl 99 --n-cpu-moe 40 --moe-cache-mib 6700 -lm none -ot per_layer_token_embd=CPU --lazy-mode on ^
  --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --batch-size 2048 --ubatch-size 1024 --threads 8 ^
  --jinja --spec-type draft-mtp --spec-draft-n-max 3 -bs --spec-draft-sampling probabilistic
```

Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0. The 512-token bench drafts greedily (it drops `--spec-draft-sampling probabilistic`). The chat numbers use the command as written.

## What the patch does

The MTP draft head (the part that guesses the next tokens) gets its own lighter copy of the output weights, requantized to Q2_K when the model loads. The main model still checks every guess with the full weights, so the text does not change.

Same PC, same command, same day. The only difference is the patch:

| | Stock llama.cpp | My build | Gain |
|---|---|---|---|
| Bench, code / explanation / JSON (6 reps) | 200.2 / 124.4 / 176.5 | **212.4 / 132.0 / 179.5** | +6 / +6 / +2 % |
| Real chat with reasoning (14 seeds) | 160.5 | **163.3** | +1.7 % |

In real chat the gain is small, inside the run-to-run noise (±3 %). The bench, without reasoning, shows it more clearly.

About the diff: it also has other experiments. Each one is off unless you set its environment variable (`LLAMA_MTP_ADAPT`, `LLAMA_MTP_DRAFT_VOCAB`, `LLAMA_MMVQ_*`, `LLAMA_CACHE_FILL_BLOCKS`, `LLAMA_CUDA_GRAPH_KEY_BY_SIZE`). Apply it with `git apply` on commit `6a56d78`; not tested on other commits.

## Earlier results, on stock llama.cpp

These were measured before the patch. Each table compares runs on the same build, so the comparisons inside it are fair. They are not directly comparable with the numbers above.

### What made the difference

| Step | t/s (code / explanation / JSON) |
|---|---|
| Default loading (`-lm mmap`) | 132 / 91 / 120 |
| `-lm auto`, typical day with browsers open | ~100 / 74 / 88 |
| `-lm auto`, more free RAM | 139 / 103 / 144 |
| **`-lm none` (experts fully loaded in RAM)** | **195 / 123 / 174** |

1. **Keep the experts fully in RAM (`-lm none`).** The biggest win: +30 % over the best `auto` run. With memory mapping, part of the experts are read from disk on cache misses. Cost: it needs ~18 GB of free RAM when loading.
2. **MTP drafting with 3 steps.** The model's own multi-token head. 60–83 % of drafts accepted, depending on the task.
3. **Probabilistic drafting (`-bs --spec-draft-sampling probabilistic`).** +8 to +10 % in real chat with reasoning, same text distribution.
4. **GPU expert cache of ~7 GB.** 94 % cache hits while generating.

Every configuration in the table gives byte-identical output.

### Full tasks (seed 7, max 49,152 tokens)

| Task | Time | Tokens | t/s | Drafts accepted |
|---|---|---|---|---|
| Solar system simulator (HTML) | 125 s | 15,956 | 131.4 | 61 % |
| Arcade game (HTML) | 154 s | 21,585 | 140.7 | 69 % |
| Personal finance app (HTML) | 77 s | 11,720 | 154.1 | 83 % |

A long real session through an agent gateway (18 min, 148k tokens) averaged 147 t/s.

### Same PC, other models (arcade game task)

| Model | Setup | Speed | Arcade game |
|---|---|---|---|
| **Qwen4-35B-A3B** | stock llama.cpp, command above | ~140 t/s | **154 s** |
| NemoChonk Nano 95B-A7B (IQ2_XXS) | Magnitude, no drafter, short "plan first" system prompt | ~60 t/s | 461 s, the best-playing game of the three |
| Muse Glimmer 1.5 30B, dense (IQ3_XXS) | llama.cpp, fully on GPU | ~47 t/s | 475 s |

Takeaway: Qwen4 for speed, Nano for quality. A dense 30B can't keep up on this card, because it reads all its weights for every token.

## Reproduce

```
python bench.py --server path/to/llama-server --model path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf -- <args from "The command">
```

It does one warm-up, then 512 tokens per prompt, 3 reps, seed 1234. It prints the median t/s and a hash of the text, so you can check that a change keeps the output identical. Set `LLAMA_MTP_DRAFT_QTYPE=q2_K` first to bench my build.

Notes:
- Close the browser and other heavy apps first: free RAM changes the result a lot.
- t/s is decode speed from llama-server's own timings. Prompt processing runs at ~1,700 t/s.
