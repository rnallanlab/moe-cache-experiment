# MoE expert-cache experiment

An experiment on how a mixture-of-experts (MoE) language model behaves on a machine that can't hold it in memory: which experts it uses, how often they are already in memory, where the time per token goes, and where every part of the model sits in a 16 GB Mac's memory while it runs.

The main run compares **Qwen4 35B-A3B** (an MoE model, 35 GB file), streamed from the SSD by the InferSSD engine, with **Qwen3.5 9B** (a dense model that fits in memory), run by Ollama. Both answer the same three six-turn chats: Python coding, general prose, and one that switches between the two.

## Articles

The write-ups are in [`articles/`](articles/), as Markdown and PDF:

| Article | What it covers |
|---|---|
| [1. Only 3B active, yet 7× slower](articles/1-moe-on-a-16gb-mac.md) ([PDF](articles/1-moe-on-a-16gb-mac.pdf)) | What an MoE is, why memory is the constraint, the measured speed gap, expert reuse by subject, and a fixed-size cache replay |
| [2. Where every byte lives](articles/2-where-every-byte-lives.md) ([PDF](articles/2-where-every-byte-lives.pdf)) | What is inside the model file, how a Mac organises memory, where each part of the model lived, and a minute-by-minute memory timeline |

## Headline results

- The MoE ran at **4.1 tokens/s** in the Python chat; the dense 9B at **28.9 tokens/s**.
- Of the MoE's 243 ms per token, **190 ms was waiting for experts to be read from the SSD**; computing them took 13 ms.
- Experts do specialise by subject, but one subject still needs dozens of experts per layer.
- The in-memory expert cache started at 3.3 GB and fell to under 0.2 GB within four minutes, as macOS and other apps took the memory back.
- In a replay with fixed-size caches, cache size mattered far more than staying on one topic.

## Layout

| Path | Contents |
|---|---|
| `articles/` | The two articles (Markdown + PDF) |
| `figures/` | Charts and table images for article 1 (SVG + PNG); `figures/memory/` for article 2 |
| `results/` | Raw and summarised measurements (see below) |
| `qwen4_expert_trace.py` | Runs the three chats against InferSSD (started with `--layer-events`) and slices each turn's per-layer events |
| `dense_baseline.py` | Runs the same chats on the dense model through Ollama |
| `replay_cache.py` | Replays the recorded expert choices through fixed-size LRU caches |
| `analyse_memory.py` | Reads the model file's tensor list and InferSSD's memory samples and log; writes the model layout and memory timeline |
| `make_figures.py`, `make_memory_figures.py` | Draw the figures for articles 1 and 2 from `results/` |
| `build_article.py`, `make_tables.py` | Build reading pages and PDFs from `articles/*.md`; render tables as images |
| `moe_expert_cache.py`, `run.command`, `run_log.txt`, `selftest_log.txt` | An earlier attempt with OLMoE-1B-7B through Hugging Face Transformers (see below) |

## Results files

| File | What it holds |
|---|---|
| `results/qwen4_{python,prose,mixed}.jsonl` | Per-turn timings plus every per-layer decoding event: experts picked, cache hits, SSD bytes, wait and compute time |
| `results/qwen4_summary.json` | Per-chat and per-turn summaries of the above |
| `results/dense_{python,prose,mixed}.jsonl` | Dense-model timings per turn |
| `results/replay_summary.json` | Fixed-size cache replay: hit rates and estimated SSD wait |
| `results/figure_data.json` | Data behind the working-set and specialisation figures |
| `results/model_layout.json` | Model file size by part (experts, embedding table, fixed weights) |
| `results/memory_timeline.json` | System memory samples, expert-cache size and per-turn markers over the run |

## Reproducing

```bash
# 1. Trace the MoE (InferSSD running on :8080 with --layer-events) and the dense model (Ollama)
python3 qwen4_expert_trace.py run && python3 qwen4_expert_trace.py analyse
python3 dense_baseline.py
python3 replay_cache.py
uv run --with gguf python3 -I analyse_memory.py

# 2. Figures, pages, PDFs and table images
python3 -I make_figures.py --png
python3 -I make_memory_figures.py --png
uv run --with markdown python3 build_article.py --pdf
uv run --with pillow python3 -I make_tables.py
uv run --with pillow python3 -I make_tables.py memory
```

Figures and PDFs are rendered with headless Google Chrome.

## Earlier OLMoE attempt

The first version of the experiment ran OLMoE-1B-7B (16 layers, 64 experts, top-8) through Hugging Face Transformers, hooking each router to record expert choices (`moe_expert_cache.py`; `--selftest` checks the analysis on synthetic data). On a 16 GB machine the 14 GB bf16 model pushed the system deep into swap, and the run was stopped before it produced results. The experiment then moved to the quantized Qwen4 model and an SSD-streaming engine that logs its expert cache directly.

## Limitations

One machine, one engine, one model pair, and a small workload (18 answers of 250 tokens). The cache replay is a simulation using the real routing decisions with a plain LRU cache. The articles list the limitations in full.
