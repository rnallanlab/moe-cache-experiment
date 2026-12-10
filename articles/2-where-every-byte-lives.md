# Where every byte lives: an MoE model inside a 16 GB Mac

*What a 35 GB mixture-of-experts model is made of, how a Mac organises its memory, and where each part of the model actually sat, minute by minute, while it answered 18 questions.*

A companion piece to *Only 3B active, yet 7× slower*. That article measured how fast a 35B mixture-of-experts (MoE) model ran on a 16 GB Mac, and found it spent most of each token waiting for the SSD. A question kept coming up: **if the Mac has 16 GB, where did it all go?** It's easy to assume the model had most of the memory to itself. It didn't, and the reasons say a lot about how MoE models and Macs fit together.

This piece answers that question in four steps:

1. What is inside the model file.
2. How a Mac organises its memory.
3. Where each part of the model was placed.
4. How that placement changed over the 24-minute run, and why.

## The setup in brief

| | |
|---|---|
| **Machine** | Mac mini with 16 GB of unified memory, everyday apps left open |
| **Model** | Qwen4 35B-A3B, Unsloth UD-Q4_K_M build (two GGUF files, 35.2 GB) |
| **Engine** | InferSSD: keeps the model on the SSD, caches recently used experts in memory, and logs what it does |
| **Run** | Three six-turn chats (Python, prose, switching), 18 answers of 250 tokens, 24 minutes in total |
| **Memory data** | InferSSD sampled system memory every few seconds (357 samples), and logged every change to its expert cache |

## 1. What is inside the model file

The 35.2 GB file holds three very different kinds of weights. The difference is how much of each one a token actually uses.

![The 35.2 GB file: 20.7 GB routed experts, 11.5 GB per-layer embedding table, 3.0 GB fixed weights.](../figures/memory/m1-model-file.png)

| Part | Size | What it does | How much each token uses |
|---|---:|---|---|
| **Routed experts** | 20.7 GB | 10,496 small feed-forward blocks (41 layers × 256), about 2 MB each | 8 of 256 in each layer: about 270 blocks per token after drafting |
| **Per-layer embedding table** | 11.5 GB | A large lookup table that feeds extra information about each token into every layer | A few rows per token |
| **Fixed weights** | 3.0 GB | Everything else: attention, routers, shared experts, embeddings, output | All of it, every token |

The fixed weights break down further:

| Fixed weight | Size | Role |
|---|---:|---|
| Linear attention (30 layers) | 1.08 GB | Keeps a fixed-size running summary of the conversation |
| Output layer | 0.54 GB | Turns the final numbers back into a token |
| Router and connection weights | 0.50 GB | Score the 256 experts and pick 8; mix each layer's input and output streams |
| Token embedding | 0.35 GB | Turns a token into numbers at the start |
| Full attention (10 layers, every 4th) | 0.34 GB | Looks back over earlier tokens directly, using a small selector to pick up to 2,048 of them |
| Shared experts | 0.14 GB | One small expert per layer that every token uses |
| Draft-head extras | 0.01 GB | Help guess the next few tokens (speculative decoding) |

Two details matter later. The fixed weights are stored at about 8 bits per weight, the experts at about 5. And the per-layer embedding table sits in its own file: the second GGUF file is exactly 11.5 GB.

## 2. How a Mac organises its memory

On a Mac, the CPU and GPU share **one pool of memory** ("unified memory"). There is no separate graphics memory. macOS divides that pool into five parts, and at any moment they add up to the whole 16 GB.

![A Mac's 16 GB of unified memory is split into locked, app memory, compressed, file cache and free; the SSD behind it is about 47 times slower.](../figures/memory/m2-mac-memory.png)

| Part (macOS name) | What it holds | Can macOS reclaim it? |
|---|---|---|
| **Locked** ("wired") | macOS's core, and any memory handed to the GPU | No. It stays put until its owner releases it |
| **App memory** ("anonymous") | Data that programs create for themselves | Yes, by compressing it or swapping it to the SSD |
| **Compressed** | App memory macOS has squeezed to make room | Partly |
| **File cache** ("file-backed") | Copies of recently read files, kept in case they're read again | Yes, easily; it's only a copy |
| **Free** | Nothing | Already free |

Three behaviours shape everything that follows:

- **macOS keeps free memory small on purpose.** Spare memory goes to the file cache, because a cached file costs nothing to throw away. Low "free" on a Mac isn't a problem in itself.
- **Locked memory is permanent while it's in use.** When a program hands data to the GPU, macOS locks it so it can't move mid-calculation.
- **Swap lives on the SSD.** When app memory runs short, macOS writes some of it to the SSD and reads it back when it's needed.

Just before the experiment started, the Mac looked like this: locked 1.6 GB, app memory 3.4 GB, compressed 0.7 GB, file cache 2.9 GB, free 7.1 GB. Another **2.2 GB of app memory was already in swap**, so the machine was under some pressure before the model loaded.

The two speeds that matter, both measured on this machine:

| Path | Speed |
|---|---:|
| Memory → CPU/GPU | about 107 GB/s |
| SSD → memory | about 2.3 GB/s, roughly 47 times slower |

## 3. Where each part of the model lived

InferSSD placed the three kinds of weights very differently.

![Fixed weights went to locked memory; routed experts stayed on the SSD with copies in the expert cache; the embedding table stayed on the SSD.](../figures/memory/m3-mapping.png)

| What | Where it lived | In memory during the run |
|---|---|---|
| **Fixed weights** (3.0 GB) | Locked memory, handed to the GPU at load | 3.0 GB, the whole time |
| **Routed experts** (20.7 GB) | On the SSD. Copies of recently used ones were kept in the **expert cache**, inside app memory | 3.3 GB of copies at load, under 0.2 GB after 4 minutes |
| **Per-layer embedding table** (11.5 GB) | On the SSD; a few rows read per token | Probably only recently read rows, in the file cache |
| **Conversation state and buffers** | InferSSD working memory, inside app memory | Under 1 GB |
| **macOS itself** | Locked memory | About 1.6 GB |
| **Your other apps** | App memory and compressed memory, plus swap on the SSD | About 3.4 GB in memory, 2.2 GB in swap |

So the fixed weights and the expert cache are **not** the same thing. The fixed weights are a different part of the model that every token needs, and they never moved. The expert cache held copies of a few routed experts, and it was the only part whose size changed.

Every time a token needed an expert that wasn't in the cache, InferSSD read it from the SSD: about 2 MB per expert, taking about 0.9 ms each.

## 4. What happened over the 24 minutes

![Over the run, locked memory stayed near 4.6 GB, the expert cache fell from 3.3 GB to under 0.2 GB within four minutes, and the file cache grew; hit rates fell from 61% to 0%.](../figures/memory/m4-timeline.png)

| Time | Event | Free | File cache | Compressed | Locked | App memory | Expert cache | Hit rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0:00 | Before start | 7.1<span class="sub">unused</span> | 2.9<span class="sub">recent file copies</span> | 0.7<span class="sub">squeezed app data</span> | 1.6<span class="sub">macOS core</span> | 3.4<span class="sub">your apps</span> | – |  |
| 0:10 | Model loaded | 0.7<span class="sub">unused</span> | 2.9<span class="sub">recent file copies</span> | 0.7<span class="sub">squeezed app data</span> | 4.6<span class="sub">macOS core + model fixed weights</span> | 6.9<span class="sub">apps + expert copies + InferSSD</span> | 3.2<span class="sub">copies of model experts</span> |  |
| 1:13 | Python turn 1 | 0.8<span class="sub">unused</span> | 3.0<span class="sub">recent file copies</span> | 0.5<span class="sub">squeezed app data</span> | 4.6<span class="sub">macOS core + model fixed weights</span> | 6.8<span class="sub">apps + expert copies + InferSSD</span> | 2.9<span class="sub">copies of model experts</span> | 61% |
| 1:53 | Python turn 2 | 1.0<span class="sub">unused</span> | 3.3<span class="sub">recent file copies</span> | 0.6<span class="sub">squeezed app data</span> | 4.8<span class="sub">macOS core + model fixed weights</span> | 6.2<span class="sub">apps + expert copies + InferSSD</span> | 1.6<span class="sub">copies of model experts</span> | 38% |
| 2:48 | Python turn 3 | 1.1<span class="sub">unused</span> | 3.6<span class="sub">recent file copies</span> | 0.6<span class="sub">squeezed app data</span> | 4.8<span class="sub">macOS core + model fixed weights</span> | 6.0<span class="sub">apps + expert copies + InferSSD</span> | 0.7<span class="sub">copies of model experts</span> | 24% |
| 3:58 | Python turn 4 | 1.2<span class="sub">unused</span> | 3.9<span class="sub">recent file copies</span> | 0.6<span class="sub">squeezed app data</span> | 4.8<span class="sub">macOS core + model fixed weights</span> | 5.8<span class="sub">apps + InferSSD working data</span> | 0.2<span class="sub">copies of model experts</span> | 7% |
| 5:11 | Python turn 5 | 1.0<span class="sub">unused</span> | 4.0<span class="sub">recent file copies</span> | 0.6<span class="sub">squeezed app data</span> | 4.8<span class="sub">macOS core + model fixed weights</span> | 5.9<span class="sub">apps + InferSSD working data</span> | 0.1<span class="sub">copies of model experts</span> | 10% |
| 6:26 | Python turn 6 | 1.2<span class="sub">unused</span> | 4.0<span class="sub">recent file copies</span> | 0.6<span class="sub">squeezed app data</span> | 4.4<span class="sub">macOS core + model fixed weights</span> | 6.1<span class="sub">apps + InferSSD working data</span> | ~0<span class="sub">nothing useful left</span> | 0% |
| 7:45–14:36 | Prose turns 1–6 | 0.7–1.1<span class="sub">unused</span> | 3.9<span class="sub">recent file copies</span> | 0.6<span class="sub">squeezed app data</span> | 4.4–4.7<span class="sub">macOS core + model fixed weights</span> | 6.2–6.3<span class="sub">apps + InferSSD working data</span> | ~0<span class="sub">nothing useful left</span> | 0–2% |
| 16:01–22:14 | Switching turns 1–6 | 0.2–0.6<span class="sub">unused</span> | 2.7–3.8<span class="sub">recent file copies</span> | 0.5<span class="sub">squeezed app data</span> | 4.6–4.7<span class="sub">macOS core + model fixed weights</span> | 6.4–7.3<span class="sub">apps (one grew ~1 GB) + InferSSD</span> | ~0<span class="sub">nothing useful left</span> | 0% |
| 23:43 | End | 0.4<span class="sub">unused</span> | 3.0<span class="sub">recent file copies</span> | 0.5<span class="sub">squeezed app data</span> | 4.3<span class="sub">macOS core + model fixed weights</span> | 7.3<span class="sub">apps + InferSSD working data</span> | – |  |

All values in GB as macOS reports them; the small grey line under each number says what that memory held. The first five columns add up to about 16 GB at every row. The expert cache is part of app memory, not extra.

The run falls into three phases:

1. **Load (first 10 seconds).** The fixed weights went into locked memory, which rose from 1.6 to 4.6 GB. The expert cache filled to 3.2 GB inside app memory, which rose from 3.4 to 6.9 GB. Free memory fell from 7.1 to 0.7 GB.
2. **The squeeze (minutes 1 to 4).** Free memory sat at or below InferSSD's safety line, so InferSSD kept handing cache space back. The cache fell from 3.2 GB to about 0.2 GB, and the share of experts found in memory fell from 61% to 7%. Over the same minutes, macOS's file cache grew by about 1 GB.
3. **Running empty (minutes 6 to 24).** The cache stayed close to zero, and InferSSD refused to store new experts, often 2,000 to 4,000 times a minute. The prose and switching chats ran almost entirely from the SSD.

Near minute 19, app memory jumped by about 1 GB while the file cache shrank by the same amount. Something other than the model took that memory; the samples don't record which program.

## 5. Why the expert cache lost

Four rules, together, decided the outcome:

1. **Locked memory comes off the top.** macOS's core (1.6 GB) and the fixed weights (3.0 GB) were locked for the whole run. That left about 11 GB for everything that *could* move.
2. **InferSSD sizes its cache from free memory.** At load it measured 3.8 GB available, kept 0.5 GB in reserve, and set the cache budget at 3.3 GB. It then shrinks the cache whenever free memory drops below that reserve.
3. **macOS keeps free memory near zero.** Spare memory goes to the file cache, so "free" kept sliding under InferSSD's line, and InferSSD kept giving way. The log shows about 10,700 shrink events and about 44,000 refusals to store a new expert, all triggered by system-wide free memory.
4. **SSD reads probably fed the file cache.** Every cache miss meant another read from the model file. Reading 400 to 600 MB per token is the kind of traffic that keeps macOS's file cache growing. The data fits this, but nothing logged it directly.

**In short:** the memory the expert cache needed was there, but it sat in the file cache and in other apps. InferSSD's rule told it to step back whenever memory looked tight, and on a busy 16 GB Mac memory always looks tight.

## 6. What would change the picture

The recorded routing can be replayed through caches of fixed size, which shows what a steady cache would have done. These are estimates: the real routing decisions, run through a simple least-recently-used cache.

![Estimated speed rises from 4.1 tokens/s measured to about 14 with a steady 10 GB cache and 19 with every expert in memory; the dense 9B ran at 28.9.](../figures/memory/m5-more-memory.png)

| Expert cache, held steady | Hit rate | Estimated speed | Total memory needed |
|---|---:|---:|---:|
| What happened (shrank to ~0) | 23% | 4.1 tok/s (measured) | – |
| 16 experts per layer (1.3 GB) | 46% | 5.3 tok/s | ~9 GB |
| 32 per layer (2.6 GB) | 60% | 6.5 tok/s | ~11 GB |
| 64 per layer (5.2 GB) | 78% | 9.2 tok/s | ~13 GB |
| 128 per layer (10.4 GB) | 92% | 13.7 tok/s | ~18 GB |
| Every expert in memory (20.7 GB) | 100% | 18.9 tok/s | ~29 GB |
| Dense 9B, fully in memory | | 28.9 tok/s (measured) | |

"Total memory needed" adds about 5 GB for macOS and apps and 3 GB of fixed weights to the cache.

What this points to:

- **A cache that holds its size matters most.** Even the 2.6 GB this Mac could have spared, held steady, would have given an estimated 60% hit rate, against the 23% measured.
- **Fewer open apps would help directly.** Every gigabyte the apps and their swapped-out memory don't use is a gigabyte the cache could keep.
- **More memory helps, with diminishing returns.** A 24 GB Mac could hold a 5–10 GB cache. The last step to every expert in memory needs about 29 GB.
- **On this machine, the dense 9B still wins.** Even with every expert in memory, the estimate is about 19 tokens/s, because each token still spends about 53 ms on attention, routing and the rest.

## What the data can't tell us

- **Which app took memory.** The samples record system totals, not memory per program.
- **The exact makeup of InferSSD's working memory.** It's inferred from the change in totals at load.
- **Whether the per-layer embedding table passed through the file cache.** It's likely, given its size and how it's read, but nothing logged it.
- **Whether a different engine would behave differently.** One that reserves a fixed cache, or prefetches experts, would change sections 4 to 6.
- **Units.** Memory figures are as macOS reports them (1 GB = 2³⁰ bytes). File sizes and the cache sizes in section 6 are decimal (1 GB = 10⁹ bytes). That's why the cache budget appears as 3.3 GB here and 3.6 GB in the companion article: they're the same 3.34 × 2³⁰ bytes.

## Appendix: data and method

**Sources.**

- **The model file's tensor list** (both GGUF files), read with the `gguf` Python package: every tensor's name, shape, quantization and size.
- **InferSSD's `memory-samples.jsonl`:** 357 snapshots of the macOS virtual-memory statistics, every 2 to 8 seconds over 24 minutes.
- **InferSSD's `server.log`:** every cache resize (with the bytes actually held), every refused admission, the start-up budget, and a marker at the start of each prompt, used to line up the 18 turns.
- **The per-turn results from the companion experiment:** hit rate and speed for each turn.

**Mapping macOS's numbers to the five parts.** Free = free + speculative pages. Locked = wired pages. App memory = anonymous pages. File cache = file-backed pages. Compressed = pages occupied by the compressor. Pages are 16 KB.

**Scripts.**

- `analyse_memory.py` groups the tensors, lines up the samples, log and turns, and writes `results/model_layout.json` and `results/memory_timeline.json`.
- `make_memory_figures.py` draws the five figures from those files and the cache replay results.
