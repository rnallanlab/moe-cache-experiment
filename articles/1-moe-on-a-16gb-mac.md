# Only 3B active, yet 7× slower: an MoE model on a 16 GB Mac

*The model uses about 3 billion of its 35 billion parameters per token. On a 16 GB Mac it still spent 78% of each token waiting for the SSD. The experiment below traced every expert it loaded to find out why.*

A mixture-of-experts (MoE) model splits most of its weights into small "experts" and uses only a few of them for each token. Qwen4 35B-A3B has 35 billion parameters but uses about 3 billion per token. So you might expect it to run like a small model.

On my 16 GB Mac mini it didn't. It ran at **4.1 tokens per second**. A 9B dense model that fits in memory (Qwen3.5 9B) ran at **28.9**, about 7× faster.

The reason is memory. The MoE file is 35 GB, more than twice the Mac's memory. Each token still needs about 270 experts, and any that aren't already in memory have to be read from the SSD, which is about 47 times slower. In my Python test, **190 of every 243 ms went to waiting for those reads**. The math itself took 13 ms.

I expected coding to help: if a Python task keeps reusing the same experts, a small cache in memory should catch most of them. It helped, but only a little. Below is what the experiment measured: which experts the model used, how often they were already in memory, and what it would take for the MoE to win.

## The setup in brief

| | |
|---|---|
| **Machine** | Mac mini with 16 GB of memory, everyday apps left open |
| **MoE model** | Qwen4 35B-A3B: 35 GB file; does not fit in memory |
| **Dense model** | Qwen3.5 9B: 7.6 GB file, run with Ollama; fits in memory |
| **Quantization** | MoE: Unsloth UD-Q4_K_M, a mixed build averaging about 5 bits per weight (experts mostly Q5_K and Q4_K). Dense: 4-bit NVFP4, Ollama's default build |
| **InferSSD** | The engine that ran the MoE model. It keeps the model on the SSD, caches recently used experts in memory, and logged every expert the model used |
| **Workload** | Three chats of six turns each, run on both models. **Python:** an LRU cache class, tests for it, a CSV parser, a performance fix, async fetching with retries, a bank-account dataclass. **Prose:** a lake at dawn, the French Revolution, interview advice, a lighthouse story, why the sky is blue, sleep habits. **Switching:** three of the Python prompts alternated with three of the prose prompts |
| **Settings** | Answers capped at 250 tokens, greedy decoding (temperature 0), thinking mode off |
| **Recorded** | For every token and layer: which experts the router picked, whether each was already in memory, bytes read from the SSD, and time spent waiting versus computing (about 84,000 events) |
| **Extra analysis** | The recorded expert choices were replayed through simulated caches of fixed size, to separate the effect of cache size from the effect of staying on one topic |

Full details are in section 3.

## 1. How MoE routing turns into memory traffic

A transformer layer has two main parts: attention, which looks back over the conversation, and a feed-forward block, which does most of the work on each token. In a **dense** model the feed-forward block is one large set of weights, and every token uses all of it.

In an **MoE** model that block is split into many small feed-forward networks called *experts*, plus a small *router* that scores them. For each token the router picks the top few experts, and only those run.

![A dense layer uses one big block for every token; an MoE layer's router picks 8 of 256 small experts in each layer.](../figures/1-dense-vs-moe.png)

Qwen4 35B-A3B has 40 layers plus a small draft head used to guess upcoming tokens, so 41 layers with experts. Each layer has **256 routed experts, of which the router picks 8 per token**, plus one *shared expert* that every token uses. Three properties decide how it behaves on a small machine:

1. **Routing is per token and per layer.** There is no single "Python expert" chosen for a whole task. Every token makes 41 separate choices of 8.
2. **Experts are stored as separate blocks of about 2 MB.** In this quantized build (about 5 bits per weight), each routed expert is 1.99 MB. A token needs up to 328 of them (41 × 8).
3. **Active parameters measure work, not memory.** The next token may pick different experts, so all 256 per layer, and the whole 35 GB file, must stay reachable.

## 2. The bottleneck: a 35 GB model and 16 GB of memory

Generating text one token at a time is limited mostly by how fast weights can be read, not by arithmetic. Roughly, speed is **bytes needed per token ÷ how fast those bytes can be read**. An MoE needs fewer bytes per token than a dense model of the same total size, but only if the experts it picks are already in fast memory.

![The 35 GB model lives on the SSD; only a small, changing expert cache fits in the 16 GB of memory.](../figures/2-memory.png)

| Tier | Size | Measured speed | Role |
|---|---|---|---|
| Model file on SSD | 35 GB | 2.29 GB/s | 21 GB of routed experts (10,496 blocks) and 14 GB of other weights |
| Expert cache in memory | 0 to 3.6 GB (0 to ~1,800 experts) | 107 GB/s | Sized by InferSSD from the memory left after macOS and apps |
| One expert | 1.99 MB | about 47× slower from SSD | A hit reads at memory speed; a miss stalls the layer about 0.91 ms |

Of the 14 GB that aren't routed experts, 11.5 GB is a per-layer token-embedding table. Attention, the shared expert and the output layer make up about 2 GB. With macOS and everyday apps sharing the same 16 GB, the model can't sit in memory.

**InferSSD**, the engine used here, handles this by keeping the model on the SSD and holding a cache of recently used experts in memory. That makes one number decisive for speed: **the share of each token's experts that are already in the cache.**

### Where the 16 GB actually went

It would be easy to assume the experiment had most of the 16 GB to itself. It didn't. InferSSD sampled system memory every few seconds during the 22-minute run, and a typical mid-run picture looked like this:

| What was in memory | About | Over the run |
|---|---:|---|
| macOS core: kernel, drivers, system services | 1.7 GB | Steady |
| Open apps: browser, chat app, background apps | 3.5 GB | Steady; another 2.2 GB of app memory was already in swap before the run started |
| The model's fixed parts: attention, output layer, token embeddings, shared expert | 3 GB | Loaded at start and kept throughout |
| InferSSD working memory: buffers and the conversation's attention (KV) cache | under 1 GB | Grew slightly as chats got longer |
| **Expert cache** | **0 to 3.6 GB** | **Started at 3.6 GB; under 0.2 GB within 4 minutes, near zero from minute 6 on** |
| macOS file cache and compressed memory | 3 to 5 GB | Grew as the SSD was read constantly |
| Free | 0.5 GB, falling to 0.1 GB | Near zero almost all the time |

So roughly 5 GB went to macOS and apps and 3 GB to the model's always-needed weights. That left 7 to 8 GB for the expert cache and macOS's file cache to share, and the file cache usually won. The figures are rounded from point-in-time samples, and some categories overlap.

At its largest, the **3.6 GB cache held about 1,800 experts: 17% of the model's 10,496**, or about 44 of the 256 in each layer. Within four minutes it held under 0.2 GB (about 100 experts, 1%), and from about minute 6 to the end it was close to empty. Two large parts of the file were not held in memory at all: most of the 21 GB of routed experts, read from the SSD on each miss, and the 11.5 GB per-layer embedding table, which is read a few rows at a time.

The question the experiment set out to test:

> If a task stays in one domain, such as writing Python, does the model keep reusing a small set of experts, so that a small cache serves most of them and the MoE stays fast even though it doesn't fit in memory?

## 3. Setup and method

**Machine.** A Mac mini with 16 GB of unified memory and its internal SSD, measured at 2.29 GB/s for InferSSD's read pattern. Everyday apps (a browser, a chat app) stayed open, as they would on a real desk.

**Models.**

| | Qwen4 35B-A3B (MoE) | Qwen3.5 9B (dense) |
|---|---|---|
| Engine | InferSSD (llama.cpp-based, streams experts from SSD) | Ollama |
| Size on disk | 35 GB (Unsloth "UD-Q4_K_M") | 7.6 GB |
| Quantization | Mixed, about 5 bits per weight on average. Experts mostly Q5_K and Q4_K; attention mostly Q8_0; embedding table IQ4_NL | 4-bit (NVFP4), Ollama's default build |
| Fits in 16 GB? | No | Yes |

**Workload.** Three six-turn chats, each turn building on the previous answers:

- **Python chat:** an LRU cache class, then tests for it, a CSV parser, a performance fix, async fetching with retries, a bank-account dataclass.
- **Prose chat:** a lake at dawn, the French Revolution, interview advice, a lighthouse story, why the sky is blue, sleep habits.
- **Switching chat:** alternates three of the Python prompts with three of the prose prompts.

Every answer was capped at 250 tokens, with greedy decoding (temperature 0) and the models' thinking mode off. The chats ran in that order on the MoE, then on the dense model, with one model loaded at a time.

**Telemetry.** Started with `--layer-events`, InferSSD logs one event per layer per decoding step: the experts picked, which were already cached, bytes read from the SSD, and time spent waiting versus computing. The three chats produced about 84,000 such events.

**Speculative decoding.** InferSSD uses the model's draft head to guess up to three tokens ahead and checks them in one step. Steps averaged about 1.4 tokens, and tokens in the same step share experts, so the MoE needed **272 to 307 expert uses per token rather than 328**.

## 4. Live results

### Result 1: SSD waits dominate each token

![Per token, the MoE waits 190 ms for the SSD and computes experts for only 13 ms; the dense 9B takes 35 ms in total.](../figures/3-time-per-token.png)

In the Python chat the MoE averaged **243 ms per token (4.1 tokens/s)**:

- **190 ms (78%)** waiting for missed experts to arrive from the SSD.
- **13 ms (5%)** computing those experts.
- **40 ms (16%)** for everything else: attention, the shared expert, the draft head.

The dense 9B took **35 ms per token (28.9 tokens/s)** for the same chat.

The middle bar is an estimate: the same run with the SSD wait removed. That leaves about 53 ms per token (about 19 tokens/s), still slower than the dense model on this machine. Even with every expert in memory, "3B active" did not make it faster than the 9B here.

### Result 2: the cache emptied as the session went on

![Over six Python turns the MoE's cache hit rate fell from 61% to 0% and its speed from 6.8 to 3.3 tokens per second, while the dense model stayed near 27 to 31.](../figures/4-cache-over-turns.png)

| Python chat | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Turn 5 | Turn 6 |
|---|---:|---:|---:|---:|---:|---:|
| MoE speed (tokens/s) | 6.8 | 4.9 | 4.1 | 3.6 | 3.5 | 3.3 |
| MoE cache hit rate | 61% | 38% | 24% | 7% | 10% | 0% |
| MoE SSD read per token | 204 MB | 329 MB | 418 MB | 501 MB | 495 MB | 550 MB |
| Dense 9B speed (tokens/s) | 27.4 | 30.2 | 29.8 | 26.3 | 29.7 | 30.7 |

The MoE's speed halved over six turns as its hit rate fell from 61% to 0%. The dense model stayed flat, which suggests the growing conversation wasn't the cause.

InferSSD's log shows why. It sizes the expert cache from the memory macOS reports as free, minus a safety margin. On a Mac in use, free memory sits near zero because macOS fills spare memory with file cache. So the **expert cache shrank from about 1,800 experts (3.6 GB) toward zero**, and spent much of the run near the bottom.

The prose and switching chats ran after the Python chat, almost entirely with an empty cache (live hit rates of 0.9% and 0.1%). Their live numbers say little about subject, which is why section 5 replays the routing through caches of fixed size.

### Result 3: one subject still spans dozens of experts per layer

![Covering half of the Python chat's expert uses needs 33 experts per layer and 80% needs 84, while the live cache usually held 0 to 9.](../figures/5-working-set.png)

If a Python task leaned on a handful of experts, a tiny cache would be enough. It doesn't:

- Over 1,500 Python tokens, the model touched **9,413 of its 10,496 experts**.
- In a typical layer, the **33 most-used experts covered half** of the Python chat's expert use, **84 covered 80%**, and 128 (half the layer) covered 92%.
- Only **77 experts in the whole model** appeared in at least half of the decoding steps. That small core is the closest thing to "always loaded".

The working set was 30 to 80 experts per layer; the live cache usually held 0 to 9. Most experts were evicted before they were needed again, then read from the SSD again.

### Result 4: experts specialise by subject, but the working sets stay broad

![Python's favourite experts are rarely used by prose and vice versa: top-16 experts cover 33% of Python uses but 3% of prose uses.](../figures/7-specialization.png)

For each layer, the analysis took the 16 experts the Python chat used most and checked how much of the prose chat's expert use went to those same 16:

- In the Python chat they handled **33%** of expert use; in the prose chat, **3%**.
- The reverse holds: prose's top 16 handled **38%** of prose and **4%** of Python.

With no specialisation, both shares would be about 6% (16 of 256). So in this model, **Python and prose run largely on different experts.** The strip shows one middle layer: Python's busiest experts are nearly idle in prose.

The "core" counts agree. 77 experts were used in at least half of the Python chat's steps and 46 in the prose chat's, but only **5** in the switching chat. Each subject has its own core, and alternating subjects keeps either from settling in.

## 5. Fixed-cache replay: cache size versus staying on topic

To take macOS memory pressure out of the picture, the recorded routing was replayed through a least-recently-used (LRU) cache of **fixed** size, holding N experts per layer and starting empty for each chat. This is a simulation, but it uses the model's real routing decisions.

![Hit rates rise from about 45% at 8 experts per layer to about 92 to 96% at 128 for all three chats; topic makes a few points of difference.](../figures/6-cache-size-replay.png)

| Experts cached per layer | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| Memory needed | 0.7 GB | 1.3 GB | 2.6 GB | 5.2 GB | 10.4 GB |
| Python chat, hit rate | 43% | 46% | 60% | 78% | 92% |
| Prose chat, hit rate | 48% | 53% | 70% | 86% | 96% |
| Switching chat, hit rate | 46% | 48% | 62% | 79% | 92% |
| Est. SSD wait per token, Python chat | 140 ms | 134 ms | 100 ms | 55 ms | 20 ms |

The cleanest test of "does staying on topic help?" uses the **same three Python prompts** in two settings: inside the Python-only chat, and inside the switching chat.

| Same Python prompts, asked in… | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| Python-only chat | 45% | 48% | 61% | 79% | 93% |
| Switching chat | 43% | 45% | 58% | 76% | 90% |

Staying on topic is worth **2 to 4 percentage points** at every cache size. Going from 8 to 128 experts per layer is worth **about 50**.

Why so little, when experts clearly specialise? Two reasons show up in the data:

1. **Each answer is long compared with how fast the cache refills.** A change of subject costs a burst of misses at the start of a turn. After that, the cache fills with the new subject's experts for the remaining ~250 tokens.
2. **Even one subject's working set is large.** Half of Python's expert use needs 33 experts per layer. A cache smaller than that misses often whatever the subject, because the 8 experts each token picks keep changing.

## 6. Practical takeaways

- **Active parameters describe compute, not memory.** An MoE gets its speed when the whole model, or at least its working set, is in fast memory. For this model that working set is roughly 64 to 128 experts per layer, or 5 to 10 GB of expert cache, by the replay.
- **On a shared machine, the cache is the first thing squeezed.** A cache sized from free memory on a 16 GB Mac running macOS and everyday apps was pushed toward zero, and speed fell to what the SSD could deliver.
- **Staying on one subject helps a little, not a lot.** Experts are subject-specific, but each subject still uses too many of them for a tiny cache to hold.
- **A smaller model that fits can beat a bigger one that doesn't.** Here the 9B dense model, fully in memory, was about 7× faster than the 35B MoE streaming from the SSD.
- **MoE isn't slow in general.** On servers and machines with plenty of memory, every expert is a hit, and the MoE gets the full benefit of doing about a tenth of the work per token.

## Key measurements at a glance

- **Speed gap.** In the same six-turn Python chat, the MoE averaged **4.1 tokens/s** (243 ms per token). The dense 9B averaged **28.9 tokens/s** (35 ms per token), about **7× faster**.
- **Waiting, not computing.** Of the MoE's 243 ms per token, **190 ms (78%)** went to waiting for missed experts to arrive from the SSD. Computing the experts took **13 ms (5%)**.
- **Experts specialise by subject.** In each layer, the 16 experts the Python chat used most handled **33%** of its expert work, but only **3%** of the prose chat's. With no specialisation both would be about 6%.
- **A subject still needs dozens of experts per layer.** Covering half of the Python chat's expert use took **33 of 256** experts per layer, and 80% took **84**. The live cache usually held **0 to 9** per layer.
- **Cache size matters far more than topic.** In a replay with fixed-size caches, staying on one subject added **2 to 4 percentage points** to the hit rate. Growing the cache from 8 to 128 experts per layer took it from about **45% to over 90%**.

## Scope and limitations

- **One machine, one engine, one model pair.** Other engines may reserve a fixed cache or prefetch experts ahead of time, and machines with 32 GB or more will behave very differently.
- **The live cache size wasn't under my control.** InferSSD set it from free memory, which is why the topic comparison relies on the replay.
- **The replay is a simulation:** real routing decisions, but a plain LRU cache with no prefetching.
- **The "all experts in memory" figure is an estimate:** the measured run minus its SSD wait.
- **Small workload:** three chats of six turns, 250-token answers, thinking mode off.
- **Speed, not quality.** The two models differ in size and ability, and this note doesn't compare their answers.

## Appendix: data

**Per-chat summary (MoE, measured live).**

| | Python | Prose | Switching |
|---|---:|---:|---:|
| Tokens generated | 1,500 | 1,397 | 1,362 |
| Decode speed (tokens/s) | 4.1 | 2.9 | 3.2 |
| Dense 9B speed, same chat (tokens/s) | 28.9 | 25.5 | 26.1 |
| Tokens per decoding step (drafting) | 1.43 | 1.41 | 1.38 |
| Expert uses per token | 272 | 307 | 283 |
| Cache hit rate | 23.1% | 0.9% | 0.1% |
| Read from SSD per token | 416 MB | 604 MB | 562 MB |
| Waiting for SSD, per token | 190 ms | 276 ms | 261 ms |
| Computing experts, per token | 13 ms | 13 ms | 13 ms |
| Whole token | 243 ms | 341 ms | 317 ms |
| Distinct experts used (of 10,496) | 9,413 | 8,147 | 9,548 |
| Experts covering 50% of use, per layer | 33 | 25 | 43 |
| Experts used in ≥ half of steps | 77 | 46 | 5 |
| Step-to-step expert reuse | 45% | 50% | 47% |

**Measured machine constants:** SSD 2.29 GB/s, memory 107 GB/s, 1.99 MB read per missed expert, 0.91 ms of SSD wait per missed expert.

**Scripts.** Four small standard-library Python scripts:

- `qwen4_expert_trace.py` runs the three chats against InferSSD (started with `--layer-events`) and slices out each turn's layer events.
- `dense_baseline.py` runs the same chats on Ollama.
- `replay_cache.py` replays the recorded routing through fixed-size LRU caches.
- `make_figures.py` draws every chart from the result files.
