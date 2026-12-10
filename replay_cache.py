#!/usr/bin/env python3
"""
Replay the recorded Qwen4 expert choices through a cache of FIXED size.

The live run's cache was resized by memory pressure (it often fell to zero), so
topic effects are hidden. Here every session gets the same per-layer LRU cache
of C experts, starting empty, and we count how many expert uses are hits.

Also compares the SAME Python prompts (turns 2, 4, 5 of the python session =
turns 0, 2, 4 of the mixed session) when asked in a pure-Python chat vs in a
chat that switches topic every turn.

Estimated SSD time uses the live run's measured cost per missed expert.
Usage: python3 replay_cache.py      Writes results/replay_summary.json
"""
import json, os
from collections import OrderedDict, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
SIZES = [8, 16, 32, 64, 128]
SESSIONS = ["python", "prose", "mixed"]


def load(name):
    turns, ev = [], []
    for line in open(os.path.join(OUT, f"qwen4_{name}.jsonl")):
        d = json.loads(line)
        if d.get("ev") != "ssd.place.layer":
            turns.append(d)
        elif d["decode"]:
            ev.append(d)
    # one decode step = layers 0..40 in order; a new step starts when the layer number resets
    steps, cur, last = [], {}, -1
    for d in sorted(ev, key=lambda d: d["seq"]):
        if d["layer"] <= last and cur:
            steps.append(cur); cur = {}
        cur[d["layer"]] = (d["seq"], d["selected_experts"], d)
        last = d["layer"]
    if cur:
        steps.append(cur)
    return turns, steps


def replay(steps, C):
    caches = defaultdict(OrderedDict)
    hits = uses = 0
    per_turn = defaultdict(lambda: [0, 0])
    for step in steps:
        for layer, (_, experts, e) in step.items():
            c = caches[layer]
            h = sum(x in c for x in experts)
            hits += h; uses += len(experts)
            per_turn[e["turn"]][0] += h; per_turn[e["turn"]][1] += len(experts)
            for x in experts:
                c[x] = True; c.move_to_end(x)
            while len(c) > max(C, len(experts)):
                c.popitem(last=False)
    return hits / uses, {t: h / u for t, (h, u) in per_turn.items()}


def main():
    res = {"sizes": SIZES, "sessions": {}}
    # cost of one missed expert, measured in the live run (all sessions pooled)
    miss = wait = 0
    data = {}
    for n in SESSIONS:
        turns, steps = load(n)
        data[n] = (turns, steps)
        for s in steps:
            for _, _, e in s.values():
                miss += e["cache_misses"]; wait += e["wait_io_us"]
    ms_per_miss = wait / miss / 1000
    res["measured_ms_per_missed_expert"] = ms_per_miss
    print(f"Measured SSD wait per missed expert: {ms_per_miss:.2f} ms\n")
    print(f"{'experts cached per layer':26}" + "".join(f"{C:>8}" for C in SIZES))
    print(f"{'(share of the 256)':26}" + "".join(f"{C/256:>8.0%}" for C in SIZES))
    for n in SESSIONS:
        turns, steps = data[n]
        toks = sum(t["timings"]["predicted_n"] for t in turns)
        uses = sum(len(v[1]) for s in steps for v in s.values())
        rows = {}
        for C in SIZES:
            hr, pt = replay(steps, C)
            rows[C] = {"hit_rate": hr, "per_turn": pt,
                       "est_ssd_ms_per_token": uses * (1 - hr) / toks * ms_per_miss}
        res["sessions"][n] = {"tokens": toks, "uses_per_token": uses / toks, "by_size": rows}
        print(f"{n + ' hit rate':26}" + "".join(f"{rows[C]['hit_rate']:>8.0%}" for C in SIZES))
        print(f"{'  est. SSD ms/token':26}" + "".join(f"{rows[C]['est_ssd_ms_per_token']:>8.0f}" for C in SIZES))
    # same Python prompts: pure-python chat (turns 2,4,5) vs switching chat (turns 0,2,4)
    print("\nSame three Python prompts, hit rate when asked in:")
    print(f"{'':26}" + "".join(f"{C:>8}" for C in SIZES))
    cmp = {}
    for label, n, ts in [("python-only chat", "python", [2, 4, 5]), ("topic-switching chat", "mixed", [0, 2, 4])]:
        vals = []
        for C in SIZES:
            pt = res["sessions"][n]["by_size"][C]["per_turn"]
            vals.append(sum(pt[t] for t in ts) / len(ts))
        cmp[label] = dict(zip(SIZES, vals))
        print(f"{label:26}" + "".join(f"{v:>8.0%}" for v in vals))
    res["same_python_prompts"] = cmp
    with open(os.path.join(OUT, "replay_summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\nWrote results/replay_summary.json")


if __name__ == "__main__":
    main()
