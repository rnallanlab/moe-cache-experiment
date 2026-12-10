#!/usr/bin/env python3
"""
Qwen4 35B-A3B expert-swap experiment on InferSSD (real SSD traffic, not a simulation).

InferSSD must be running with --layer-events. For each request this script
cuts out the new `ssd.place.layer` events from the run's native-events.jsonl.
Each event is one layer of one decode step and says which experts were used,
which were already in memory (cache_hit), bytes read from the SSD, and time
spent waiting for the SSD vs computing.

Three multi-turn sessions are run in order:
  python  - 6 Python coding turns (same topic all the way)
  prose   - 6 non-coding turns (control)
  mixed   - alternates Python and prose every turn (topic switching)

Usage:  python3 qwen4_expert_trace.py run   [--tokens 250]
        python3 qwen4_expert_trace.py analyse
Writes: results/qwen4_<session>.jsonl (raw events + per-turn timings),
        results/qwen4_summary.json
Standard library only.
"""
import argparse, glob, json, os, sys, time, urllib.request
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
URL = "http://127.0.0.1:8080/v1/chat/completions"
RUNS = os.path.expanduser("~/.local/share/inferssd/state/runs")

PY = [
    "Write a Python class LRUCache with get and put in O(1) using a dict and a doubly linked list.",
    "Add type hints and docstrings to it, then write pytest tests for eviction order.",
    "Write a Python function that parses a CSV file of orders (id, customer, amount) and returns total amount per customer, using only the standard library.",
    "This is slow, explain why and fix it:\n\ndef dedupe(xs):\n    out = []\n    for x in xs:\n        if x not in out:\n            out.append(x)\n    return out",
    "Write an async Python function that fetches 10 URLs concurrently with asyncio and aiohttp, with a timeout and retries.",
    "Write a Python dataclass for a bank account with deposit and withdraw methods that raise a custom exception on overdraft.",
]
PROSE = [
    "Describe a quiet morning at a mountain lake.",
    "Summarize the causes of the French Revolution in a paragraph.",
    "Give me advice for preparing for a job interview.",
    "Write a short story opening about a lighthouse keeper.",
    "Explain why the sky is blue to a ten-year-old.",
    "What are good habits for getting better sleep?",
]
SESSIONS = {
    "python": PY,
    "prose": PROSE,
    "mixed": [PY[2], PROSE[1], PY[4], PROSE[3], PY[5], PROSE[5]],
}


def events_file():
    runs = sorted(glob.glob(os.path.join(RUNS, "*", "native-events.jsonl")), key=os.path.getmtime)
    if not runs:
        sys.exit("No InferSSD run found")
    return runs[-1]


def chat(msgs, max_tokens):
    body = json.dumps({"messages": msgs, "max_tokens": max_tokens, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def run(tokens):
    os.makedirs(OUT, exist_ok=True)
    ef = events_file()
    print("events:", ef)
    for name, prompts in SESSIONS.items():
        print(f"\n== {name} ==")
        msgs, path = [], os.path.join(OUT, f"qwen4_{name}.jsonl")
        with open(path, "w") as out:
            for i, p in enumerate(prompts):
                msgs.append({"role": "user", "content": p})
                start = os.path.getsize(ef)
                t0 = time.time()
                d = chat(msgs, tokens)
                wall = time.time() - t0
                time.sleep(0.5)  # let the event writer flush
                with open(ef, "rb") as f:
                    f.seek(start)
                    new = f.read().decode(errors="replace").splitlines()
                reply = d["choices"][0]["message"].get("content") or ""
                msgs.append({"role": "assistant", "content": reply})
                tm = d.get("timings", {})
                out.write(json.dumps({"turn": i, "prompt": p, "wall_s": wall, "timings": tm,
                                      "usage": d.get("usage")}) + "\n")
                n = 0
                for line in new:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    if e.get("ev") == "ssd.place.layer":
                        e["turn"] = i
                        out.write(json.dumps(e) + "\n")
                        n += 1
                print(f"  turn {i}: {tm.get('predicted_n')} tok at {tm.get('predicted_per_second', 0):.1f} tok/s, "
                      f"{n} layer events | {p[:50]!r}")
    print("\nDone. Now: python3 qwen4_expert_trace.py analyse")


def load(name):
    turns, ev = [], []
    for line in open(os.path.join(OUT, f"qwen4_{name}.jsonl")):
        d = json.loads(line)
        (ev if d.get("ev") == "ssd.place.layer" else turns).append(d)
    return turns, ev


def analyse_session(name):
    turns, ev = load(name)
    dec = [e for e in ev if e["decode"]]
    pre = [e for e in ev if not e["decode"]]
    toks = sum(t["timings"].get("predicted_n", 0) for t in turns)
    dec_ms = sum(t["timings"].get("predicted_ms", 0) for t in turns)
    steps = len({(e["turn"], e["token"]) for e in dec})
    L = len({e["layer"] for e in dec})

    def tot(es, k):
        return sum(e[k] for e in es)

    routes = sum(len(e["selected_experts"]) for e in dec)
    hits = sum(sum(e["cache_hit"]) for e in dec)
    # usage counts per (layer, expert) across decode steps
    use = Counter((e["layer"], x) for e in dec for x in e["selected_experts"])
    per_layer = defaultdict(Counter)
    for (l, x), c in use.items():
        per_layer[l][x] = c
    distinct = sum(len(c) for c in per_layer.values())
    # how many experts cover 50% / 80% of routes, averaged over layers
    def n_cover(c, p):
        s, target = 0, sum(c.values()) * p / 100
        for i, (_, v) in enumerate(c.most_common(), 1):
            s += v
            if s >= target:
                return i
    cover = {p: [n_cover(c, p) for c in per_layer.values()] for p in (50, 80)}
    # "always used": experts present in >= 50% of decode steps of their layer
    steps_per_layer = Counter(e["layer"] for e in dec)
    always = sum(1 for (l, x), c in use.items() if c >= 0.5 * steps_per_layer[l])
    # locality: share of a step's experts that the previous step in the same layer also used
    prev, reuse = {}, []
    for e in sorted(dec, key=lambda e: e["seq"]):
        s = set(e["selected_experts"])
        if e["layer"] in prev:
            reuse.append(len(s & prev[e["layer"]]) / len(s))
        prev[e["layer"]] = s
    per_turn = []
    for t in turns:
        te = [e for e in dec if e["turn"] == t["turn"]]
        n = t["timings"].get("predicted_n", 0) or 1
        r = sum(len(e["selected_experts"]) for e in te) or 1
        per_turn.append({
            "turn": t["turn"], "topic": "python" if t["prompt"] in PY else "prose",
            "context_tokens": t["timings"].get("prompt_n", 0) + t["timings"].get("cache_n", 0),
            "tok_per_s": t["timings"].get("predicted_per_second", 0),
            "cache_hit_rate": sum(sum(e["cache_hit"]) for e in te) / r,
            "ssd_mb_per_token": sum(e["read_bytes"] for e in te) / n / 1e6,
            "ssd_wait_ms_per_token": sum(e["wait_io_us"] for e in te) / n / 1000,
        })
    return {
        "session": name,
        "per_turn": per_turn,
        "tokens": toks,
        "decode_steps": steps,
        "tokens_per_step": toks / steps if steps else 0,
        "tok_per_s": toks / (dec_ms / 1000) if dec_ms else 0,
        "layers": L,
        "expert_uses_per_token": routes / toks,
        "cache_hit_rate": hits / routes,
        "ssd_mb_per_token": tot(dec, "read_bytes") / toks / 1e6,
        "ssd_wait_ms_per_token": tot(dec, "wait_io_us") / toks / 1000,
        "expert_compute_ms_per_token": tot(dec, "compute_us") / toks / 1000,
        "moe_layer_wall_ms_per_token": tot(dec, "wall_us") / toks / 1000,
        "decode_ms_per_token": dec_ms / toks,
        "prefill_tokens": sum(t["timings"].get("prompt_n", 0) for t in turns),
        "prefill_ssd_mb": tot(pre, "read_bytes") / 1e6,
        "distinct_experts_used": distinct,
        "distinct_share_of_all": distinct / (L * 256),
        "experts_cover_50pct_per_layer": sum(cover[50]) / len(cover[50]),
        "experts_cover_80pct_per_layer": sum(cover[80]) / len(cover[80]),
        "experts_in_half_of_steps": always,
        "step_to_step_reuse": sum(reuse) / len(reuse),
        "_use": use,
    }


def analyse():
    res = {n: analyse_session(n) for n in SESSIONS if os.path.exists(os.path.join(OUT, f"qwen4_{n}.jsonl"))}
    rows = [
        ("tokens generated", "tokens", "{:.0f}"),
        ("decode speed (tok/s)", "tok_per_s", "{:.1f}"),
        ("tokens per step (drafting)", "tokens_per_step", "{:.2f}"),
        ("expert uses per token", "expert_uses_per_token", "{:.0f}"),
        ("cache hit rate", "cache_hit_rate", "{:.1%}"),
        ("SSD read per token (MB)", "ssd_mb_per_token", "{:.0f}"),
        ("waiting for SSD, ms/token", "ssd_wait_ms_per_token", "{:.1f}"),
        ("expert compute, ms/token", "expert_compute_ms_per_token", "{:.1f}"),
        ("expert layers total, ms/token", "moe_layer_wall_ms_per_token", "{:.1f}"),
        ("whole decode, ms/token", "decode_ms_per_token", "{:.1f}"),
        ("distinct experts used (of 10,496)", "distinct_experts_used", "{:.0f}"),
        ("experts covering 50% of uses/layer", "experts_cover_50pct_per_layer", "{:.1f}"),
        ("experts covering 80% of uses/layer", "experts_cover_80pct_per_layer", "{:.1f}"),
        ("experts used in >=half of steps", "experts_in_half_of_steps", "{:.0f}"),
        ("step-to-step expert reuse", "step_to_step_reuse", "{:.1%}"),
    ]
    names = list(res)
    print(f"{'':38}" + "".join(f"{n:>10}" for n in names))
    for label, k, f in rows:
        print(f"{label:38}" + "".join(f"{f.format(res[n][k]):>10}" for n in names))
    for n in names:
        print(f"\n{n} per turn: " + " | ".join(
            f"t{p['turn']} {p['topic'][:2]} ctx{p['context_tokens']} {p['tok_per_s']:.1f}t/s hit{p['cache_hit_rate']:.0%}"
            for p in res[n]["per_turn"]))
    if "python" in res and "prose" in res:
        tops = {}
        for n in ("python", "prose"):
            pl = defaultdict(Counter)
            for (l, x), c in res[n]["_use"].items():
                pl[l][x] = c
            tops[n] = {l: {x for x, _ in c.most_common(16)} for l, c in pl.items()}
        common = [len(tops["python"][l] & tops["prose"].get(l, set())) / 16 for l in tops["python"]]
        print(f"\nTop-16 experts per layer shared by python and prose: {sum(common)/len(common):.0%} "
              f"(chance ~{16/256:.0%})")
        res["top16_overlap_python_vs_prose"] = sum(common) / len(common)
    for r in res.values():
        if isinstance(r, dict):
            r.pop("_use", None)
    with open(os.path.join(OUT, "qwen4_summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\nWrote results/qwen4_summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse"])
    ap.add_argument("--tokens", type=int, default=250)
    a = ap.parse_args()
    run(a.tokens) if a.cmd == "run" else analyse()
