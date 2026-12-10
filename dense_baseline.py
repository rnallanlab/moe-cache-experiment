#!/usr/bin/env python3
"""
Dense baseline: run the same three sessions as qwen4_expert_trace.py through a
dense model on Ollama (default qwen3.5:9b), thinking off, greedy, same token cap.
Records per-turn decode and prefill speed.

Usage:  python3 dense_baseline.py [--model qwen3.5:9b] [--tokens 250]
Writes: results/dense_<session>.jsonl
Standard library only.
"""
import argparse, json, os, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_expert_trace import SESSIONS, OUT  # same prompts

def chat(model, msgs, tokens):
    body = json.dumps({"model": model, "messages": msgs, "stream": False, "think": False,
                       "options": {"num_predict": tokens, "temperature": 0}}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--tokens", type=int, default=250)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    chat(a.model, [{"role": "user", "content": "hi"}], 5)  # load the model first
    for name, prompts in SESSIONS.items():
        print(f"== {name} ==")
        msgs = []
        with open(os.path.join(OUT, f"dense_{name}.jsonl"), "w") as out:
            for i, p in enumerate(prompts):
                msgs.append({"role": "user", "content": p})
                d = chat(a.model, msgs, a.tokens)
                msgs.append({"role": "assistant", "content": d["message"]["content"]})
                row = {"turn": i, "prompt": p, "model": a.model,
                       "predicted_n": d["eval_count"], "predicted_ms": d["eval_duration"] / 1e6,
                       "prompt_n": d.get("prompt_eval_count", 0), "prompt_ms": d.get("prompt_eval_duration", 0) / 1e6}
                row["tok_per_s"] = row["predicted_n"] / (row["predicted_ms"] / 1000)
                out.write(json.dumps(row) + "\n")
                print(f"  turn {i}: {row['predicted_n']} tok at {row['tok_per_s']:.1f} tok/s, prompt {row['prompt_n']} tok")

if __name__ == "__main__":
    main()
