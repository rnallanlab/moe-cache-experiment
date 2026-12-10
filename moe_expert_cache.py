#!/usr/bin/env python3
"""
MoE expert-reuse / cache-hit experiment.

Runs a multi-turn *coding* chat (and a prose chat as a control) through a real
Mixture-of-Experts model, records which experts every token is routed to in
every layer, and reports:

  1. Concentration  - how many of the E experts per layer cover 50/80/90% of
                      all routing decisions (are "a few experts always used"?)
  2. Locality       - how many of token t's top-k experts token t-1 also used
  3. Cache hit rate - simulated per-layer expert cache (LRU, and a static
                      "most popular" cache) at several cache sizes, vs. the
                      random baseline C/E. This is what matters when experts
                      are offloaded to CPU/SSD and only some fit on the GPU.
  4. (optional) tokens/s vs. dense models, with --dense.

Default model: allenai/OLMoE-1B-7B-0125-Instruct
  16 layers, 64 experts per layer, top-8 routing, ~7B total / ~1.3B active.
  Needs ~14 GB of RAM/VRAM in bf16. Works on CUDA, Apple MPS, or (slowly) CPU.

Install:   pip install torch transformers accelerate numpy
Run:       python moe_expert_cache.py                 # coding + prose sessions
           python moe_expert_cache.py --tokens 120    # shorter answers
           python moe_expert_cache.py --dense         # also time dense models
           python moe_expert_cache.py --selftest      # check the maths, no model
Outputs:   prints a report and writes moe_results.json (raw traces included).
"""
import argparse, json, time, sys
from collections import OrderedDict
import numpy as np

# --------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------
CODING = [
    "Write a Python class LRUCache with get and put in O(1), using a dict and a doubly linked list.",
    "Add type hints and docstrings, then write pytest tests covering eviction order.",
    "Now port the class to TypeScript with generics.",
    "This function is slow, explain why and fix it:\n\ndef dedupe(xs):\n    out = []\n    for x in xs:\n        if x not in out:\n            out.append(x)\n    return out",
    "Write a SQL query returning the top 3 customers by total order value per country, from tables customers(id, name, country) and orders(id, customer_id, amount).",
    "Write a bash one-liner that finds the 10 largest files under the current directory.",
]
PROSE = [
    "Describe a quiet morning at a mountain lake.",
    "Summarize the causes of the French Revolution in a paragraph.",
    "Give me advice for preparing for a job interview.",
    "Write a short story opening about a lighthouse keeper.",
    "Explain why the sky is blue to a ten-year-old.",
    "What are good habits for getting better sleep?",
]

# --------------------------------------------------------------------------
# Analysis (pure numpy; trace = int array [tokens, layers, k])
# --------------------------------------------------------------------------
def concentration(trace, E):
    """Per layer: #experts needed to cover 50/80/90% of activations."""
    T, L, k = trace.shape
    out = []
    for l in range(L):
        counts = np.bincount(trace[:, l, :].ravel(), minlength=E)
        frac = np.sort(counts)[::-1].cumsum() / counts.sum()
        out.append({p: int(np.searchsorted(frac, p / 100) + 1) for p in (50, 80, 90)}
                   | {"unused": int((counts == 0).sum()), "max_share": float(counts.max() / counts.sum())})
    return out

def locality(trace):
    """Mean fraction of token t's experts that token t-1 also used (per layer)."""
    T, L, k = trace.shape
    if T < 2:
        return [float("nan")] * L
    res = []
    for l in range(L):
        ov = [len(set(trace[t, l]) & set(trace[t - 1, l])) / k for t in range(1, T)]
        res.append(float(np.mean(ov)))
    return res

def lru_hit_rate(trace, C):
    """Per-layer LRU cache of C experts (C >= k). A token needs all k experts at
    once: count hits against the cache as it was before the token, then load
    the misses and evict least-recently-used experts not needed by this token."""
    T, L, k = trace.shape
    hits = 0
    for l in range(L):
        cache = OrderedDict()
        for t in range(T):
            need = [int(e) for e in trace[t, l]]
            hits += sum(e in cache for e in need)
            for e in need:
                cache[e] = True
                cache.move_to_end(e)
            while len(cache) > C:
                cache.popitem(last=False)
    return hits / trace.size

def static_hit_rate(trace, C, E, fit_on=None):
    """Cache the C most-used experts per layer (counted on fit_on, default the
    same trace = an optimistic oracle) and never change it."""
    fit_on = trace if fit_on is None else fit_on
    T, L, k = trace.shape
    hits = 0
    for l in range(L):
        top = set(np.argsort(np.bincount(fit_on[:, l, :].ravel(), minlength=E))[::-1][:C].tolist())
        hits += sum(int(e) in top for e in trace[:, l, :].ravel())
    return hits / trace[:, :, :].size

def analyse(trace, E, k, cache_sizes, fit_on=None):
    return {
        "tokens": int(trace.shape[0]),
        "concentration": concentration(trace, E),
        "locality": locality(trace),
        "locality_random_baseline": k / E,
        "cache": [{"C": C, "random": C / E, "lru": lru_hit_rate(trace, C),
                   "static_oracle": static_hit_rate(trace, C, E),
                   **({"static_from_other_session": static_hit_rate(trace, C, E, fit_on)} if fit_on is not None else {})}
                  for C in cache_sizes],
    }

def print_report(name, r, E, k):
    L = len(r["locality"])
    c = r["concentration"]
    print(f"\n=== {name}: {r['tokens']} generated tokens, {L} layers, {E} experts, top-{k} ===")
    avg = lambda key: np.mean([x[key] for x in c])
    print(f"Concentration (avg over layers): {avg(50):.1f} experts cover 50% of routing, "
          f"{avg(80):.1f} cover 80%, {avg(90):.1f} cover 90%  "
          f"(uniform would be {E*.5:.0f}/{E*.8:.0f}/{E*.9:.0f}); "
          f"unused experts/layer {avg('unused'):.1f}; busiest expert takes {100*avg('max_share'):.1f}% "
          f"(uniform {100/E:.1f}%)")
    print(f"Locality: token t reuses {100*np.nanmean(r['locality']):.1f}% of token t-1's experts "
          f"(random {100*r['locality_random_baseline']:.1f}%)")
    print(f"{'cache C/E':>10} {'random':>8} {'LRU':>8} {'static*':>8}" +
          (f" {'static(other)':>14}" if "static_from_other_session" in r["cache"][0] else ""))
    for row in r["cache"]:
        line = f"{row['C']:>4}/{E:<5} {100*row['random']:>7.1f}% {100*row['lru']:>7.1f}% {100*row['static_oracle']:>7.1f}%"
        if "static_from_other_session" in row:
            line += f" {100*row['static_from_other_session']:>13.1f}%"
        print(line)
    print("  * static = the C most-used experts of this same run (optimistic, hindsight).")

# --------------------------------------------------------------------------
# Model side
# --------------------------------------------------------------------------
def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.bfloat16

def install_hooks(model, E, k, sink):
    """Hook every router ('...mlp.gate'). Handles a plain Linear returning
    logits, and newer router modules returning tuples with top-k indices."""
    import torch
    handles, layer_ids = [], {}
    for name, mod in model.named_modules():
        if not name.endswith("mlp.gate"):
            continue
        li = len(layer_ids)
        layer_ids[name] = li

        def hook(_m, _inp, out, li=li):
            idx = None
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for o in outs:  # prefer explicit indices if the router returns them
                if torch.is_tensor(o) and not o.is_floating_point() and o.shape[-1] == k:
                    idx = o
            if idx is None:
                for o in outs:
                    if torch.is_tensor(o) and o.is_floating_point() and o.shape[-1] == E:
                        idx = o.float().topk(k, dim=-1).indices
                        break
            if idx is not None:
                sink.append((li, idx.reshape(-1, k).cpu().numpy()))
        handles.append(mod.register_forward_hook(hook))
    if not handles:
        sys.exit("No router modules named '*mlp.gate' found; adjust install_hooks for this model.")
    return handles, len(layer_ids)

def run_session(model, tok, prompts, max_new, E, k, device):
    """Multi-turn chat. Returns decode trace [tokens, layers, k], prefill tokens, timings."""
    import torch
    sink, msgs, decode_steps, t_gen, n_gen, prefill_tokens = [], [], [], 0.0, 0, 0
    handles, L = install_hooks(model, E, k, sink)
    try:
        for p in prompts:
            msgs.append({"role": "user", "content": p})
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            sink.clear()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False, use_cache=True)
            if device == "cuda":
                torch.cuda.synchronize()
            t_gen += time.perf_counter() - t0
            new = out[0, ids.shape[1]:]
            n_gen += len(new)
            reply = tok.decode(new, skip_special_tokens=True)
            msgs.append({"role": "assistant", "content": reply})
            print(f"  [{len(new)} tok] {p[:60]!r} -> {reply[:70].strip()!r}...")
            # Each forward call produces one record per layer. Calls with >1 row
            # are prefill (prompt); single-row calls are decode steps.
            step = {}
            for li, arr in sink:
                if arr.shape[0] > 1:
                    if li == 0:
                        prefill_tokens += arr.shape[0]
                    continue
                step.setdefault(li, []).append(arr[0])
            n = min(len(v) for v in step.values()) if step else 0
            for t in range(n):
                decode_steps.append(np.stack([step[li][t] for li in range(L)]))
    finally:
        for h in handles:
            h.remove()
    if not decode_steps:
        sys.exit("No routing data captured: the router hooks didn't fire as expected for this "
                 "transformers version. Share run_log.txt so the hook can be adjusted.")
    trace = np.stack(decode_steps).astype(np.int16)
    return trace, prefill_tokens, n_gen / t_gen

def time_model(model_id, prompts, max_new, device, dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    n = t = 0
    for p in prompts[:3]:
        enc = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = m.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False)
        if device == "cuda":
            torch.cuda.synchronize()
        t += time.perf_counter() - t0
        n += out.shape[1] - ids.shape[1]
    del m
    return n / t

# --------------------------------------------------------------------------
def selftest():
    """Synthetic traces with known properties, to sanity-check the maths."""
    rng = np.random.default_rng(0)
    T, L, E, k = 400, 4, 64, 8
    uni = np.stack([[rng.choice(E, k, replace=False) for _ in range(L)] for _ in range(T)])
    # 'sticky': each token keeps 6 of the previous token's experts
    st = np.zeros((T, L, k), int)
    for l in range(L):
        cur = rng.choice(E, k, replace=False)
        for t in range(T):
            keep = rng.choice(cur, 6, replace=False)
            new = rng.choice(np.setdiff1d(np.arange(E), keep), 2, replace=False)
            cur = np.concatenate([keep, new]); st[t, l] = cur
    # 'skewed': experts 0..15 get most traffic
    p = np.r_[np.full(16, 4.0), np.ones(48)]; p /= p.sum()
    sk = np.stack([[rng.choice(E, k, replace=False, p=p) for _ in range(L)] for _ in range(T)])
    for name, tr in [("uniform random", uni), ("sticky (6/8 reused)", st), ("skewed popularity", sk)]:
        print_report(name, analyse(tr, E, k, [8, 16, 32]), E, k)
    r = analyse(uni, E, k, [16])
    assert abs(r["cache"][0]["lru"] - 16 / 64) < 0.05, "LRU on uniform should be ~C/E"
    assert abs(np.mean(r["locality"]) - k / E) < 0.03, "locality on uniform should be ~k/E"
    assert np.mean(analyse(st, E, k, [16])["locality"]) > 0.7
    print("\nselftest OK")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="allenai/OLMoE-1B-7B-0125-Instruct")
    ap.add_argument("--tokens", type=int, default=200, help="max new tokens per turn")
    ap.add_argument("--cache", default="8,16,24,32,48", help="cache sizes (experts per layer)")
    ap.add_argument("--dense", action="store_true", help="also time dense models")
    ap.add_argument("--dense-models", default="allenai/OLMo-2-0425-1B-Instruct,allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device, dtype = pick_device()
    print(f"Loading {a.model} on {device} ...")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(device).eval()
    cfg = model.config
    E = getattr(cfg, "num_experts", None) or getattr(cfg, "num_local_experts", None) or getattr(cfg, "n_routed_experts")
    k = cfg.num_experts_per_tok
    sizes = [int(x) for x in a.cache.split(",") if int(x) < E]

    results = {"model": a.model, "device": device, "experts": E, "top_k": k}
    traces = {}
    for name, prompts in [("coding", CODING), ("prose", PROSE)]:
        print(f"\nRunning {name} session ({len(prompts)} turns) ...")
        tr, pre, tps = run_session(model, tok, prompts, a.tokens, E, k, device)
        traces[name] = tr
        results[name] = {"prefill_tokens": pre, "tokens_per_s": tps}
    for name, other in [("coding", "prose"), ("prose", "coding")]:
        results[name] |= analyse(traces[name], E, k, sizes, fit_on=traces[other])
        print_report(f"{name} session", results[name], E, k)
        print(f"  static(other) = cache picked from the {other} session's popular experts.")
        print(f"  decode speed: {results[name]['tokens_per_s']:.1f} tok/s on {device}")
    # overlap of each layer's popular experts between sessions
    C = sizes[len(sizes) // 2]
    ov = [len(set(np.argsort(np.bincount(traces['coding'][:, l].ravel(), minlength=E))[::-1][:C]) &
              set(np.argsort(np.bincount(traces['prose'][:, l].ravel(), minlength=E))[::-1][:C])) / C
          for l in range(traces["coding"].shape[1])]
    results["popular_overlap_code_vs_prose"] = {"C": C, "per_layer": ov}
    print(f"\nTop-{C} experts shared by coding and prose sessions: {100*np.mean(ov):.0f}% on average per layer")

    if a.dense:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        results["dense_tokens_per_s"] = {}
        for mid in a.dense_models.split(","):
            print(f"\nTiming dense {mid} ...")
            results["dense_tokens_per_s"][mid] = time_model(mid, CODING, a.tokens, device, dtype)
            print(f"  {results['dense_tokens_per_s'][mid]:.1f} tok/s")
        print("\nNote: Hugging Face's eager MoE code loops over experts in Python, so it\n"
              "understates MoE speed. Use vLLM / llama.cpp for a fair speed comparison.")

    results["traces"] = {n: t.tolist() for n, t in traces.items()}
    with open("moe_results.json", "w") as f:
        json.dump(results, f)
    print("\nWrote moe_results.json")

if __name__ == "__main__":
    main()
