"""Where every byte lived: model-file layout + system-memory timeline for the Qwen4 run.

Run:  uv run --with gguf python3 -I analyse_memory.py [RUN_DIR]
Reads the GGUF tensor list, InferSSD's memory-samples.jsonl and server.log, and the
per-turn results, and writes results/model_layout.json and results/memory_timeline.json.
"""
import datetime, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
STATE = os.path.expanduser("~/.local/share/inferssd/state/runs")
MODEL = os.path.expanduser("~/.local/share/inferssd/models/unsloth--Qwen4-35B-A3B-GGUF/UD-Q4_K_M")
GIB = 2 ** 30


def model_layout():
    from gguf import GGUFReader
    groups = {k: 0 for k in ["routed_experts", "per_layer_embedding_table", "full_attention",
                             "linear_attention", "router_and_connections", "shared_experts",
                             "token_embedding", "output_layer", "draft_head", "norms_and_small"]}
    count = {}
    for f in sorted(glob.glob(os.path.join(MODEL, "*.gguf"))):
        for t in GGUFReader(f).tensors:
            n, b = t.name, int(t.n_bytes)
            if "_exps" in n:
                g = "routed_experts"
            elif n.startswith("per_layer_token_embd"):
                g = "per_layer_embedding_table"
            elif "shexp" in n:
                g = "shared_experts"
            elif n.startswith("token_embd"):
                g = "token_embedding"
            elif n.startswith("output"):
                g = "output_layer"
            elif "nextn" in n:
                g = "draft_head"
            elif re.search(r"\.(attn_qkv_gate|ssm_)", n):
                g = "linear_attention"
            elif re.search(r"\.(attn_q|attn_k|attn_v|attn_output|indexer)", n):
                g = "full_attention"
            elif re.search(r"\.(ffn_gate_inp|hc_|ple_)", n):
                g = "router_and_connections"
            else:
                g = "norms_and_small"
            groups[g] += b
            count[g] = count.get(g, 0) + 1
    files = {os.path.basename(f): os.path.getsize(f) for f in sorted(glob.glob(os.path.join(MODEL, "*.gguf")))}
    return {"bytes": groups, "tensors": count, "files": files, "total_bytes": sum(groups.values())}


def vm(sample):
    v = dict((k.strip(), int(n)) for k, n in re.findall(r"^(.*?):\s+(\d+)\.", sample["raw_vm_stat"], re.M))
    p = 16384 / GIB
    return {"free": (v["Pages free"] + v["Pages speculative"]) * p,
            "locked": v["Pages wired down"] * p,
            "app": v["Anonymous pages"] * p,
            "file_cache": v["File-backed pages"] * p,
            "compressed": v["Pages occupied by compressor"] * p,
            "inferssd_rss": sample["rss_bytes"] / GIB,
            "swap_used": sample["swap_bytes"] / GIB}


def ts(line):
    return datetime.datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S.%f")


def timeline(run):
    log = [l for l in open(os.path.join(run, "server.log"), errors="ignore") if l.startswith("20")]
    t0 = ts(log[0])
    samples = [json.loads(l) for l in open(os.path.join(run, "memory-samples.jsonl"))]
    m0 = samples[0]["monotonic"]  # first sample is taken as the server starts
    series = [dict(t=round(s["monotonic"] - m0, 1), **{k: round(v, 3) for k, v in vm(s).items()}) for s in samples]

    cache = []   # resident expert bytes, as InferSSD reports them when it resizes the cache
    rejected = {}
    budget = None
    for l in log:
        if "ssd_cpu_sink_cache" not in l:
            continue
        t = round((ts(l) - t0).total_seconds(), 1)
        m = re.search(r"valid_bytes=(\d+)", l)
        if "cache_shrink=1" in l and m:
            cache.append((t, int(m.group(1)) / GIB))
        if "admission_rejected=1" in l:
            rejected[int(t // 60)] = rejected.get(int(t // 60), 0) + 1
        b = re.search(r"auto_budget=(\d+).*available=(\d+) floor=(\d+)", l)
        if b and budget is None:
            budget = {"budget_gib": int(b.group(1)) / GIB, "available_gib": int(b.group(2)) / GIB,
                      "reserve_gib": int(b.group(3)) / GIB}
    # thin to one point per 5 s (max within the bucket)
    thin = {}
    for t, g in cache:
        k = int(t // 5) * 5
        thin[k] = max(thin.get(k, 0), g)

    starts = [round((ts(l) - t0).total_seconds(), 1) for l in log if "prefill_regrow" in l]
    turns, i = [], 0
    for chat in ["python", "prose", "mixed"]:
        for line in open(os.path.join(OUT, f"qwen4_{chat}.jsonl")):
            d = json.loads(line)
            if "wall_s" in d:
                turns.append({"chat": chat, "turn": d["turn"] + 1, "start": starts[i], "wall_s": round(d["wall_s"], 1)})
                i += 1
    summ = json.load(open(os.path.join(OUT, "qwen4_summary.json")))
    for tr in turns:
        pt = summ[tr["chat"]]["per_turn"][tr["turn"] - 1]
        tr["hit_rate"] = round(pt["cache_hit_rate"], 4)
        tr["tok_per_s"] = round(pt["tok_per_s"], 2)
    return {"t0": t0.isoformat(), "samples": series, "cache_resident_gib": sorted(thin.items()),
            "admission_rejected_per_min": sorted(rejected.items()), "budget": budget, "turns": turns,
            "physical_gib": 16}


if __name__ == "__main__":
    run = sys.argv[1] if len(sys.argv) > 1 else max(
        (d for d in glob.glob(os.path.join(STATE, "*")) if os.path.getsize(os.path.join(d, "native-events.jsonl")) > 1e6),
        key=lambda d: os.path.getsize(os.path.join(d, "native-events.jsonl")))
    json.dump(model_layout(), open(os.path.join(OUT, "model_layout.json"), "w"), indent=1)
    json.dump(timeline(run), open(os.path.join(OUT, "memory_timeline.json"), "w"))
    print("wrote results/model_layout.json and results/memory_timeline.json")
