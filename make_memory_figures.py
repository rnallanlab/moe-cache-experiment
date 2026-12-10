#!/usr/bin/env python3
"""
Figures for the memory write-up ("Where every byte lives"), drawn from
results/model_layout.json, results/memory_timeline.json and results/replay_summary.json.
Run:  python3 -I make_memory_figures.py --png
"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figures import svg, T, title, INK, INK2, GRID, SSD, RAM

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures", "memory")

# one colour per kind of memory, used the same way in every figure
LOCK = "#555555"   # locked (wired): macOS core + the model's fixed weights
APP = "#257de0"    # app memory: other apps, InferSSD working data
EXP = SSD          # routed experts / expert cache
FILEC = "#00b894"  # macOS file cache
COMP = "#f2a600"   # compressed
FREE = "#e3e3e3"   # free
J = lambda n: json.load(open(os.path.join(RES, n)))


def rect(x, y, w, h, fill, stroke=None, op=1, rx=4, extra=""):
    s = f' stroke="{stroke}" stroke-width="2"' if stroke else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w,0):.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" fill-opacity="{op}"{s} {extra}/>'


# ---------------------------------------------------------------- M1 what is in the file
def fig_file():
    m = J("model_layout.json")["bytes"]
    gb = {k: v / 1e9 for k, v in m.items()}
    fixed = sum(gb[k] for k in ["full_attention", "linear_attention", "router_and_connections",
                                "shared_experts", "token_embedding", "output_layer", "draft_head"])
    total = sum(gb.values())
    b = title(f"What is inside the {total:.1f} GB model file",
              "Three kinds of weights, used very differently by each token.")
    x0, W, y = 40, 1080, 120
    sc = W / total
    parts = [("Routed experts", gb["routed_experts"], EXP, "10,496 blocks of ~2 MB; each token uses 8 of 256 per layer"),
             ("Per-layer embedding table", gb["per_layer_embedding_table"], "url(#hatch)", "a lookup table; each token reads a few rows"),
             ("Fixed weights", fixed, LOCK, "every token uses all of them")]
    x = x0
    for name, v, col, _ in parts:
        b += rect(x, y, v * sc - 3, 64, col, op=(0.9 if col == LOCK else (0.25 if col == EXP else 1)),
                  stroke=(EXP if col == EXP else None))
        x += v * sc
    # labels under bar
    x = x0
    lab_y = [y + 98, y + 98, y + 98]
    for (name, v, col, desc), ly in zip(parts, lab_y):
        if name == "Fixed weights":
            b += T(x0 + W, ly + 56, f"{name}: {v:.1f} GB", 16, anchor="end", weight=700) + T(x0 + W, ly + 78, desc, 14, INK2, anchor="end")
        else:
            b += T(x + 2, ly, f"{name}: {v:.1f} GB", 16, weight=700) + T(x + 2, ly + 22, desc, 14, INK2)
        x += v * sc
    b += f'<line x1="{x0 + W - fixed*sc/2:.0f}" y1="{y+64}" x2="{x0 + W - fixed*sc/2:.0f}" y2="{y+136}" stroke="{INK2}"/>'
    # zoom on fixed weights
    y2 = 330
    b += T(x0, y2, f"Inside the {fixed:.1f} GB of fixed weights", 18, weight=700)
    rows = [("Linear attention (30 layers): running summary", gb["linear_attention"]),
            ("Output layer: numbers back into a token", gb["output_layer"]),
            ("Router and connection weights (pick 8 of 256, mix streams)", gb["router_and_connections"]),
            ("Token embedding: token into numbers", gb["token_embedding"]),
            ("Full attention (10 layers) + token selector", gb["full_attention"]),
            ("Shared experts: one per layer, always used", gb["shared_experts"]),
            ("Draft head extras (guesses the next tokens)", gb["draft_head"])]
    bx, bw = x0 + 470, 520
    mx = max(v for _, v in rows)
    for i, (name, v) in enumerate(rows):
        yy = y2 + 26 + i * 34
        b += T(x0, yy + 17, name, 14)
        b += rect(bx, yy + 3, max(v / mx * bw, 2), 20, LOCK, op=0.9, rx=3)
        b += T(bx + max(v / mx * bw, 2) + 8, yy + 18, f"{v:.2f} GB", 14, INK2)
    b += T(x0, y2 + 290, "Sizes from the model file's tensor list (Unsloth UD-Q4_K_M build). Fixed weights are mostly 8-bit; experts average about 5 bits.", 13, INK2)
    return svg(1160, 640, b, f"The {total:.1f} GB file: {gb['routed_experts']:.1f} GB routed experts, {gb['per_layer_embedding_table']:.1f} GB per-layer embedding table, {fixed:.1f} GB fixed weights.")


# ---------------------------------------------------------------- M2 the Mac memory model
def fig_mac():
    s0 = J("memory_timeline.json")["samples"][0]
    b = title("How a Mac's memory is organised",
              "CPU and GPU share one pool of memory. macOS splits it into five parts; the SSD sits behind it.")
    # processor
    b += rect(400, 104, 360, 56, "#ffffff", stroke=INK, rx=10) + T(580, 139, "CPU + GPU (share the same memory)", 16, anchor="middle", weight=700)
    b += f'<line x1="580" y1="162" x2="580" y2="206" stroke="{INK}" stroke-width="2" marker-end="url(#ar)" marker-start="url(#ar)"/>'
    b += T(596, 190, "about 107 GB/s", 14, INK2)
    # memory bar (before the run started)
    x0, W, y = 40, 1080, 214
    order = [("Locked", s0["locked"], LOCK, .9), ("App memory", s0["app"], APP, .85), ("Compressed", s0["compressed"], COMP, .85),
             ("File cache", s0["file_cache"], FILEC, .85), ("Free", s0["free"], FREE, 1)]
    tot = sum(v for _, v, _, _ in order)
    x = x0
    for name, v, col, op in order:
        w = v / tot * W
        b += rect(x, y, w - 3, 62, col, op=op)
        if w > 170:
            b += T(x + 10, y + 38, f"{name} {v:.1f} GB", 15, "#ffffff" if col in (LOCK, APP) else INK, weight=700)
        x += w
    b += T(x0, y - 10, "16 GB of unified memory (as it was just before the experiment started)", 15, weight=700)
    # descriptions
    desc = [("Locked (\"wired\")", LOCK, "Cannot be moved, compressed or swapped. macOS's core, and anything handed to the GPU."),
            ("App memory", APP, "Data that programs create. macOS can compress it or swap it to the SSD when memory is short."),
            ("Compressed", COMP, "App memory macOS has squeezed to make room."),
            ("File cache", FILEC, "Copies of recently read files, kept in case they are read again. Given back when needed."),
            ("Free", FREE, "Unused. macOS keeps this small on purpose: spare memory goes to the file cache.")]
    sizes = [s0["locked"], s0["app"], s0["compressed"], s0["file_cache"], s0["free"]]
    for i, ((n, col, d), v) in enumerate(zip(desc, sizes)):
        yy = 318 + i * 32
        b += rect(x0, yy - 14, 16, 16, col, op=.9, rx=3) + T(x0 + 26, yy, f"{n}  {v:.1f} GB", 15, weight=700) + T(x0 + 270, yy, d, 14, INK2)
    # SSD
    ys = 500
    b += f'<line x1="580" y1="{ys-14}" x2="580" y2="{ys+22}" stroke="{SSD}" stroke-width="2" marker-end="url(#aro)" marker-start="url(#aro)"/>'
    b += T(596, ys + 8, "about 2.3 GB/s: roughly 47 times slower", 14, INK2)
    b += rect(x0, ys + 30, W, 62, SSD, op=.15, stroke=SSD, rx=8)
    b += T(x0 + 16, ys + 58, "SSD (storage)", 16, weight=700) + T(x0 + 16, ys + 80, "the 35 GB model file, and swap: app memory macOS moved out of RAM (2.2 GB already, before the run)", 14, INK2)
    return svg(1160, 620, b, "A Mac's 16 GB of unified memory is split into locked, app memory, compressed, file cache and free; the SSD behind it is about 47 times slower.")


# ---------------------------------------------------------------- M3 mapping
def fig_map():
    b = title("Where each part lived while the model ran",
              "Left: what had to be stored. Right: where it went. Only the expert cache changed size.")
    L, R, Wl, Wr = 40, 690, 430, 430
    left = [("macOS itself", "kernel, drivers, system services", LOCK),
            ("Fixed weights (3.0 GB)", "attention, router, shared experts, embeddings, output", LOCK),
            ("Routed experts (20.7 GB)", "10,496 blocks; 8 of 256 per layer per token", EXP),
            ("Per-layer embedding table (11.5 GB)", "lookup table; a few rows per token", "#9a9a9a"),
            ("Conversation state + buffers", "KV cache, running summaries, scratch space", APP),
            ("Your other apps", "browser, chat app, background apps", APP)]
    right = [("Locked memory  ~4.6 GB", "macOS core ~1.6 + fixed weights ~3.0; never moves", LOCK, 0),
             ("Expert cache (app memory)", "copies of recently used experts: 3.3 GB at load, under 0.2 GB after 4 min", EXP, 1),
             ("App memory, the rest", "other apps ~3.4 GB + InferSSD working data under 1 GB", APP, 2),
             ("File cache  3 to 4 GB", "recently read files, likely including table rows", FILEC, 3),
             ("SSD only", "every expert not cached (read on each miss), most of the table, swap", SSD, 4)]
    ly = lambda i: 120 + i * 76
    ry = lambda i: 128 + i * 90
    for i, (n, d, col) in enumerate(left):
        b += rect(L, ly(i), Wl, 58, col, op=.14, stroke=col, rx=8)
        b += T(L + 14, ly(i) + 25, n, 15, weight=700) + T(L + 14, ly(i) + 45, d, 13, INK2)
    for n, d, col, j in right:
        b += rect(R, ry(j), Wr, 64, col, op=.14, stroke=col, rx=8)
        b += T(R + 14, ry(j) + 27, n, 15, weight=700) + T(R + 14, ry(j) + 48, d, 13, INK2)
    links = [(0, 0, INK, 0), (1, 0, INK, 0), (2, 1, EXP, 0), (2, 4, EXP, 0), (3, 3, "#9a9a9a", 1),
             (3, 4, "#9a9a9a", 0), (4, 2, APP, 0), (5, 2, APP, 0), (5, 4, APP, 0)]
    for i, j, col, dashed in links:
        x1, y1, x2, y2 = L + Wl, ly(i) + 29, R, ry(j) + 32
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        b += f'<path d="M{x1},{y1} C{x1+110},{y1} {x2-110},{y2} {x2-4},{y2}" fill="none" stroke="{col}" stroke-width="2"{dash} marker-end="url(#ar)" opacity=".8"/>'
    b += T(L, 600, "Dashed: inferred from the memory numbers, not logged directly. Sizes as macOS reports them.", 13, INK2)
    return svg(1160, 624, b, "Fixed weights went to locked memory; routed experts stayed on the SSD with copies in the expert cache; the embedding table stayed on the SSD.")


# ---------------------------------------------------------------- M4 timeline
def fig_timeline():
    tl = J("memory_timeline.json")
    S = tl["samples"]
    cache = tl["cache_resident_gib"]
    turns = tl["turns"]
    def cache_at(t):
        v = 0.0
        for ct, g in cache:
            if ct <= t:
                v = g
            else:
                break
        return v
    b = title("Memory over the 24-minute run",
              "The five parts macOS reports, every few seconds. The expert cache is carved out of app memory.")
    x0, y0, W, H = 70, 130, 1050, 330
    tmax = S[-1]["t"]
    X = lambda t: x0 + t / tmax * W
    Y = lambda g: y0 + H - g / 16 * H
    # chat bands
    chats = [("Python chat", "python"), ("Prose chat", "prose"), ("Switching chat", "mixed")]
    for name, key in chats:
        ts = [t for t in turns if t["chat"] == key]
        a, z = ts[0]["start"], ts[-1]["start"] + ts[-1]["wall_s"]
        b += T((X(a) + X(z)) / 2, y0 - 12, name, 14, INK, anchor="middle", weight=700)
        b += f'<line x1="{X(a):.1f}" y1="{y0-4}" x2="{X(z):.1f}" y2="{y0-4}" stroke="{INK2}" stroke-width="1.5"/>'
    # stacked areas
    layers = [("locked", LOCK, .85), ("cache", EXP, .9), ("app_rest", APP, .8), ("compressed", COMP, .85),
              ("file_cache", FILEC, .8), ("free", FREE, 1)]
    pts = []
    for s in S:
        c = min(cache_at(s["t"]), s["app"])
        pts.append({"t": s["t"], "locked": s["locked"], "cache": c, "app_rest": s["app"] - c,
                    "compressed": s["compressed"], "file_cache": s["file_cache"], "free": s["free"]})
    base = [0.0] * len(pts)
    for key, col, op in layers:
        top = [bs + p[key] for bs, p in zip(base, pts)]
        d = "M" + " L".join(f"{X(p['t']):.1f},{Y(tp):.1f}" for p, tp in zip(pts, top))
        d += " L" + " L".join(f"{X(p['t']):.1f},{Y(bs):.1f}" for p, bs in reversed(list(zip(pts, base)))) + " Z"
        b += f'<path d="{d}" fill="{col}" fill-opacity="{op}" stroke="#ffffff" stroke-width=".6"/>'
        base = top
    # axes
    for g in (0, 4, 8, 12, 16):
        b += f'<line x1="{x0}" y1="{Y(g):.1f}" x2="{x0+W}" y2="{Y(g):.1f}" stroke="#ffffff" stroke-opacity=".6" stroke-width="1"/>'
        b += T(x0 - 10, Y(g) + 5, f"{g} GB", 13, INK2, anchor="end")
    for m in range(0, int(tmax // 60) + 1, 4):
        b += T(X(m * 60), y0 + H + 22, f"{m} min", 13, INK2, anchor="middle")
    # direct labels at chosen times
    def lab(t, key, text, color="#ffffff"):
        i = min(range(len(pts)), key=lambda k: abs(pts[k]["t"] - t))
        p = pts[i]
        lo = sum(p[k] for k, _, _ in layers[:[k for k, _, _ in layers].index(key)])
        return T(X(t), Y(lo + p[key] / 2) + 5, text, 13, color, anchor="middle", weight=700)
    b += lab(900, "locked", "Locked: macOS core + fixed weights")
    b += lab(900, "app_rest", "App memory: other apps + InferSSD working data")
    b += lab(900, "file_cache", "File cache", INK)
    b += lab(25, "cache", "Expert cache", INK) if False else ""
    # expert cache callout
    b += f'<line x1="{X(40):.1f}" y1="{Y(5.2):.1f}" x2="{X(160):.1f}" y2="{y0+H+50:.1f}" stroke="{EXP}" stroke-width="1.5"/>'
    b += T(X(165), y0 + H + 55, "Expert cache (orange): 3.3 GB at load, under 0.2 GB after 4 minutes", 13, INK, weight=700)
    b += T(X(1300), Y(15.7) + 4, "Free", 12, INK2, anchor="middle")
    # hit-rate strip
    yh = y0 + H + 100
    b += T(x0, yh - 24, "Share of experts already in memory, per turn", 14, weight=700)
    hh = 60
    for t in turns:
        a, z = X(t["start"]), X(t["start"] + t["wall_s"])
        h = t["hit_rate"] * hh / 0.7
        b += rect(a + 1, yh + hh - h, z - a - 3, h, EXP, op=.85, rx=2)
        b += f'<line x1="{a+1:.1f}" y1="{yh+hh}" x2="{z-2:.1f}" y2="{yh+hh}" stroke="#bdbdbd"/>'
        if t["chat"] == "python":
            b += T((a + z) / 2, yh + hh - h - 5, f"{t['hit_rate']:.0%}", 12, INK, anchor="middle")
    b += T(X(1010), yh + hh - 8, "prose and switching turns: 0 to 2%", 12, INK2, anchor="middle")
    return svg(1160, 650, b, "Over the run, locked memory stayed near 4.6 GB, the expert cache fell from 3.3 GB to under 0.2 GB within four minutes, and the file cache grew; hit rates fell from 61% to 0%.")


# ---------------------------------------------------------------- M5 what more memory buys
def fig_buys():
    rp = J("replay_summary.json")["sessions"]["python"]["by_size"]
    other = 53.0  # measured: 243 ms per token minus 190 ms SSD wait
    rows = [("Measured (cache shrank to ~0)", 1000 / 243, 0, "measured")]
    for n, gbsz in [(16, 1.3), (32, 2.6), (64, 5.2), (128, 10.4)]:
        w = rp[str(n)]["est_ssd_ms_per_token"]
        rows.append((f"Fixed cache, {n} per layer ({gbsz} GB)", 1000 / (other + w), gbsz, f"{rp[str(n)]['hit_rate']:.0%} hits"))
    rows.append(("Every expert in memory (21 GB)", 1000 / other, 20.7, "100% hits"))
    rows.append(("Dense 9B, fits in memory", 28.9, None, "measured"))
    b = title("What a bigger, steady expert cache would buy (Python chat)",
              "Estimated from the recorded routing replayed through fixed-size caches. Hatched bars are estimates.")
    x0, lw, bw, y = 40, 400, 560, 112
    for i, (name, tps, gbsz, note) in enumerate(rows):
        yy = y + i * 54
        est = note not in ("measured",)
        col = EXP if i == 0 else ("#555555" if gbsz is None else EXP)
        b += T(x0, yy + 22, name, 15, weight=(700 if not est else 400))
        w = tps / 30 * bw
        fill = "url(#hatch)" if est else col
        b += rect(x0 + lw, yy + 4, w, 28, fill, stroke=(EXP if est else None), op=(1 if est else .9), rx=3)
        txt = f"{tps:.1f} tok/s" + (f"  ·  {note}" if est else "")
        b += T(x0 + lw + w + 10, yy + 24, txt, 14, INK)
        if gbsz:
            need = 5 + 3 + gbsz
            b += T(1120, yy + 24, f"needs ~{need:.0f} GB", 13, INK2, anchor="end")
    b += T(x0, y + len(rows) * 54 + 20, "\"Needs\" = about 5 GB for macOS and apps + 3 GB of fixed weights + the cache. The 16 GB Mac had room for roughly 8 GB of cache at best,", 13, INK2)
    b += T(x0, y + len(rows) * 54 + 40, "and only if nothing else grew. Estimates assume a plain LRU cache; an engine that prefetches experts could do somewhat better.", 13, INK2)
    return svg(1160, y + len(rows) * 54 + 66, b, "Estimated speed rises from 4.1 tokens/s measured to about 14 with a steady 10 GB cache and 19 with every expert in memory; the dense 9B ran at 28.9.")


FIGS = {"m1-model-file": fig_file, "m2-mac-memory": fig_mac, "m3-mapping": fig_map,
        "m4-timeline": fig_timeline, "m5-more-memory": fig_buys}


def main():
    os.makedirs(FIG, exist_ok=True)
    for name, fn in FIGS.items():
        open(os.path.join(FIG, name + ".svg"), "w").write(fn())
    print("wrote", len(FIGS), "SVGs to figures/memory/")
    if "--png" in sys.argv:
        chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        for name in FIGS:
            src = os.path.join(FIG, name + ".svg")
            head = open(src).read(400)
            w = int(head.split('width="')[2].split('"')[0]); h = int(head.split('height="')[2].split('"')[0])
            html = os.path.join(FIG, f".{name}.html")
            open(html, "w").write(f'<html><body style="margin:0">{open(src).read()}</body></html>')
            subprocess.run([chrome, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                            f"--window-size={w},{h}", f"--screenshot={os.path.join(FIG, name + '.png')}", "file://" + html],
                           check=True, capture_output=True)
            os.remove(html)
        print("rendered PNGs (2x) to figures/memory/")


if __name__ == "__main__":
    main()
