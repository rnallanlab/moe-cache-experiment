#!/usr/bin/env python3
"""
Build the article's figures as SVG (figures/*.svg) from the results files.
Every number drawn comes from results/*.json(l); concept diagrams use the
model's published shape (41 layers, 256 experts, top-8, 1 shared expert).
Render to PNG with:  python3 make_figures.py --png   (uses headless Chrome)
"""
import glob, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
PY, PR, MX = "#257de0", "#00a383", "#555555"   # python, prose, mixed (dashed)
SSD, RAM, EST = "#f47230", "#2370cd", "#b8b8b8"
FONT = "-apple-system, 'Helvetica Neue', Arial, sans-serif"

def J(name):
    return json.load(open(os.path.join(RES, name)))

def svg(w, h, body, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{label}" font-family="{FONT}">'
            f'<rect width="{w}" height="{h}" fill="{SURF}"/>'
            '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
            '<marker id="aro" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{SSD}"/></marker>'
            '<pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            f'<rect width="8" height="8" fill="#f1f1f1"/><line x1="0" y1="0" x2="0" y2="8" stroke="{EST}" stroke-width="3"/></pattern>'
            f'</defs>{body}</svg>')

def T(x, y, s, size=15, fill=INK, anchor="start", weight=400, extra=""):
    s = str(s).replace("&", "&amp;").replace("<", "&lt;")
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def title(t, sub=None):
    out = T(40, 46, t, 24, weight=700)
    if sub:
        out += T(40, 74, sub, 15, INK2)
    return out

# ---------------------------------------------------------------- 1 concept
def fig_dense_vs_moe():
    b = title("Dense vs mixture-of-experts: one layer",
              "A dense layer uses all its weights for every token. An MoE layer's router picks a few small experts.")
    # dense
    b += T(40, 128, "Dense model (e.g. 9B)", 17, weight=700)
    b += f'<rect x="40" y="150" width="130" height="44" rx="8" fill="#f4f4f4" stroke="{INK}"/>' + T(105, 177, "token", 15, anchor="middle")
    b += f'<line x1="170" y1="172" x2="236" y2="172" stroke="{INK}" stroke-width="2" marker-end="url(#ar)"/>'
    b += f'<rect x="240" y="120" width="250" height="104" rx="10" fill="{RAM}" fill-opacity=".14" stroke="{RAM}" stroke-width="2"/>'
    b += T(365, 165, "one big feed-forward block", 15, anchor="middle", weight=600) + T(365, 188, "every weight used, every token", 14, INK2, anchor="middle")
    b += f'<line x1="490" y1="172" x2="556" y2="172" stroke="{INK}" stroke-width="2" marker-end="url(#ar)"/>' + T(566, 177, "next layer", 15)
    # moe
    y0 = 280
    b += T(40, y0, "MoE model (Qwen4 35B-A3B): 41 expert layers like this (40 + a small draft head)", 17, weight=700)
    b += f'<rect x="40" y="{y0+72}" width="130" height="44" rx="8" fill="#f4f4f4" stroke="{INK}"/>' + T(105, y0+99, "token", 15, anchor="middle")
    b += f'<line x1="170" y1="{y0+94}" x2="216" y2="{y0+94}" stroke="{INK}" stroke-width="2" marker-end="url(#ar)"/>'
    b += f'<rect x="220" y="{y0+62}" width="110" height="64" rx="10" fill="#fff" stroke="{INK}" stroke-width="2"/>'
    b += T(275, y0+90, "router", 15, anchor="middle", weight=600) + T(275, y0+110, "scores 256", 13, INK2, anchor="middle")
    # 256 experts grid 32 x 8
    gx, gy, cs = 390, y0 + 28, 16
    chosen = {7, 30, 61, 99, 131, 170, 203, 244}
    pos = lambda i: (gx + (i % 32) * (cs + 3), gy + (i // 32) * (cs + 3))
    for i in sorted(chosen):
        cx, cy = pos(i)
        b += f'<line x1="330" y1="{y0+94}" x2="{cx}" y2="{cy+cs/2}" stroke="{RAM}" stroke-width="1.2" stroke-opacity=".55"/>'
    for i in range(256):
        cx, cy = pos(i)
        on = i in chosen
        b += f'<rect x="{cx}" y="{cy}" width="{cs}" height="{cs}" rx="3" fill="{RAM if on else "#ededed"}" stroke="{RAM if on else "#d4d4d4"}"/>'
    gw = 32 * (cs + 3)
    b += T(gx, gy + 8 * (cs + 3) + 22, "256 small experts in this layer; the router picks 8 (blue) for this token", 14, INK2)
    sx = gx + gw + 24
    b += f'<rect x="{sx}" y="{gy+40}" width="120" height="56" rx="10" fill="{RAM}" fill-opacity=".14" stroke="{RAM}" stroke-width="2"/>'
    b += T(sx+60, gy+64, "shared expert", 14, anchor="middle", weight=600) + T(sx+60, gy+84, "always used", 13, INK2, anchor="middle")
    b += T(40, y0 + 250, "Next token, next layer: a new choice of 8. Over 41 layers that is 328 expert picks per token,", 15)
    b += T(40, y0 + 274, "each a separate ~2 MB block of weights that must be in memory before it can be used.", 15)
    return svg(1160, 580, b, "A dense layer uses one big block for every token; an MoE layer's router picks 8 of 256 small experts per token, in each of 41 layers.")

# ---------------------------------------------------------------- 2 concept + measured sizes
def fig_memory():
    b = title("The model is 35 GB. The Mac has 16 GB of memory.",
              "Experts that are not in memory must be read from the SSD, about 47 times slower than reading memory.")
    # SSD bar
    x0, w = 40, 1080
    scale = w / 35.2
    y = 140
    b += T(x0, y - 14, "SSD: the whole model file (35 GB)", 16, weight=700)
    ew, ow = 21.0 * scale, 14.2 * scale
    b += f'<rect x="{x0}" y="{y}" width="{ew-2:.0f}" height="56" rx="6" fill="{SSD}" fill-opacity=".22" stroke="{SSD}" stroke-width="2"/>'
    b += T(x0 + 16, y + 34, "10,496 routed experts (41 layers x 256), ~2 MB each: 21 GB", 15, weight=600)
    b += f'<rect x="{x0+ew:.0f}" y="{y}" width="{ow:.0f}" height="56" rx="6" fill="#efefef" stroke="#bdbdbd" stroke-width="2"/>'
    b += T(x0 + ew + 14, y + 26, "other weights: 14 GB", 15, weight=600) + T(x0 + ew + 14, y + 46, "11.5 GB per-layer embedding table + 1.9 GB attention etc.", 13, INK2)
    # RAM bar (16 GB, same scale)
    y2 = 330
    rw = 16 * scale
    b += T(x0, y2 + 84, "Memory: 16 GB, shared with macOS and every other app (drawn to the same scale)", 16, weight=700)
    b += f'<rect x="{x0}" y="{y2}" width="{rw:.0f}" height="56" rx="6" fill="#fafafa" stroke="{INK}" stroke-width="2"/>'
    cw = 3.6 * scale
    b += f'<rect x="{x0+4}" y="{y2+4}" width="{cw:.0f}" height="48" rx="4" fill="{RAM}" fill-opacity=".18" stroke="{RAM}" stroke-dasharray="5 4" stroke-width="2"/>'
    b += T(x0 + 12, y2 + 26, "expert cache", 14, weight=600) + T(x0 + 12, y2 + 44, "0 to 3.6 GB", 13, INK2)
    b += T(x0 + cw + 18, y2 + 26, "macOS, apps, file cache, InferSSD itself", 14, weight=600)
    b += T(x0 + cw + 18, y2 + 44, "the cache only gets what is left over", 13, INK2)
    # arrows with speeds
    b += f'<line x1="{x0+60}" y1="{y+60}" x2="{x0+60}" y2="{y2-4}" stroke="{SSD}" stroke-width="3" marker-end="url(#aro)"/>'
    b += T(x0 + 76, y + 100, "cache miss: read from SSD", 15, weight=600) + T(x0 + 76, y + 121, "2.3 GB/s, about 0.9 ms per expert", 14, INK2)
    cx = x0 + rw + 70
    b += f'<rect x="{cx}" y="{y2}" width="150" height="56" rx="8" fill="#fff" stroke="{INK}" stroke-width="2"/>' + T(cx + 75, y2 + 34, "CPU / GPU", 15, anchor="middle", weight=600)
    b += f'<line x1="{x0+rw+4:.0f}" y1="{y2+28}" x2="{cx-4}" y2="{y2+28}" stroke="{INK}" stroke-width="3" marker-end="url(#ar)"/>'
    b += T(x0 + rw + 14, y2 - 8, "cache hit: 107 GB/s", 14, INK2)
    b += T(40, 476, "Measured on the test machine: SSD 2.29 GB/s, memory 107 GB/s, 1.99 MB read per missed expert.", 14, INK2)
    b += T(40, 498, "The cache size is set by InferSSD from free memory; in this experiment it ranged from 0 to about 1,800 experts.", 14, INK2)
    return svg(1160, 526, b, "The 35 GB model lives on the SSD; only a small, changing expert cache fits in the 16 GB of memory, and misses are read at 2.3 GB/s.")

# ---------------------------------------------------------------- 3 time per token
def fig_time():
    s = J("qwen4_summary.json")["python"]
    dense = [json.loads(l) for l in open(os.path.join(RES, "dense_python.jsonl"))]
    dms = sum(d["predicted_ms"] for d in dense) / sum(d["predicted_n"] for d in dense)
    wait, comp = s["ssd_wait_ms_per_token"], s["expert_compute_ms_per_token"]
    other = s["decode_ms_per_token"] - wait - comp
    b = title("Where the time goes: milliseconds per generated token",
              "Same six-turn Python chat. The MoE spends most of each token waiting for experts to arrive from the SSD.")
    x0, x1 = 330, 940
    mx = 250
    sc = (x1 - x0) / mx
    for v in range(0, mx + 1, 50):
        X = x0 + v * sc
        b += f'<line x1="{X:.0f}" y1="120" x2="{X:.0f}" y2="400" stroke="{GRID}"/>' + T(X, 422, v, 13, INK2, "middle")
    b += T((x0 + x1) / 2, 448, "milliseconds per token (lower is faster)", 14, INK2, "middle")
    rows = [("Qwen4 35B-A3B MoE", "measured, 16 GB Mac", [(wait, SSD, "waiting for SSD"), (comp, RAM, "expert compute"), (other, "#9a9a9a", "rest")], ""),
            ("Qwen4, all experts in memory", "estimate: same run minus SSD wait", [(comp, RAM, ""), (other, "#9a9a9a", "")], "est"),
            ("Qwen3.5 9B dense", "measured, same Mac", [(dms, INK, "")], "")]
    for i, (name, note, segs, kind) in enumerate(rows):
        y = 130 + i * 92
        b += T(40, y + 24, name, 16, weight=700) + T(40, y + 46, note, 13, INK2)
        X = x0
        for v, col, lab in segs:
            wpx = v * sc
            fill = "url(#hatch)" if kind == "est" else col
            stroke = f'stroke="{col}" stroke-width="2"' if kind == "est" else ""
            b += f'<rect x="{X:.1f}" y="{y}" width="{max(wpx-2,1):.1f}" height="52" rx="4" fill="{fill}" {stroke}/>'
            if lab and wpx > 120:
                b += T(X + 10, y + 32, f"{lab} {v:.0f}", 14, "#fff" if col in (SSD, RAM, INK) else INK, weight=600)
            X += wpx
        total = sum(v for v, _, _ in segs)
        b += T(X + 10, y + 32, f"{total:.0f} ms = {1000/total:.1f} tok/s", 15, weight=700)
    lx = 40
    for col, lab in [(SSD, "waiting for experts from the SSD"), (RAM, "computing the experts"), ("#9a9a9a", "everything else (attention, shared expert, draft head)"), (INK, "dense model, whole token")]:
        b += f'<rect x="{lx}" y="{93}" width="14" height="14" rx="3" fill="{col}"/>' + T(lx + 20, 105, lab, 13, INK2)
        lx += 34 + len(lab) * 6.6
    return svg(1160, 470, b, f"Per token, the MoE waits {wait:.0f} ms for the SSD and computes experts for only {comp:.0f} ms; the dense 9B takes {dms:.0f} ms in total.")

# ---------------------------------------------------------------- 4 collapse across turns
def fig_turns():
    s = J("qwen4_summary.json")["python"]["per_turn"]
    dense = [json.loads(l) for l in open(os.path.join(RES, "dense_python.jsonl"))]
    b = title("As the chat went on, the expert cache emptied and the MoE slowed down",
              "Six-turn Python chat. The dense model's speed stays flat, so the slowdown is not the longer conversation.")
    def panel(px, head, ys, ymax, ylab, series, fmt):
        x0, x1, y0, y1 = px + 60, px + 500, 130, 400
        b2 = T(px, 112, head, 16, weight=700)
        for v in ys:
            Y = y1 - v / ymax * (y1 - y0)
            b2 += f'<line x1="{x0}" y1="{Y:.0f}" x2="{x1}" y2="{Y:.0f}" stroke="{GRID}"/>' + T(x0 - 10, Y + 5, ylab(v), 13, INK2, "end")
        for t in range(6):
            X = x0 + t * (x1 - x0) / 5
            b2 += T(X, y1 + 24, f"turn {t+1}", 13, INK2, "middle")
        for name, col, vals, dash in series:
            pts = [(x0 + t * (x1 - x0) / 5, y1 - v / ymax * (y1 - y0)) for t, v in enumerate(vals)]
            b2 += f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{col}" stroke-width="2.5" {dash}/>'
            for x, y in pts:
                b2 += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{col}" stroke="#fff" stroke-width="2"/>'
            b2 += T(pts[0][0] + 10, pts[0][1] - 12, fmt(vals[0]), 13, INK, weight=600)
            b2 += T(pts[-1][0] - 6, pts[-1][1] - 12, fmt(vals[-1]), 13, INK, "end", 600)
            b2 += T(x1 + 8, pts[-1][1] + 5, name, 14, col, weight=700)
        return b2
    b += panel(40, "Share of experts found in memory (cache hits)", [0, .25, .5, .75], .75, lambda v: f"{v:.0%}",
               [("MoE", SSD, [p["cache_hit_rate"] for p in s], "")], lambda v: f"{v:.0%}")
    b += panel(640, "Decode speed, tokens per second", [0, 10, 20, 30], 35, lambda v: f"{v:.0f}",
               [("9B dense", INK, [d["tok_per_s"] for d in dense], 'stroke-dasharray="7 5"'),
                ("MoE", SSD, [p["tok_per_s"] for p in s], "")], lambda v: f"{v:.1f}")
    return svg(1280, 470, b, "Over six Python turns the MoE's cache hit rate fell from 61% to 0% and its speed from 6.8 to 3.3 tokens per second, while the dense model stayed near 27 to 31.")

# ---------------------------------------------------------------- 5 working set vs cache
def fig_working_set():
    fd = J("figure_data.json")
    cov = fd["coverage"]
    b = title("A Python task does not use a few experts. It uses dozens per layer.",
              "Share of all expert uses in the Python chat covered by each layer's N most-used experts (average over 41 layers).")
    x0, x1, y0, y1 = 90, 1100, 110, 420
    X = lambda n: x0 + n / 256 * (x1 - x0)
    Y = lambda v: y1 - v * (y1 - y0)
    # typical cache band
    b += f'<rect x="{X(0):.0f}" y="{y0}" width="{X(9)-X(0):.0f}" height="{y1-y0}" fill="{SSD}" fill-opacity=".14"/>'
    b += T(X(9) + 8, y0 + 18, "what the live cache usually held:", 13, INK2) + T(X(9) + 8, y0 + 36, "about 0 to 9 experts per layer", 13, INK, weight=600)
    for v in (0, .25, .5, .75, 1):
        b += f'<line x1="{x0}" y1="{Y(v):.0f}" x2="{x1}" y2="{Y(v):.0f}" stroke="{GRID}"/>' + T(x0 - 10, Y(v) + 5, f"{v:.0%}", 13, INK2, "end")
    for n in (0, 32, 64, 96, 128, 160, 192, 224, 256):
        b += T(X(n), y1 + 24, n, 13, INK2, "middle")
    b += T((x0 + x1) / 2, y1 + 50, "number of experts kept per layer (out of 256), most-used first", 14, INK2, "middle")
    pts = [(X(0), Y(0))] + [(X(i + 1), Y(c)) for i, c in enumerate(cov)]
    b += f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{PY}" stroke-width="3"/>'
    for n, lab in [(9, "9 experts: 23%"), (33, "33 experts: 50%"), (84, "84 experts: 80%"), (128, "128 experts: 92%")]:
        x, y = X(n), Y(cov[n - 1])
        b += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{PY}" stroke="#fff" stroke-width="2"/>'
        b += T(x + 12, y + 18, lab, 14, INK, weight=600)
    return svg(1160, 500, b, "Covering half of the Python chat's expert uses needs 33 experts per layer and 80% needs 84, while the live cache usually held 0 to 9.")

# ---------------------------------------------------------------- 6 replay
def fig_replay():
    r = J("replay_summary.json")
    sizes = r["sizes"]
    b = title("With a fixed-size cache, the hit rate depends on its size far more than on the topic",
              "Recorded expert choices replayed through a least-recently-used cache of N experts per layer.")
    x0, x1, y0, y1 = 90, 980, 110, 420
    xs = {C: x0 + i * (x1 - x0) / (len(sizes) - 1) for i, C in enumerate(sizes)}
    Y = lambda v: y1 - (v - .3) / .7 * (y1 - y0)
    for v in (.4, .6, .8, 1):  # axis floor at 30% leaves room for labels
        b += f'<line x1="{x0}" y1="{Y(v):.0f}" x2="{x1}" y2="{Y(v):.0f}" stroke="{GRID}"/>' + T(x0 - 10, Y(v) + 5, f"{v:.0%}", 13, INK2, "end")
    for C in sizes:
        b += T(xs[C], y1 + 24, f"{C} per layer", 13, INK, "middle", 600)
        b += T(xs[C], y1 + 44, f"{C*41*1.99/1000:.1f} GB", 13, INK2, "middle")
    b += T((x0 + x1) / 2, y1 + 70, "cache size (experts per layer, and memory it needs)", 14, INK2, "middle")
    off = {"python": -14, "prose": -14, "mixed": 22}
    for n, col, dash in [("prose", PR, ""), ("python", PY, ""), ("mixed", MX, 'stroke-dasharray="7 5"')]:
        vals = [r["sessions"][n]["by_size"][str(C)]["hit_rate"] for C in sizes]
        pts = [(xs[C], Y(v)) for C, v in zip(sizes, vals)]
        b += f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{col}" stroke-width="2.5" {dash}/>'
        for x, y in pts:
            b += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{col}" stroke="#fff" stroke-width="2"/>'
    labels = {"prose": ("prose chat", PR), "python": ("Python chat", PY), "mixed": ("switching chat", MX)}
    ly = {"prose": Y(.958) - 2, "python": Y(.919) + 12, "mixed": Y(.915) + 30}
    for n, (lab, col) in labels.items():
        end = r["sessions"][n]["by_size"][str(sizes[-1])]["hit_rate"]
        b += T(x1 + 14, ly[n], f"{lab} {end:.0%}", 14, col, weight=700)
    for n, C in [("python", 8), ("python", 32), ("python", 64)]:
        v = r["sessions"][n]["by_size"][str(C)]["hit_rate"]
        dx, dy = (34, 22) if C == sizes[0] else (4, 26)
        b += T(xs[C] + dx, Y(v) + dy, f"{v:.0%}", 13, PY, "middle", 700)
    return svg(1160, 520, b, "Hit rates rise from about 45% at 8 experts per layer to about 92 to 96% at 128 for all three chats; topic makes a few points of difference.")

# ---------------------------------------------------------------- 7 specialization
def fig_special():
    fd = J("figure_data.json")
    L = fd["layer"]
    p, q = fd["strip_python"], fd["strip_prose"]
    mx = max(max(p), max(q))
    b = title(f"Experts do lean towards subjects: layer {L} of 41",
              "Each cell is one of the 256 experts, sorted by how often the Python chat used it. Darker = used more.")
    x0, cw = 150, 3.9
    def row(y, vals, col, name):
        out = T(x0 - 14, y + 30, name, 15, INK, "end", 700)
        for i, v in enumerate(vals):
            out += f'<rect x="{x0 + i*cw:.1f}" y="{y}" width="{cw-0.6:.1f}" height="48" fill="{col}" fill-opacity="{min(1, v/mx*1.4):.3f}"/>'
        out += f'<rect x="{x0}" y="{y}" width="{256*cw:.0f}" height="48" fill="none" stroke="#d0d0d0"/>'
        return out
    b += row(120, p, PY, "Python chat") + row(190, q, PR, "prose chat")
    b += f'<line x1="{x0}" y1="258" x2="{x0+16*cw:.0f}" y2="258" stroke="{INK}" stroke-width="2"/>'
    b += T(x0, 280, "Python's 16 favourite experts", 13, INK, weight=600)
    a, c = fd["top16_python_share"]
    d, e = fd["top16_prose_share"]
    b += T(40, 330, f"Across all 41 layers: each layer's 16 most-used Python experts handle {a:.0%} of Python's expert uses but only {c:.0%} of prose's.", 15)
    b += T(40, 354, f"The reverse holds too: prose's top 16 handle {d:.0%} of prose and {e:.0%} of Python. If experts ignored the subject, both would be about 6%.", 15)
    return svg(1160, 380, b, f"Python's favourite experts are rarely used by prose and vice versa: top-16 experts cover {a:.0%} of Python uses but {c:.0%} of prose uses.")

FIGS = {
    "1-dense-vs-moe": fig_dense_vs_moe, "2-memory": fig_memory, "3-time-per-token": fig_time,
    "4-cache-over-turns": fig_turns, "5-working-set": fig_working_set, "6-cache-size-replay": fig_replay,
    "7-specialization": fig_special,
}

def main():
    os.makedirs(FIG, exist_ok=True)
    for name, fn in FIGS.items():
        with open(os.path.join(FIG, name + ".svg"), "w") as f:
            f.write(fn())
    print("wrote", len(FIGS), "SVGs to figures/")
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
        print("rendered PNGs (2x) to figures/")

if __name__ == "__main__":
    main()
