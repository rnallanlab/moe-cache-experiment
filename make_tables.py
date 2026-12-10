"""Render every table in a built article page as its own PNG, for places that don't display tables well.

Run after build_article.py:
      uv run --with pillow python3 -I make_tables.py            (article 1 -> figures/)
      uv run --with pillow python3 -I make_tables.py memory     (article 2 -> figures/memory/)
Writes table-N-<name>.png (and key-measurements.png if the page has the callout) at 2x scale, cropped.
"""
import os, re, subprocess, sys, tempfile
from PIL import Image, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = {
    "main": (os.path.join(HERE, "build", "1-moe-on-a-16gb-mac.html"), os.path.join(HERE, "figures"),
             ["setup", "storage-tiers", "memory-use", "models", "python-turns", "replay", "same-prompts", "summary"]),
    "memory": (os.path.join(HERE, "build", "2-where-every-byte-lives.html"), os.path.join(HERE, "figures", "memory"),
               ["setup", "model-parts", "fixed-weights", "mac-memory-parts", "speeds", "placement", "timeline", "more-memory"]),
}
PAGE, FIG, NAMES = PAGES[sys.argv[1] if len(sys.argv) > 1 else "main"]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
WIDTH = 900
WIDE = {"table-7-timeline": 1300}   # tables with many numeric columns get a wider canvas

page = open(PAGE, encoding="utf-8").read()
style = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
head_links = "\n".join(re.findall(r"<link[^>]+>", page))
tables = re.findall(r"<table>.*?</table>", page, re.S)
assert len(tables) == len(NAMES), f"expected {len(NAMES)} tables, found {len(tables)}"
callout = re.search(r'<aside class="callout">.*?</aside>', page, re.S)
items = [(f"table-{i}-{n}", t) for i, (n, t) in enumerate(zip(NAMES, tables), 1)]
if callout:
    items.append(("key-measurements", callout.group(0)))

extra = """
body{margin:0;padding:24px 28px;background:#fff}
.wrap{width:%dpx}
.callout{margin:0}
table{width:100%%}
""" % (WIDTH - 56)

tmp = tempfile.mkdtemp()
for name, tbl in items:
    width = WIDE.get(name, WIDTH) if "2-where-every-byte-lives" in PAGE else WIDTH
    css = extra.replace(f"width:{WIDTH - 56}px", f"width:{width - 56}px")
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">{head_links}
<style>{style}{css}</style></head><body><div class="wrap">{tbl}</div></body></html>"""
    src = os.path.join(tmp, f"{name}.html")
    open(src, "w", encoding="utf-8").write(html)
    out = os.path.join(FIG, f"{name}.png")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=2", "--virtual-time-budget=3000",
                    f"--window-size={width},1400", f"--screenshot={out}", "file://" + src],
                   check=True, capture_output=True)
    im = Image.open(out).convert("RGB")
    diff = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255)))
    l, t, r, b = diff.getbbox()
    pad = 40
    im.crop((max(0, l - pad), max(0, t - pad), min(im.width, r + pad), min(im.height, b + pad))).save(out)
    print("wrote", os.path.relpath(out, HERE))
