#!/usr/bin/env python3
"""Build a reading page (build/<name>.html) from an article in articles/, inlining figures/*.svg.

Run:  uv run --with markdown python3 build_article.py                 (all articles)
      uv run --with markdown python3 build_article.py articles/X.md   (one article)
Add --pdf to also print each page to articles/<name>.pdf with headless Chrome.
"""
import glob, os, re, subprocess, sys
import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SEARCH = {
    "1-moe-on-a-16gb-mac": "A long-form explainer with charts on how mixture-of-experts language models behave when they do not fit in memory. It walks through how experts and routing work, then presents a measured experiment comparing a 35B MoE model and a 9B dense model on a 16 GB Mac, with diagrams, data tables and limitations.",
    "2-where-every-byte-lives": "A long-form explainer with diagrams on how a 35 GB mixture-of-experts language model is laid out, how a 16 GB Mac divides its memory between locked memory, app memory, file cache and the SSD, and where each part of the model sat during a measured 24-minute run.",
}


def build(SRC, pdf=False):
    SRCDIR = os.path.dirname(SRC)
    name = os.path.splitext(os.path.basename(SRC))[0]
    md = open(SRC).read()
    search = SEARCH.get(name, "A long-form technical article with diagrams and data tables.")
    title_line, body_md = md.split("\n", 1)
    title = title_line.lstrip("# ").strip()
    html = markdown.markdown(body_md, extensions=["tables"])

    def inline(m):
        alt, src = m.group(1), m.group(2)
        svg = open(os.path.normpath(os.path.join(SRCDIR, src)).replace(".png", ".svg")).read()
        return f'<figure>{svg}<figcaption>{alt}</figcaption></figure>'

    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>', inline, html)
    # lead paragraph (first <p><em>…</em></p>) becomes the dek
    html = re.sub(r'^\s*<p><em>(.*?)</em></p>', r'<p class="dek">\1</p>', html, count=1, flags=re.S)
    # "Key measurements at a glance": heading + list become a blue callout box
    html = re.sub(r'<h2>Key measurements at a glance</h2>\s*(<ul>.*?</ul>)',
                  r'<aside class="callout"><p class="callout-label">Key measurements at a glance</p>\1</aside>',
                  html, count=1, flags=re.S)
    # right-align numeric table cells handled by markdown's align attrs; wrap tables for phones
    # drop header rows that are entirely empty (key/value tables)
    html = re.sub(r"<thead>\s*<tr>\s*(?:<th[^>]*>\s*</th>\s*)+</tr>\s*</thead>", "", html)
    html = html.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")

    page = f"""<!DOCTYPE html>
    <html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="color-scheme" content="light">
    <title>{title}</title>
    <meta name="claude:search" content="{search}">
    <link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap" rel="stylesheet">
    <style>
    /* VOICE: a careful technical long-read, calm and exact.
       IDEA: an engineering notebook turned essay: prose column, wide figures that carry the argument.
       PICTURE: the seven measured figures, set wider than the text, on white plates.
       COLOUR and TYPE: white page, near-black ink, SSD orange and Python blue come from the charts; Inter headings, Source Serif body.
       LAYOUT: one 680px reading column, figures and tables break out to 980px, stacked on phones. */
    :root{{color-scheme:light;--bg:#ffffff;--ink:#191919;--ink2:#5c5c5c;--rule:#e4e4e4;--plate:#ffffff;--accent:#f47230}}
    html,body,:root,:root[data-theme]{{color-scheme:light !important;background:#ffffff !important;color:#191919}}
    *{{box-sizing:border-box;min-width:0}}
    body{{margin:0;background:var(--bg);color:var(--ink);font:18px/1.65 'Source Serif 4',Georgia,serif;overflow-x:clip}}
    main{{max-width:980px;margin:0 auto;padding:clamp(28px,5vw,72px) max(5vw,18px) 96px}}
    main>*{{max-width:680px;margin-inline:auto}}
    main>figure,main>.scroll{{max-width:980px}}
    h1,h2,h3{{font-family:Inter,system-ui,sans-serif;letter-spacing:-.01em;text-wrap:balance}}
    h1{{font-size:clamp(32px,5.2vw,48px);line-height:1.06;font-weight:800;margin:0 auto 18px}}
    h3{{font-size:20px;margin:36px auto 10px;font-weight:700}}
    .dek{{font-size:21px;line-height:1.5;color:var(--ink2);margin-bottom:40px}}
    h2{{font-size:26px;line-height:1.2;font-weight:700;margin:56px auto 14px;padding-top:22px;border-top:1px solid var(--rule)}}
    p,li{{margin-top:0}} li{{margin-bottom:8px}}
    strong{{font-weight:600}}
    td .sub{{display:block;font-size:12px;line-height:1.3;color:var(--ink2);margin-top:3px;white-space:normal}}
    .callout{{margin:40px auto;padding:22px 26px 10px;background:#f6f8fb;border:1px solid #dfe5ee;border-left:5px solid #1f3f8f;border-radius:2px}}
    .callout-label{{font:700 14px/1.2 Inter,system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase;color:#1f3f8f;margin:0 0 12px}}
    .callout ul{{margin:0 0 12px;padding-left:20px}}.callout li{{margin:0 0 10px}}
    blockquote{{margin:24px auto;padding:4px 0 4px 20px;border-left:3px solid var(--accent);font-style:italic;color:var(--ink)}}
    code{{font:15px/1.4 ui-monospace,Menlo,monospace;background:#f2f2f2;padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}}
    figure{{margin:36px auto 40px;padding:0}}
    figure svg{{display:block;width:100%;height:auto;background:var(--plate);border-radius:10px;border:1px solid var(--rule)}}
    figcaption{{font:14px/1.5 Inter,system-ui,sans-serif;color:var(--ink2);margin-top:10px;max-width:680px}}
    .scroll{{overflow-x:auto;margin:24px auto 32px}}
    table{{border-collapse:collapse;width:100%;font:15px/1.4 Inter,system-ui,sans-serif;font-variant-numeric:tabular-nums}}
    th,td{{padding:9px 12px;border-bottom:1px solid var(--rule);white-space:nowrap;text-align:left}}
    th{{font-weight:600;border-bottom:2px solid var(--ink)}}
    td[style*="right"],th[style*="right"]{{text-align:right}}
    td:not([style*="right"]){{white-space:normal}}
    td:first-child{{white-space:normal;min-width:9em}}
    @media print{{figure,table,tr,.callout{{break-inside:avoid}}h2,h3{{break-after:avoid}}}}
    @media(max-width:600px){{body{{font-size:17px}}.dek{{font-size:19px}}h2{{font-size:22px}}table{{font-size:13px}}th,td{{padding:7px 8px}}}}
    </style></head><body><main>
    <h1>{title}</h1>
    {html}
    </main></body></html>"""
    os.makedirs(BUILD, exist_ok=True)
    out = os.path.join(BUILD, name + ".html")
    open(out, "w").write(page)
    print("wrote", os.path.relpath(out, HERE), len(page) // 1024, "KB")
    if pdf:
        dst = os.path.join(SRCDIR, name + ".pdf")
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=5000",
                        f"--print-to-pdf={dst}", "file://" + out], check=True, capture_output=True)
        print("wrote", os.path.relpath(dst, HERE))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    srcs = [os.path.abspath(a) for a in args] or sorted(glob.glob(os.path.join(HERE, "articles", "*.md")))
    for src in srcs:
        build(src, pdf="--pdf" in sys.argv)
