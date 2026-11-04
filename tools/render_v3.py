"""Render the v3 post: src/v3.html + data/v3/numbers.json + tools/refs.json -> v3/index.html.

    python tools/build_v3.py --src ../kwtfs-public   # numbers and figures
    python tools/render_v3.py

Same placeholders and the same fact check as tools/render.py.
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render  # noqa: E402  pylint: disable=g-import-not-at-top

ROOT = render.ROOT
URL = render.SITE_URL + "v3/"
TITLE = "Knowing When to Think, at 8B"
LEDE = ("The fast-or-slow recipe from the first post, repeated on Qwen3-8B with three seeds per arm. Labels shift "
        "with model size, the regret reward stays stable, and it teaches a rule that transfers: reason when a "
        "question is harder than it looks.")

SHELL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{lede}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{lede}">
<meta property="og:image" content="{site}img/v3-seeds-light.png">
<link rel="stylesheet" href="../style.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
</head>
<body>
<header class="masthead"><div class="inner"><span>Independent research · test-time compute · <a href="../">part 1</a></span>
<button class="theme-toggle" type="button">Light / dark</button></div></header>
<div class="title-block">
<h1>{title}</h1>
<p class="lede">{lede}</p>
</div>
<div class="byline">
<div><b>Author</b>Tinevimbo Musingadi</div>
<div><b>Published</b>November 2026</div>
<div><b>Code</b><a href="https://github.com/TinevimboMusingadi/kwtfs-public/tree/v3">kwtfs-public (v3)</a></div>
<div><b>Model</b>Qwen3-8B + LoRA, trained with Tunix on spot TPU v6e</div>
</div>
<div class="layout">
<nav class="toc"><b>Contents</b>
{toc}
</nav>
<article>
{body}
</article>
</div>
<footer>{title} · Tinevimbo Musingadi · 2026. Every result on this page is generated from the experiment outputs by <code>tools/build_v3.py</code> and filled in by <code>tools/render_v3.py</code>.</footer>
<script src="../js/common.js"></script>
</body>
</html>
"""


def main():
  numbers = json.loads((ROOT / "data" / "v3" / "numbers.json").read_text(encoding="utf-8"))
  refs = json.loads((ROOT / "tools" / "refs.json").read_text(encoding="utf-8"))
  src = (ROOT / "src" / "v3.html").read_text(encoding="utf-8")
  body, order = render.render_body(src, numbers, refs)
  page = SHELL.format(site=render.SITE_URL, title=TITLE, lede=LEDE, toc=render.toc(body), body=body)
  out = ROOT / "v3" / "index.html"
  out.parent.mkdir(exist_ok=True)
  out.write_text(page, encoding="utf-8")
  print(f"v3/index.html: {len(page):,} chars, {len(order)} references cited")


if __name__ == "__main__":
  main()
