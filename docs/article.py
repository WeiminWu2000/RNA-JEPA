"""Render blog.md to an offline article. The optional local demo embeds real sequences."""

import argparse
import base64
import html
from pathlib import Path
from markdown_it import MarkdownIt

root = Path(__file__).resolve().parents[1]
args = argparse.ArgumentParser(description=__doc__)
args.add_argument("--demo", type=Path)
args.add_argument("--output", type=Path, default=root / "article.html")
opts = args.parse_args()
body = MarkdownIt().enable("table").render((root / "blog.md").read_text())
for filename, mime in (
    ("method.png", "png"),
    ("effect.svg", "svg+xml"),
    ("baselines.svg", "svg+xml"),
):
    data = base64.b64encode((root / "docs" / filename).read_bytes()).decode()
    body = body.replace("docs/" + filename, "data:image/" + mime + ";base64," + data)
body = body.replace("<table>", '<div class="table" tabindex="0"><table>').replace(
    "</table>", "</table></div>"
)
if opts.demo:
    demo = opts.demo.read_text()
    assert "bpRNA_CRW_15573" in demo and 'id="mode"' in demo
    demo = demo.replace(
        "</style>",
        "header{display:none}body{background:#fff}main{padding:8px}.intro{margin:12px 0}h1{font-size:36px}</style>",
    )
    example = (
        '<div class="example"><iframe title="Interactive base pairs and contact map" srcdoc="'
        + html.escape(demo, quote=True)
        + '"></iframe></div>'
    )
    body = body.replace(
        "<h2>What the gain means</h2>", example + "<h2>What the gain means</h2>"
    )
body = body.replace("<p>Remember U1", '<p id="example">Remember U1')
page = (
    """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When does masking help RNA pairing? · RNA-JEPA</title>
<style>
*{box-sizing:border-box}body{color:#143635;background:#fffefa;margin:0;font:21px/1.64 Georgia,serif}
main{width:min(760px,90vw);margin:auto;padding:42px 0 75px}
header,footer{font:600 13px/1.5 Arial,sans-serif;letter-spacing:.09em;display:flex;justify-content:space-between;gap:8px;color:#086c64}
header{border-bottom:1px solid #b0c7c2;padding-bottom:20px}
h1{font-size:clamp(43px,6.25vw,78px);line-height:1.03;letter-spacing:-.045em;margin:.72em 0 .44em}
h2{font-size:clamp(29px,4vw,39px);letter-spacing:-.035em;margin:1.45em 0 .3em;line-height:1.2}
h1+p{font-size:1.16em;line-height:1.49}p{margin:.94em 0}a,strong{color:#006c60}a{text-underline-offset:3px}
img{display:block;width:100%;margin:36px auto}code{font-size:.82em}
.table{overflow:auto;margin:32px 0}table{width:100%;font:16px/1.45 Arial,sans-serif;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:14px 10px;text-align:right;border-bottom:1px solid #cbd9d7}th{background:#143f3c;color:white}th:first-child,td:first-child{text-align:left}
.example{width:min(1150px,96vw);position:relative;left:50%;transform:translateX(-50%);margin:32px 0}
iframe{width:100%;background:white;border:1px solid #bfd4ce;border-radius:14px;height:1160px}
footer{margin-top:56px;padding-top:20px;border-top:1px solid #b0c7c2}
@media(max-width:850px){body{font-size:18px}main{padding-top:25px}header,footer{font-size:11px}th,td{font-size:13px;padding:9px 5px}iframe{height:1670px}}
</style></head><body><main><header><span>RNA-JEPA</span><a href="#example">PAIR EXAMPLE ↓</a></header>"""
    + body
    + """<footer>RNA-JEPA &nbsp; / &nbsp; bpRNA-TS0 &nbsp; / &nbsp; THREE MATCHED SEEDS</footer></main>
<script>const f=document.querySelector('iframe');if(f){const fit=()=>{f.style.height=f.contentDocument.body.offsetHeight+28+'px'};f.addEventListener('load',()=>{fit();new ResizeObserver(fit).observe(f.contentDocument.body)});window.addEventListener('resize',fit);}</script></body></html>"""
)
opts.output.write_text(page)
