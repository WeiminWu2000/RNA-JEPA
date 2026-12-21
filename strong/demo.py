"""Build an offline comparison using the original fixed gallery of 12 RNAs."""

import json
from pathlib import Path
from playwright.sync_api import sync_playwright
from .benchmark import ROOT, read, digest
from rna_jepa.metrics import metrics

OUT = ROOT / "context"


def collect(mode):
    folder = OUT / mode
    m = read(folder / "metrics.json")
    selection = read(folder / "selection.json")
    rows = [
        r
        for r in read("raw/test.json")
        if 70 <= len(r["s"]) <= 120 and any(j - i >= 30 for i, j in r["p"])
    ][:12]
    gallery = [dict(id=r["id"], s=r["s"], R=dict(pairs=r["p"])) for r in rows]
    for arm in "BC":
        use_base = not mode and arm == "B"
        src = ROOT if use_base else folder
        d = read(src / f"42{arm}.predictions.json")
        assert d["lock"] == (selection["previous"] if use_base else digest(selection))
        for r in gallery:
            v = d["pred"][r["id"]]
            assert list(metrics(v["pairs"], r["R"]["pairs"])) == v["metrics"]
            r[arm] = dict(pairs=v["pairs"], metrics=v["metrics"])
    runs = {k: dict(f1=v["full_exact"][0]) for k, v in m["runs"].items()}
    deltas = [
        dict(seed=s, delta=100 * (runs[f"{s}C"]["f1"] - runs[f"{s}B"]["f1"]))
        for s in (17, 42, 73)
    ]
    diff = (m["calibrated"] if mode else m)["exact"]
    mean = diff["delta_points"]
    assert abs(mean - sum(d["delta"] for d in deltas) / 3) < 1e-10
    return dict(
        metrics=dict(
            n=m["n"],
            runs=runs,
            percentage_points=deltas,
            mean=dict(delta=mean),
            ci=diff["conditional_CI"],
        ),
        gallery=gallery,
    )


def main():
    data = [collect(k) for k in ("", "single", "ablation")]
    page = Path("rna_jepa/demo.html").read_text()
    page = page.replace("bpRNA-spot-0 · TS0", "Exploratory · Full bpRNA-TS0")
    page = page.replace(
        "Follow an arc between two letters. Find the same pair as a dot below.",
        "Change the number of templates available at inference. Both models trained with up to 12.",
    )
    page = page.replace(
        '<section class="panel">',
        """<section class="panel">
<div class="controls"><label class="eyebrow">Templates at inference<select id="mode"><option value="0">Up to 12 · primary</option><option value="1">One · ablation</option><option value="2">None · ablation</option></select></label><div id="summary" style="font-variant-numeric:tabular-nums"></div></div>""",
        1,
    )
    page = page.replace(
        "const data=__DATA__,",
        "const scenarios=__DATA__; let data=scenarios[0]; const ",
    )
    page = page.replace(
        "function plot(){",
        """function plot(){
 const s=data.metrics;
 const avg=a=>s.percentage_points.reduce((t,x)=>t+s.runs[x.seed+a].f1,0)*100/3;
 $('summary').textContent='Mean exact F1 · B '+fmt(avg('B'))+'%   /   C '+fmt(avg('C'))+'%';
 """,
    ).replace(
        "+' points';", "+' points · 95% interval ['+s.ci.map(signed).join(', ')+']';"
    )
    page = page.replace(
        "$('gallery').onchange=load;",
        "$('gallery').onchange=load; $('mode').onchange=()=>{data=scenarios[+$('mode').value];plot();load()};",
    )
    page = page.replace(
        "<footer>",
        "<footer>Thresholds were calibrated on validation for each setting. Intervals resample molecules with seeds held fixed. The two ablations reuse the same checkpoints and test set. ",
    )
    path = OUT / "index.html"
    path.write_text(page.replace("__DATA__", json.dumps(data).replace("<", "\\u003c")))
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for w in (390, 1366):
            p = browser.new_page(
                viewport=dict(width=w, height=900),
                offline=True,
                is_mobile=w == 390,
                has_touch=w == 390,
            )
            errors = []
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.goto(path.resolve().as_uri())
            for k, d in enumerate(data):
                p.select_option("#mode", str(k))
                assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
                assert f"{d['metrics']['mean']['delta']:+.2f}" in p.inner_text("#mean")
                for idx, r in enumerate(d["gallery"]):
                    p.select_option("#gallery", str(idx))
                    for arm in "BCR":
                        p.click(f"[data-v={arm}]")
                        assert p.locator("#map circle").count() == len(r[arm]["pairs"])
                assert not errors, errors
            print("Verified all three settings and 12 examples at width", w)
        browser.close()


if __name__ == "__main__":
    main()
