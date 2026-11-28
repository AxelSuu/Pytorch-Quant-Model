"""Build the GitHub Pages site from the committed benchmark reports.

Stdlib only, so the Pages workflow needs no project install:

    python scripts/build_site.py            # writes site/index.html
"""

from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/AxelSuu/PyQuant"
NAMES = {
    "historical": "Historical quantiles",
    "ewma_fhs": "EWMA volatility (FHS)",
    "chronos2": "Chronos-2 zero-shot",
    "chronos2_market": "Chronos-2 + SPY, VIX",
    "tft": "TFT (this project)",
}
DESCRIPTIONS = {
    "historical": "Empirical quantiles of the trailing 252 daily returns.",
    "ewma_fhs": "RiskMetrics EWMA volatility (λ = 0.94) times empirical standardized "
    "shocks. The reference every score is measured against.",
    "chronos2": "Amazon's Chronos-2 foundation model, zero-shot on 512 days of returns. "
    "Never trained on these symbols.",
    "chronos2_market": "Chronos-2 with SPY returns and VIX as past covariates.",
    "tft": "Temporal Fusion Transformer on prices, technicals, macro and sector features. "
    "Log-return target, refit every 50 days on purged, embargoed history.",
}


def esc(x: object) -> str:
    return html.escape(str(x))


def pct(x: float, digits: int = 1) -> str:
    v = round(x * 100, digits)
    return f"{'+' if v > 0 else ''}{v:.{digits}f}%"


def name(model: str) -> str:
    return NAMES.get(model, model)


def nice_step(span: float) -> float:
    for step in (0.0025, 0.005, 0.01, 0.02, 0.05):
        if span / step <= 8:
            return step
    return 0.1


def forest(report: dict, chart_id: str) -> str:
    """Point estimate and 95% interval per model, zero = the reference."""
    ref = report["reference"]
    rows = [p for p in report["pooled"] if p["model"] != ref]
    lo = min(min(p["crps_skill_ci"][0] for p in rows), 0.0)
    hi = max(max(p["crps_skill_ci"][1] for p in rows), 0.0)
    pad = (hi - lo) * 0.12 or 0.005
    step = nice_step(hi - lo + 2 * pad)
    lo = step * ((lo - pad) // step)
    hi = step * -((-(hi + pad)) // step)

    label_w, plot_w, row_h, top, bottom = 200, 420, 40, 12, 44
    width = label_w + plot_w + 24
    height = top + row_h * len(rows) + bottom

    def x(v: float) -> float:
        return label_w + (v - lo) / (hi - lo) * plot_w

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="{chart_id}-t" '
        f'class="forest" id="{chart_id}">'
    ]
    ticks, t = [], lo
    while t <= hi + 1e-12:
        ticks.append(t)
        t += step
    for t in ticks:
        parts.append(
            f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" '
            f'y2="{height - bottom}" class="grid"/>'
            f'<text x="{x(t):.1f}" y="{height - bottom + 18}" class="tick">'
            f"{esc(pct(t, 2 if step < 0.005 else 1))}</text>"
        )
    parts.append(
        f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top - 4}" y2="{height - bottom}" '
        f'class="zero"/>'
        f'<text x="{x(0):.1f}" y="{height - 6}" class="axis-label">'
        f"worse   ←   CRPS skill vs {esc(name(ref))}   →   better</text>"
    )
    for i, p in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        a, b = p["crps_skill_ci"]
        tip = (
            f"{name(p['model'])}|Skill {pct(p['crps_skill'], 2)}"
            f"|95% CI [{pct(a, 2)}, {pct(b, 2)}]"
            f"|Better on {p['n_better']}, worse on {p['n_worse']} of {p['n_symbols']}"
            f"|80% band covered {p['coverage']:.1%}"
        )
        cls = "row own" if p["model"] == "tft" else "row"
        parts.append(
            f'<g class="{cls}" data-tip="{esc(tip)}" tabindex="0">'
            f'<rect x="0" y="{cy - row_h / 2:.1f}" width="{width}" height="{row_h}" '
            f'class="hit"/>'
            f'<text x="{label_w - 14}" y="{cy + 4:.1f}" class="row-label">'
            f"{esc(name(p['model']))}</text>"
            f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" class="ci"/>'
            f'<circle cx="{x(p["crps_skill"]):.1f}" cy="{cy:.1f}" r="5.5" class="dot"/>'
            "</g>"
        )
    parts.append("</svg>")
    return "".join(parts)


def symbol_table(report: dict) -> str:
    ref = report["reference"]
    models = [p["model"] for p in report["pooled"] if p["model"] != ref]
    cells = {(s["symbol"], s["model"]): s for s in report["per_symbol"]}
    symbols = sorted({s["symbol"] for s in report["per_symbol"]})
    scale = max(abs(s["crps_skill"]) for s in report["per_symbol"] if s["model"] != ref) or 1
    head = "".join(f"<th>{esc(name(m))}</th>" for m in models)
    body = []
    for sym in symbols:
        tds = []
        for m in models:
            c = cells.get((sym, m))
            if c is None:
                tds.append('<td class="na">n/a</td>')
                continue
            v = c["crps_skill"]
            alpha = min(1.0, abs(v) / scale) * 0.42
            tone = "pos" if v > 0 else "neg"
            mark = {"better": " ▲", "worse": " ▼"}.get(c["verdict"], "")
            sig = " sig" if mark else ""
            lo, hi = c["crps_skill_ci"]
            tds.append(
                f'<td class="{tone}{sig}" style="--a:{alpha:.3f}" '
                f'title="95% CI [{pct(lo, 2)}, {pct(hi, 2)}]">{esc(pct(v))}{mark}</td>'
            )
        body.append(f'<tr><th scope="row">{esc(sym)}</th>{"".join(tds)}</tr>')
    return (
        f'<div class="table-wrap"><table class="grid-table"><thead><tr><th>Symbol</th>'
        f"{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def pooled_table(report: dict) -> str:
    ref = report["reference"]
    rows = []
    for p in report["pooled"]:
        a, b = p["crps_skill_ci"]
        ci = "reference" if p["model"] == ref else f"[{pct(a)}, {pct(b)}]"
        rows.append(
            f"<tr><th scope='row'>{esc(name(p['model']))}</th><td>{esc(pct(p['crps_skill']))}"
            f"</td><td>{esc(ci)}</td><td>{p['n_better']} / {p['n_worse']} / {p['n_symbols']}"
            f"</td><td>{p['coverage']:.1%}</td></tr>"
        )
    return (
        "<div class='table-wrap'><table class='num-table'><thead><tr><th>Model</th>"
        "<th>Skill</th><th>95% CI</th><th>Better / worse / symbols</th>"
        f"<th>80% band coverage</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def model_stats(report: dict, model: str) -> dict:
    rows = [s for s in report["per_symbol"] if s["model"] == model]
    if not rows:
        return {}
    secs = [s["seconds"] for s in rows if s["seconds"] == s["seconds"]]
    return {
        "minutes": sum(secs) / len(secs) / 60 if secs else float("nan"),
        "directional": sum(s["directional_accuracy"] for s in rows) / len(rows),
    }


def verdict(report: dict) -> tuple[str, str]:
    ref = report["reference"]
    winners = [p for p in report["pooled"] if p["model"] != ref and p["crps_skill_ci"][0] > 0]
    if winners:
        best = max(winners, key=lambda p: p["crps_skill"])
        return "Yes", f"{name(best['model'])} beats {name(ref)} by {pct(best['crps_skill'])}."
    return "No", f"Nothing forecasts daily returns better than {name(ref)}."


def git_sha() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


CSS = """
:root{color-scheme:light;--surface:#ffffff;--surface-2:#f6f6f4;--text:#191919;
--text-2:#5f5f5f;--rule:#e4e4e0;--grid:#ececea;--series-1:#257de0;--own:#f47230;
--pos:37,125,224;--neg:236,70,71;--code:#f1f1ee}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--surface:#191919;
--surface-2:#222221;--text:#efefef;--text-2:#a3a3a3;--rule:#333331;--grid:#2c2c2b;
--series-1:#338ced;--own:#e76624;--pos:51,140,237;--neg:235,98,99;--code:#262625}}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--text);
font:16px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:880px;margin:0 auto;padding:56px 24px 80px}
a{color:var(--series-1)}
h1{font-size:15px;letter-spacing:.08em;text-transform:uppercase;color:var(--text-2);
margin:0 0 28px;font-weight:600}
h1 a{color:inherit;text-decoration:none}
h2{font-size:22px;margin:64px 0 8px;letter-spacing:-.01em}
h3{font-size:16px;margin:28px 0 6px}
p{margin:0 0 14px}
.lede{color:var(--text-2);max-width:680px}
.question{font-size:clamp(28px,4.4vw,40px);line-height:1.15;letter-spacing:-.02em;
margin:0 0 18px;font-weight:650}
.answer{font-size:clamp(40px,7vw,64px);font-weight:750;letter-spacing:-.03em;
line-height:1;margin:0 0 12px}
.answer span{color:var(--text-2);font-weight:500;font-size:.38em;letter-spacing:0;
display:block;margin-top:14px;line-height:1.35}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;
margin:36px 0 0}
.tile{background:var(--surface-2);border-radius:10px;padding:16px 18px}
.tile .k{font-size:13px;color:var(--text-2)}
.tile .v{font-size:28px;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.tile .s{font-size:13px;color:var(--text-2)}
figure{margin:20px 0 8px}
figcaption{font-size:14px;color:var(--text-2);margin-top:6px}
.fig-scroll{overflow-x:auto}
.forest{width:100%;min-width:560px;height:auto;display:block}
.forest text{fill:var(--text);font-size:13px}
.forest .tick{fill:var(--text-2);text-anchor:middle;font-size:12px;
font-variant-numeric:tabular-nums}
.forest .axis-label{fill:var(--text-2);text-anchor:middle;font-size:12px}
.forest .row-label{text-anchor:end}
.forest .own .row-label{font-weight:650}
.forest .grid{stroke:var(--grid);stroke-width:1}
.forest .zero{stroke:var(--text-2);stroke-width:1.5;stroke-dasharray:4 4}
.forest .ci{stroke:var(--series-1);stroke-width:2;stroke-linecap:round}
.forest .dot{fill:var(--series-1);stroke:var(--surface);stroke-width:2}
.forest .own .ci{stroke:var(--own)}.forest .own .dot{fill:var(--own)}
.forest .hit{fill:transparent}
.forest .row:hover .hit,.forest .row:focus .hit{fill:var(--surface-2)}
.forest .row:focus{outline:none}
.tip{position:fixed;pointer-events:none;background:var(--text);color:var(--surface);
font-size:13px;line-height:1.45;padding:8px 10px;border-radius:6px;opacity:0;
transition:opacity .08s;max-width:280px;z-index:10}
.tip b{display:block;margin-bottom:2px}
.table-wrap{overflow-x:auto;margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid var(--rule);
white-space:nowrap}
th:first-child,td:first-child{text-align:left}
thead th{font-weight:600;color:var(--text-2);font-size:13px}
tbody th{font-weight:600}
.grid-table td{background:rgba(var(--pos),var(--a))}
.grid-table td.neg{background:rgba(var(--neg),var(--a))}
.grid-table td.sig{font-weight:700}
.grid-table td.na{color:var(--text-2);background:none}
dl.models{display:grid;grid-template-columns:200px 1fr;gap:6px 20px;margin:12px 0}
dl.models dt{font-weight:600}dl.models dd{margin:0;color:var(--text-2)}
@media (max-width:600px){dl.models{grid-template-columns:1fr}dl.models dd{margin-bottom:8px}}
pre{background:var(--code);border-radius:8px;padding:14px 16px;overflow-x:auto;
font-size:13.5px;line-height:1.55}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.hero-img{width:100%;border-radius:8px;border:1px solid var(--rule);margin-top:10px}
footer{margin-top:72px;padding-top:18px;border-top:1px solid var(--rule);
font-size:13px;color:var(--text-2)}
"""

JS = """
const tip=document.querySelector('.tip');
function show(g,x,y){const [h,...rest]=g.dataset.tip.split('|');
tip.innerHTML='<b></b>'+rest.map(()=>'<div></div>').join('');
tip.querySelector('b').textContent=h;
tip.querySelectorAll('div').forEach((d,i)=>d.textContent=rest[i]);
const w=tip.offsetWidth;tip.style.left=Math.min(x+14,innerWidth-w-8)+'px';
tip.style.top=(y+14)+'px';tip.style.opacity=1}
document.querySelectorAll('.forest .row').forEach(g=>{
g.addEventListener('mousemove',e=>show(g,e.clientX,e.clientY));
g.addEventListener('mouseleave',()=>tip.style.opacity=0);
g.addEventListener('focus',()=>{const r=g.getBoundingClientRect();show(g,r.left+r.width/2,r.top+r.height/2)});
g.addEventListener('blur',()=>tip.style.opacity=0)});
"""


def build(out_dir: Path) -> Path:
    year = json.loads((ROOT / "results/benchmark.json").read_text())
    four = json.loads((ROOT / "results/benchmark_1000.json").read_text())
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    sha = git_sha()
    word, sentence = verdict(year)
    ref = year["reference"]
    tft = next((p for p in year["pooled"] if p["model"] == "tft"), None)
    chronos = next((p for p in year["pooled"] if p["model"] == "chronos2"), None)
    t_stats, c_stats = model_stats(year, "tft"), model_stats(year, "chronos2")
    n_symbols = len({s["symbol"] for s in year["per_symbol"]})
    n_four = len({s["symbol"] for s in four["per_symbol"]})
    four_spread = max(
        abs(p["crps_skill"]) for p in four["pooled"] if p["model"] != four["reference"]
    )
    dirs = [model_stats(year, p["model"])["directional"] for p in year["pooled"]]

    tiles = []
    if tft:
        a, b = tft["crps_skill_ci"]
        tiles.append(("TFT vs EWMA", pct(tft["crps_skill"], 2), f"95% CI [{pct(a)}, {pct(b)}]"))
        ties = tft["n_symbols"] - tft["n_better"] - tft["n_worse"]
        tiles.append(
            (
                "TFT per symbol",
                f"{tft['n_worse']} worse",
                f"{tft['n_better']} better, {ties} ties of {tft['n_symbols']}",
            )
        )
    if chronos:
        a, b = chronos["crps_skill_ci"]
        tiles.append(
            ("Chronos-2 zero-shot", pct(chronos["crps_skill"], 2), f"95% CI [{pct(a)}, {pct(b)}]")
        )
    if t_stats and c_stats:
        tiles.append(
            (
                "Cost per symbol",
                f"{t_stats['minutes']:.0f} min",
                f"TFT training, vs {c_stats['minutes'] * 60:.0f} s for Chronos-2",
            )
        )
    tiles_html = "".join(
        f"<div class='tile'><div class='k'>{esc(k)}</div><div class='v'>{esc(v)}</div>"
        f"<div class='s'>{esc(s)}</div></div>"
        for k, v, s in tiles
    )
    models_html = "".join(f"<dt>{esc(name(m))}</dt><dd>{esc(DESCRIPTIONS[m])}</dd>" for m in NAMES)
    commit = f' at <a href="{REPO}/commit/{sha}"><code>{sha[:7]}</code></a>' if sha else ""

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyQuant: does a Temporal Fusion Transformer beat a volatility model?</title>
<meta name="description" content="{esc(word)}. {esc(sentence)} Benchmark of a TFT, Chronos-2 and volatility baselines on {n_symbols} large caps.">
<style>{CSS}</style></head>
<body><main>
<h1><a href="{REPO}">PyQuant</a></h1>
<p class="question">Does a Temporal Fusion Transformer forecast stock returns better than a
volatility model?</p>
<p class="answer">{esc(word)}.<span>{esc(sentence)} The TFT is slightly worse, and a
foundation model that has never seen these stocks does as well as anything trained on them.</span></p>
<div class="tiles">{tiles_html}</div>

<h2>One year, five models</h2>
<p class="lede">{n_symbols} large caps across six sectors. At each of the last
{year["per_symbol"][0]["n_origins"]} trading days ({esc(year["first_origin"])} to
{esc(year["last_origin"])}), every model forecasts deciles of each of the next
{year["horizon"]} daily log returns, using only data up to that day. Scores are paired
day by day against {esc(name(ref))}.</p>
<figure><div class="fig-scroll">{forest(year, "f-year")}</div>
<figcaption>Dot: pooled CRPS skill across symbols. Line: 95% moving-block bootstrap interval,
averaged per date so a market-wide shock counts once. Hover or focus a row for detail.</figcaption>
</figure>
{pooled_table(year)}

<h2>Four years, the cheap models</h2>
<p class="lede">The same {n_four} symbols over {four["per_symbol"][0]["n_origins"]} trading days
({esc(four["first_origin"])} to {esc(four["last_origin"])}), without the TFT. Every challenger
lands within {pct(four_spread)} of {esc(name(four["reference"]))}, and every 80% band covers
close to 80% of outcomes.</p>
<figure><div class="fig-scroll">{forest(four, "f-four")}</div></figure>
{pooled_table(four)}

<h2>Per symbol</h2>
<p class="lede">One-year CRPS skill vs {esc(name(ref))}. Blue is better, red is worse;
bold with ▲ or ▼ when the symbol's own 95% interval excludes zero.</p>
{symbol_table(year)}

<h2>What this means</h2>
<p>Point forecasts carry nothing for any model: the median is no better than predicting a
zero return, and directional accuracy is {min(dirs):.1%} to {max(dirs):.1%}. What is
forecastable in daily equity returns is their scale, because volatility clusters, and an
exponentially weighted moving average already captures it. A transformer with macro, sector
and technical features adds no measurable information beyond that, and its band is the least
calibrated of the five.</p>
<p>The result is a measurement, not a verdict on the architecture: one horizon, one
universe, daily bars. Implied volatility from options is the one input that could plausibly
beat EWMA, and <code>pyquant snapshot</code> records it daily.</p>

<h2>The models</h2>
<dl class="models">{models_html}</dl>
<h3>Scoring</h3>
<p>CRPS, estimated as the mean pinball loss over the deciles: a proper score for a whole
predictive distribution, so it cannot be gamed by widening or narrowing the band. Skill is
<code>1 - CRPS(model) / CRPS({esc(ref)})</code>. Intervals come from a moving-block bootstrap
with {year["block_size"]}-day blocks, which absorbs both the horizon overlap and volatility
clustering.</p>

<h2>Try it</h2>
<pre><code>uv sync --extra foundation
uv run pyquant forecast NVO --zero-shot   # Chronos-2, any ticker, no training
uv run pyquant benchmark AAPL MSFT JPM    # score every model on the last 250 days</code></pre>
<img class="hero-img" src="nvo.png" alt="Zero-shot 5-day forecast fan chart for NVO">

<footer>PyQuant {esc(version)}{commit}. Generated from
<a href="{REPO}/tree/main/results"><code>results/</code></a> by
<code>scripts/build_site.py</code>. Not investment advice.</footer>
</main><div class="tip" role="status"></div>
<script>{JS}</script></body></html>
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(page)
    shutil.copy(ROOT / "nvo.png", out_dir / "nvo.png")
    return out_dir / "index.html"


if __name__ == "__main__":
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "site"))
