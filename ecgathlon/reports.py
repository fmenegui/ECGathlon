"""Write a self-contained HTML scorecard for one or more previously scored runs."""

import json
from html import escape
from pathlib import Path

from .protocolo import EVENTS, VIEWS

STYLE = """
:root{font:16px/1.55 system-ui,sans-serif;color:#162e40;background:#f4f6f8;font-variant-numeric:tabular-nums}
body{max-width:1110px;margin:3rem auto;padding:0 4vw}header{border-top:5px solid #086e67}
h1{font-size:clamp(26px,4vw,43px);line-height:1.14;letter-spacing:-.04em;margin:.3em 0}
b,summary{color:#006c63}p{max-width:86ch}h2{margin:2em 0 .35em;font-size:21px}
section{overflow:auto}table{border-spacing:2px;width:100%;font-size:14px;background:#fff}
td,th{padding:8px;text-align:center;white-space:nowrap}thead{color:#4c6575}th:first-child{text-align:left;position:sticky;left:0;background:white}
td{background:linear-gradient(to right,#c5f3e9 var(--w),#f1f6fa var(--w))}td small{display:block;font-size:.75em}
details{padding:.8em 0;border-bottom:1px solid #cdd8dd}summary{cursor:pointer}pre{overflow:auto;font-size:13px}small{color:#486276}
@media print{body{padding:0;margin:0}table{font-size:10px}td,th{padding:4px}h2{margin-top:.75em}section{break-inside:avoid}}
"""
LABELS = [
    "Time",
    "Voltage",
    "Rhythm",
    "Axis",
    "R pattern",
    "P / QRS",
    "ST / T",
    "Codes",
    "MI",
    "OMI",
    "Mean",
]


def page(results, out):
    if not results:
        raise ValueError("No scores")
    keys = {
        tuple(o[k] for k in ("lote", "input_hash", "versao", "split"))
        for o in results.values()
    }
    if len(keys) != 1:
        raise ValueError("Cannot mix cohorts, rendering inputs or score versions")
    one = next(iter(results.values()))
    n = one["n"]
    split = escape(one["split"])
    h = [
        '<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>ECGathlon 1.1 | Scorecard</title><style>'
        + STYLE
        + "</style><body>",
        "<header><p><b>ECGathlon 1.1</b> / "
        + split
        + "</p><h1>How does each reader perform?</h1></header>",
        f"<p>{n['ECG']} structured ECGs and {n['trios']} coronary triplets. Each entry covers {n['recebidas']} images. The index gives the clean view half of the weight and the remaining views one sixth each. All ten events have the same weight.</p>",
    ]
    if one["split"] != "test":
        h += [
            "<p><b>Development or external data. Exclude from the test leaderboard.</b></p>"
        ]
    h += [
        "<p>Scores are points on a 0 to 100 scale. Small numbers below scores show 95% Bayesian bootstrap intervals where requested. Use the compare command for paired differences. An unavailable event prevents calculation of the overall index.</p>"
    ]
    for v, name in [
        ("indice", "Weighted index"),
        ("HQ", "Clean"),
        ("R", "Reduced resolution"),
        ("N", "Added noise"),
        ("RN", "Reduced resolution and noise"),
    ]:
        h += [
            "<h2>"
            + name
            + "</h2><section><table><thead><tr><th>Reader</th>"
            + "".join("<th>" + k + "</th>" for k in LABELS)
            + "</tr></thead><tbody>"
        ]
        for model, obj in results.items():
            row = obj["placar"][v]
            h += ["<tr><th>" + escape(model) + "</th>"]
            for k in [k for k, _ in EVENTS] + ["geral"]:
                a = row[k]
                if not a:
                    h.append("<td>n/a</td>")
                else:
                    interval = (
                        f"<small>{a[1]:.1f} to {a[2]:.1f}</small>"
                        if len(a) == 3
                        else ""
                    )
                    h.append(
                        f'<td style="--w:{float(a[0]):.2f}%">{a[0]:.2f}{interval}</td>'
                    )
            h += ["</tr>"]
        h += ["</tbody></table></section>"]
    h += [
        "<h2>Coverage and measurement error</h2><p>Coverage counts eligible structured fields returned. Errors use returned measurements only. Coronary ties earn half credit. An invalid comparison earns zero.</p><section><table><thead><tr><th>Reader</th><th>View</th><th>Coverage</th><th>Valid MI / OMI</th><th>Rate (bpm)</th><th>QRS (ms)</th><th>QT (ms)</th><th>Axis (°)</th></tr></thead><tbody>"
    ]
    for model, s in results.items():
        for v in VIEWS:
            a = s["detalhes"][v]
            cov = a["fraction_eligible_fields_returned"]
            cells = [
                v,
                f"{100 * cov:.1f}%" if cov is not None else "n/a",
                str(a["respostas_validas"]["COR"]) + " / " + str(n["COR"]),
            ]
            for k in ("fc_bpm", "qrs_ms", "qt_ms", "eixo_qrs"):
                f = a.get(k, {})
                cells.append(
                    f"{f['mae']:.1f} ({f['validos']}/{f['n']})"
                    if f.get("mae") is not None
                    else "n/a"
                )
            h += [
                "<tr><th>"
                + escape(model)
                + "</th>"
                + "".join("<td>" + c + "</td>" for c in cells)
                + "</tr>"
            ]
    h += ["</tbody></table></section>"]
    for model, s in results.items():
        for label, item in s.get("extensions", {}).items():
            h += [
                "<details><summary>"
                + escape(model + " / " + label)
                + "</summary><pre>"
                + escape(json.dumps(item["views"], ensure_ascii=False, indent=2))
                + "</pre></details>"
            ]
    h += [
        "<p><small>Research only. Check training, tools and image budget before comparing systems. Supplementary metrics may contain local data. Review before sharing.</small></p></body></html>"
    ]
    Path(out).write_text("".join(h), encoding="utf8")


def report(specs, out):
    results = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name.strip() or name in results:
            raise ValueError("Use distinct NAME=FOLDER arguments")
        f = Path(path)
        j = f / "scores.json" if f.is_dir() else f
        results[name] = json.loads(j.read_text())
    if Path(out).suffix.lower() != ".html":
        raise ValueError("Choose an .html output file")
    page(results, out)
    print(len(results), "readers in", out)
