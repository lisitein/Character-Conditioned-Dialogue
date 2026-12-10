"""Convert report/REPORT.md to a print-ready HTML and then to PDF with headless Edge.

Usage:  .venv/Scripts/python.exe nlp_project/report/build_pdf.py
Output: nlp_project/report/REPORT.html, nlp_project/report/REPORT.pdf

Kept in the repo so the PDF can be regenerated after the human-eval table is filled.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import markdown

HERE = pathlib.Path(__file__).resolve().parent
MD = HERE / "REPORT.md"
HTML = HERE / "REPORT.html"
PDF = HERE / "REPORT.pdf"
EDGE = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CSS = """
@page { size: A4; margin: 20mm 18mm 22mm 18mm; }
body { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt; line-height: 1.55;
       color: #111; max-width: none; margin: 0; text-align: left; }
h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 6pt 0; text-align: left; }
h2 { font-size: 13pt; margin: 18pt 0 6pt; border-bottom: 0.6pt solid #999; padding-bottom: 2pt;
     text-align: left; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 13pt 0 4pt; text-align: left; page-break-after: avoid; }
p { margin: 0 0 6pt; orphans: 3; widows: 3; }
ul, ol { margin: 0 0 7pt 0; padding-left: 16pt; page-break-before: avoid; }
p:has(+ol), p:has(+ul) { break-after: avoid; page-break-after: avoid; }
li { margin-bottom: 2pt; }
table { border-collapse: collapse; width: 100%; font-size: 8.6pt; margin: 6pt 0 10pt;
        page-break-inside: avoid; }
th, td { border: 0.5pt solid #bbb; padding: 2.5pt 4pt; text-align: left; vertical-align: top; }
th { background: #f0f0f0; font-weight: bold; }
code { font-family: "Consolas", monospace; font-size: 8.8pt; background: #f5f5f5; padding: 0 1pt; }
pre { font-family: "Consolas", monospace; font-size: 8.4pt; background: #f7f7f7; padding: 5pt;
      border-left: 2pt solid #ccc; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
hr { border: none; border-top: 0.5pt solid #bbb; margin: 12pt 0; }
blockquote { margin: 6pt 0 6pt 10pt; padding-left: 8pt; border-left: 2pt solid #ccc; color: #333; }
"""


def main() -> int:
    text = MD.read_text(encoding="utf-8")
    # markdown tables in this report use pipes; enable the extensions we rely on
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html5",
    )
    # the title block: first h1 becomes a cover heading, keep as-is but give it air
    html = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Character-Conditioned Dialogue Generation — NLP project report</title>"
        f"<style>{CSS}</style></head><body>\n{body}\n</body></html>"
    )
    HTML.write_text(html, encoding="utf-8")

    if not EDGE.exists():
        print(f"EDGE not found at {EDGE}; wrote {HTML} only", file=sys.stderr)
        return 1
    cmd = [
        str(EDGE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF}",
        HTML.as_uri(),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if not PDF.exists():
        print(r.stdout[-2000:], r.stderr[-2000:], file=sys.stderr)
        return 1
    print(f"wrote {HTML.name} ({len(html)} chars) and {PDF.name} ({PDF.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
