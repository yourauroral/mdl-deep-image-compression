import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_defense_has_no_required_local_figures():
    source = (ROOT / "slides" / "defense.tex").read_text(encoding="utf-8")
    preamble, body = source.split(r"\begin{document}", 1)
    assert r"\IfFileExists{../figures/#1}" in preamble
    assert r"\IfFileExists{#1}" in preamble
    assert r"\IfFigureExists{#2}" in preamble
    frames = re.findall(r"\\figureframe\{[^}]+\}\{([^}]+)\}", body)
    assert frames and all(Path(name).suffix == ".png" for name in frames)

    # Pure image frames are optional. The results slide must also work on
    # a fresh checkout where the local baseline chart hasn't been generated.
    chart, table = body.split(r"\IfFigureExists{baseline.png}{", 1)[1].split("}{%", 1)
    assert r"\includegraphics" in chart and "{baseline.png}" in chart
    assert body.count(r"\includegraphics") == 1
    fallback = table.split(r"\end{center}", 1)[0]
    assert r"\begin{tabular}" in fallback
    assert "2.8328" in fallback
