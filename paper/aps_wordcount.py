"""APS word-equivalent count for main.tex (Letter limit of Physical Review Applied: 4500).

Run: python paper/aps_wordcount.py
Rules, from the APS length guide for Letters:
  total = text + displayed math + figures + tables
  text: body, captions, footnotes. Not counted: title, byline, abstract, acknowledgments, references.
  displayed math: 16 words for each row of a single-column equation
  figure: 150/AR + 20 (single column) or 300/(0.5 AR) + 40 (double column), AR = width/height
  table: 13 + 6.5 per line (single column) or 26 + 13 per line (double column)
The statements after the acknowledgments are reported as a separate line, because
the guide does not say if they count.
"""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT = 4500


def count_words(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\(label|ref|includegraphics|input|bibliography)(\[[^\]]*\])?\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\cite\{[^}]*\}", " CITE ", tex)
    tex = re.sub(r"\$[^$]*\$", " MATH ", tex)
    tex = re.sub(r"\\(begin|end)\{[^}]*\}(\{[^}]*\})?", " ", tex)
    tex = re.sub(r"\\(head|textit|textbf|emph|caption|section|paragraph\*?)\b", " ", tex)
    tex = re.sub(r"\\[a-zA-Z]+", "MACRO", tex)
    tex = re.sub(r"[{}~\\]", " ", tex)
    return len([w for w in tex.split() if re.search(r"[A-Za-z0-9]", w)])


def aspect(pdf):
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    w, h = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", out).groups())
    return w / h


def main():
    src = (HERE / "main.tex").read_text()
    body = src.split(r"\maketitle", 1)[1].split(r"\bibliography", 1)[0]
    body = re.sub(r"\\begin\{acknowledgments\}.*?\\end\{acknowledgments\}", "", body, flags=re.S)
    statements = ""
    match = re.search(r"\\paragraph\*\{Data availability\.\}.*?(?=\\appendix)", body, flags=re.S)
    if match:
        statements = match.group(0)
        body = body.replace(statements, "")

    equations = re.findall(r"\\begin\{(equation|align|eqnarray)\*?\}(.*?)\\end\{\1\*?\}", body, flags=re.S)
    equation_rows = sum(1 + len(re.findall(r"\\\\", content)) for _, content in equations)
    body = re.sub(r"\\begin\{(equation|align|eqnarray)\*?\}.*?\\end\{\1\*?\}", " ", body, flags=re.S)

    figure_words, captions = 0.0, ""
    for star, content in re.findall(r"\\begin\{figure(\*?)\}(.*?)\\end\{figure\*?\}", body, flags=re.S):
        ar = aspect(HERE / re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", content).group(1))
        figure_words += 300 / (0.5 * ar) + 40 if star else 150 / ar + 20
        captions += re.search(r"\\caption\{(.*)\}\s*\\label", content, flags=re.S).group(1) + " "
    body = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", " ", body, flags=re.S)

    table_words = 0.0
    for star, content in re.findall(r"\\begin\{table(\*?)\}(.*?)\\end\{table\*?\}", body, flags=re.S):
        tabular = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", content, flags=re.S).group(1)
        lines = len(re.findall(r"\\\\", tabular))
        for name in re.findall(r"\\input\{([^}]*)\}", tabular):
            lines += len(re.findall(r"\\\\", (HERE / name).read_text()))
        table_words += 26 + 13 * lines if star else 13 + 6.5 * lines
        captions += re.search(r"\\caption\{(.*?)\}\s*\\label", content, flags=re.S).group(1) + " "
    body = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", " ", body, flags=re.S)

    main_text, _, appendix = body.partition(r"\appendix")
    parts = {
        "main text": count_words(main_text),
        "appendices": count_words(appendix),
        "captions": count_words(captions),
        f"displayed math ({equation_rows} rows x 16)": 16 * equation_rows,
        "figures": round(figure_words),
        "tables": round(table_words),
    }
    total = sum(parts.values())
    extra = count_words(statements)
    for name, value in parts.items():
        print(f"{name:34s}{value:6d}")
    print(f"{'TOTAL':34s}{total:6d}   limit {LIMIT}, margin {LIMIT - total}")
    print(f"{'data and AI statements':34s}{extra:6d}   total with them {total + extra}")
    sys.exit(0 if total + extra <= LIMIT else 1)


if __name__ == "__main__":
    main()
