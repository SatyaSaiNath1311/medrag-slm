"""Turn main.tex into a pandoc-friendly LaTeX file for the Word version.
Resolves \ref from main.aux, numbers sections IEEE-style, prefixes captions, swaps PDF figures for PNG."""
import re, sys
src, aux, out = sys.argv[1:4]
s = open(src).read()
labels = {}
for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{(.*?)\}\{\d+\}", open(aux).read()):
    labels[m.group(1)] = m.group(2).replace(r"\mbox  {", "").replace("}", "").strip()

# captions: prefix with number taken from the label inside the same float
def float_fix(m):
    body = m.group(0)
    lab = re.search(r"\\label\{([^}]+)\}", body)
    if lab and lab.group(1) in labels:
        n = labels[lab.group(1)]
        pre = f"Fig. {n}. " if lab.group(1).startswith("fig") else f"TABLE {n}. "
        body = body.replace(r"\caption{", r"\caption{" + pre, 1)
    return body
s = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", float_fix, s, flags=re.S)

s = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], s)
s = re.sub(r"\\label\{[^}]+\}", "", s)

# IEEE-style section numbers
roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
sec, sub = -1, 0
def head(m):
    global sec, sub
    kind, title = m.group(1), m.group(2)
    if kind == "section":
        sec += 1; sub = 0
        return r"\section{" + f"{roman[sec]}. {title}" + "}"
    sub += 1
    return r"\subsection{" + f"{chr(64 + sub)}. {title}" + "}"
s = re.sub(r"\\(section|subsection)\{([^}]*)\}", head, s)

s = re.sub(r"\\author\{.*?\n\}\n", "", s, flags=re.S)
s = s.replace(r"\maketitle", "").replace(r"\IEEEoverridecommandlockouts", "")
s = re.sub(r"(figures/[A-Za-z_]+)\.pdf", r"\1.png", s)
s = s.replace(r"\phantom{0}", "")
s = re.sub(r"\\multirow\{\d+\}\{\*\}\{([^}]*)\}", r"\1", s)
s = s.replace(r"\begin{IEEEkeywords}", r"\textbf{\textit{Index Terms}}---").replace(r"\end{IEEEkeywords}", "")
s = s.replace(r"\bibliographystyle{IEEEtran}", "").replace(r"\bibliography{refs}", "")
s = s.replace("~", " ")
s = re.sub(r"\\(begin|end)\{(figure|table)\*\}", r"\\\1{\2}", s)
s = s.replace(r"\multicolumn{3}{@{}l}", r"\multicolumn{3}{l}")
# inline math -> plain text (Word gets Unicode, not equations)
def m2t(m):
    t = m.group(1)
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\^\{([^}]*)\}", lambda x: r"\textsuperscript{" + x.group(1).replace("-", "−") + "}", t)
    t = re.sub(r"_([A-Za-z])", r"\\textsubscript{\1}", t)
    for a, b in ((r"\rightarrow", "→"), (r"\Delta", "Δ"), (r"\geq", "≥"), (r"\langle", "⟨"), (r"\rangle", "⟩"),
                 ("{=}", "="), ("<", "<"), (">", ">")):
        t = t.replace(a, b)
    t = re.sub(r"(?<![\\{A-Za-z])([A-Za-z])(?![A-Za-z}])", r"\\textit{\1}", t)  # single-letter variables
    t = t.replace("=", " = ").replace("<", " < ").replace(">", " > ")
    t = re.sub(r"^-$", "−", t).replace("1-", "1 − ")
    return t
s = re.sub(r"\$([^$]+)\$", m2t, s)
s = s.replace("$$", "")
s = re.sub(r"\\cmidrule\(lr\)\{[^}]*\}", "", s)
open(out, "w").write(s)
