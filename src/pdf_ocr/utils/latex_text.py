"""Convert inline LaTeX in OCR output to the plain Unicode a text layer needs.

Element-level OCR models often answer a text prompt with math markup
(``$ a_{1} $``, ``\\textcircled{1}``) for handwritten symbols. Searchable text
must hold what a reader would type, so math spans become Unicode text.
"""

import html
import re

_SYMBOLS = {
    "longrightarrow": "→", "longleftarrow": "←", "longleftrightarrow": "↔", "Longrightarrow": "⇒",
    "Longleftrightarrow": "⇔", "uparrow": "↑", "downarrow": "↓", "nearrow": "↗", "searrow": "↘",
    "swarrow": "↙", "nwarrow": "↖", "mapsto": "↦", "implies": "⇒", "iff": "⇔",
    "mid": "|", "vert": "|", "dots": "...", "ldots": "...", "cdots": "...", "therefore": "∴",
    "because": "∵", "rightarrow": "→", "to": "→", "leftarrow": "←", "Rightarrow": "⇒",
    "Leftarrow": "⇐", "leftrightarrow": "↔", "Leftrightarrow": "⇔", "times": "×", "cdot": "·",
    "neq": "≠", "ne": "≠", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "approx": "≈",
    "pm": "±", "in": "∈", "notin": "∉", "subseteq": "⊆", "subset": "⊂", "cup": "∪", "cap": "∩",
    "infty": "∞", "forall": "∀", "exists": "∃", "neg": "¬", "land": "∧", "wedge": "∧",
    "lor": "∨", "vee": "∨", "bowtie": "⋈", "emptyset": "∅", "varnothing": "∅", "sum": "Σ",
    "prod": "Π", "sqrt": "√", "circ": "°", "degree": "°", "lfloor": "⌊", "rfloor": "⌋",
    "langle": "⟨", "rangle": "⟩", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "epsilon": "ε", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "phi": "φ", "omega": "ω", "Delta": "Δ", "Sigma": "Σ", "Pi": "Π", "Omega": "Ω",
    "quad": " ", "qquad": " ", "%": "%", "&": "&", "#": "#", "_": "_", "{": "{", "}": "}",
}
_SUB = str.maketrans("0123456789+-=()aeoxhklmnpstijruv", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜᵢⱼᵣᵤᵥ")
_SUP = str.maketrans("0123456789+-=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ")
_CIRCLED = {str(n): chr(0x2460 + n - 1) for n in range(1, 21)}
# Bounded spans keep malformed input linear: an unmatched opener scans at most 1000 characters.
_MATH = re.compile(r"\$\$(.{1,1000}?)\$\$|\$(.{1,1000}?)\$|\\\((.{1,1000}?)\\\)|\\\[(.{1,1000}?)\\\]", re.S)
_KEPT_SPACE = ""
_LATEX_SYNTAX = re.compile(r"[\\^_{}]")
_WRAPPERS = r"underline|overline|text|textrm|textbf|textit|mathrm|mathbf|mathit|mathsf|operatorname|boldsymbol|hat|bar|tilde|vec"
_MATH_WRAPPERS = _WRAPPERS.replace("text|textrm|textbf|textit|", "")  # text wrappers are handled apart


def _script(match: re.Match, table) -> str:
    body = match.group(1) if match.group(1) is not None else match.group(2)
    converted = body.translate(table)
    # A script that has no Unicode form keeps its plain characters.
    return converted if all(c != o or c in " " for c, o in zip(converted, body)) else body


def _math_to_text(expr: str) -> str:
    expr = re.sub(r"\\textcircled\{\s*(\d+)\s*\}", lambda m: _CIRCLED.get(m.group(1), m.group(1)), expr)
    # Text wrappers hold words, so their spaces survive the math-space join below.
    # Innermost wrappers first (\underline{\mathrm{PK}}); text wrappers hold words,
    # so their spaces survive the math-space join below at any nesting.
    for _ in range(4):
        expr = re.sub(r"\\text(?:rm|bf|it)?\s*\{([^{}]*)\}", lambda m: m.group(1).strip().replace(" ", _KEPT_SPACE), expr)
        expr = re.sub(rf"\\(?:{_MATH_WRAPPERS})\s*\{{([^{{}}]*)\}}", r"\1", expr)
    expr = re.sub(r"\\x(left|right)arrow\s*\{([^{}]*)\}",
                  lambda m: f" {'←' if m.group(1) == 'left' else '→'} {m.group(2)} ", expr)
    expr = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", expr)
    expr = re.sub(r"\\([A-Za-z]+|[%&#_{}])", lambda m: _SYMBOLS.get(m.group(1), m.group(1)), expr)
    expr = re.sub(r"\s*_\s*(?:\{([^{}]*)\}|(\S))", lambda m: _script(m, _SUB), expr)
    expr = re.sub(r"\s*\^\s*(?:\{([^{}]*)\}|(\S))", lambda m: _script(m, _SUP), expr)
    expr = expr.replace("{", "").replace("}", "").replace("\\,", " ").replace("\\ ", " ")
    expr = re.sub(r"\s+", " ", expr).strip()
    # LaTeX ignores spaces in math: join spaced letters and brackets ("P K ( S )").
    expr = re.sub(r"(?<=[\w(])\s+(?=[\w()])|\s+(?=\))", "", expr)
    return expr.replace(_KEPT_SPACE, " ")


def latex_to_text(text: str) -> str:
    """Replace math spans (and stray commands) with Unicode text."""
    if "\\" not in text and "$" not in text:
        return text
    def convert(m: re.Match) -> str:
        expr = next(g for g in m.groups() if g is not None)
        # "$5 and $6" is currency, not math: require LaTeX syntax inside the span.
        return _math_to_text(expr) if _LATEX_SYNTAX.search(expr) else m.group(0)

    out = _MATH.sub(convert, text)
    if "\\" in out:
        out = re.sub(r"\\textcircled\{\s*(\d+)\s*\}", lambda m: _CIRCLED.get(m.group(1), m.group(1)), out)
        out = re.sub(rf"\\(?:{_WRAPPERS})\s*\{{([^{{}}]*)\}}", r"\1", out)
        out = re.sub(r"\\x(left|right)arrow\s*\{([^{}]*)\}",
                     lambda m: f" {'←' if m.group(1) == 'left' else '→'} {m.group(2)} ", out)
        out = re.sub(r"\\([A-Za-z]+)", lambda m: _SYMBOLS.get(m.group(1), m.group(0)), out)
    return re.sub(r"[ \t]+", " ", out).strip()


_HTML_TAGS = r"table|thead|tbody|tfoot|caption|colgroup|col|tr|td|th|br|hr|p|div|span|b|i|u|s|em|strong|sup|sub|small|mark"
_HTML_TAG = re.compile(rf"</?(?:{_HTML_TAGS})\b[^<>]*/?>", re.IGNORECASE)


def html_to_text(text: str) -> str:
    """Drop formatting tags (tables, line breaks, emphasis) that models emit.

    Only known formatting tags are removed: angle-bracket text that belongs
    to the document ("<new schema>", "a < b > c") is kept.
    """
    if "<" not in text:
        return text
    text = re.sub(r"</tr\s*>", "\n", text, flags=re.IGNORECASE)
    text = _HTML_TAG.sub(" ", text)
    text = html.unescape(text)
    return "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")).strip()
