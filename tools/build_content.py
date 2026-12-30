#!/usr/bin/env python3
"""Turn the LaTeX formula sheets into what the page reads: src/content/content.js and src/content/drawings.js.

Usage: python3 -B tools/build_content.py <folder of the sheets> [--check] [--draft]     (--draft: a preview of unfinished sheets; faults are printed, not blocking)
The sheets (Fiches/, Figures/, Settings/, donnees/) are the single source; nothing under src/content/ is edited by hand.
Needs latex and dvisvgm. A drawing is redrawn only when its source or the shared style changed (cache in build/drawings/).
"""
# SPDX-License-Identifier: Apache-2.0
import hashlib, html, json, math, re, subprocess, sys, unicodedata
import picture_programs
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; CACHE = ROOT / "build/drawings"
BASES = {"currentColor": (0, 0, 0), "var(--c1)": (0, 0, 255), "var(--c2)": (255, 128, 0), "var(--c3)": (220, 40, 150), "var(--c4)": (0, 140, 0), "var(--c1b)": (0, 0, 170), "var(--c5)": (205, 20, 20)}
faults = []

def argument(t, i):
    n, j = 1, i + 1
    while n: j += 2 if t[j] == "\\" else 1; n += (t[j-1] == "{") - (t[j-1] == "}") if t[j-1] in "{}" and t[j-2] != "\\" else 0
    return t[i+1:j-1], j

def plain(t, where):
    """Text outside maths: the few text commands a sheet may use, French spacing, HTML escaping."""
    out, i = [], 0
    while i < len(t):
        m = re.compile(r"\\(textbf|textit|emph|textsuperscript|text|og|fg|ldots|dots|\\)(?![a-zA-Z])\s*|\\([,%&_# ])").match(t, i)
        if not m: out.append(html.escape(t[i], quote=False)); i += 1; continue
        k, i = m[1] or m[2], m.end()
        if k in ("textbf", "textit", "emph", "textsuperscript", "text"):
            a, i = argument(t, i); tag = {"textbf": "b", "textsuperscript": "sup", "text": "span"}.get(k, "i"); out.append(f"<{tag}>{plain(a, where)}</{tag}>")
        else:
            if k == "fg": out = ["".join(out).rstrip()]
            out.append({"og": "«\u202f", "fg": "\u202f»", ",": "\u202f", "\\": "<br>", "ldots": "…", "dots": "…", " ": " ", "&": "&amp;"}.get(k, k)); i += 2 if t[i:i+2] == "{}" else 0
    s = "".join(out)
    if "\\" in s: faults.append(f"{where}: text command left over: {s[max(0, s.index(chr(92))-20):][:60]!r}")
    s = s.replace("~", "\u00a0").replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”").replace("'", "’")
    return re.sub(r"\s+([;:!?])", "\u00a0\\1", re.sub(r"[ \t\r\n]+", " ", s)).replace("{", "").replace("}", "")

def rich(t, where):
    parts = re.split(r"(?<!\\)\$", t)
    if len(parts) % 2 == 0: faults.append(f"{where}: unbalanced $")
    maths = parts[1::2]  # set aside while the text is read: a formula may sit inside bold text
    s = plain("".join(f"\x00{i // 2}\x01" if i % 2 else p for i, p in enumerate(parts)), where)
    s = re.sub("\x00(\\d+)\x01", lambda m: f"\\({html.escape(maths[int(m[1])].strip(), quote=False)}\\)", s).strip()
    return re.sub(r"\(?\\\((?:(?!\\\)).)*\\\)(?:[\u00a0\u202f]?[.,;:!?)»…]+)", r'<span class="nb">\g<0></span>', s, flags=re.S)  # a stop never starts a line alone

def pieces(t):
    """A formula cut at its top-level \\qquad and before its implications, so that a narrow screen stacks the parts instead of scrolling."""
    out, depth, start, i = [], 0, 0, 0
    while i < len(t):
        m = re.compile(r"\\(begin|end|left|right|qquad|Rightarrow|Leftrightarrow|Longrightarrow|iff)(?![a-zA-Z])|\\.|[{}]", re.S).match(t, i)
        if not m: i += 1; continue
        k = m[1] or m[0]
        if not depth and k == "qquad": out.append(t[start:i]); start = m.end()
        elif not depth and k in ("Rightarrow", "Leftrightarrow", "Longrightarrow", "iff") and t[start:i].strip(" \\"): out.append(re.sub(r"(\\[ ,;:!]|\s)+$", "", t[start:i])); start = i
        depth += {"begin": 1, "left": 1, "{": 1, "end": -1, "right": -1, "}": -1}.get(k, 0); i = m.end()
    return [html.escape(x.strip(), quote=False) for x in out + [t[start:]] if x.strip()]

def grid(t):
    """A formula that is one array of at least three rows and two columns: a real table for the page, [[columns that follow a rule], has a header, rows of cells]."""
    m = re.fullmatch(r"\\begin\{array\}\{([lcr| ]+)\}(.*)\\end\{array\}", t.strip(), re.S)
    if not m or "dots" in m[2]: return None  # a matrix with its dots stays a formula
    rows, cell, depth, i, s = [[]], "", 0, 0, m[2]
    while i < len(s):
        k = re.compile(r"\\\\(?:\[[^\]]*\])?|\\[a-zA-Z]+|\\.|.", re.S).match(s, i)[0]; i += len(k)
        if not depth and k == "&": rows[-1].append(cell.strip()); cell = ""; continue
        if not depth and k.startswith("\\\\"): rows[-1].append(cell.strip()); rows.append([]); cell = ""; continue
        depth += {"{": 1, "\\begin": 1, "\\left": 1, "}": -1, "\\end": -1, "\\right": -1}.get(k, 0); cell += k
    rows[-1].append(cell.strip()); rows = [x for x in rows if x != [""]]
    header = len(rows) > 1 and rows[1][0].startswith("\\hline"); rows = [[c.replace("\\hline", "").strip() for c in x] for x in rows]
    if len(rows) < 3 or min(map(len, rows)) < 2 or len({len(x) for x in rows}) > 1: return None
    ruled, n = [], 0
    for c in m[1].replace(" ", ""): ruled, n = (ruled + [n], n) if c == "|" else (ruled, n + 1)
    return [ruled, header, [[html.escape(c, quote=False) for c in x] for x in rows]]

TRUE_COLOURS = {"Physique/onde_spectre", "Chimie/elchim_aeration", "Chimie/solution_indicateurs", "Divers/graphe_palette"}  # the colour is the subject: visible spectrum, rust, indicators, palette seen by a colour-blind eye
def colour(m, name):
    h = m[0][1:]; h = "".join(c * 2 for c in h) if len(h) == 3 else h; c = tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
    if min(c) >= 253: return "var(--bg)"
    best = None
    for ink, b in BASES.items():  # c = t.b + (1 - t).white: a tint of one of the style's inks
        d = [255 - x for x in b]; t = sum((255 - x) * y for x, y in zip(c, d)) / sum(y * y for y in d); e = max(abs(255 - t * y - x) for x, y in zip(c, d))
        if 0 < t <= 1.02 and (best is None or e < best[0] - 1): best = (e, t, ink)
    if best and best[0] <= 6: return best[2] if best[1] > .97 else f"color-mix(in srgb,{best[2]} {round(100 * best[1])}%,var(--bg))"
    for ink, b in list(BASES.items())[1:]:  # an ink darkened with black: with the text's colour, so that it still stands out on a dark page
        k = sum(x * y for x, y in zip(c, b)) / sum(y * y for y in b)
        if .4 < k < 1 and max(abs(k * y - x) for x, y in zip(c, b)) <= 8: return f"color-mix(in srgb,{ink} {round(100 * k)}%,currentColor)"
    for one, a in list(BASES.items())[1:]:  # two inks mixed
        for two, b in list(BASES.items())[1:]:
            d = [x - y for x, y in zip(a, b)]; k = sum((x - y) * z for x, y, z in zip(c, b, d)) / (sum(z * z for z in d) or 1)
            if 0 < k < 1 and max(abs(y + k * z - x) for x, y, z in zip(c, b, d)) <= 4: return f"color-mix(in srgb,{one} {round(100 * k)}%,{two})"
    if name not in TRUE_COLOURS: stray.add(f"#{h} in {name}")
    return "#" + h
stray = set()

def fitted(key):
    """dvisvgm counts letters where TeX sets them, not where TikZ moves them: some boxes come out far too large. The TeX page then gives the size."""
    svg, dvi = CACHE / f"{key}.svg", CACHE / f"{key}.dvi"; page = re.search(rb"papersize=([\d.]+)pt,([\d.]+)pt", dvi.read_bytes()) if dvi.exists() else None
    if not page: return svg
    top = svg.read_text(encoding="utf-8")[:600]; sizes = [float(re.search(rf"\b{x}=['\"]([\d.]+)", top)[1]) for x in ("width", "height")]
    if all(a <= 1.12 * float(b) for a, b in zip(sizes, page.groups())): return svg
    best = CACHE / f"{key}-page.svg"
    if not best.exists(): subprocess.run(["dvisvgm", "--no-fonts", "--bbox=papersize", "--optimize=all", "--precision=2", "-o", str(best), str(dvi)], capture_output=True)
    return best if best.exists() else svg

NUMBER = r"-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?"
def box_of(d):
    """Box of a path as dvisvgm writes it: absolute commands; the control points are enough."""
    x = y = 0; X, Y = [], []
    for c, args in re.findall(r"([A-Za-z])([^A-Za-z]*)", d):
        v = [float(n) for n in re.findall(NUMBER, args)]
        if c == "H": X += v; x = v[-1]
        elif c == "V": Y += v; y = v[-1]
        elif c in "MLCSQT": X += v[::2]; Y += v[1::2]; x, y = v[-2:]
        elif c not in "Zz": raise ValueError(f"path command {c}")
        if c in "HV": X.append(x); Y.append(y)
    return min(X), min(Y), max(X), max(Y)

def light(h):
    """A grey of a picture of light: from no light, which is black on a light page and the page's own background on a dark one (Louis, 28 December 2026), to white."""
    v = round(int(h[:2], 16) / 2.55); return "var(--dark)" if v == 0 else "white" if v == 100 else f"color-mix(in srgb,white {v}%,var(--dark))"

def true_picture(t):
    """A picture of light (fringes, modes, rings): its greys are the subject and stay as they are, on a dark page too; axes, frame and words around it follow the page.
    A true colour is written rgb(…), which colour() leaves alone. The picture is where the large grey shapes are; a word inside it keeps its own colour."""
    ns = "{http://www.w3.org/2000/svg}"; ET.register_namespace("", ns[1:-1]); ET.register_namespace("xlink", "http://www.w3.org/1999/xlink"); root = ET.fromstring(t)
    clips = {c.get("id"): box_of(c[0].get("d")) for c in root.iter(ns + "clipPath") if len(c) and c[0].get("d")}; leaves = []
    def onto(m, b): p = [(m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]) for x in b[::2] for y in b[1::2]]; return min(q[0] for q in p), min(q[1] for q in p), max(q[0] for q in p), max(q[1] for q in p)
    def walk(e, m, ink, clip):
        if e.tag in (ns + "defs", ns + "clipPath"): return
        for kind, args in re.findall(r"(\w+)\(([^)]*)\)", e.get("transform", "")):
            v = [float(x) for x in re.findall(NUMBER, args)]
            if kind == "translate": k = [1, 0, 0, 1, v[0], (v + [0])[1]]
            elif kind == "scale": k = [v[0], 0, 0, v[-1], 0, 0]
            elif kind == "rotate" and len(v) == 1: c, s = math.cos(math.radians(v[0])), math.sin(math.radians(v[0])); k = [c, s, -s, c, 0, 0]
            elif kind == "matrix": k = v
            else: raise ValueError(e.get("transform"))
            m = [m[0]*k[0]+m[2]*k[1], m[1]*k[0]+m[3]*k[1], m[0]*k[2]+m[2]*k[3], m[1]*k[2]+m[3]*k[3], m[0]*k[4]+m[2]*k[5]+m[4], m[1]*k[4]+m[3]*k[5]+m[5]]
        ink = {a: e.get(a, ink[a]) for a in ink}; c = re.search(r"#([\w-]+)", e.get("clip-path", ""))
        if c and c[1] in clips: b = onto(m, clips[c[1]]); clip = b if not clip else (max(b[0], clip[0]), max(b[1], clip[1]), min(b[2], clip[2]), min(b[3], clip[3]))
        if e.tag in (ns + "path", ns + "use", ns + "rect"):
            if e.tag == ns + "path": b = box_of(e.get("d"))
            else: x, y, w, h = (float(e.get(a, o)) for a, o in (("x", 0), ("y", 0), ("width", 3), ("height", 3))); b = (x, y, x + w, y + h)
            b = onto(m, b); b = b if not clip else (max(b[0], clip[0]), max(b[1], clip[1]), min(b[2], clip[2]), min(b[3], clip[3])); leaves.append((e, b, ink))
        elif e is not root and e.tag != ns + "g": raise ValueError(f"unexpected {e.tag}")
        for x in e: walk(x, m, ink, clip)
        for a in ink: e.attrib.pop(a, None) if e.tag == ns + "g" else None
    walk(root, [1, 0, 0, 1, 0, 0], {"fill": "#000", "stroke": "none"}, None)
    grey = lambda h: re.fullmatch(r"#(?:([0-9a-f]{2})\1\1|([0-9a-f])\2\2)", h); parts = []
    for e, b, ink in leaves:  # the large filled greys, gathered into separate pictures
        if e.tag != ns + "use" and grey(ink["fill"]) and min(b[2] - b[0], b[3] - b[1]) > 9:
            near = [p for p in parts if b[0] < p[0][2] + 1 and p[0][0] < b[2] + 1 and b[1] < p[0][3] + 1 and p[0][1] < b[3] + 1]; parts = [p for p in parts if p not in near]; n = [b] + [p[0] for p in near]
            parts.append(((min(x[0] for x in n), min(x[1] for x in n), max(x[2] for x in n), max(x[3] for x in n)), {ink["fill"]}.union(*(p[1] for p in near))))
    parts = [p[0] for p in parts if p[1] - {"#fff"}]  # white alone: the ground of a label
    for e, b, ink in leaves:
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; home = next((p for p in parts if p[0] <= x <= p[2] and p[1] <= y <= p[3]), None)
        frame = home and ink["fill"] == "none" and all(abs(u - w) < 1.5 for u, w in zip(b, home)); line = e.tag == ns + "path" and ink["fill"] == "none" and home and (b[2] - b[0] < .1 and min(abs(b[0] - home[0]), abs(b[0] - home[2])) < 1.5 or b[3] - b[1] < .1 and min(abs(b[1] - home[1]), abs(b[1] - home[3])) < 1.5)
        for a, h in ink.items():
            if h == "none": e.set(a, h); continue
            full = "".join(c * 2 for c in h[1:]) if len(h) == 4 else h[1:]; e.set(a, h if not home or frame or line else light(full) if full[:2] == full[2:4] == full[4:] else "rgb({},{},{})".format(*(int(full[i:i+2], 16) for i in (0, 2, 4))))
    if not parts: raise ValueError("no picture found")
    return ET.tostring(root, encoding="unicode").replace(" />", "/>")

def draw(job):
    source, name = job; f = source / "Figures" / f"{name}.tex"
    if not f.exists(): return name, None, "not drawn yet"
    style = b"".join((source / "Settings" / s).read_bytes() for s in ("1_Dessins.tex", "Notations.tex")); key = hashlib.sha256(b"4" + style + f.read_bytes()).hexdigest()[:16]; svg = CACHE / f"{key}.svg"
    if not svg.exists():
        CACHE.mkdir(parents=True, exist_ok=True); tex = CACHE / f"{key}.tex"
        tex.write_text("\\documentclass[dvisvgm,tikz,border=1pt]{standalone}\n\\usepackage[T1]{fontenc}\\usepackage[french]{babel}\\usepackage{cmbright,amsmath,amssymb,mathtools,pgfplots,circuitikz,siunitx}\\pgfplotsset{compat=1.18}\n\\input{Settings/1_Dessins}\\input{Settings/Notations}\n\\begin{document}\\shorthandoff{:;!?}\\input{Figures/" + name + "}\\end{document}\n", encoding="utf-8")
        r = subprocess.run(["latex", "-interaction=nonstopmode", f"-output-directory={CACHE}", str(tex)], cwd=source, capture_output=True, text=True, errors="replace")
        if "\n! " in r.stdout: return name, None, r.stdout[r.stdout.index("\n! "):][:200]
        subprocess.run(["dvisvgm", "--no-fonts", "--bbox=2pt", "--optimize=all", "--precision=2", "-o", str(svg), str(CACHE / f"{key}.dvi")], capture_output=True)
        if not svg.exists(): return name, None, "dvisvgm wrote nothing"
    t = fitted(key).read_text(encoding="utf-8"); t = t[t.index("<svg"):]
    if "\n% éclairement\n" in f.read_text(encoding="utf-8"):
        try: t = true_picture(t)
        except (ValueError, AssertionError, ET.ParseError) as wrong: return name, None, f"picture of light: {wrong}"
    p = "d" + key[:5]
    t = re.sub(r"\bid=(['\"])", rf"id=\1{p}", t); t = re.sub(r"((?:xlink:)?href=['\"])#", rf"\1#{p}", t); t = t.replace("url(#", f"url(#{p}"); t = re.sub(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b(?=['\";\s])", lambda m: colour(m, name), t)
    w, tall = (float(re.search(rf"\b{x}=['\"]([\d.]+)", t)[1]) for x in ("width", "height")); t = re.sub(r"\s(?:width|height)=['\"][\d.]+pt['\"]", "", t, count=2)
    return name, {"w": round(w), "h": round(tall), "s": t.replace("<svg", "<svg fill='currentColor' role='img'", 1).replace("\n", "")}, ""

def slug(t): return re.sub(r"[^a-z0-9]+", "-", unicodedata.normalize("NFD", t.lower()).encode("ascii", "ignore").decode()).strip("-")

PLAIN = {"Remarque", "Précision", "Condition", "Conditions", "Détail", "Où"}  # third column titles that say nothing more than the grey line itself
PICTURED, WORDED = ("dessin", "graphe"), ("mot", "nom", "sens", "analogie", "equation", "phrase")  # kinds of exercises answered by a picture, by words; the others by a formula
def lessons(source, sheets):
    """The learning mode: Exercices/ of the sheets project, read by its own tool, which refuses what the page could not show."""
    if not (source / "outils/extraire_exercices.py").exists(): return []
    r = subprocess.run([sys.executable, "-B", str(source / "outils/extraire_exercices.py")], capture_output=True, text=True)
    if r.returncode: faults.append("exercises: " + "; ".join(r.stdout.splitlines()[-4:])); return []
    where, e, found = {s["f"]: s["s"] for s in sheets}, lambda t: html.escape(t, quote=False), []
    put = lambda kind, t, w: "Exercices/" + t if kind in PICTURED else rich(t, w) if kind in WORDED else e(t)  # an answer: a drawing, words, or a formula
    for d in json.loads((source / "donnees/exercices.json").read_text(encoding="utf-8")):
        w = f"exercises/{d['nom']}"
        found.append({"n": d["nom"], "m": d["matiere"], "s": where[d["formulaire"]], "f": d["formulaire"], "l": d["niveaux"], "c": rich(d["rappel"], w), "x": [
            {"f": x["fiche"], "n": x["niveau"], "t": x["type"], "q": rich(x["enonce"], w), "r": put(x["type"], x["juste"], w), "w": [[put(x["type"], a, w), rich(why, w), k] for a, why, k in x["faux"]],
             **({"d": "Exercices/" + x["dessin"]} if x.get("dessin") else {}), **({"h": x["indice"]} if x.get("indice") else {}), **({"g": "Exercices/" + x["gag"]} if x.get("gag") else {}), **({"p": rich(x["replique"], w)} if x.get("replique") else {}), **({"s": e(x["formule"])} if x.get("formule") else {}), **({"m": rich(x["memo"], w)} if x.get("memo") else {})} for x in d["exercices"]]})
    return found

def schools(source):
    """The contest's results, kept in a plain text file beside the exercises, so that the jokes change without touching the code."""
    p = source / "donnees/ecoles.json"
    return [{"from": r["de"], "to": r["a"], "strong": r["fort"], "weak": r["faible"], "names": [html.escape(x, quote=False) for x in r["ecoles"]], "line": html.escape(r["phrase"], quote=False)} for r in json.loads(p.read_text(encoding="utf-8"))] if p.exists() else []

def remarks(source):
    """What the examiner says after an answer: a plain text file too, same reason."""
    p = source / "donnees/colleurs.json"
    return {k: [html.escape(x, quote=False) for x in v] for k, v in json.loads(p.read_text(encoding="utf-8")).items()} if p.exists() else {}

FREE = {"Apache 2.0", "CC BY 3.0", "CC BY 4.0", "CC0", "Domaine public"}  # a public application: naming the source is not enough, the licence must allow the copy
def webp_size(b):
    kind = b[12:16]; n = lambda i, k: int.from_bytes(b[i:i + k], "little")
    if kind == b"VP8X": return 1 + n(24, 3), 1 + n(27, 3)
    if kind == b"VP8L": return 1 + (n(21, 4) & 0x3fff), 1 + (n(21, 4) >> 14 & 0x3fff)
    return n(26, 2) & 0x3fff, n(28, 2) & 0x3fff

BROAD = 1.25  # from this width over height on, the opening turns the picture on an upright screen

def pictures_of_the_day(source, known):
    """Images/ of the sheets project: catalogues in JSON beside the pictures. Rules: docs/consignes-images.md there. Returns the entries and the files to copy."""
    found, files, attribute = [], {}, lambda t: html.escape(t, quote=True)
    programs = {n: f"{p.name}, fonction {d}" for p in sorted((source / "outils/images").glob("*.py")) for n, d in re.findall(r'^@picture\("([^"]+)"\)\ndef (\w+)', p.read_text(encoding="utf-8"), re.M)}  # which function drew which picture
    programs |= {n: f"art_in_pocket.py, figure {f} d’Art in Pocket" for n, f in re.findall(r'^    "([a-z0-9-]+)": \("([a-z0-9-]+)",', (source / "outils/images/art_in_pocket.py").read_text(encoding="utf-8"), re.M)}
    for catalogue in sorted((source / "Images").glob("*.json")):
        for x in json.loads(catalogue.read_text(encoding="utf-8")):
            w, f, s, wrong = f"picture {x['id']}", source / "Images" / f"{x['id']}.webp", x["source"], []
            if x["id"] in files: wrong.append("twice")
            if not re.fullmatch(r"[a-z0-9-]+", x["id"]): wrong.append("identifier")
            if x["theme"] not in ("Optique", "Mathématiques"): wrong.append("theme")
            written = "equation" in x
            if (s["sorte"] == "equation") != written: wrong.append("an equation has its field, and no other kind has it")
            if not written and s["licence"] not in FREE: wrong.append(f"licence {s['licence']!r} does not allow the copy")
            if s["sorte"] not in ("calcul", "publication", "equation") or not s["credit"]: wrong.append("kind or credit of the source")
            if (s["sorte"] == "publication" and not (s.get("titre") and s["lien"])) or (s["lien"] and not s["lien"].startswith("https://doi.org/")): wrong.append("a publication needs its title, its authors and its DOI")  # MainActivity.kt opens no other address
            if x.get("fiche") and x["fiche"] not in known: wrong.append(f"unknown sheet {x['fiche']}")
            if not x.get("alt") or not x["texte"] or len(x["texte"]) > 340: wrong.append("text")
            if written: files[x["id"]] = b""; faults.extend(f"{w}: {y}" for y in wrong)
            elif not f.exists(): faults.append(f"{w}: no file"); continue
            b = b"" if written else f.read_bytes(); wide, tall = (0, 0) if written else webp_size(b)
            if written: look = {"e": html.escape(x["equation"].strip(), quote=False)}
            else: look = {"w": wide, "h": tall}
            if written: wrong = []
            elif len(b) > 184320 or not 700 <= wide <= 1200 or not .95 <= wide / tall <= 1.95: wrong.append(f"{len(b) // 1024} kB, {wide} by {tall}")
            for v in x.get("vues", []):  # the same subject seen otherwise: the field, the phase
                g = source / "Images" / f"{v['fichier']}.webp"; again = g.read_bytes() if g.exists() else b""
                if not again or webp_size(again) != (wide, tall) or len(again) > 184320: wrong.append(f"view {v['fichier']}: missing, too heavy or of another size")
                files[v["fichier"]] = again
            if x.get("vues"): look["v"] = [{"n": x["vue"]}, *({"n": v["nom"], "c": rich(v["conditions"], w), "i": v["fichier"]} for v in x["vues"])]
            large = {n: g for n in [x["id"], *(v["fichier"] for v in x.get("vues", []))] if (g := source / "Images/grand" / f"{n}.webp").exists()}  # computed again on more points: what is enlarged and saved
            if large:
                look["q"] = 1; files.update({f"grand/{n}": g.read_bytes() for n, g in large.items()})
                for n, g in large.items():
                    big = webp_size(files[f"grand/{n}"])
                    if big[0] < 1.5 * wide or abs(big[0] / big[1] - wide / tall) > .01 or g.stat().st_size > 430_000: wrong.append(f"large picture {n}: {big[0]} by {big[1]}, {g.stat().st_size // 1024} kB")
                if len(large) != 1 + len(x.get("vues", [])): wrong.append("large picture: every view, or none")
            again = x.get("refaire")
            if s["sorte"] == "calcul" and not again: wrong.append("computed here: its equations are missing (refaire)")
            if again: look["r"] = {"e": [html.escape(t.strip(), quote=False) for t in again["equations"]], "t": rich(again["texte"], w), "p": programs.get(x["id"], "")}
            faults.extend(f"{w}: {y}" for y in wrong); files[x["id"]] = b
            found.append({"id": x["id"], "theme": x["theme"], "n": rich(x["titre"], w), "text": rich(x["texte"], w), "c": rich(x.get("conditions", ""), w), "f": x.get("fiche", ""), "alt": attribute(x["alt"]), "k": s["sorte"], **look,
                          "source": {"title": attribute(s.get("titre", "")), "by": attribute(s["credit"]).rstrip("."), "licence": attribute(s["licence"]), "at": attribute(s["lien"]), "changed": attribute(s.get("modification", "")).rstrip(".")}})
    chapters = {f"chapitres/{x['image']}" for x in json.loads((source / "Images/chapitres/chapitres.json").read_text(encoding="utf-8"))} if (source / "Images/chapitres/chapitres.json").exists() else set()  # under the contents of each chapter of the book: not in the application
    for f in (source / "Images").rglob("*.webp"):
        if (n := f.relative_to(source / "Images").with_suffix("").as_posix()) not in files and n not in chapters: faults.append(f"picture {n}: in no catalogue")
    return sorted(found, key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest()), {k: b for k, b in files.items() if b}  # a fixed order that mixes the catalogues

def main():
    source = Path(sys.argv[1]).resolve(); check, draft = "--check" in sys.argv, "--draft" in sys.argv
    subprocess.run([sys.executable, "-B", str(source / "outils/extraire.py")], check=not check and not draft, capture_output=True)
    sheets, macros, sections = (json.loads((source / p).read_text(encoding="utf-8")) for p in ("donnees/formulaires.json", "donnees/notations.json", "docs/sections.json"))
    out, names = [], []
    for s in sheets:
        w, blocks = f"{s['formulaire']}/{s['id']}", []
        for b in s["blocs"]:
            k = b["type"]
            if k == "formule": g = grid(b["tex"]); blocks.append(["g", *g] if g else ["f", pieces(b["tex"])])
            elif k == "dessin": blocks.append(["d", b["nom"]]); names.append(b["nom"])
            elif k == "valeur": blocks.append(["v", rich(b["nom"], w), html.escape(b["symbole"], quote=False), html.escape(b["valeur"] + (r"\;\mathrm{" + b["unite"] + "}" if b["unite"] else ""), quote=False)])
            elif k == "colonnes": third = b["titres"][2].strip(); blocks.append(["h", *(rich(x, w) for x in b["titres"][:2]), *([rich(third, w)] if third and third not in PLAIN else [])])
            elif k == "ligne": blocks.append(["l", rich(b["nom"], w), html.escape(b["gauche"], quote=False), pieces(b["droite"]), rich(b["condition"], w)])
            else: blocks.append([{"texte": "t", "condition": "c", "avec": "a"}[k], rich(b["tex"], w)])
        out.append({"id": s["id"], "n": rich(s["nom"], w), "m": s["matiere"], "s": s["section"], "f": s["formulaire"], "r": rich(s["rubrique"], w), "k": s["motscles"], "t": s["nature"], "lv": s.get("niveau", ""), "v": s["voir"], "b": blocks})
    known = {s["id"] for s in out}; pending = sorted({v for s in out for v in s["v"]} - known)
    if pending: print("references to sheets not written yet, left out:", ", ".join(pending))
    for s in out: s["v"] = [v for v in s["v"] if v in known]
    days, images = pictures_of_the_day(source, known); learning = lessons(source, out); shown = {n: f"Exercices, {l['n']}" for l in learning for x in l["x"] for n in [x[k] for k in "hgd" if k in x] + ([x["r"], *(v[0] for v in x["w"])] if x["t"] in PICTURED else [])}; names += shown
    with ThreadPoolExecutor(4) as pool: done = list(pool.map(draw, [(source, n) for n in dict.fromkeys(names)]))
    drawings = {n: d for n, d, _ in done if d}; faults.extend(f"drawing {n}: {e}" for n, d, e in done if not d)
    if stray: faults.append(f"colours outside the style, kept as they are: {sorted(stray)}")
    m = {k[1:]: ([v, n] if (n := max([int(x) for x in re.findall(r"#(\d)", v)], default=0)) else v) for k, v in macros.items()}
    version = re.search(r'versionName = "([^"]+)"', (ROOT / "android/app/build.gradle.kts").read_text(encoding="utf-8"))[1]
    packs = {}  # one file of drawings per collection of sheets, read by the page when it needs it
    for s in out:
        for b in s["b"]:
            if b[0] == "d" and b[1] in drawings: packs.setdefault(b[1], s["f"])
    for n, f in shown.items():
        if n in drawings: packs.setdefault(n, f)
    order = list(dict.fromkeys(packs.values())); sizes = {n: [order.index(f), drawings[n]["w"], drawings[n]["h"]] for n, f in packs.items()}
    data = {"version": version, "lessons": learning, "schools": schools(source), "remarks": remarks(source), "macros": m, "sections": sections, "drawings": sizes, "pictures": days, "sheets": out}
    text = "window.FORMULAIRE=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    pictures = ["Object.assign(window.FORMULAIRE_DRAWINGS," + json.dumps({n: drawings[n]["s"] for n, g in packs.items() if g == f}, ensure_ascii=False, separators=(",", ":")) + ");\n" for f in order]
    seen = json.loads((source / "outils/images/ouverture.json").read_text(encoding="utf-8")); there = {x["id"] for x in days}
    faults.extend(f"outils/images/ouverture.json: no picture {n}" for n in [*seen["entieres"], *seen["mots"]] if n not in there)
    lists = {t: [0 if "e" in x or x["id"] in seen["mots"] else [("grand/" if "q" in x else "") + x["id"], int(x["w"] >= BROAD * x["h"]), seen["entieres"].get(x["id"], 0)] for x in days if x["theme"] == t] for t in ("Optique", "Mathématiques")}  # read by src/boot.js before anything else
    if not check:
        folder = ROOT / "src/content"; folder.mkdir(parents=True, exist_ok=True); (folder / "content.js").write_text(text, encoding="utf-8")
        (folder / "programs.js").write_text("window.FORMULAIRE_PROGRAMS=" + json.dumps(picture_programs.packed(picture_programs.every(source)), ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")  # read when « Refaire cette image » is opened on a computer
        (folder / "opening.js").write_text("window.FORMULAIRE_OPENING=" + json.dumps(lists, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
        for old in folder.glob("drawings*.js"): old.unlink()  # written by this tool
        bank = folder / "pictures"; bank.mkdir(exist_ok=True)
        for old in bank.rglob("*.webp"): old.unlink()  # written by this tool
        (bank / "grand").mkdir(exist_ok=True)
        for name, b in images.items(): (bank / f"{name}.webp").write_bytes(b)
        for i, x in enumerate(pictures): (folder / f"drawings-{i}.js").write_text(x, encoding="utf-8")
    print(f"{len(out)} sheets, {len(drawings)} drawings, content {len(text.encode())//1024} kB, drawings {sum(len(x.encode()) for x in pictures)//1024} kB in {len(pictures)} files, the largest {max((len(x.encode()) for x in pictures), default=0)//1024} kB, {len(days)} pictures and equations of the day {sum(map(len, images.values()))//1024} kB, {len(faults)} faults"); [print("  -", x) for x in faults[:40]]
    return bool(faults) and not draft
if __name__ == "__main__": sys.exit(main())
