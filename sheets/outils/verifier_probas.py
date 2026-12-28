"""Notations de probabilités : signale ce qui s'écarte des consignes (docs/consignes-formulaires.md). Lit seulement ; code 1 s'il reste un écart.
Usage : python3 -B outils/verifier_probas.py [--bref]"""
import re, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent
INTERDITS = [
    ("densité notée f, écrire p_X", r"(?<![A-Za-z\\])f_(?:\{[A-Z]|[A-Z])"),
    ("probabilité d'un nombre, écrire \\Pro(X=x)", r"\\Pro(?:\\left|\\big)?\((?:[a-z]|x_[a-z0-9])\)"),
    ("P sans double barre, écrire \\Pro", r"(?<![A-Za-z\\{])P\((?=[A-Z(])"),
    ("p sans indice, écrire p_X(x)", r"(?<![A-Za-z\\_^{])p\((?:[xyztv]|[A-Z]=)"),
    ("écart type, écrire \\sigma_X", r"\\sigma(?:\\left)?\((?=[A-Z\\])"),
]
F_NUE = re.compile(r"(?<![A-Za-z\\_])f(?:\\left)?\((?:x|t|y|u|\\frac|g)|\$f(?:\\geq|\$)|\}\{f\}")
def ecarts(p):
    fiche, dens, dessin = "", False, p.parts[-3] == "Figures"
    lignes = p.read_text(encoding="utf-8").splitlines()
    for n, l in enumerate(lignes, 1):
        if m := re.search(r"\\begin\{fiche\}(?:\[[^]]*\])?\{([^}]*)\}", l):
            corps = []
            for k in lignes[n:]:
                if "\\end{fiche}" in k: break
                corps.append(k)
            fiche, dens = m[1], bool(re.search("densit", l + " ".join(corps)))
        if l.lstrip().startswith("%"): continue
        for nom, motif in INTERDITS:
            for m in re.finditer(motif, l): yield n, fiche, nom, l[max(0, m.start() - 25):m.end() + 25].strip()
        if (dens or (dessin and "densit" in p.stem)):
            for m in F_NUE.finditer(l): yield n, fiche, "f près d'une densité : densité (p_X) ou fonction (g) ?", l[max(0, m.start() - 25):m.end() + 25].strip()
if __name__ == "__main__":
    fiches = [p for p in sorted((R / "Fiches").rglob("*.tex")) if "\\Pro" in p.read_text(encoding="utf-8")]
    dessins = [p for p in sorted((R / "Figures").rglob("*.tex")) if re.match("loi_|probabilite_|repartition|esperance|variable_|densite", p.stem)]
    total = 0
    for p in fiches + dessins:
        e = list(ecarts(p)); total += len(e)
        if e: print(f"{p.relative_to(R)} : {len(e)}")
        if "--bref" not in sys.argv:
            for n, f, nom, bout in e: print(f"  {n:4} {f} | {nom} | {bout}")
    print(f"{total} écart(s), {len(fiches)} fichiers de fiches, {len(dessins)} dessins lus"); sys.exit(total > 0)
