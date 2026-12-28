#!/usr/bin/env python3
"""Compile les formulaires : python3 -B outils/compiler.py [un/fichier.tex ...] ; sans argument, chaque formulaire puis le livre ; --livre : le livre seul
(tous les chapitres, par matière et par niveau). pdf/ pour les documents, aux/ pour le reste ; aux/<nom>-1.png, -2.png... pour regarder les pages."""
# SPDX-License-Identifier: Apache-2.0
import hashlib, json, re, subprocess, sys, unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
R = Path(__file__).resolve().parent.parent
def tex(nom, corps, img=True, reglages=""):
    (R / "aux").mkdir(exist_ok=True); (R / "pdf").mkdir(exist_ok=True); s = re.sub(r"[^\w-]+", "_", nom); f = R / "aux" / f"{s}.tex"
    f.write_text("\\documentclass[10pt]{article}\n\\input{Settings/Fiches}\n" + reglages + "\\begin{document}\n" + corps + "\n\\end{document}\n", encoding="utf-8")
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory=aux", f"aux/{s}.tex"], cwd=R, capture_output=True, text=True, errors="replace")
        l = (R / "aux" / f"{s}.log").read_text(encoding="utf-8", errors="replace")
        if "Rerun" not in l and "undefined references" not in l: break
    e = re.findall(r"(?m)^! .*(?:\n.*){0,3}", l); o = [x for x in re.findall(r"Overfull .hbox \(([\d.]+)pt", l) if float(x) > 2]; p = R / "aux" / f"{s}.pdf"
    if p.exists() and not e: (R / "pdf" / f"{nom}.pdf").write_bytes(p.read_bytes())
    if p.exists() and img:
        for v in (R / "aux").glob(f"{s}-*.png"): v.unlink()
        subprocess.run(["pdftoppm", "-r", "80", "-png", str(p), str(R / "aux" / s)])
    n = re.search(r"Output written on .*?\((\d+) page", l.replace("\n", ""))
    return f"{nom} : {'ÉCHEC' if e or not n else n[1] + ' pages'} ; débordements {o}" + "".join("\n   " + x.replace("\n", "\n   ") for x in e[:4]), not e and bool(n)
def un(f):
    f = Path(f).resolve(); return tex(f"{f.parent.name} - {f.stem}", f"\\input{{{f.relative_to(R).with_suffix('')}}}" if " " not in str(f.relative_to(R)) else f"\\input{{\"{f.relative_to(R).with_suffix('')}\"}}")
def dessins():
    """Compile une fois chaque dessin, par paquets en parallèle, dans aux/dessins/ ; rend les lignes \\dessinfait que le livre lit."""
    D = R / "aux/dessins"; D.mkdir(parents=True, exist_ok=True); style = "".join((R / "Settings" / f"{x}.tex").read_text(encoding="utf-8") for x in ("Fiches", "1_Dessins", "Notations"))
    noms = sorted(set(re.findall(r"\\dessin(?:\[[^\]]*\])?\{([^}]*)\}", "".join(f.read_text(encoding="utf-8") for f in (R / "Fiches").rglob("*.tex"))))); paquets = [noms[i:i + 60] for i in range(0, len(noms), 60)]
    def un_paquet(p):
        k = hashlib.sha256((style + "".join(n + (R / "Figures" / f"{n}.tex").read_text(encoding="utf-8") for n in p)).encode()).hexdigest()[:16]
        if not (D / f"{k}.pdf").exists():
            (D / f"{k}.tex").write_text("\\documentclass[10pt]{article}\n\\input{Settings/Fiches}\n\\usepackage[active,tightpage]{preview}\\setlength{\\PreviewBorder}{0pt}\n\\begin{document}\n" + "\n".join(f"\\begin{{preview}}\\input{{Figures/{n}}}\\end{{preview}}\\clearpage" for n in p) + "\n\\end{document}\n", encoding="utf-8")
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory=aux/dessins", f"aux/dessins/{k}.tex"], cwd=R, capture_output=True, text=True, errors="replace"); m = re.search(r"\((\d+) page", r.stdout.replace("\n", ""))
            if not m or int(m[1]) != len(p) or re.search(r"(?m)^! ", r.stdout): (D / f"{k}.pdf").unlink(missing_ok=True); print("dessins refusés :", k, p[0], m and m[1], len(p)); return []
        return [f"\\dessinfait{{{n}}}{{aux/dessins/{k}.pdf}}{{{i}}}" for i, n in enumerate(p, 1)]
    with ThreadPoolExecutor(6) as ex: return [l for p in ex.map(un_paquet, paquets) for l in p]
def livre():
    F, S, N, E = (json.loads((R / p).read_text(encoding="utf-8")) for p in ("donnees/formulaires.json", "docs/sections.json", "docs/niveaux.json", "donnees/exercices.json"))
    version = re.search(r'versionName = "(.*)"', (R.parent / "android/app/build.gradle.kts").read_text())[1]; mois = "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()
    j, mille = date.today(), lambda n: f"{n:,}".replace(",", "\\,"); vus = {b["nom"] for d in F for b in d["blocs"] if b["type"] == "dessin"} if "nom" in next(b for d in F for b in d["blocs"] if b["type"] == "dessin") else None
    r = "".join(f"\\newcommand{{\\livre{k}}}{{{v}}}\n" for k, v in (("version", version), ("date", f"{j.day} {mois[j.month - 1]} {j.year}"), ("fiches", mille(len(F))), ("notes", mille(sum(not d["ajout"] for d in F))), ("exercices", mille(sum(len(d["exercices"]) for d in E))), ("sectionsexercices", ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix"][len(E)] if len(E) < 11 else len(E)),
        ("dessins", mille(len(vus) if vus else sum(b["type"] == "dessin" for d in F for b in d["blocs"])))))
    T, ordre = {}, list(N["formulaires"])  # l'ordre du livre : celui des sections, puis celui de docs/niveaux.json
    for f in (R / "Fiches").rglob("*.tex"):
        m = re.search(r"\\Formulaire\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}", f.read_text(encoding="utf-8")); T.setdefault((m[1], N["formulaires"][m[3]]), []).append((S[m[1]].index(m[2]), ordre.index(m[3]), f))
    c = ["\\Couverture\\Prologue\\Sommaire"]
    for matiere in S:
        c.append(f"\\Matiere{{{matiere}}}")
        for n, sens in N["niveaux"].items():
            if (matiere, n) in T: c += [f"\\Niveau{{{'Master' if n == 'M' else n}}}{{{'' if n == 'M' else sens}}}"] + [f"\\input{{\"{f.relative_to(R).with_suffix('')}\"}}" for _, _, f in sorted(T[matiere, n])]
    noms = sorted(F, key=lambda d: cle(d["nom"])); lettre = None; c.append("\\Page{Index des fiches}{\\footnotesize\\raggedright\\begin{multicols}{3}")
    for d in noms:
        l = (cle(d["nom"]) or "#")[0].upper(); l = l if l.isalpha() else "#"
        if l != lettre: c.append(f"\\par\\addvspace{{2mm}}\\textbf{{\\color{{ftitre}}{'0-9' if l == '#' else l}}}"); lettre = l
        c.append(f"\\entree{{{d['id']}}}{{{d['nom']}}}")
    return tex("Mordicus", "\n".join(c + ["\\end{multicols}}\\Application\\Licence"]), False, r + "\\input{Settings/Livre}\n" + "\n".join(dessins()) + "\n")
cle = lambda s: re.sub(r"[^a-z0-9 ]", "", unicodedata.normalize("NFD", re.sub(r"\\[a-zA-Z]+", "", s)).replace("œ", "oe").replace("’", " ").replace("'", " ").lower()).strip()
if __name__ == "__main__":
    if sys.argv[1:] == ["--livre"]: s, bon = livre(); print(s); sys.exit(not bon)
    A = sys.argv[1:] or sorted((R / "Fiches").rglob("*.tex"))
    with ThreadPoolExecutor(3) as ex: S = list(ex.map(un, A))
    if not sys.argv[1:]:
        S.append(livre())
        if (R / "docs/releve-des-corrections.tex").exists(): S.append(tex("Relevé des corrections", "\\Formulaire{Prépa}{Relevé}{Relevé des corrections}\\input{docs/releve-des-corrections}", False))
    print("\n".join(x for x, _ in S)); sys.exit(not all(k for _, k in S))
