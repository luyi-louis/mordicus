#!/usr/bin/env python3
"""Compile les formulaires : python3 -B outils/compiler.py [un/fichier.tex ...] ; sans argument, chaque formulaire puis le livre ; --livre : le livre seul ; --livres [mots] : les livres découpés par matière et par niveau, dans pdf/livres/ ; --methodes : les deux guides de méthode, dans pdf/methodes/
(tous les chapitres, par matière et par niveau). pdf/<matière>/<chapitre>.pdf, le livre à la racine de pdf/ ; aux/ pour le reste ; aux/<nom>-1.png, -2.png... pour regarder les pages."""
# SPDX-License-Identifier: Apache-2.0
import fcntl, hashlib, json, re, subprocess, sys, unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
R = Path(__file__).resolve().parent.parent
def tex(nom, corps, img=True, reglages="", sous=None):
    cible = R / "pdf" / f"{sous or nom}.pdf"; (R / "aux").mkdir(exist_ok=True); cible.parent.mkdir(parents=True, exist_ok=True); s = re.sub(r"[^\w-]+", "_", nom); f = R / "aux" / f"{s}.tex"
    f.write_text("\\documentclass[10pt]{article}\n\\input{Settings/Fiches}\n" + reglages + "\\begin{document}\n" + corps + "\n\\end{document}\n", encoding="utf-8")
    for _ in range(4):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory=aux", f"aux/{s}.tex"], cwd=R, capture_output=True, text=True, errors="replace")
        l = (R / "aux" / f"{s}.log").read_text(encoding="utf-8", errors="replace")
        if "Rerun" not in l and "undefined references" not in l: break
    e = re.findall(r"(?m)^! .*(?:\n.*){0,3}", l); o = [x for x in re.findall(r"Overfull .hbox \(([\d.]+)pt", l) if float(x) > 2]; p = R / "aux" / f"{s}.pdf"
    if p.exists() and not e: cible.write_bytes(p.read_bytes())
    if p.exists() and img:
        for v in (R / "aux").glob(f"{s}-*.png"): v.unlink()
        subprocess.run(["pdftoppm", "-r", "80", "-png", str(p), str(R / "aux" / s)])
    n = re.search(r"Output written on .*?\((\d+) page", l.replace("\n", ""))
    return f"{nom} : {'ÉCHEC' if e or not n else n[1] + ' pages'} ; débordements {o}" + "".join("\n   " + x.replace("\n", "\n   ") for x in e[:4]), not e and bool(n)
def un(f):
    f = Path(f).resolve(); n = str(f.relative_to(R).with_suffix("")); return tex(f"{f.parent.name} - {f.stem}", f'\\input{{"{n}"}}' if " " in n else f"\\input{{{n}}}", sous=f"{f.parent.name}/{f.stem}", reglages="\n".join(dessins([f])) + "\n")
MARGE = 12  # pt autour de chaque dessin compilé : ce qui dépasse de sa boîte n'est plus coupé, et se voit (outils/dessins.py)
# pour chaque dessin : la boîte du dessin, puis le rectangle qui contient les cadres de ses graphes, et leur nombre
CADRES = r"""\makeatletter\newwrite\cadres\immediate\openout\cadres=\jobname.cadres
\newdimen\cadre@g\newdimen\cadre@d\newdimen\cadre@b\newdimen\cadre@h\newcount\cadre@n\newdimen\cadre@pg\newdimen\cadre@pd\newdimen\cadre@pb\newdimen\cadre@ph
\def\cadre@coin#1{\pgfpointtransformed{\pgfpointanchor{current axis}{#1}}\ifdim\pgf@x<\cadre@g\global\cadre@g=\pgf@x\fi\ifdim\pgf@x>\cadre@d\global\cadre@d=\pgf@x\fi\ifdim\pgf@y<\cadre@b\global\cadre@b=\pgf@y\fi\ifdim\pgf@y>\cadre@h\global\cadre@h=\pgf@y\fi}
\def\cadre@un{\cadre@coin{south west}\cadre@coin{north east}\global\advance\cadre@n by 1 }
\AddToHook{env/axis/after}{\cadre@un}\AddToHook{env/semilogxaxis/after}{\cadre@un}\AddToHook{env/semilogyaxis/after}{\cadre@un}\AddToHook{env/loglogaxis/after}{\cadre@un} % après la fin du graphe : avant, son décalage (at=) n'est pas appliqué
\tikzset{every picture/.append style={execute at end picture={\global\cadre@pg=\pgf@picminx\global\cadre@pd=\pgf@picmaxx\global\cadre@pb=\pgf@picminy\global\cadre@ph=\pgf@picmaxy}}}
\newcommand{\Mesure}[1]{\global\cadre@g=16000pt\global\cadre@d=-16000pt\global\cadre@b=16000pt\global\cadre@h=-16000pt\global\cadre@n=0 \begin{preview}\input{Figures/#1}\end{preview}\immediate\write\cadres{\the\cadre@pg\space\the\cadre@pd\space\the\cadre@pb\space\the\cadre@ph\space\the\cadre@g\space\the\cadre@d\space\the\cadre@b\space\the\cadre@h\space\the\cadre@n}\clearpage}
\makeatother
"""
CITE = re.compile(r"\\dessin(?:\[[^\]]*\])?\{([^}]*)\}")
def dessins(fichiers=None):
    """Compile une fois chaque dessin des fichiers donnés (tous, sans argument), par paquets en parallèle, dans aux/dessins/ ; rend les lignes \\dessinfait{nom}{fichier}{page}{gauche du cadre}{largeur du cadre, 0 sans graphe}. Un dessin n'est refait que si lui ou le style commun a changé (aux/dessins/index.json)."""
    D = R / "aux/dessins"; D.mkdir(parents=True, exist_ok=True); noms = sorted({n for f in fichiers or (R / "Fiches").rglob("*.tex") for n in CITE.findall(Path(f).read_text(encoding="utf-8"))})
    style = (R / "Settings/Fiches.tex").read_text(encoding="utf-8").split("\\ExplSyntaxOn")[0] + "".join((R / "Settings" / f"{x}.tex").read_text(encoding="utf-8") for x in ("1_Dessins", "Notations"))
    cles = {n: hashlib.sha256((style + CADRES + n + (R / "Figures" / f"{n}.tex").read_text(encoding="utf-8")).encode()).hexdigest()[:16] for n in noms}
    def paquet(p):
        k = hashlib.sha256("".join(cles[n] for n in p).encode()).hexdigest()[:16]; essai = D / f"{k}-essai"
        essai.with_suffix(".tex").write_text("\\documentclass[10pt]{article}\n\\input{Settings/Fiches}\n\\usepackage[active,tightpage]{preview}\\setlength{\\PreviewBorder}{" + f"{MARGE}pt" + "}\n" + CADRES + "\\begin{document}\n" + "\n".join(f"\\Mesure{{{n}}}" for n in p) + "\n\\end{document}\n", encoding="utf-8")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory=aux/dessins", f"aux/dessins/{k}-essai.tex"], cwd=R, capture_output=True, text=True, errors="replace"); m = re.search(r"\((\d+) page", r.stdout.replace("\n", ""))
        if not m or int(m[1]) != len(p) or re.search(r"(?m)^! ", r.stdout): essai.with_suffix(".pdf").unlink(missing_ok=True); print("dessins refusés :", k, p[0], "…", p[-1], m and m[1], len(p)); return {}
        M = [[float(x) for x in re.findall(r"-?[\d.]+", l)] for l in essai.with_suffix(".cadres").read_text().splitlines()]; assert len(M) == len(p), k
        G = [[round(v, 2) for v in (d - g, h - b, cg - g, cd - cg, cb - b, ch - cb)] + [int(n)] if n else [round(d - g, 2), round(h - b, 2), 0, 0, 0, 0, 0] for g, d, b, h, cg, cd, cb, ch, n in M]  # largeur, hauteur ; cadre : gauche, largeur, bas, hauteur ; nombre de graphes
        essai.with_suffix(".pdf").rename(D / f"{k}.pdf"); return {n: [cles[n], f"{k}.pdf", i, G[i - 1]] for i, n in enumerate(p, 1)}  # sous son nom une fois entier : un arrêt en route ne laisse pas un paquet tronqué
    with (D / "index.lock").open("w") as verrou:
        fcntl.flock(verrou, fcntl.LOCK_EX); f = D / "index.json"; index = json.loads(f.read_text()) if f.exists() else {}; ici = {x.name for x in D.glob("*.pdf")}
        a_faire = [n for n in noms if index.get(n, [0])[0] != cles[n] or index[n][1] not in ici]
        with ThreadPoolExecutor(2) as ex:
            for fait in ex.map(paquet, [a_faire[i:i + 40] for i in range(0, len(a_faire), 40)]): index.update(fait); (D / "index.tmp").write_text(json.dumps(index, ensure_ascii=False)); (D / "index.tmp").rename(f)
    seul = lambda m: m if m[3] >= 90 and m[0] - m[2] - m[3] <= .12 * m[3] and m[2] <= .4 * m[3] else [m[0], m[1], 0, 0]  # sous 3 cm, un petit cadre garde sa taille ; beaucoup de texte à côté du cadre : le dessin compte pour sa largeur entière, sinon il sort de la page
    return [f"\\dessinfait{{{n}}}{{aux/dessins/{index[n][1]}}}{{{index[n][2]}}}{{{seul(index[n][3])[2]}}}{{{seul(index[n][3])[3]}}}" for n in noms if index.get(n, [0])[0] == cles[n]]
def images_chapitres():
    """L'image calculée de chaque chapitre, posée sur un rectangle d'or noir, et ses quelques lignes (Images/chapitres/chapitres.json) ; rend les lignes \\imagechapitre{chapitre}{fichier}{ce que l'on voit}{un peu d'histoire}."""
    from PIL import Image
    D = R / "aux/chapitres"; D.mkdir(parents=True, exist_ok=True); L = []; W, H = 1200, 742
    for x in json.loads((R / "Images/chapitres/chapitres.json").read_text(encoding="utf-8")):
        s = next(f for f in (R / "Images/chapitres" / f"{x['image']}.webp", R / "Images/grand" / f"{x['image']}.webp", R / "Images" / f"{x['image']}.webp") if f.exists()); d = D / f"{x['image']}.jpg"
        if not d.exists() or d.stat().st_mtime < s.stat().st_mtime:
            i = Image.open(s).convert("RGB"); w, h = i.size
            if w / h > 1.45:  # presque le rectangle d'or : on rogne un peu ; sinon l'image entière, le noir autour
                c = min(w, h * W / H), min(h, w * H / W); i = i.crop((int((w - c[0]) / 2), int((h - c[1]) / 2), int((w + c[0]) / 2), int((h + c[1]) / 2)))
            i.thumbnail((W, H), Image.LANCZOS); i = i if i.size[1] == H or i.size[0] == W else i.resize((round(i.size[0] * H / i.size[1]), H), Image.LANCZOS); f = Image.new("RGB", (W, H)); f.paste(i, ((W - i.size[0]) // 2, (H - i.size[1]) // 2)); f.save(d, quality=84, optimize=True)
        L.append(f"\\imagechapitre{{{x['chapitre']}}}{{aux/chapitres/{x['image']}.jpg}}{{{x['voir']}}}{{{x['histoire']}}}")
    return L
def licence():
    """Le texte de ../LICENSE, mot pour mot : ses paragraphes, sans ses fins de ligne."""
    P = re.split(r"\n[ \t]*\n", (R.parent / "LICENSE").read_text(encoding="utf-8").strip("\n")); r = []
    sur = lambda s: re.sub(r"[&%$#_{}]", r"\\\g<0>", s).replace('"', "\\textquotedbl{}")
    for i, p in enumerate(P):
        t = sur(" ".join(p.split()))
        if i == 0: t = "{\\centering " + "\\\\".join(sur(l.strip()) for l in p.split("\n")) + "\\par}"
        elif re.match(r"\([a-z]\) ", t): t = "\\hangindent=1.6em\\hangafter=1 " + t
        else: t = re.sub(r"^(\d+\. [A-Z][^.]*\.|[A-Z ,]{12,}$|APPENDIX: .*)", r"\\textbf{\1}", t)
        r.append(t)
    return "\n\n".join(r)
MOIS = "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()
SUJET = {"Divers": "Laboratoire et outils"}; NOM = lambda n: "Master" if n == "M" else n
def decoupage():
    """Les livres : (None, None), le livre entier ; (matière, None), une matière ; (matière, niveau), quand elle en a plusieurs. Avec leur nombre de fiches."""
    F, S, N = (json.loads((R / p).read_text(encoding="utf-8")) for p in ("donnees/formulaires.json", "docs/sections.json", "docs/niveaux.json")); n = lambda m=None, v=None: sum((m is None or d["matiere"] == m) and (v is None or N["formulaires"][d["formulaire"]] == v) for d in F)
    L = {(None, None): n()}
    for m in S:
        V = {v: k for v in N["niveaux"] if (k := n(m, v))}; L[m, None] = n(m)
        if len(V) > 1 and m != "Divers": L.update({(m, v): k for v, k in V.items()})
    return L
def nom_livre(m, v): return "Mordicus" if m is None else "-".join(["Mordicus", *unicodedata.normalize("NFD", SUJET.get(m, m)).encode("ascii", "ignore").decode().split(), *([NOM(v)] if v else [])])
def livre(sujet=None, niveau=None):
    """Le livre entier, ou celui d'une matière, ou d'une matière à un niveau : mêmes chapitres, mêmes pages."""
    F, S, N, E = (json.loads((R / p).read_text(encoding="utf-8")) for p in ("donnees/formulaires.json", "docs/sections.json", "docs/niveaux.json", "donnees/exercices.json"))
    chapitre = lambda f: (sujet is None or f["matiere"] == sujet) and (niveau is None or N["formulaires"][f["formulaire"]] == niveau); F = list(filter(chapitre, F)); entier = sujet is None
    if not entier: S = {sujet: S[sujet]}
    version = re.search(r'versionName = "(.*)"', (R.parent / "android/app/build.gradle.kts").read_text())[1]
    j, mille = date.today(), lambda n: f"{n:,}".replace(",", "\\,"); vus = {b["nom"] for d in F for b in d["blocs"] if b["type"] == "dessin"} if "nom" in next(b for d in F for b in d["blocs"] if b["type"] == "dessin") else None
    r = "".join(f"\\newcommand{{\\livre{k}}}{{{v}}}\n" for k, v in (("version", version), ("date", f"{j.day} {MOIS[j.month - 1]} {j.year}"), ("fiches", mille(len(F))), ("notes", mille(sum(not d["ajout"] for d in F))), ("exercices", mille(sum(len(d["exercices"]) for d in E))), ("sectionsexercices", ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix"][len(E)] if len(E) < 11 else len(E)),
        ("dessins", mille(len(vus) if vus else sum(b["type"] == "dessin" for d in F for b in d["blocs"])))))
    L, minuscule = decoupage(), lambda m: SUJET.get(m, m).lower(); gras = lambda m, v, x: f"\\textbf{{{x}}}" if (m, v) == (sujet, niveau) else x; case = lambda m, v: gras(m, v, mille(L[m, v])) if (m, v) in L else ""
    tableau = "\\begin{tabular}{@{}l" + "r" * (len(N["niveaux"]) + 1) + "@{}}\\toprule Matière & " + " & ".join(NOM(v) for v in N["niveaux"]) + " & tous niveaux\\\\\\midrule " + "\\\\".join(" & ".join([gras(m, None, SUJET.get(m, m)), *(case(m, v) for v in N["niveaux"]), case(m, None)]) for m in json.loads((R / "docs/sections.json").read_text(encoding="utf-8"))) + "\\\\\\midrule " + gras(None, None, "Livre entier") + " &" * (len(N["niveaux"]) + 1) + " " + case(None, None) + "\\\\\\bottomrule\\end{tabular}"
    de = "" if entier else ("d'" if minuscule(sujet)[0] in "aeio" else "de ") + minuscule(sujet); long = {"L1": "de première année de licence", "L2": "de deuxième année de licence", "L3": "de troisième année de licence", "M": "de master"}
    objet = "Formulaire de mathématiques, de physique, de chimie,\\\\de sciences industrielles et d'informatique" if entier else "Mesures, graphes, compte rendu,\\\\constantes et analyse vectorielle" if sujet == "Divers" else f"Formulaire {de}" + (f",\\\\niveau {long[niveau]}" if niveau else "")
    contenu = "Le livre comprend cinq matières : mathématiques, physique, chimie, sciences industrielles et informatique. Une dernière partie, «~Divers~», réunit le travail au laboratoire (mesures et incertitudes, graphes, compte rendu), les constantes et l'analyse vectorielle." if entier else f"Ce livre réunit les chapitres {de}" + (f" {long[niveau]}." if niveau else ", à tous les niveaux." if sujet != "Divers" else ".")
    r += "".join(f"\\newcommand{{\\livre{k}}}{{{v}}}\n" for k, v in (("sujet", "" if entier else SUJET.get(sujet, sujet) + (f" {NOM(niveau)}" if niveau else "")), ("objet", objet), ("contenu", contenu), ("autres", tableau)))
    T, ordre = {}, list(N["formulaires"])  # l'ordre du livre : celui des sections, puis celui de docs/niveaux.json
    for f in (R / "Fiches").rglob("*.tex"):
        m = re.search(r"\\Formulaire\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}", f.read_text(encoding="utf-8"))
        if chapitre({"matiere": m[1], "formulaire": m[3]}): T.setdefault((m[1], N["formulaires"][m[3]]), []).append((S[m[1]].index(m[2]), ordre.index(m[3]), f))
    c = [*images_chapitres(), "\\Couverture\\Prologue\\Sommaire"]  # les légendes se lisent après \begin{document} : avant, « : » et « ? » n'ont pas leur espace insécable
    for matiere in S:
        c.append(f"\\Matiere{{{matiere}}}")
        for n, sens in N["niveaux"].items():
            if (matiere, n) in T: c += [f"\\Niveau{{{'Master' if n == 'M' else n}}}{{{'' if n == 'M' else sens}}}"] + [f"\\input{{\"{f.relative_to(R).with_suffix('')}\"}}" for _, _, f in sorted(T[matiere, n])]
    c.append("\\Index")  # une partie par matière, par lettre ; « Divers » en fait deux, par chapitre
    for titre, garde in [(m, lambda d, m=m: d["matiere"] == m) for m in S if m != "Divers"] + [(t, lambda d, s=s: d["matiere"] == "Divers" and d["section"] == s) for s, t in (("Laboratoire", "Méthodologie, graphes et laboratoire"), ("Outils et constantes", "Outils et constantes")) if "Divers" in S]:
        repere = None; c.append(f"\\IndexPartie{{{titre}}}{{\\footnotesize\\raggedright\\begin{{multicols}}{{3}}\\raggedcolumns")
        for d in sorted(filter(garde, F), key=lambda d: (ordre.index(d["formulaire"]) if d["matiere"] == "Divers" else 0, cle(d["nom"]))):
            l = (cle(d["nom"]) or "#")[0].upper(); l = d["formulaire"] if d["matiere"] == "Divers" else l if l.isalpha() else "0-9"
            if l != repere: c.append(f"\\IndexRepere{{{l}}}"); repere = l
            c.append(f"\\entree{{{d['id']}}}{{{d['nom']}}}")
        c.append("\\end{multicols}}")
    assert sum(l.startswith("\\entree") for l in c) == len(F), "index : des fiches manquent"
    nom = nom_livre(sujet, niveau); fichier = f"{'' if entier else 'livres/'}{nom}_v{version}"; court = R / "pdf" / f"{'' if entier else 'livres/'}{nom}.pdf"  # le numéro de version à la fin du nom (Louis, 30 décembre 2026)
    if court.exists() and not court.is_symlink(): court.rename(R / "pdf" / f"{fichier}.pdf")
    s = tex(nom, "\n".join(c + [("\\Application" if entier else "") + f"\\Licence{{{licence()}}}\\Quatrieme"]), False, r + "\\input{Settings/Livre}\n" + "\n".join(dessins([f for L in T.values() for _, _, f in L])) + "\n", sous=fichier)
    sans = set(N["formulaires"]) - {x["chapitre"] for x in json.loads((R / "Images/chapitres/chapitres.json").read_text(encoding="utf-8"))}
    if entier and sans: s = (s[0] + f"\n   chapitres sans image : {', '.join(sorted(sans))}", s[1])
    if entier and (R / "pdf" / f"{fichier}.pdf").exists(): court.unlink(missing_ok=True); court.symlink_to(f"{nom}_v{version}.pdf")  # Mordicus.pdf mène toujours au dernier
    return s
def methode(f):
    """Un guide de méthode, Méthodes/<titre>.tex : même couverture, mêmes pages que les livres ; en tête du fichier, « % couverture : », « % sujet : », « % objet : »."""
    t = f.read_text(encoding="utf-8"); dit = lambda k: re.search(rf"(?m)^% {k} : (.*)$", t)[1]; j = date.today(); version = re.search(r'versionName = "(.*)"', (R.parent / "android/app/build.gradle.kts").read_text())[1]
    r = "".join(f"\\newcommand{{\\livre{k}}}{{{v}}}\n" for k, v in (("version", version), ("date", f"{j.day} {MOIS[j.month - 1]} {j.year}"), ("sujet", dit("sujet")), ("objet", dit("objet")), ("contenu", ""), ("autres", "")))
    r += f"\\input{{Settings/Livre}}\n\\input{{Settings/Methode}}\n\\renewcommand{{\\livretitre}}{{{f.stem}}}\\renewcommand{{\\livregrandtitre}}{{{dit('couverture')}}}\\hypersetup{{pdftitle={{{f.stem}}}}}\n"
    return tex(f.stem, f'\\Couverture\\input{{"Méthodes/{f.stem}"}}\n\\MargesLivre\\Licence{{{licence()}}}\\Quatrieme', False, r, sous=f"methodes/{unicodedata.normalize('NFD', f.stem).encode('ascii', 'ignore').decode().replace(' ', '-')}_v{version}")
cle = lambda s: re.sub(r"[^a-z0-9 ]", "", unicodedata.normalize("NFD", re.sub(r"\\[a-zA-Z]+", "", s)).replace("œ", "oe").replace("’", " ").replace("'", " ").lower()).strip()
if __name__ == "__main__":
    if sys.argv[1:] == ["--livre"]: s, bon = livre(); print(s); sys.exit(not bon)
    if sys.argv[1:2] == ["--livres"]:  # les livres découpés, tous ou ceux dont le nom contient un des mots donnés
        with ThreadPoolExecutor(3) as ex: S = list(ex.map(lambda k: livre(*k), [k for k in decoupage() if k[0] and (not sys.argv[2:] or any(m in nom_livre(*k) for m in sys.argv[2:]))]))
        print("\n".join(x for x, _ in S)); sys.exit(not all(k for _, k in S))
    if sys.argv[1:] == ["--methodes"]:  # les deux guides : faire un graphe, écrire un rapport
        with ThreadPoolExecutor(2) as ex: S = list(ex.map(methode, [f for f in sorted((R / "Méthodes").glob("*.tex")) if f.stem != "valeurs"]))
        print("\n".join(x for x, _ in S)); sys.exit(not all(k for _, k in S))
    A = sys.argv[1:] or sorted((R / "Fiches").rglob("*.tex"))
    with ThreadPoolExecutor(3) as ex: S = list(ex.map(un, A))
    if not sys.argv[1:]:
        S.append(livre())
        if (R / "docs/releve-des-corrections.tex").exists(): S.append(tex("Relevé des corrections", "\\Formulaire{Prépa}{Relevé}{Relevé des corrections}\\input{docs/releve-des-corrections}", False))
    print("\n".join(x for x, _ in S)); sys.exit(not all(k for _, k in S))
