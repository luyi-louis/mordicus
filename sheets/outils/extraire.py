#!/usr/bin/env python3
"""Lit les fiches LaTeX et écrit donnees/formulaires.json et notations.json pour l'application, et docs/releve-des-corrections.tex.
Refuse ce que l'application ne saurait pas lire : champ inconnu, macro non déclarée, identifiant en double, dessin absent.
Usage : python3 -B outils/extraire.py [--verifier]   (--verifier : contrôle seul, n'écrit rien)"""
# SPDX-License-Identifier: Apache-2.0
import json, re, sys, unicodedata
from pathlib import Path
R = Path(__file__).resolve().parent.parent
CHAMPS = {"texte": 1, "formule": 1, "condition": 1, "avec": 1, "valeur": 4, "dessin": 1, "motscles": 1, "correction": 2, "ajout": 0, "nature": 1, "niveau": 1, "voir": 1, "colonnes": 3, "ligne": 4, "moitie": 0}
NATURES, REGLE = ("formule", "loi", "théorème", "propriété", "définition", "méthode"), "règle du 2026-12-28, relire « Nature de chaque fiche », « Les formules d'abord », « Un tableau » dans docs/consignes-formulaires.md"
# commandes de LaTeX que le moteur de formules de l’application (MathJax, celui de Lab in Pocket) sait lire ; en ajouter une seulement après l'avoir essayée
WEB = set("""frac dfrac tfrac sqrt sum prod int iint iiint oint oiint lim sup inf max min sin cos tan arcsin arccos arctan ln log exp det dim gcd binom dbinom
left right middle big Big bigg Bigg bigl bigr Bigl Bigr quad qquad text textbf textit mathrm mathbb mathcal mathscr mathbf boldsymbol operatorname limits nolimits displaystyle textstyle
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
infty partial nabla cdot cdots ldots dots vdots ddots times div pm mp ast star circ bullet oplus bigoplus otimes wedge vee cap cup bigcap bigcup setminus emptyset varnothing
in notin ni subset subseteq supset supseteq forall exists nexists neg land lor le leq ge geq ne neq equiv sim simeq approx propto ll gg perp parallel mid nmid to mapsto longmapsto rightarrow leftarrow
Rightarrow Leftarrow Leftrightarrow iff implies longrightarrow Longrightarrow Longleftrightarrow leftrightarrow xrightarrow xleftarrow rightleftharpoons uparrow downarrow nearrow searrow hookrightarrow
hat widehat tilde widetilde bar overline underline vec dot ddot overrightarrow overbrace underbrace overset underset stackrel substack prime degree
langle rangle lvert rvert lVert rVert vert Vert lfloor rfloor lceil rceil lbrace rbrace hbar ell Re Im aleph angle triangle square blacksquare
begin end hline tag boxed color textcolor not mathring mathop phantom hphantom vphantom smash arg cosh sinh tanh coth cot""".split())
ENV = {"matrix", "pmatrix", "bmatrix", "vmatrix", "Vmatrix", "cases", "aligned", "array", "gathered", "smallmatrix"}
fautes, SECTIONS, NIVEAUX = [], *(json.loads((R / f"docs/{x}.json").read_text(encoding="utf-8")) for x in ("sections", "niveaux"))
def arg(t, i):
    while i < len(t) and t[i] in " \n\t%":
        if t[i] == "%": i = t.find("\n", i)
        i += 1
    if i >= len(t) or t[i] != "{": raise ValueError(f"accolade attendue : …{t[max(0, i-40):i+20]!r}")
    n, j = 1, i + 1
    while n:
        if t[j] == "\\": j += 2; continue
        n += (t[j] == "{") - (t[j] == "}"); j += 1
    return t[i+1:j-1].strip(), j
def macros():
    s = (R / "Settings/Notations.tex").read_text(encoding="utf-8")
    return {m[1]: m[2] for m in re.finditer(r"(?m)^\\(?:re)?newcommand\{(\\[A-Za-z]+)\}(?:\[\d\])?\{(.*)\}\s*$", s)}
def controle(maths, ou, M):
    for x in re.findall(r"\\([A-Za-z]+)", maths):
        if x not in WEB and "\\" + x not in M: fautes.append(f"{ou} : \\{x} inconnue de l'application")
    for x in re.findall(r"\\begin\{(\w+\*?)\}", maths):
        if x not in ENV: fautes.append(f"{ou} : environnement {x} dans une formule")
def fiches(t, f, M):
    t = re.sub(r"(?<!\\)%.*", "", t); m = re.search(r"\\Formulaire\s*\{([^{}]*)\}\s*\{([^{}]*)\}\s*\{([^{}]*)\}", t)
    if not m: fautes.append(f"{f} : \\Formulaire absent"); return []
    if m[2] not in SECTIONS.get(m[1], []): fautes.append(f"{f.name} : section inconnue, {m[1]} / {m[2]} ; voir docs/sections.json")
    rub, out = "", []
    for x in re.finditer(r"\\Rubrique\s*\{([^{}]*)\}|\\begin\{fiche\}(?:\[(\w+)\])?", t):
        if x[1] is not None: rub = x[1]; continue
        try: ident, i = arg(t, x.end()); nom, i = arg(t, i)
        except ValueError as e: fautes.append(f"{f} : {e}"); continue
        fin = t.index(r"\end{fiche}", i); c, ou, blocs, k = t[i:fin], f"{f.name}/{ident}", [], 0
        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", ident): fautes.append(f"{ou} : identifiant à écrire en minuscules, chiffres et tirets")
        d = {"id": ident, "nom": nom, "matiere": m[1], "section": m[2], "formulaire": m[3], "rubrique": rub, "blocs": blocs, "motscles": [], "corrections": [], "ajout": False, "nature": "", "niveau": NIVEAUX["formulaires"].get(m[3], ""), "voir": []}
        while (y := re.compile(r"\s*(?:\\([A-Za-z]+)\s*(?:\[([^\]]*)\])?|(\S))").match(c, k)):
            if y[3] or y[1] not in CHAMPS: fautes.append(f"{ou} : hors des champs permis : {c[y.start():y.start()+50].strip()!r}"); break
            k, a = y.end(), []
            for _ in range(CHAMPS[y[1]]): v, k = arg(c, k); a.append(v)
            if y[1] == "motscles": d["motscles"] = [z.strip() for z in a[0].split(",") if z.strip()]
            elif y[1] == "moitie": pass  # mise en page du livre seulement
            elif y[1] == "ajout": d["ajout"] = True
            elif y[1] == "nature": d["nature"] = a[0]
            elif y[1] == "niveau": d["niveau"] = a[0]
            elif y[1] == "voir": d["voir"] = [z.strip() for z in a[0].split(",") if z.strip()]
            elif y[1] == "colonnes":
                blocs.append({"type": "colonnes", "titres": a})
                if not a[1].strip(): fautes.append(f"{ou} : deuxième colonne sans titre, la question de cours ne dirait pas ce qu'elle attend")
            elif y[1] == "ligne":
                if not any(b["type"] == "colonnes" for b in blocs): fautes.append(f"{ou} : \\ligne sans \\colonnes avant")
                if a[3].strip() and not next((b["titres"][2].strip() for b in reversed(blocs) if b["type"] == "colonnes"), "-"): fautes.append(f"{ou} : troisième colonne sans titre, sa remarque « {a[3][:30]} » ne s'imprime pas")
                blocs.append(dict(type="ligne", nom=a[0], gauche=a[1], droite=a[2], condition=a[3])); [controle(z, ou, M) for z in [a[1], a[2], *re.findall(r"\$([^$]*)\$", a[3])]]
            elif y[1] == "correction": d["corrections"].append({"ancien": a[0], "raison": a[1]})
            elif y[1] == "dessin":
                if not (R / "Figures" / f"{a[0]}.tex").exists(): fautes.append(f"{ou} : dessin absent {a[0]}")
                blocs.append({"type": "dessin", "nom": a[0]})
            elif y[1] == "valeur": blocs.append(dict(type="valeur", nom=a[0], symbole=a[1], valeur=a[2], unite=a[3])); [controle(z, ou, M) for z in a[1:]]
            else:
                blocs.append({"type": y[1], "tex": a[0]})
                for z in ([a[0]] if y[1] == "formule" else re.findall(r"\$([^$]*)\$", a[0])): controle(z, ou, M)
                if y[1] != "formule" and (w := [z for z in re.findall(r"\\([A-Za-z]+)", re.sub(r"\$[^$]*\$", "", a[0])) if z not in ("textbf", "textit", "emph", "og", "fg")]): fautes.append(f"{ou} : commande de texte non permise {w[:3]}")
        if re.search(r"\\mathrm\{[^{}]*\\mu\b", c): fautes.append(f"{ou} : µ perdu à l'impression ; écrire \\mu\\mathrm m")
        if any("°" in re.sub(r"\\text\{[^{}]*\}", "", z) for b in blocs for z in [b.get("tex", "") if b["type"] == "formule" else "", b.get("gauche", ""), b.get("droite", ""), *re.findall(r"(?<!\\)\$([^$]*)(?<!\\)\$", b.get("tex", "") if b["type"] == "texte" else "")]): fautes.append(f"{ou} : degré perdu à l'impression ; écrire ^\\circ")
        if m_grec := re.search(r"[\u0370-\u03ff]", re.sub(r"\\motscles\{[^{}]*\}", "", c)): fautes.append(f"{ou} : « {m_grec[0]} » arrête le livre ; écrire la lettre grecque dans une formule")
        if not d["motscles"]: fautes.append(f"{ou} : mots-clés absents")
        if d["nature"] not in NATURES: fautes.append(f"{ou} : \\nature absente ou inconnue ({', '.join(NATURES)}) ; {REGLE}")
        if d["niveau"] not in NIVEAUX["niveaux"]: fautes.append(f"{ou} : niveau absent ou inconnu ({', '.join(NIVEAUX['niveaux'])}) ; le donner au formulaire dans docs/niveaux.json, ou à la fiche par \\niveau")
        out.append(d)
    pratique, dernier, sans = lambda d: d["nature"] in ("formule", "loi"), None, None
    for d in out:
        if d["rubrique"] != dernier: dernier, autre = d["rubrique"], False
        if pratique(d) and autre: fautes.append(f"{f.name}/{d['id']} : formule après une définition, une propriété, un théorème ou une méthode dans « {dernier} » ; {REGLE}")
        autre = autre or not pratique(d)
    avec = {d["rubrique"] for d in out if pratique(d)}
    for d in out:
        if d["rubrique"] not in avec: sans = d["rubrique"]
        elif sans is not None: fautes.append(f"{f.name} : la rubrique « {sans} », sans formule, vient avant « {d['rubrique']} » ; {REGLE}"); break
    return out
if __name__ == "__main__":
    M, F = macros(), []
    for f in sorted((R / "Fiches").rglob("*.tex")): F += fiches(f.read_text(encoding="utf-8"), f, M)
    for f in [*(R / "Fiches").rglob("*.tex"), *(R / "Figures").rglob("*.tex"), *(R / "Settings").glob("*.tex")]:
        if re.search("tomc" + "zyk", f.read_text(encoding="utf-8"), re.I): fautes.append(f"{f.name} : nom de famille ; écrire ℓouis")
    vus = {}
    for d in F:
        if d["id"] in vus: fautes.append(f"identifiant en double : {d['id']} ({vus[d['id']]} et {d['formulaire']})")
        vus[d["id"]] = d["formulaire"]
    attente = sorted({f"{v} (depuis {d['id']})" for d in F for v in d["voir"] if v not in vus})
    if attente: print("renvois vers des fiches pas encore écrites :", ", ".join(attente[:20]))
    print(f"{len(F)} fiches, {sum(b['type'] in ('formule', 'ligne') for d in F for b in d['blocs'])} formules, {sum(b['type'] == 'dessin' for d in F for b in d['blocs'])} dessins, {sum(len(d['corrections']) for d in F)} corrections, {sum(d['ajout'] for d in F)} fiches ajoutées, {len(fautes)} fautes")
    for x in fautes[:60]: print("  -", x)
    if "--verifier" not in sys.argv:
        (R / "donnees").mkdir(exist_ok=True)
        (R / "donnees/formulaires.json").write_text(json.dumps(F, ensure_ascii=False, indent=1), encoding="utf-8")
        (R / "donnees/notations.json").write_text(json.dumps(M, ensure_ascii=False, indent=1), encoding="utf-8")
        L, der = ["% écrit par outils/extraire.py, ne pas modifier à la main"], None
        for d in F:
            for c in d["corrections"]:
                if der != (d["matiere"], d["formulaire"]): der = (d["matiere"], d["formulaire"]); L.append(f"\\Rubrique{{{der[0]}, {der[1]}}}")
                L.append(f"\\textbf{{{d['nom']}}}\\par Avant : {c['ancien']}\\par Raison : {c['raison']}\\par\\medskip")
        if der: (R / "docs/releve-des-corrections.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.exit(bool(fautes))
