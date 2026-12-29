#!/usr/bin/env python3
"""Lit Exercices/<matière>/<section>.tex et écrit donnees/exercices.json pour le mode apprentissage de l'application.
Lit aussi Exercices/Écoles.txt, le résultat du concours, et écrit donnees/ecoles.json : chaque note de 0 à 20 doit mener quelque part.
Lit aussi Exercices/Khôlleurs.txt, les répliques après une réponse, et écrit donnees/colleurs.json.
Refuse : fiche inconnue, moins de trois versions fausses, version en double, trou absent, macro inconnue de l'application.
Usage : python3 -B outils/extraire_exercices.py [--verifier]   (--verifier : contrôle seul, n'écrit rien). Format : docs/consignes-exercices.md"""
# SPDX-License-Identifier: Apache-2.0
import collections, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extraire as E
TYPES = ("erreur", "trou", "ordre", "homogene", "dessin", "nom", "mot", "ecriture", "sens", "analogie", "equation", "phrase", "graphe"); IMAGES = ("dessin", "graphe"); MOTS = ("nom", "mot", "sens", "analogie", "equation", "phrase")   # réponses en images, en mots ; les autres en formules
CHAMPS = {"enonce": 1, "formule": 1, "dessin": 1, "juste": 1, "faux": 2, "memo": 1, "replique": 1, "gag": 1, "indice": 1}
CAS = {"erreur": "erreur", "trou": "trou", "homogène": "homogene", "ordre": "ordre", "dessin": "dessin", "mot": "mot", "indice": "indice", "série": "serie", "juste": "juste", "sens": "sens", "analogie": "analogie", "équation": "equation", "phrase": "phrase", "graphe": "graphe"}
def propre(t): return re.sub(r" ([?!:;»])", "\u00a0\\1", t.replace("« ", "«\u00a0").replace("'", "’"))   # typographie des phrases qui ne passent pas par LaTeX
serre = lambda t: re.sub(r"\\[,;:!]|\s", "", t)

def lire(f, fiches, M):
    t = re.sub(r"(?<!\\)%.*", "", f.read_text(encoding="utf-8")); i = t.index("\\Exercices") + len("\\Exercices"); tete = []
    for _ in range(5): a, i = E.arg(t, i); tete.append(a)
    d = dict(zip(("matiere", "nom", "formulaire", "niveaux", "rappel"), tete)); d["exercices"] = []; faute = E.fautes.append
    for n, m in enumerate(re.finditer(r"\\begin\{exercice\}(.*?)\\end\{exercice\}", t, re.S), 1):
        b, j = m[1], 0; (fiche, j), = [E.arg(b, j)]; (niveau, j), = [E.arg(b, j)]; (type_, j), = [E.arg(b, j)]
        ou = f"{f.stem} n° {n} ({fiche}, {type_})"; x = {"fiche": fiche, "niveau": int(niveau), "type": type_, "faux": []}
        while c := re.compile(r"\s*\\([a-z]+)\s*(?:\[(\d)\])?").match(b, j):
            nom, j = c[1], c.end(); a = []
            if nom not in CHAMPS: faute(f"{ou} : champ inconnu, {nom}"); break
            for _ in range(CHAMPS[nom]): v, j = E.arg(b, j); a.append(v)
            if nom == "faux": x["faux"].append([*a, int(c[2] or 1)])
            elif nom in x: faute(f"{ou} : deux fois {nom}")
            else: x[nom] = a[0]
        if b[j:].strip(): faute(f"{ou} : reste non lu, {b[j:].strip()[:60]!r}")
        if fiche not in fiches: faute(f"{ou} : fiche inconnue")
        if type_ not in TYPES: faute(f"{ou} : type inconnu")
        if x["niveau"] not in (1, 2, 3): faute(f"{ou} : niveau 1, 2 ou 3")
        for k in ("enonce", "juste"):
            if not x.get(k): faute(f"{ou} : {k} absent"); x[k] = ""
        if len(x["faux"]) < 3: faute(f"{ou} : {len(x['faux'])} versions fausses, il en faut trois au moins")
        toutes = [serre(v) for v in [x["juste"], *(v[0] for v in x["faux"])]]
        if len(set(toutes)) < len(toutes): faute(f"{ou} : deux versions identiques")
        if any(not v[1] for v in x["faux"]): faute(f"{ou} : raison d'une version fausse absente")
        if (type_ == "trou") != (x.get("formule", "").count("\\trou") == 1): faute(f"{ou} : un \\trou, et un seul, pour ce type seulement")
        if (type_ in ("trou", "equation")) != ("formule" in x): faute(f"{ou} : un champ formule, pour les types trou et equation seulement")
        if type_ == "ordre" and not x.get("memo"): faute(f"{ou} : memo absent, il donne le calcul ou la valeur exacte")
        deux = [v for v in x["faux"] if v[2] == 2]
        if deux and (x["niveau"] == 1 or type_ not in ("erreur", "homogene")): faute(f"{ou} : deux erreurs, seulement aux niveaux 2 et 3, pour une formule entière")
        if any(v[2] not in (1, 2) for v in x["faux"]): faute(f"{ou} : une ou deux erreurs, pas plus")
        versions = [x["juste"], *(v[0] for v in x["faux"])]
        for image in versions if type_ in IMAGES else [x["dessin"]] if x.get("dessin") else []:
            if not (E.R / "Figures/Exercices" / f"{image}.tex").is_file(): faute(f"{ou} : dessin absent, {image!r}")
        if x.get("indice") and (type_ in IMAGES or "dessin" in x): faute(f"{ou} : un indice est un dessin, la question en a déjà un")
        if x.get("indice"):
            x["indice"] = x["indice"] if "/" in x["indice"] else f"Exercices/{x['indice']}"
            if not (E.R / "Figures" / f"{x['indice']}.tex").is_file(): faute(f"{ou} : dessin d'indice absent, {x['indice']!r}")
        if x.get("gag") and not (E.R / "Figures/Exercices" / f"{x['gag']}.tex").is_file(): faute(f"{ou} : gag absent, {x['gag']!r}")
        if x.get("gag") and x.get("replique"): faute(f"{ou} : un gag ou une réplique, pas les deux")
        if (type_ == "nom" and "dessin" not in x) or ("dessin" in x and type_ not in ("nom", "sens")): faute(f"{ou} : un champ dessin, obligatoire pour le type nom, permis pour sens")
        maths = [x.get("formule", "").replace("\\trou", ""), *(versions if type_ not in IMAGES + MOTS else [])]
        for prose in (x["enonce"], x.get("memo", ""), *(v[1] for v in x["faux"]), *(versions if type_ in MOTS else [])):
            p = re.split(r"(?<!\\)\$", prose); maths += p[1::2]
            if len(p) % 2 == 0: faute(f"{ou} : $ non fermé, {prose[:50]}")
        for v in maths: E.controle(v, ou, M)
        d["exercices"].append(x)
    return d

def ecoles(f, sections):
    """Une ligne : règle | école / école | phrase. La première ligne qui convient l'emporte ; une section absente la rend muette."""
    out, muettes = [], []
    for n, l in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        if not l.strip() or l.lstrip().startswith("#"): continue
        ou, c = f"{f.stem} ligne {n}", [x.strip() for x in l.split("|")]; r = {"de": 0, "a": 20, "fort": [], "faible": []}
        if len(c) not in (2, 3) or not c[1]: E.fautes.append(f"{ou} : règle | école | phrase"); continue
        for q in (x.strip() for x in c[0].split(",")):
            if m := re.fullmatch(r"(\d+)(?:\s*à\s*(\d+))?", q): r["de"], r["a"] = int(m[1]), int(m[2] or m[1])
            elif m := re.fullmatch(r"(fort|faible) en (.+)", q): r[m[1]].append(m[2])
            else: E.fautes.append(f"{ou} : règle non comprise, {q!r}")
        if not 0 <= r["de"] <= r["a"] <= 20: E.fautes.append(f"{ou} : note entre 0 et 20")
        if absentes := [s for s in r["fort"] + r["faible"] if s not in sections]: muettes.append(f"{c[1]} ({', '.join(absentes)})"); continue
        out.append({**r, "ecoles": [propre(x.strip()) for x in c[1].split("/") if x.strip()], "phrase": propre(c[2]) if len(c) == 3 else ""})
    seules = [r for r in out if not r["fort"] + r["faible"]]
    if manque := [k for k in range(21) if not any(r["de"] <= k <= r["a"] for r in seules)]: E.fautes.append(f"{f.stem} : aucune ligne pour les notes {manque}")
    if muettes: print("Écoles muettes, section à écrire :", " ; ".join(muettes))
    return out

def repliques(f):
    """Une ligne : cas | réplique du khôlleur."""
    out = {v: [] for v in CAS.values()}
    for n, l in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        if not l.strip() or l.lstrip().startswith("#"): continue
        c = [x.strip() for x in l.split("|", 1)]
        if len(c) < 2 or c[0] not in CAS or not c[1]: E.fautes.append(f"{f.stem} ligne {n} : cas | réplique, cas parmi {', '.join(CAS)}"); continue
        out[CAS[c[0]]].append(propre(c[1]))
    if vides := [k for k, v in CAS.items() if not out[v]]: E.fautes.append(f"{f.stem} : aucune réplique pour {', '.join(vides)}")
    return out

def main():
    fiches = {m for f in (E.R / "Fiches").rglob("*.tex") for m in re.findall(r"\\begin\{fiche\}(?:\[\w+\])?\{([^}]*)\}", f.read_text(encoding="utf-8"))}
    M = E.macros(); out = [lire(f, fiches, M) for m in E.SECTIONS for f in sorted((E.R / "Exercices" / m).glob("*.tex"))]
    titres = {i: r for f in (E.R / "Fiches").rglob("*.tex") for r, corps in re.findall(r"\\Rubrique\{((?:[^{}]|\{[^{}]*\})*)\}([\s\S]*?)(?=\\Rubrique\{|\Z)", f.read_text(encoding="utf-8")) for i in re.findall(r"\\begin\{fiche\}(?:\[\w+\])?\{([^}]*)\}", corps)}   # rubrique de chaque fiche : un axe de la surface des résultats
    for r in sorted({titres[x["fiche"]] for d in out for x in d["exercices"] if "$" in titres.get(x["fiche"], "")}): E.fautes.append(f"rubrique « {r} » : une formule dans un titre ne s'affiche pas sur la surface des résultats")
    liste = E.R / "Exercices/Écoles.txt"; prix = ecoles(liste, {d["nom"] for d in out}) if liste.exists() else []
    mots = E.R / "Exercices/Khôlleurs.txt"; dits = repliques(mots) if mots.exists() else {}
    if not E.fautes and "--verifier" not in sys.argv: (E.R / "donnees/colleurs.json").write_text(json.dumps(dits, ensure_ascii=False, indent=1), encoding="utf-8")
    if not E.fautes and "--verifier" not in sys.argv: (E.R / "donnees").mkdir(exist_ok=True); (E.R / "donnees/ecoles.json").write_text(json.dumps(prix, ensure_ascii=False, indent=1), encoding="utf-8")
    if not E.fautes and "--verifier" not in sys.argv: (E.R / "donnees").mkdir(exist_ok=True); (E.R / "donnees/exercices.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for d in out: print(f"{d['nom']} : {len(d['exercices'])} exercices", dict(sorted(collections.Counter((x["niveau"], x["type"]) for x in d["exercices"]).items())))
    print(f"Concours : {len(prix)} lignes, {len({e for r in prix for e in r['ecoles']})} résultats ; khôlleurs : {sum(map(len, dits.values()))} répliques")
    for x in E.fautes: print("FAUTE", x)
    print(len(E.fautes), "fautes"); return bool(E.fautes)
if __name__ == "__main__": sys.exit(main())
