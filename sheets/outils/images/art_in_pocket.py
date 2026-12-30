#!/usr/bin/env python3
"""Bring figures of Art in Pocket, by the same author, into the picture of the day: Images/<id>.webp and Images/grand/<id>.webp.

Usage:  python3 -B outils/images/art_in_pocket.py [--out DIR] [--part 1/2] [id ...]     every picture by default
        python3 -B outils/images/art_in_pocket.py --list

Needs numpy, Pillow, node, a Chromium browser, and the application's folder beside this project (https://github.com/luyi-louis/art-in-pocket),
or ART_IN_POCKET=<folder>. Each figure is computed by its own code there, src/figures/, on 2160 points a side or so; the smaller
picture is the same one on half the points. The captions are in Images/art-in-pocket.json."""
# SPDX-License-Identifier: Apache-2.0
import io, math, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
import style

ART = Path(os.environ.get("ART_IN_POCKET", Path(__file__).resolve().parents[4] / "art-in-pocket"))
# our name: the figure there, its settings as in the address of its page, width and height, and how finely each point is drawn
FIGURES = {
    "ruban-de-mobius": ("mobius-band", "zoom=1", 1080, 1080, 2),
    "rose-de-maurer": ("maurer-rose", "width=1.6", 1080, 1080, 1),
    "phyllotaxie": ("phyllotaxis", "", 1080, 1080, 1),
    "spirale-d-euler": ("clothoid", "", 1080, 1000, 1),
    "cellules-de-voronoi": ("voronoi-cells", "", 1080, 1080, 1),
    "poussiere-limite": ("limit-dust", "points=12&zoom=0.8", 1080, 1080, 1),
    "hypotrochoides": ("rolling-circles", "strands=3&width=1.6&palette=orchid", 1080, 1080, 1),
    "courbe-de-gosper": ("peano-gosper", "palette=orchid", 1080, 1040, 1),
    "fougere-de-barnsley": ("barnsley-fern", "", 1000, 1050, 1),
    "courbe-du-dragon": ("dragon-curve", "", 1080, 760, 1),
    "flocon-de-koch": ("koch-snowflake", "", 1000, 1050, 1),
    "arbre-de-pythagore": ("pythagoras-tree", "", 1080, 800, 1),
    "triangle-de-pascal": ("pascal-triangle", "modulus=7&rows=112", 1080, 960, 1),
    "attracteur-de-rossler": ("rossler-attractor", "", 1080, 1000, 2),
    "bras-de-galaxie": ("spiral-galaxy", "palette=orchid", 1080, 1000, 1),
    "chambre-a-bulles": ("bubble-chamber", "", 1080, 1000, 1),
    "toile-cosmique": ("cosmic-web", "palette=ember", 1080, 1000, 1),
    "nervures-d-une-feuille": ("leaf-veins", "", 1080, 1000, 1),
    "chemins-du-blob": ("slime-mould", "", 1080, 1080, 1),
    "rivieres-d-une-ile": ("river-island", "palette=glacier", 1080, 1080, 1),
    "nuages-qui-s-enroulent": ("rolling-clouds", "", 1080, 1000, 1),
    "empreinte-digitale": ("fingerprint", "palette=copper", 1000, 1050, 1),
    "lignes-de-champ-electrique": ("field-lines", "look=0&palette=ember", 1080, 1000, 1),
    "deux-galaxies-se-croisent": ("colliding-galaxies", "stars=3&glow=0.4&palette=orchid", 1080, 1000, 1),
    "modele-d-ising": ("ising-model", "", 1024, 1024, 1),
    "electron-et-deux-fentes": ("quantum-slits", "", 1024, 1024, 1),
    "cristal-de-neige": ("snow-crystal", "", 1080, 1080, 1),
    "corail-du-hasard": ("random-coral", "", 1080, 1080, 1),
    "tas-de-sable": ("sandpile", "power=14&palette=copper", 1080, 1080, 1),
    "automate-regle-30": ("cellular-automaton", "lines=120&palette=orchid", 1080, 870, 1),
    "bulle-de-savon": ("soap-bubble", "", 1080, 1080, 2),
    "carreaux-de-truchet": ("truchet-tiles", "", 1080, 1000, 2),
}

FINE = "rose-de-maurer hypotrochoides poussiere-limite deux-galaxies-se-croisent".split()   # allowed more bytes: the finest lines, and the dust
TRIMMED = "ruban-de-mobius attracteur-de-rossler arbre-de-pythagore courbe-du-dragon".split()


def drawn(name, folder):
    """The figure, as Art in Pocket draws it on twice our points each way."""
    figure, settings, w, h, fine = FIGURES[name]
    done = subprocess.run(["node", str(ART / "tools/draw.cjs"), str(folder), "--size", f"{2 * w}x{2 * h}", "--fine", str(fine), "--set", settings, figure], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"{name}: {done.stdout[-600:]} {done.stderr[-600:]}")
    im = Image.open(Path(folder) / f"{figure}.png").convert("RGB")
    if name in TRIMMED:   # the subject alone, with a margin, no narrower than square and no wider than 1.9
        x0, y0, x1, y1 = im.convert("L").point(lambda v: 255 if v > 8 else 0).getbbox(); m = round(.05 * max(x1 - x0, y1 - y0)); w, h = x1 - x0 + 2 * m, y1 - y0 + 2 * m
        w, h = max(w, h), max(h, math.ceil(max(w, h) / 1.9)); x, y = (x0 + x1 - w) // 2, (y0 + y1 - h) // 2; im = im.crop((x, y, x + w, y + h))
    return im


def kept(name, im, limit, out, full=False):
    """Written under the limit, a little smaller where the finest lines would otherwise be spoilt."""
    for part in (1, .87, .75):
        small = im if part == 1 else im.resize((round(im.width * part), round(im.height * part)), Image.LANCZOS); b = io.BytesIO(); small.save(b, "WEBP", quality=74, method=6)
        if b.tell() <= limit:
            break
    return style.save(name, np.asarray(small), limit, out, full)


if __name__ == "__main__":
    args = sys.argv[1:]; out = style.OUT; part, parts = 1, 1
    if "--list" in args:
        print("\n".join(FIGURES)); sys.exit()
    if "--out" in args:
        k = args.index("--out"); out = Path(args[k + 1]); del args[k:k + 2]
    if "--part" in args:
        k = args.index("--part"); part, parts = map(int, args[k + 1].split("/")); del args[k:k + 2]
    (out / "grand").mkdir(parents=True, exist_ok=True); failed = 0
    for name in (args or list(FIGURES))[part - 1::parts]:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="mordicus-art-") as d:
            big = drawn(name, d); small = big.resize((1080, round(1080 * big.height / big.width)), Image.LANCZOS)
            try:
                print(f"{name}: {kept(name, small, 170_000 if name in FINE else 130_000, out)}; grand {kept(name, big, 420_000 if name in FINE else 280_000, out / 'grand', True)}, {time.time() - t0:.0f} s", flush=True)
            except (AssertionError, SystemExit) as e:
                failed += 1; big.save(out / f"{name}-refused.png"); print(f"{name}: REFUSED, {e}", flush=True)
    sys.exit(bool(failed))
