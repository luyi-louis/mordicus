#!/usr/bin/env python3
"""The program shown under each computed picture: does it stand alone, and does it draw that picture?

  python3 -B tests/check-programs.py                 all of them read: Python and C compiled, no name missing (a minute)
  python3 -B tests/check-programs.py --run [id ...]  each one run in an empty folder, its picture compared with the published one.
                                                     Long: a program already run, and unchanged since, is not run again (build/programs-checked.json).
      --before <command>   put before each run, such as a queue for heavy work"""
# SPDX-License-Identifier: Apache-2.0
import builtins, hashlib, json, math, re, shutil, subprocess, symtable, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "tools")); sys.dont_write_bytecode = True
import picture_programs as programs

FAR = 4.0   # mean difference, out of 255, on a picture reduced to 270 points across: WebP alone gives less than 1.5
source = ROOT / "sheets"; faults = []


def missing(text):
    """Global names that nothing defines."""
    table = symtable.symtable(text, "p", "exec"); top = {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()} | set(dir(builtins)) | {"__name__"}; found = set()
    def deep(t):
        found.update(s.get_name() for s in t.get_symbols() if (s.is_global() or t is table) and s.is_referenced() and s.get_name() not in top and not (t is not table and t.get_name() == "top" and (s.is_assigned() or s.is_parameter())))
        for c in t.get_children(): deep(c)
    deep(table); return found


def read(name, p):
    text = programs.text(p); wrong = []
    if "SPDX" in text or "icen" in re.sub(r"silicen|licenc?iate", "", text.lower()): wrong.append("speaks of a licence: that belongs to the settings")
    if re.search(r"/home/|louis", text.lower()): wrong.append("a path or a name of the author's computer")
    if p["kind"] == "html":
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as f:
            f.write(re.search(r"<script>\n(.*)</script></html>", text, re.S)[1]); f.flush(); r = subprocess.run(["node", "--check", f.name], capture_output=True, text=True)
            if r.returncode: wrong.append(r.stderr[:300])
        return [f"{name}: {w}" for w in wrong]
    compile(text, name, "exec")
    if lost := missing(text): wrong.append(f"names missing: {sorted(lost)}")
    if c := [m for m in re.findall(r'r?"""(.*?)"""', text, re.S) if re.search(r"^#include|^void |^static |^double ", m, re.M)]:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "k.c").write_text("\n".join(([] if "_C = [" in text or 'STYLE' in text else []) + c if "_C = [" in text else ["\n".join(c[:1])])); parts = ["\n".join(c)] if "_C = [" in text else c
            for part in parts:
                (Path(d) / "k.c").write_text(part); r = subprocess.run(["cc", "-O0", "-w", "-fopenmp", "-shared", "-fPIC", "-Werror=implicit-function-declaration", "-Wl,--no-undefined", "-o", f"{d}/k.so", f"{d}/k.c", "-lm"], capture_output=True, text=True)
                if r.returncode and "_C = [" not in text: wrong.append("C: " + r.stderr[:400])
    return [f"{name}: {w}" for w in wrong]


TRIMMED = re.search(r'TRIMMED = "([^"]*)"', (source / "outils/images/art_in_pocket.py").read_text(encoding="utf-8"))[1].split()
def trimmed(im):
    x0, y0, x1, y1 = im.convert("L").point(lambda v: 255 if v > 8 else 0).getbbox(); m = round(.05 * max(x1 - x0, y1 - y0)); w, h = x1 - x0 + 2 * m, y1 - y0 + 2 * m
    w, h = max(w, h), max(h, math.ceil(max(w, h) / 1.9)); x, y = (x0 + x1 - w) // 2, (y0 + y1 - h) // 2; return im.crop((x, y, x + w, y + h))


def small(im): return np.asarray(im.convert("RGB").resize((270, round(270 * im.height / im.width)), Image.LANCZOS), float)


def run(name, p, before):
    text = programs.text(p); (ROOT / "build").mkdir(exist_ok=True); d = Path(tempfile.mkdtemp(prefix="program-", dir=ROOT / "build")); t = time.time()   # not in /tmp: a browser installed by snap cannot read it
    try:
        (d / f"{name}.{p['kind']}").write_text(text, encoding="utf-8")
        if p["kind"] == "py": r = subprocess.run([*before, sys.executable, "-B", f"{name}.py"], cwd=d, capture_output=True, text=True)
        else:
            if "three.js" in p["need"]: shutil.copy(source.parents[1] / "art-in-pocket/src/vendor/three.js", d)
            r = subprocess.run([*before, "node", str(ROOT / "tests/draw-page.cjs"), str(d / f"{name}.html"), str(d / f"{name}.png")], capture_output=True, text=True)
        if r.returncode or not (d / f"{name}.png").exists(): return f"does not run: {(r.stderr or r.stdout)[-500:]}", None, time.time() - t
        drawn = Image.open(d / f"{name}.png").convert("RGB")
        if name in TRIMMED: drawn = trimmed(drawn)   # published without the ground around the subject
        mine, there = small(drawn), small(Image.open(source / "Images" / f"{name}.webp")); k = min(mine.shape[0], there.shape[0])
        if abs(mine.shape[0] - there.shape[0]) > 2: return f"another shape: {mine.shape[:2]} for {there.shape[:2]}", None, time.time() - t
        mine, there = mine[:k], there[:k]
        far = float(np.abs(mine - there).mean()); return (f"another picture: {far:.1f} out of 255" if far > FAR else ""), far, time.time() - t
    finally: shutil.rmtree(d)


if __name__ == "__main__":
    args = sys.argv[1:]; before = []
    if "--before" in args: k = args.index("--before"); before = args[k + 1].split(); del args[k:k + 2]
    running = "--run" in args; ids = [a for a in args if a != "--run"]; found = programs.every(source, ids or None)
    computed = {i for f in (source / "Images").glob("*.json") for x in json.loads(f.read_text(encoding="utf-8")) if x["source"]["sorte"] == "calcul" for i in [x["id"], *(v["fichier"] for v in x.get("vues", []))]}
    if not ids: faults += [f"{i}: no program" for i in sorted(computed - set(found))]
    if not running:
        with ThreadPoolExecutor(4) as pool: faults += [w for l in pool.map(lambda x: read(*x), found.items()) for w in l]
    else:
        ledger = ROOT / "build/programs-checked.json"; ledger.parent.mkdir(exist_ok=True); done = json.loads(ledger.read_text()) if ledger.exists() else {}
        for name, p in found.items():
            key = hashlib.sha256(programs.text(p).encode() + (source / "Images" / f"{name}.webp").read_bytes()).hexdigest()
            if done.get(name, {}).get("key") == key and not done[name]["wrong"]: continue
            wrong, far, took = run(name, p, before); done[name] = {"key": key, "wrong": wrong, "far": far, "seconds": round(took)}; ledger.write_text(json.dumps(done, indent=1, ensure_ascii=False))
            print(f"{'BAD' if wrong else 'ok '} {name}: {wrong or f'{far:.2f} out of 255'}, {took:.0f} s", flush=True)
            if wrong: faults.append(f"{name}: {wrong}")
    print("\n".join(faults[:60])); print(f"{len(found)} programs {'run' if running else 'read'}, {len(faults)} faults"); sys.exit(bool(faults))
