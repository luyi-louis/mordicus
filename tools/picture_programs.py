#!/usr/bin/env python3
"""The program that draws each picture of the day, alone in one file: what the reader of the desktop application copies or saves.

  python3 -B tools/picture_programs.py sheets <folder> [id ...]     write the programs, to run them (tests/check-programs.py)

The pictures are drawn by the programs of sheets/outils/images, several pictures to a program and a common style.py. For one
picture, only what its function needs is kept: Python by the names it uses (ast and symtable), the C text function by function.
Nothing is rewritten but the names: `style.glow` becomes `glow`, or `style_glow` where the program has a `glow` of its own.
Figures of Art in Pocket are JavaScript: tools/figure_page.mjs makes one page that draws the figure in any browser."""
# SPDX-License-Identifier: Apache-2.0
import ast, json, os, re, subprocess, symtable, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
END = '''if __name__ == "__main__":
    rgb = np.asarray({draw}())
    rgb = {finish}(rgb / 255 if rgb.dtype == np.uint8 else rgb)
    Image.fromarray((rgb * 255 + .5).astype(np.uint8)).save("{name}.png")
'''


# ---------------------------------------------------------------- C, function by function
def bare(text):
    """The same text, its comments and strings blanked: positions do not move."""
    return re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])\'', lambda m: re.sub(r"[^\n]", " ", m[0]), text, flags=re.S)


def c_items(text):
    """[(the text of an item, the names it defines, the names it uses)], comments kept with what follows them."""
    plain, items, start, i, n = bare(text), [], 0, 0, len(text)
    while i < n:
        line = plain[i:(plain.find("\n", i) + 1) or n]
        if not line.strip(): i += len(line); continue
        if line.lstrip().startswith("#"):
            end = i
            while True:
                stop = (plain.find("\n", end) + 1) or n; more = plain[end:stop].rstrip("\n").endswith("\\"); end = stop
                if not more or end >= n: break
        else:
            end, depth, braces = i, 0, False
            while end < n:
                c = plain[end]; end += 1
                if c in "({[": depth += 1; braces |= c == "{"
                elif c in ")}]": depth -= 1
                if not depth and (c == ";" or c == "}" and not re.match(r"\s*(;|\w|\*|,|=)", plain[end:end + 40] if not re.match(r"\s*\n", plain[end:]) else "")): break
            stop = plain.find("\n", end); rest = plain[end:stop if stop >= 0 else n]
            if not rest.strip(): end = stop + 1 if stop >= 0 else n   # with the comment at the end of its line
        body = plain[i:end]
        if m := re.match(r"\s*#\s*define\s+(\w+)", body): names = {m[1]}
        elif body.lstrip().startswith("#"): names = None   # an include, a pragma: always kept
        else:
            head = body.split("{")[0] if re.search(r"\)\s*\{", body) else body
            names = {m[1]} if (m := re.search(r"(\w+)\s*\([^()]*(?:\([^()]*\)[^()]*)*\)\s*(?:__attribute__.*)?$", head.strip())) and "{" in body and "=" not in head else set(re.findall(r"[A-Za-z_]\w*(?=\s*(?:\[[^\]]*\]\s*)*(?:=|,|;|\())", re.sub(r"\{.*?\}", "", body, flags=re.S))) | set(re.findall(r"\b(?:struct|union|enum)\s+(\w+)", body)) | (set(re.findall(r"(\w+)\s*;\s*$", body)) if re.match(r"\s*typedef", body) else set()) | (set(re.findall(r"\w+", body)) if re.match(r"\s*enum", body) else set())
        items.append((text[start:end].strip("\n"), names, set(re.findall(r"[A-Za-z_]\w*", body)))); start = i = end
    return items


def pruned(text, wanted):
    """The C text, only what the functions `wanted` need."""
    items = c_items(text); keep, todo = set(), set(wanted)
    while todo:
        name = todo.pop()
        for k, (_, names, uses) in enumerate(items):
            if k not in keep and names and name in names: keep.add(k); todo |= uses - {name}
    known, there = {n for _, names, _ in items for n in names or ()}, {n for k in keep for n in items[k][1]}   # a pragma goes with the names it speaks of
    return "\n".join(t for k, (t, names, uses) in enumerate(items) if k in keep or names is None and not uses & known - there) if keep else ""


# ---------------------------------------------------------------- Python, statement by statement
class Module:
    def __init__(self, path):
        self.text = path.read_text(encoding="utf-8"); self.lines = self.text.splitlines(); self.tree = ast.parse(self.text); self.name = path.stem
        table = symtable.symtable(self.text, str(path), "exec"); self.tables = {(t.get_name(), t.get_lineno()): t for t in table.get_children()}
        self.imports, self.units, self.where, self.pictures = {}, [], {}, {}
        for s in self.tree.body:
            if isinstance(s, (ast.Import, ast.ImportFrom)):
                for a in s.names: self.imports[a.asname or a.name.split(".")[0]] = (getattr(s, "module", None), a)
                continue
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant): continue
            if isinstance(s, ast.If) and "__main__" in ast.unparse(s.test): continue
            first = min([s.lineno] + [d.lineno for d in getattr(s, "decorator_list", [])]); last = s.end_lineno
            if self.units and first <= self.units[-1]["last"]: u = self.units[-1]; u["last"] = max(last, u["last"]); u["nodes"].append(s)
            else: u = {"first": first, "last": last, "nodes": [s]}; self.units.append(u)
            for d in getattr(s, "decorator_list", []):
                if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "picture": self.pictures[d.args[0].value] = s.name
        for k, u in enumerate(self.units):
            u["defines"] = {n for s in u["nodes"] for n in self.defined(s)}; u["uses"] = {n for s in u["nodes"] for n in self.used(s)}
            u["style"] = {n.attr for s in u["nodes"] for n in ast.walk(s) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "style"}
            u["words"] = {n.value for s in u["nodes"] for n in ast.walk(s) if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"\w+", n.value)} | {n.attr for s in u["nodes"] for n in ast.walk(s) if isinstance(n, ast.Attribute)}
            for n in u["defines"]: self.where.setdefault(n, []).append(k)
        self.bound = {n.id for n in ast.walk(self.tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {a.arg for a in ast.walk(self.tree) if isinstance(a, ast.arg)} | {n for u in self.units for n in u["defines"]} | set(self.imports)
        self.from_style = {k for k, (m, _) in self.imports.items() if m == "style"}

    @staticmethod
    def defined(s):
        if isinstance(s, (ast.FunctionDef, ast.ClassDef)): return {s.name}
        return {n.id for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

    def used(self, s):
        if not isinstance(s, (ast.FunctionDef, ast.ClassDef)): return {n.id for n in ast.walk(s) if isinstance(n, ast.Name)}
        outside = [d for d in s.decorator_list if getattr(getattr(d, "func", None), "id", "") not in ("picture", "check")] + (s.args.defaults + [d for d in s.args.kw_defaults if d] if isinstance(s, ast.FunctionDef) else s.bases)
        found = {n.id for d in outside for n in ast.walk(d) if isinstance(n, ast.Name)}
        def deep(t): found.update(x.get_name() for x in t.get_symbols() if x.is_global() and not (t.get_name() == "top" and (x.is_assigned() or x.is_parameter()))); [deep(c) for c in t.get_children()]  # symtable takes a function named "top" for the module
        deep(self.tables[s.name, min([s.lineno] + [d.lineno for d in s.decorator_list])] if (s.name, min([s.lineno] + [d.lineno for d in s.decorator_list])) in self.tables else self.tables[s.name, s.lineno]); return found

    def closure(self, names):
        """The units needed, the names of the common style they use."""
        keep, todo = set(), set(names)
        while todo:
            for k in self.where.get(todo.pop(), []):
                if k not in keep: keep.add(k); todo |= self.units[k]["uses"]
        return sorted(keep)

    def source(self, k, renamed, c_names):
        """The text of a unit: decorators of the bank off, names of the common style changed, C text pruned."""
        u = self.units[k]; lines = self.lines[u["first"] - 1:u["last"]]; edits = []
        above = u["first"] - 2; comments = []
        while above >= 0 and self.lines[above].startswith("#") and not self.lines[above].startswith("# --"): comments.insert(0, self.lines[above]); above -= 1
        def edit(node, old, new):  # columns are counted in bytes
            edits.append((node.lineno - u["first"], node.col_offset, len(old.encode()), new))
        for s in u["nodes"]:
            local = {n.id for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {a.arg for a in ast.walk(s) if isinstance(a, ast.arg)} if isinstance(s, (ast.FunctionDef, ast.ClassDef)) else set()
            stated = {x for g in ast.walk(s) if isinstance(g, ast.Global) for x in g.names}
            for n in ast.walk(s):
                if self.name != "style" and isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "style": edit(n.value, f"style.{n.attr}", renamed.get(n.attr, n.attr))
                elif self.name == "style" and isinstance(n, ast.Name) and n.id in renamed and (n.id not in local or n.id in stated): edit(n, n.id, renamed[n.id])
                elif self.name == "style" and isinstance(n, ast.Global):
                    for x in n.names:
                        if x in renamed: at = lines[n.lineno - u["first"]].index(x); edits.append((n.lineno - u["first"], at, len(x), renamed[x]))
            if self.name == "style" and isinstance(s, (ast.FunctionDef, ast.ClassDef)) and s.name in renamed: at = lines[s.lineno - u["first"]].index(s.name); edits.append((s.lineno - u["first"], at, len(s.name), renamed[s.name]))
        for row, col, size, new in sorted(set(edits), reverse=True):
            b = lines[row].encode(); old = b[col:col + size].decode(); assert old.split(".")[-1] in new, (self.name, lines[row], old, new); lines[row] = (b[:col] + new.encode() + b[col + size:]).decode()
        off = {d.lineno - u["first"] for s in u["nodes"] for d in getattr(s, "decorator_list", []) if getattr(getattr(d, "func", None), "id", "") in ("picture", "check")}
        text = "\n".join(comments + [l for i, l in enumerate(lines) if i not in off])
        def c(m):
            less = pruned(m[2], c_names); return f"{m[1]}\n{less}\n{m[3]}" if less else ""
        if is_c(u): text = re.sub(r'(r?""")(.*?)(""")', c, text, flags=re.S)
        for m in re.findall(r"^.*\b_LIB\.(\w+)\.(?:restype|argtypes) = .*$", text, re.M):
            if m not in c_names: text = re.sub(rf"^.*\b_LIB\.{m}\.(?:restype|argtypes) = .*\n?", "", text, flags=re.M)
        return text


def is_c(u): return any(isinstance(n, ast.Constant) and isinstance(n.value, str) and re.search(r"^(static |void |double |#include|#define)", n.value, re.M) for s in u["nodes"] for n in ast.walk(s))


def c_defined(module):
    """Every name of the C texts of a program."""
    return {n for u in module.units if is_c(u) for s in u["nodes"] for x in ast.walk(s) if isinstance(x, ast.Constant) and isinstance(x.value, str) and "\n" in x.value for _, names, _ in c_items(x.value) for n in names or ()}


def imported(modules, texts):
    """The imports that the text uses, one line for the plain ones, one per package for the others."""
    words = set(re.findall(r"[A-Za-z_]\w*", re.sub(r'r?"""(.*?)"""', "", "\n".join(texts), flags=re.S))); plain, others = {}, {}
    for m in modules:
        for bound, (package, a) in m.imports.items():
            if bound in words and package != "style" and a.name != "style":
                (plain if package is None else others.setdefault(package, {}))[f"{a.name} as {a.asname}" if a.asname else a.name] = 1
    single = sorted(x for x in plain if " as " not in x)
    return "\n".join(([f"import {', '.join(single)}"] if single else []) + [f"import {x}" for x in sorted(plain) if " as " in x] + [f"from {p} import {', '.join(sorted(o))}" for p, o in sorted(others.items(), key=lambda x: (x[0] != "pathlib", x[0]))])


def bundle(module, style, name):
    """[(kind, text)]: the pieces of one program, in order. The kind "own" is the function that draws the picture."""
    draw = module.pictures[name]; clash = {n: f"style_{n}" for n in style.where if n in module.bound - module.from_style}
    def words(m, units): return {w for k in units for w in m.units[k]["words"] | m.units[k]["uses"]}
    own = module.closure({draw})
    for _ in range(3):  # what the C calls is known once the units are: `lib` is kept by `call`, KERNELS by `lib`
        needed = {n for k in own for n in module.units[k]["style"]} | (module.from_style & {n for k in own for n in module.units[k]["uses"]}) | {"finish"}
        common = style.closure(needed)
    # statements that add C text to a list (dynamique.py): those that hold a function called
    c = c_defined(module); called = {w for w in words(module, [k for k in own if not is_c(module.units[k])]) if w in c}
    called -= {m for k in own for m in re.findall(r"_LIB\.(\w+)\.restype", "\n".join(module.lines[module.units[k]["first"] - 1:module.units[k]["last"]])) if not any(m in module.units[j]["words"] for j in own if j != k)}
    if any("_C" in module.units[k]["defines"] for k in own):
        extra = [k for k, u in enumerate(module.units) if k not in own and u["uses"] == {"kernel"} and is_c(u)]
        everything = [x.value for k in own + extra for s in module.units[k]["nodes"] for x in ast.walk(s) if isinstance(x, ast.Constant) and isinstance(x.value, str) and is_c(module.units[k])]
        items = [i for t in everything for i in c_items(t)]; todo, full = set(called), set()
        while todo:
            n = todo.pop(); full.add(n); todo |= {u for _, names, uses in items if names and n in names for u in uses if u in c} - full
        called = full; own = sorted(set(own + extra + module.closure({"kernel"})))
    c_style = c_defined(style); called_style = {w for w in words(style, [k for k in common if not is_c(style.units[k])]) if w in c_style}
    pieces = [("style", style.source(k, clash, called_style)) for k in common] + [("own" if draw in module.units[k]["defines"] else "help", module.source(k, clash, called)) for k in own]
    pieces = [(k, t) for k, t in pieces if t.strip() and not re.fullmatch(r"kernel\(\s*\)", t.strip())]
    end = END.format(draw=draw, finish=clash.get("finish", "finish"), name=name); head = imported([style, module], [t for _, t in pieces] + [end])
    return [("import", head), *pieces, ("end", end)]


def needs(pieces):
    """What the reader must have, in the words of the application."""
    text = "\n".join(t for _, t in pieces); found = [n for n, m in (("numpy", "numpy"), ("scipy", "scipy"), ("Pillow", "PIL"), ("matplotlib", "matplotlib")) if re.search(rf"^(import|from) {m}\b", text, re.M)]
    return found + (["un compilateur C (cc)"] if '["cc"' in text else [])


def every(source, only=None):
    """{picture: pieces}, the docstring first; the figures of Art in Pocket left out when its folder is not beside this one."""
    folder = source / "outils/images"; style = Module(folder / "style.py"); found = {}
    titles = {i: x["titre"] for f in (source / "Images").glob("*.json") for x in json.loads(f.read_text(encoding="utf-8")) if x["source"]["sorte"] == "calcul" for i in [x["id"], *(v["fichier"] for v in x.get("vues", []))]}
    plain = lambda t: re.sub(r"\$([^$]*)\$", lambda m: re.sub(r"\\[a-z]+ ?|[{}\\]", "", m[1]), t)
    for p in sorted(folder.glob("*.py")):
        if p.stem in ("style", "art_in_pocket", "chapitres"): continue
        module = Module(p)
        for name in module.pictures:
            if name not in titles or only and name not in only: continue
            pieces = bundle(module, style, name); need = needs(pieces)
            head = f'"""{plain(titles[name])}. Image du jour de Mordicus.\n\npython3 {name}.py écrit {name}.png dans le dossier courant.\nIl faut {", ".join(need[:-1])} et {need[-1]}."""'
            found[name] = {"kind": "py", "need": need, "pieces": [("head", head), *pieces]}
    art = Path(os.environ.get("ART_IN_POCKET", source.parents[1] / "art-in-pocket"))
    table = next(s.value for s in ast.parse((folder / "art_in_pocket.py").read_text(encoding="utf-8")).body if isinstance(s, ast.Assign) and s.targets[0].id == "FIGURES")
    figures = {n: v for n, v in ast.literal_eval(table).items() if n in titles and (not only or n in only)}
    if figures and (art / "src/engine.js").exists():
        done = subprocess.run(["node", "--expose-internals", "--no-warnings", str(ROOT / "tools/figure_page.mjs"), str(art)], input=json.dumps({n: [*v, plain(titles[n])] for n, v in figures.items()}), capture_output=True, text=True)
        if done.returncode: raise SystemExit(done.stderr)
        for n, pieces in json.loads(done.stdout).items(): found[n] = {"kind": "html", "need": ["un navigateur"] + (["three.js"] if any('src="three.js"' in p[1] for p in pieces) else []), "pieces": [tuple(p) for p in pieces]}
    elif figures: print(f"{len(figures)} figures of Art in Pocket without their program: its folder is not beside this one ({art})", file=sys.stderr)
    return found


def spaced(program):
    """[(kind, text)], each text with the empty lines above it: put end to end, they are the whole file."""
    gap, out = "\n\n\n" if program["kind"] == "py" else "\n", []
    for kind, t in program["pieces"]:
        above = "" if not out else "\n\n" if kind == "import" or not re.match(r"(def|class|@|#|if )", t) else gap
        out.append((kind, above + t.strip("\n")))
    return out


def text(program): return "".join(t for _, t in spaced(program)) + "\n"


def packed(programs):
    """What the page reads (src/day.js): the texts once each, and for each picture its extension, what it needs, the rank of its texts and which one draws."""
    texts, rank, of = [], {}, {}
    for name, p in programs.items():
        own = []
        for _, t in spaced(p):
            if t not in rank: rank[t] = len(texts); texts.append(t)
            own.append(rank[t])
        of[name] = [p["kind"], p["need"], own, [k for k, _ in p["pieces"]].index("own")]
    return {"texts": texts, "of": of}


if __name__ == "__main__":
    source, to, only = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3:]; to.mkdir(parents=True, exist_ok=True); total = 0
    for name, p in every(source, only).items(): t = text(p); total += len(t); (to / f"{name}.{p['kind']}").write_text(t, encoding="utf-8")
    print(f"{len(list(to.iterdir()))} programs, {total / 1e6:.2f} MB")
