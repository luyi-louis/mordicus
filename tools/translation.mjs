// The texts of the application, to be translated elsewhere, then the file made from the translation. How it goes: docs/translation.md.
//   node --expose-internals tools/translation.mjs list [<folder>]                                  every text, in <folder>/texts.jsonl (build/translation by default)
//   node --expose-internals tools/translation.mjs pack <code> <name> <translation.jsonl> [--strict]   checks it and writes src/content/language-<code>.js; what is missing or damaged stays in French, and is listed
// One text a line: { id, kind, fr, where, forms?, marks? }. A formula, a tag, a name to fill in are masked, ⟦1⟧, ⟦2⟧…, and listed in `marks`: a translator, even a small model, never sees nor breaks them.
// One translation a line: { id, to }, with the same marks; `to` is an object, { one, other, … }, for a text that depends on a number. The id is a print of the French: a sentence rewritten has another one, and its old translation is no longer used.
// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs"; import path from "node:path"; import { createHash } from "node:crypto"; import { createRequire } from "node:module"; import { fileURLToPath } from "node:url";
const { parse } = createRequire(import.meta.url)("internal/deps/acorn/acorn/dist/acorn"), root = path.join(path.dirname(fileURLToPath(import.meta.url)), ".."), src = path.join(root, "src"), read = f => fs.readFileSync(path.join(src, f), "utf8");
const MASKED = /\\\(.*?\\\)|\$[^$]*\$|<[^>]+>|&#?\w+;|\{[^{}\s]+\}/gs, letters = t => /\p{L}{2}/u.test(t.replace(MASKED, " ")), print = t => createHash("sha256").update(t).digest("hex").slice(0, 12), inFormula = /\\text\{([^{}]*)\}/g;

export function texts() {
  const found = new Map(), add = (fr, kind, where, forms) => { if (!letters(fr) || found.has(fr)) return; const kept = []; const mask = t => t.replace(MASKED, m => { let k = kept.indexOf(m); if (k < 0) k = kept.push(m) - 1; return `⟦${k + 1}⟧`; }); found.set(fr, { id: print(forms ? forms.join("\n") : fr), kind, fr: mask(fr), ...(forms ? { forms: forms.map(mask) } : {}), where, kept, key: fr }); };
  const literal = n => n?.type === "Literal" && typeof n.value === "string" ? n.value : null;
  for (const file of ["say.js", "history.js", "day.js", "side.js", "app.js"]) (function walk(n) { // what the page itself says
    if (!n || typeof n !== "object") return; if (Array.isArray(n)) return n.forEach(walk); if (!n.type) return;
    if (n.type === "CallExpression" && n.callee.name === "say" && literal(n.arguments[0]) !== null) add(literal(n.arguments[0]), "interface", file);
    if (n.type === "CallExpression" && n.callee.name === "many" && literal(n.arguments[1]) !== null) add(literal(n.arguments[1]), "plural", file, [literal(n.arguments[1]), literal(n.arguments[2])]);
    for (const [k, v] of Object.entries(n)) if (k !== "type") walk(v);
  })(parse(read(file), { ecmaVersion: "latest", sourceType: "script" }));
  const body = read("index.html").split("<body>")[1].replace(/<script.*?<\/script>/gs, ""); for (const m of body.matchAll(/(?:aria-label|placeholder|title)="([^"]+)"|>([^<>]+)</g)) add((m[1] ?? m[2]).trim(), "interface", "index.html");
  const data = new Function("window", read("content/content.js") + "; return window.FORMULAIRE;")({}), { everyText } = new Function("window", read("say.js").split("/* In another language:")[0] + "; return { everyText };")({});
  for (const [m, sections] of Object.entries(data.sections)) { add(m, "name", "matière"); for (const s of sections) add(s, "name", `section, ${m}`); }
  for (const s of data.sheets) { add(s.f, "name", `chapitre, ${s.m}, ${s.s}`); add(s.r, "name", `partie, ${s.f}`); }
  for (const l of data.lessons) add(l.n, "name", `exercices, ${l.m}`); for (const n of ["Divers", "Autres"]) add(n, "name", "reste d’une liste");
  const told = (part, where) => everyText({ sheets: [], ...part }, t => { add(t, "content", where); for (const [, w] of t.matchAll(inFormula)) add(w, "formula", where); return t; }); // the words inside a formula, for themselves
  for (const s of data.sheets) told({ sheets: [s] }, `${s.m}, ${s.f}, ${s.n}`); for (const l of data.lessons) told({ lessons: [l] }, `exercices, ${l.n}`); told({ schools: data.schools }, "résultat d’un concours, ton mordant"); told({ remarks: data.remarks }, "réplique après une réponse, ton mordant"); for (const p of data.pictures) told({ pictures: [p] }, `image du jour, ${p.n}`);
  return [...found.values()];
}

export function pack(code, name, lines, all = texts()) { // [the words, what is wrong]
  const given = new Map(lines.map(l => [l.id, l.to])), words = {}, wrong = [], forms = new Intl.PluralRules(code).resolvedOptions().pluralCategories, marks = t => (t.match(/⟦\d+⟧/g) ?? []).sort().join();
  const inside = new Map(all.filter(t => t.kind === "formula").map(t => [t.key, given.get(t.id)])), back = (t, to) => to.replace(/⟦(\d+)⟧/g, (_, k) => t.kept[k - 1].replace(inFormula, (all, w) => inside.get(w) ? `\\text{${inside.get(w)}}` : all));
  for (const t of all) {
    const to = given.get(t.id), said = `${t.id} « ${t.fr.slice(0, 60)} »`; if (to === undefined || to === "") { wrong.push("missing: " + said); continue; }
    const fits = (x, model) => typeof x === "string" && x.trim() && [...new Set(marks(x).split(","))].join() === [...new Set(marks(model).split(","))].join() && !/[<>{}]/.test(x.replace(/⟦\d+⟧/g, "")) && (model.includes("\\") || !x.includes("\\"));
    if (t.kind === "plural") { if (typeof to !== "object" || forms.some(f => typeof to[f] !== "string" || !fits(to[f], f === "other" ? t.forms[1] : to[f]))) { wrong.push(`forms ${forms.join(", ")} expected: ${said}`); continue; } words[t.key] = Object.fromEntries(forms.map(f => [f, back(t, to[f])])); }
    else if (!fits(to, t.fr)) wrong.push("marks lost, or a tag added: " + said); else words[t.key] = back(t, to);
  }
  return [{ code, name, words }, wrong];
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [what, ...rest] = process.argv.slice(2).filter(a => !a.startsWith("--"));
  if (what === "list") {
    const all = texts(), folder = rest[0] ?? path.join(root, "build/translation"), kinds = {}; fs.mkdirSync(folder, { recursive: true }); for (const t of all) kinds[t.kind] = (kinds[t.kind] ?? 0) + 1;
    fs.writeFileSync(path.join(folder, "texts.jsonl"), all.map(({ kept, key, ...t }) => JSON.stringify(kept.length ? { ...t, marks: kept } : t)).join("\n") + "\n"); console.log(`${all.length} texts, ${Math.round(all.reduce((n, t) => n + t.fr.length, 0) / 1000)} thousand signs: ${Object.entries(kinds).map(([k, n]) => `${n} ${k}`).join(", ")}\n${path.join(folder, "texts.jsonl")}`);
  } else if (what === "pack" && rest.length === 3) {
    const [code, name, file] = rest, [made, wrong] = pack(code, name, fs.readFileSync(file, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l)));
    fs.writeFileSync(path.join(src, `content/language-${code}.js`), `window.FORMULAIRE_LANGUAGE=${JSON.stringify(made)};\n`); console.log(`${Object.keys(made.words).length} texts in ${name}, ${wrong.length} left in French`); wrong.slice(0, 40).forEach(w => console.log("  - " + w)); process.exitCode = wrong.length && process.argv.includes("--strict") ? 1 : 0;
  } else { console.error("list [<folder>] | pack <code> <name> <translation.jsonl> [--strict]"); process.exitCode = 2; }
}
