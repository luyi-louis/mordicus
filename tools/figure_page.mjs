// One page for each figure of Art in Pocket shown as a picture of the day: only what its drawing needs, taken from the application's own code.
// Called by tools/picture_programs.py:  node --expose-internals tools/figure_page.mjs <folder of art-in-pocket> < {name: [figure, settings, width, height, points drawn for each one, title]}  > {name: [[kind, text], …]}
// Drawn on twice the points each way, as sheets/outils/images/art_in_pocket.py does before reducing: at the size of the picture, the dust came out a third brighter.
// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs"; import path from "node:path"; import { createRequire } from "node:module";
const { parse } = createRequire(import.meta.url)("internal/deps/acorn/acorn/dist/acorn"), art = process.argv[2], wanted = JSON.parse(fs.readFileSync(0, "utf8"));
const LEFT = new Set(["family", "text", "tex", "source", "lucky", "play", "more", "links"]); // what a figure says of itself for the gallery

const words = node => { const found = new Set(); (function walk(n) { if (!n || typeof n !== "object") return; if (Array.isArray(n)) return n.forEach(walk); if (n.type === "Identifier") found.add(n.name); for (const [k, v] of Object.entries(n)) if (k !== "type" && !(n.type === "MemberExpression" && k === "property" && !n.computed) && !(n.type === "Property" && k === "key" && !n.computed)) walk(v); })(node); return found; };
const names = s => s.type === "FunctionDeclaration" || s.type === "ClassDeclaration" ? [s.id.name] : s.type === "VariableDeclaration" ? s.declarations.flatMap(d => [...words(d.id)]) : [];
/** The statements of a file, each with the comment above it. */
function statements(file) {
  const text = fs.readFileSync(path.join(art, file), "utf8"), comments = [], tree = parse(text, { ecmaVersion: "latest", sourceType: "script", onComment: comments }), all = [];
  for (const top of tree.body) for (const s of top.type === "BlockStatement" ? top.body : [top]) {
    if (s.type === "ExpressionStatement" && s.directive) continue; let start = s.start;
    for (const c of [...comments].reverse()) if (c.end <= start && /^[ \t]*\n?[ \t]*$/.test(text.slice(c.end, start)) && !/SPDX|^ ?-{8}/.test(c.value)) start = c.start;
    let end = s.end; const same = /^[ \t]*\/\/[^\n]*/.exec(text.slice(end)); if (same) end += same[0].length;
    const figure = s.type === "ExpressionStatement" && s.expression.callee?.name === "figure" ? s.expression.arguments[0] : null; let code = text.slice(start, end);
    if (figure) { const own = figure.properties, cuts = own.filter(p => LEFT.has(p.key?.name)).map(p => { let to = p.end; while (/[ \t,]/.test(text[to])) to++; return [p.start - start, to - start]; }); for (const [a, b] of cuts.reverse()) code = code.slice(0, a) + code.slice(b); code = code.replace(/^[ \t]+\n/gm, "").replace(/[ \t]+$/gm, ""); s.expression.arguments[0] = { ...figure, properties: own.filter(p => !LEFT.has(p.key?.name)) }; }
    all.push({ file, code, defines: names(s), uses: words(s), figure: figure?.properties.find(p => p.key.name === "id").value.value, kind: figure?.properties.find(p => p.key.name === "kind").value.value });
  }
  return all;
}
const common = ["src/palettes.js", "src/engine.js"].flatMap(statements), families = fs.readdirSync(path.join(art, "src/figures")).filter(f => f.endsWith(".js") && f !== "list.js").map(f => statements("src/figures/" + f)), out = {};
for (const [name, [id, settings, width, height, fine, title]] of Object.entries(wanted)) {
  const family = families.find(l => l.some(s => s.figure === id)); if (!family) throw Error("no figure " + id); const own = family.find(s => s.figure === id), keep = new Set([own]), todo = [...own.uses, "figure", "settingsOf", "paint"];
  const painter = { ...common.find(s => s.defines.includes("PAINTERS")) }; const only = "paint" + own.kind[0].toUpperCase() + own.kind.slice(1); painter.code = `const PAINTERS = { ${own.kind}: ${only} };`; painter.uses = new Set([only]);
  const there = [...common.map(s => s.defines.includes("PAINTERS") ? painter : s), ...family.filter(s => !s.figure)], done = new Set();
  while (todo.length) { const n = todo.pop(); if (done.has(n)) continue; done.add(n); for (const s of there) if (s.defines.includes(n) && !keep.has(s)) { keep.add(s); todo.push(...s.uses); } }
  const q = new URLSearchParams(settings), given = { p: {} }; for (const [k, v] of q) { if (k === "zoom") given.view = { zoom: Number(v) }; else if (k === "palette") given.palette = v; else given.p[k] = Number(v); }
  const solid = own.kind === "space", list = there.filter(s => keep.has(s));
  const engine = list.filter(s => s.file.startsWith("src/") && !s.file.startsWith("src/figures")), helpers = list.filter(s => s.file.startsWith("src/figures")), twice = helpers.some(s => s.defines.some(n => engine.some(e => e.defines.includes(n)))); // the same name twice: the figure's in a block of its own, as in its file
  out[name] = [["head", `<!DOCTYPE html>\n<html lang="fr"><meta charset="utf-8"><title>${title}. Image du jour de Mordicus</title>\n<!-- À ouvrir dans un navigateur. Clic droit sur la figure pour l’enregistrer.${solid ? " Il faut three.js à côté : src/vendor/three.js d’Art in Pocket." : ""} -->\n<style>html{background:#000}canvas{display:block;margin:auto;max-width:100%;max-height:100vh}</style>\n<canvas width="${2 * width}" height="${2 * height}"></canvas>\n${solid ? '<script src="three.js"></script>\n' : ""}<script>\n"use strict";`],
    ...engine.map(s => ["help", s.code]), ...(twice ? [["help", "{"]] : []), ...helpers.map(s => ["help", s.code]), ["own", own.code], ["end", `${twice ? "}\n" : ""}const f = BY_ID.get(${JSON.stringify(id)});\npaint(f, settingsOf(f, ${JSON.stringify(given)}), document.querySelector("canvas"), { fine: ${fine} });\n</script></html>`]];
}
process.stdout.write(JSON.stringify(out));
