// SPDX-License-Identifier: Apache-2.0
// The words. French is the language the application is written in and the key of every text; a translation is one more file, content/language-<code>.js, read before this one (boot.js), and nothing else changes.
//   window.FORMULAIRE_LANGUAGE = { code: "en", name: "English", words: { "Tout replier": "Fold all", "{n} résultat": { one: "{n} result", other: "{n} results" }, … } }
// No file, no word: the French is shown. There is no button for it yet. The list of the texts, and the file made from their translations: tools/translation.mjs; how it goes: docs/translation.md.
"use strict";
const TONGUE = window.FORMULAIRE_LANGUAGE ?? { code: "fr", words: null };
/* A name or a number put in its place; {n}, how many, keeps its word on the same line. */
const placed = (t, values) => values ? t.replace(/\{([^{}\s]+)\}( ?)/g, (all, k, gap) => k in values ? values[k] + (gap && k === "n" ? "\u00a0" : gap) : all) : t;
/* One text, whole sentences only: say("Question {at} sur {total}", { at, total }). Never two halves put together: another language has another order. */
const say = (t, values) => placed(TONGUE.words?.[t] ?? t, values);
/* A text that depends on a number: the singular and the plural in French; as many forms as it needs in another language (Arabic has six). */
const plural = new Intl.PluralRules(TONGUE.code);
function many(n, one, several, values) { const found = TONGUE.words?.[one]; return placed(!found ? (n > 1 ? several : one) : typeof found === "string" ? found : found[plural.select(n)] ?? found.other, { n: figure(n), ...values }); }
const figure = n => n.toLocaleString(TONGUE.code, { maximumFractionDigits: 1, useGrouping: false }); // 7.5: « 7,5 »

/* The texts that come with the sheets: every field a reader sees, given to `change` and replaced by what it returns. Subjects, sections, chapters and parts are not here: they are addresses and keys of what the reader has kept, so they stay in French and go through say() where they are shown.
   The words inside a formula, \text{…}, count too. The French of a field changed is kept in `was`: an exercise is known by it (history.js). */
const WORDED = new Set(["mot", "nom", "sens", "analogie", "equation", "phrase"]), PICTURED = new Set(["dessin", "graphe"]); // exercises answered by words, by a picture; the others by a formula
const original = (o, k) => o.was?.[k] ?? o[k];
function everyText(data, change) {
  const put = (o, k, t) => { if (t !== o[k]) { (o.was ??= {})[k] ??= o[k]; o[k] = t; } }, letters = t => typeof t === "string" && /\p{L}/u.test(t);
  const words = (o, ...keys) => { for (const k of keys) if (letters(o?.[k])) put(o, k, change(o[k])); }, inside = t => t.replace(/\\text\{([^{}]*)\}/g, (all, t) => /\p{L}{2}/u.test(t) ? `\\text{${change(t)}}` : all), formula = (o, ...keys) => { for (const k of keys) if (letters(o?.[k])) put(o, k, inside(o[k])); };
  for (const s of data.sheets) {
    words(s, "n"); s.k.forEach((_, i) => words(s.k, i));
    for (const b of s.b) switch (b[0]) {
      case "t": case "c": case "a": words(b, 1); break; case "v": words(b, 1); formula(b, 2, 3); break; case "h": words(b, 1, 2, 3); break;
      case "f": b[1].forEach((_, i) => formula(b[1], i)); break; case "g": b[3].forEach(cells => cells.forEach((_, i) => formula(cells, i))); break; case "l": words(b, 1, 4); formula(b, 2); b[3].forEach((_, i) => formula(b[3], i)); }
  }
  for (const l of data.lessons ?? []) { words(l, "c"); for (const x of l.x) { words(x, "q", "m", "p"); formula(x, "s"); if (!PICTURED.has(x.t)) (WORDED.has(x.t) ? words : formula)(x, "r"); for (const w of x.w) { words(w, 1); if (!PICTURED.has(x.t)) (WORDED.has(x.t) ? words : formula)(w, 0); } } }
  for (const r of data.schools ?? []) words(r, "line");
  for (const list of Object.values(data.remarks ?? {})) list.forEach((_, i) => words(list, i));
  for (const p of data.pictures ?? []) { words(p, "n", "text", "c", "alt"); for (const v of p.v ?? []) words(v, "n", "c"); if (p.r) { words(p.r, "t"); p.r.e.forEach((_, i) => formula(p.r.e, i)); } if (p.e) formula(p, "e"); words(p.source, "by", "changed"); }
  return data;
}

/* In another language: the direction of reading, the words written in the page itself, then those of the sheets */
document.documentElement.lang = TONGUE.code; document.documentElement.dir = TONGUE.dir ?? (/^(ar|fa|he|ur)\b/.test(TONGUE.code) ? "rtl" : "ltr");
if (TONGUE.words) {
  const texts = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); while (texts.nextNode()) { const t = texts.currentNode, own = t.data.trim(); if (own && !t.parentNode.closest("script")) t.data = t.data.replace(own, () => say(own)); }
  for (const e of document.body.querySelectorAll("[aria-label],[placeholder],[title]")) for (const a of ["aria-label", "placeholder", "title"]) if (e.hasAttribute(a)) e.setAttribute(a, say(e.getAttribute(a)));
  if (window.FORMULAIRE) everyText(window.FORMULAIRE, t => say(t));
}
document.documentElement.style.setProperty("--veil", JSON.stringify(say("Toucher pour voir"))); // written by app.css over a hidden formula
