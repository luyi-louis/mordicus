// SPDX-License-Identifier: Apache-2.0
"use strict";
const DATA = window.FORMULAIRE ?? { macros: {}, sections: {}, drawings: {}, sheets: [] }, DRAWINGS = window.FORMULAIRE_DRAWINGS = {};
const $ = id => document.getElementById(id), views = $("views");
const byId = new Map(DATA.sheets.map(s => [s.id, s]));
const flat = t => t.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/œ/g, "oe").replace(/[’']/g, " ");
const text = h => h.replace(/<[^>]+>/g, "").replace(/\\\(|\\\)/g, "").replace(/\\[a-zA-Z]+|[{}$]/g, " ");
const link = (...parts) => "#/" + parts.map(encodeURIComponent).join("/");
const favourites = new Set(store.get("favourites", []));

/* Formulas: drawn when they come near the screen, in the order they were met. */
let engine = false, waiting = new Set();
window.MathJax = {
  tex: { inlineMath: [["\\(", "\\)"]], displayMath: [], macros: DATA.macros, processEnvironments: false, processRefs: false },
  svg: { fontCache: "global" }, options: { enableMenu: false },
  startup: { typeset: false, ready() { MathJax.startup.defaultReady();
    // Android's WebView measures 0.19 em for this typeface's ex instead of 0.44; MathJax sizes everything with it, scripts included.
    const output = MathJax.startup.output, measure = output.measureMetrics; output.measureMetrics = function (...a) { const m = measure.apply(this, a); return { ...m, ex: m.em * 0.442, scale: 1 }; };
    MathJax.startup.promise.then(() => { engine = true; flush(); }); } },
};
/* Drawings: one file per collection of sheets, read when one of its sheets comes near; until then their place is kept. */
const packs = new Map();
const pack = n => { if (!packs.has(n)) packs.set(n, new Promise(done => { const s = document.createElement("script"); s.src = `content/drawings-${n}.js`; s.onload = s.onerror = done; document.head.append(s); })); return packs.get(n); };
const picture = async holder => { const name = holder.dataset.drawing; if (!DRAWINGS[name]) await pack(DATA.drawings[name][0]); if (DRAWINGS[name]) holder.innerHTML = DRAWINGS[name]; };
const observers = new WeakMap(); // one per screen: a margin counts only from the element that scrolls
function observer(view) {
  if (!observers.has(view)) observers.set(view, new IntersectionObserver((entries, own) => { for (const e of entries) if (e.isIntersecting) { own.unobserve(e.target); waiting.add(e.target); } flush(); }, { root: view, rootMargin: "1200px 0px" }));
  return observers.get(view);
}
let busy = false;
async function flush() {
  if (!engine || busy) return;
  busy = true;
  while (waiting.size) {
    const batch = [...waiting].slice(0, 6); batch.forEach(n => waiting.delete(n));
    await Promise.all(batch.flatMap(n => [...n.querySelectorAll("[data-drawing]:empty")].map(picture)));
    const live = batch.filter(n => { if (n.isConnected) return true; const v = n.closest(".view"); if (v) observer(v).observe(n); return false; }); // a formula taken off the page meanwhile has no size
    if (!live.length) continue;
    try { await MathJax.typesetPromise(live); } catch (error) { console.error(error); }
    MathJax.typesetClear(live); // otherwise MathJax holds on to every formula ever drawn, closed screens included, and goes through them all again each time
    live.forEach(n => { n.dataset.drawn = "1"; n.querySelectorAll("mjx-container>svg").forEach(inEm); n.querySelectorAll(FITTED).forEach(fit); });
    await new Promise(requestAnimationFrame);
  }
  busy = false;
}
function inEm(svg) { // MathJax writes its sizes in ex: same reason, write em
  const em = t => t.replace(/(-?[\d.]+)ex/g, (_, n) => (n * 0.442).toFixed(4) + "em");
  for (const a of ["width", "height", "style"]) svg.setAttribute(a, em(svg.getAttribute(a) ?? ""));
}
const FITTED = ".formula>span,.option .cell>span,.gridbox";
function fit(span) { // a formula or a grid slightly too wide shrinks, down to 65 %; beyond, it scrolls under the finger
  const box = span.querySelector("table,mjx-container"), pad = e => { const s = getComputedStyle(e); return parseFloat(s.paddingLeft) + parseFloat(s.paddingRight); }, room = span.parentNode.clientWidth - pad(span.parentNode) - pad(span); if (!box || room <= 0) return; // folded or hidden: fitted when shown
  box.style.fontSize = ""; const ratio = room / (box.tagName === "TABLE" ? box : box.firstElementChild).getBoundingClientRect().width;
  if (ratio < 1) box.style.fontSize = Math.max(65, Math.floor(ratio * 99)) + "%";
  span.classList.toggle("wide", ratio < .65); // its end fades, to say that it goes on
}
const draw = root => root.querySelectorAll("[data-math]").forEach(n => observer(root.closest(".view")).observe(n));

/* Pieces of page */
const star = id => `<button class="star" data-star="${id}" aria-label="${say("Favori")}" aria-pressed="${favourites.has(id)}"><svg viewBox="0 0 24 24"><path d="M12 3.5l2.6 5.5 6 .8-4.4 4.2 1.1 6L12 17.100l-5.300 2.900 1.100-6-4.400-4.200 6-.8z"/></svg></button>`;
const framed = (name, k) => { const d = DATA.drawings[name]; return `<span data-drawing="${name}" style="display:block;max-width:${Math.round(d[1] * k)}px;aspect-ratio:${d[1]}/${d[2]};margin:auto"></span>`; };
function block(b) {
  switch (b[0]) {
    case "f": return `<div class="formula">${b[1].map(t => `<span>\\(\\displaystyle ${t}\\)</span>`).join("")}</div>`;
    case "g": return `<div class="gridbox"><table class="grid">${b[3].map((cells, i) => `<tr${b[2] && !i ? ' class="top"' : ""}>${cells.map((c, j) => `<td${b[1].includes(j) ? ' class="ruled"' : ""}>${c ? `\\(\\displaystyle ${c}\\)` : ""}</td>`).join("")}</tr>`).join("")}</table></div>`;
    case "t": return `<p>${b[1]}</p>`;
    case "c": return `<p class="cond">${say("Si {condition}", { condition: b[1] })}</p>`;
    case "a": return `<p class="with">${say("Où {sens}", { sens: b[1] })}</p>`;
    case "d": return DATA.drawings[b[1]] ? `<button class="drawing" aria-label="${say("Agrandir le dessin")}">${framed(b[1], SIDE.on ? 1.65 : 1.9)}</button>` : "";
  }
  return "";
}
function body(s) {
  let out = "", rows = "", lines = "", head = "", n = 0, formulas = [], beside = "", below = "";
  const flushFormulas = () => { // three formulas or more: one per line, alternating, an implication staying with what it follows
    if (formulas.length > 2) out += `<div class="listed">${formulas.map(p => block(["f", p])).join("")}</div>`; else if (formulas.length) out += block(["f", formulas.flat()]);
    formulas = [];
  };
  const close = () => { flushFormulas(); if (rows) out += `<div class="values">${rows}</div>`; if (lines) out += `<table class="lines">${head}<tbody>${lines}</tbody></table>`; rows = lines = head = ""; };
  for (const b of s.b) switch (b[0]) {
    case "v": rows += `<span>${b[1]}</span><span>\\(${b[2]}\\)</span><span>\\(${b[3]}\\)</span>`; break;
    case "h": close(); head = `<thead><tr><th>${b[1]}</th><th>${b[2]}${b[3] ? `<p class="cond">${b[3]}</p>` : ""}</th></tr></thead>`; break;
    case "l": lines += `<tr id="l-${s.id}-${n++}"><td${b[2] ? ` aria-label="${text(b[1])}">\\(\\displaystyle ${b[2]}\\)` : ` class="name">${b[1]}`}</td><td><div class="cell formula">${b[3].map(t => `<span>\\(\\displaystyle ${t}\\)</span>`).join("")}</div>${b[4] ? `<p class="cond">${b[4]}</p>` : ""}</td></tr>`; break;
    case "f": if (rows || lines) close(); b[1].forEach((p, i) => i && /^\\(Rightarrow|Leftrightarrow|Longrightarrow|iff)/.test(p) ? formulas.at(-1).push(p) : formulas.push([p])); break;
    case "d": if (SIDE.on && DATA.drawings[b[1]]) { DATA.drawings[b[1]][1] > 270 ? below += block(b) : beside += block(b); break; } // a computer: beside the text, or under it when it is broad
    default: close(); out += block(b);
  }
  close(); const told = out; out = ""; if (s.v.length) out += `<p class="see">${say("Voir {fiches}", { fiches: s.v.map(id => `<a href="${link("x", id)}">${byId.get(id).n}</a>`).join(", ") })}</p>`;
  return SIDE.on && beside ? `<div class="told">${told}${out}</div><div class="beside">${beside}</div>${below}` : told + out + below;
}
const NATURE = { définition: say("Définition"), propriété: say("Propriété"), théorème: say("Théorème"), loi: say("Loi"), méthode: say("Technique") }, nature = s => NATURE[s.t] ? `<span class="nature" data-nature="${flat(s.t)}">${NATURE[s.t]}</span>` : "";
const sheet = s => `<article class="sheet" data-math id="s-${s.id}"><header><h3>${nature(s)}${s.n}</h3>${star(s.id)}</header><div class="body">${body(s)}</div></article>`;
const row = (href, name, small, count) => `<a class="row" data-math href="${href}"><span>${name}${small ? `<small>${small}</small>` : ""}</span>${count ? `<span class="count">${count}</span>` : ""}</a>`;
const sheetRow = ({ s, line }) => line === undefined ? row(link("x", s.id), nature(s) + s.n, [say(s.s), say(s.f), s.lv === "M" ? say("master") : s.lv].filter(Boolean).join(", ")) : row(link("x", s.id, line), s.b.filter(b => b[0] === "l")[line][1], `${say(s.f)}, ${s.n}`);
const group = (list, key) => { const m = new Map(); for (const s of list) { if (!m.has(s[key])) m.set(s[key], []); m.get(s[key]).push(s); } return m; };

/* Parts that fold, one title under the other: folded, they are the table of contents. A single part stays open. */
const fold = (parts, open = parts.length < 2) => (parts.length > 1 ? `<div class="folding"><button data-fold>${open ? say("Tout replier") : say("Tout déplier")}</button></div>` : "") +
  parts.map(([name, n, html]) => name ? `<details class="part" data-name="${text(name).replace(/"/g, "")}"${open ? " open" : ""}><summary data-math><h2>${say(name)}</h2><span class="count">${n}</span></summary>${html}</details>` : html).join("");

/* Search */
const index = DATA.sheets.flatMap(s => [{ s, name: flat(text(s.n)), keys: flat(s.k.join(" ")), place: flat(`${say(s.f)} ${text(say(s.r))} ${say(s.s)} ${say(s.m)} ${NATURE[s.t] ?? s.t}`), rest: flat(s.b.filter(b => "tcav".includes(b[0])).map(b => text(b[1])).join(" ")) },
  ...s.b.filter(b => b[0] === "l").map((b, line) => ({ s, line, name: flat(text(b[1])), keys: "", place: flat(`${say(s.f)} ${text(s.n)} ${text(say(s.r))} ${say(s.s)} ${say(s.m)} ${s.k.join(" ")}`), rest: "" }))]);
function find(query) {
  const words = flat(query).split(/\s+/).filter(Boolean); if (!words.length) return [];
  const starts = (t, w) => t.startsWith(w) || t.includes(" " + w), found = [];
  for (const e of index) {
    let total = 0, own = false;
    for (const w of words) { const n = starts(e.name, w) ? 8 : e.name.includes(w) ? 5 : starts(e.keys, w) ? 4 : starts(e.place, w) ? 2 : starts(e.rest, w) ? 1 : 0; if (!n) { total = 0; break; } total += n; own ||= n >= 5; }
    if (total && (own || e.line === undefined)) found.push([total + (e.s.t === "formule" || e.s.t === "loi" ? .5 : 0), e]); // formulas first; a line of a table answers only to its own name
  }
  return found.sort((a, b) => b[0] - a[0]).map(f => f[1]);
}

const KINDS = [["méthode", say("Techniques de calcul")], ["théorème", say("Théorèmes")], ["loi", say("Lois et principes")], ["propriété", say("Propriétés")], ["définition", say("Définitions")]];

/* Levels: one at a time, or all; a filter on the lists, never on the search nor on a sheet reached by a link */
const LEVELS = [["", say("Tout")], ["L1", "L1"], ["L2", "L2"], ["L3", "L3"], ["M", say("Master")]].filter(([v]) => !v || DATA.sheets.some(s => s.lv === v));
const level = () => LEVELS.some(([v]) => v === store.get("level", "")) ? store.get("level", "") : "";
const levelled = () => { const v = level(); return v ? DATA.sheets.filter(s => s.lv === v) : DATA.sheets; };
/* Sections struck off by the reader leave the lists, never the search, the favourites nor a sheet opened by a link. What is struck off is kept, so that a new section comes in by itself. */
const shelf = (m, s) => m + "/" + s, listed = () => { const off = struck("noShelves"); return off.size ? levelled().filter(s => !off.has(shelf(s.m, s.s))) : levelled(); }, opened = new Set(); // opened: the panels of the home screen, until the application closes
const levels = () => LEVELS.length < 3 ? "" : `<div class="levels" role="group" aria-label="${say("Niveau")}">${LEVELS.map(([v, l]) => `<button data-level="${v}" aria-pressed="${v === level()}">${l}</button>`).join("")}</div>`;

/* Learning: one section, one level, short series. A formula is shown right or wrong, drawn at random from its versions; nothing is computed. */
const LESSONS = DATA.lessons ?? [], EFFORT = [["1", say("Cours"), say("Les grandes formules, strictement. Zéro ou une erreur par formule.")], ["2", say("Approfondi"), say("Cas moins courants, valeurs à connaître. Zéro, une ou deux erreurs.")], ["3", say("Expert"), say("Résultats pointus. Zéro, une ou deux erreurs.")]];
const EXERCISES = [["mix", say("Mélange")], ["erreur", say("Corriger une formule")], ["trou", say("Compléter une formule")], ["dessin", say("Courbes et schémas")], ["mot", say("Le mot juste, la bonne écriture")], ["homogene", say("Vérifier l’homogénéité")], ["ordre", say("Ordres de grandeur")],
  ["sens", say("Comprendre le phénomène")], ["analogie", say("Analogies")], ["equation", say("Lire une équation")], ["phrase", say("La phrase exacte")], ["graphe", say("Le graphe recevable")]];
const JUDGED = { dessin: [say("Juste"), say("Faux")], graphe: [say("Recevable"), say("Non recevable")] }, NONE = { homogene: say("Homogène, rien à changer"), phrase: say("Exacte, rien à changer") }, unchanged = x => NONE[x.t] ?? say("Pas d’erreur");
const cited = t => say("«\u00a0{phrase}\u00a0»", { phrase: t }), written = (x, tex) => x.t === "phrase" ? `<p class="given">${cited(tex)}</p>` : `<div class="formula given"><span>${maths(tex)}</span></div>`; // what is shown to be corrected or read
const FAMILY = { nom: "dessin", ecriture: "mot" }, family = x => FAMILY[x.t] ?? x.t; // two kinds told apart only by the form of their answers
const effort = () => EFFORT.some(([v]) => v === store.get("effort", "1")) ? store.get("effort", "1") : "1";
const pool = (lesson, n, kind) => lesson.x.filter(x => String(x.n) === n && (kind === "mix" || family(x) === kind));
const pick = a => a[Math.floor(Math.random() * a.length)], shuffled = a => { const b = [...a]; for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };
const maths = t => `\\(\\displaystyle ${t}\\)`, HOLE = "\\boxed{\\;?\\;}";
let question = null; // the one on the screen
/* The contest: twenty questions, from as many sections as possible, every subject among them, and a school at the end. The schools and their rules come with the exercises; the first rule that fits wins. */
const CONTEST = "*", SCHOOLS = DATA.schools ?? [], owner = new Map(LESSONS.flatMap(l => l.x.map(x => [x, l]))), results = new Set(SCHOOLS.flatMap(r => r.names));
/* Its composition: what was struck off is kept, not what was chosen, so that a new section comes in by itself. */
const GRADES = [["L1", "L1"], ["L2", "L2"], ["L3", "L3"], ["M", say("Master")]], grade = x => byId.get(x.f)?.lv ?? "", graded = new Set(LESSONS.flatMap(l => l.x.map(grade)));
const struck = k => new Set(store.get(k, k === "noNatures" ? ["méthode"] : [])), strike = (k, names, off) => { const s = struck(k); for (const n of names) off ? s.add(n) : s.delete(n); store.set(k, [...s]); };
const eligible = (l, n) => { const g = struck("noGrades"); return pool(l, n, "mix").filter(x => !g.has(grade(x))); };
const chosen = n => { const s = struck("noSections"); return LESSONS.filter(l => !s.has(l.n)).map(l => eligible(l, n)).filter(x => x.length); };
const signature = () => [...LESSONS.map(l => l.n).filter(n => struck("noSections").has(n)), ...[...struck("noGrades")].filter(g => graded.has(g)).sort()].join("+"); // a best score holds for one composition
/* Drawn at random, but two questions on one sheet, often the same scene with a word changed, only come when every other sheet has had its turn. */
const apart = a => { const seen = new Map(), turn = x => { const k = seen.get(x.f) ?? 0; seen.set(x.f, k + 1); return k; }; return shuffled(a).map(x => [turn(x), x]).sort((p, q) => p[0] - q[0]).map(p => p[1]); };
function paper(n) { // each section in turn, down to the last question or to twenty; with more than twenty sections, one of each subject first, so that none is left out by chance
  const met = new Set(), first = d => { const m = owner.get(d[0]).m, is = !met.has(m); met.add(m); return is; }, drawn = shuffled(chosen(n)).map(d => [first(d), d]), decks = [...drawn.filter(d => d[0]), ...drawn.filter(d => !d[0])].map(d => apart(d[1]).reverse()), list = [];
  while (list.length < 20 && decks.some(d => d.length)) for (const d of decks) if (d.length && list.length < 20) list.push(d.pop());
  return shuffled(list);
}
/* The examiner: one line after each fault, drawn without repeating as long as some are left. Louis's wish: biting, never kind. */
const REMARKS = DATA.remarks ?? {}, CASES = { nom: "dessin", ecriture: "mot" }, bags = {}; let last = "";
/* The lines the student heard in orals, typed on the phone and kept there: one fault out of two. What is typed is text, never code nor a formula. */
const heard = () => store.get("lines", []), safe = t => t.replace(/[&<>"]/g, c => `&#${c.charCodeAt(0)};`).replace(/\\/g, "\\\u2060"), quote = l => typeof l === "string" ? cited(l) : `${cited(safe(l.t))}${l.w ? `<small>${safe(l.w)}</small>` : ""}`;
function remark(k) {
  if (k !== "juste" && k !== "heard" && heard().length && Math.random() < .5) return remark("heard");
  let b = bags[k]; if (!b?.length) { b = bags[k] = shuffled(k === "heard" ? heard() : REMARKS[k] ?? []); if (b.length > 1 && (b.at(-1).t ?? b.at(-1)) === (last.t ?? last)) b.reverse(); } return last = b.pop() ?? "";
}
/* The reader, pupil or teacher: asked once, with the level and the subjects. A teacher also gets every line of the examiner, sorted by what went wrong, and the course questions. */
const teacher = () => store.get("role", "pupil") === "teacher", WHO = [["pupil", say("Élève")], ["teacher", say("Prof")]];
const FAULTS = [["erreur", say("Formule fausse")], ["trou", say("Formule mal complétée")], ["homogene", say("Pas homogène")], ["ordre", say("Ordre de grandeur")], ["dessin", say("Courbe ou schéma")], ["mot", say("Le mauvais mot")], ["sens", say("Phénomène mal compris")], ["analogie", say("Analogie ratée")], ["equation", say("Équation mal lue")], ["phrase", say("À un mot près")], ["graphe", say("Graphe refusé")], ["indice", say("Faux, malgré un indice")], ["serie", say("Trois fautes de suite")], ["juste", say("Réponse juste")]];
const anyLine = () => { if (!bags.any?.length) bags.any = shuffled([...heard(), ...Object.values(REMARKS).flat()]); return bags.any.pop(); };
const typed = all => `<form class="telling"><textarea id="said" rows="3" maxlength="200" placeholder="${say("Ce qui a été dit")}" aria-label="${say("La phrase")}"></textarea><input id="who" maxlength="40" placeholder="${say("Par qui, si on ose")}" aria-label="${say("Auteur")}" autocomplete="off"><button class="go">${say("Ajouter")}</button></form>${all.map((l, i) => `<div class="heard"><p class="remark">${quote(l)}</p><button data-unsay="${i}">${say("Retirer")}</button></div>`).reverse().join("")}<p class="note">${all.length ? say("Une faute sur deux, au hasard. Sur cet appareil, nulle part ailleurs.") : say("Sur cet appareil, nulle part ailleurs.")}</p>`; // the lines typed on this phone, and where to type them
const keepLine = view => { view.querySelector("form").addEventListener("submit", e => { e.preventDefault(); const said = view.querySelector("#said").value.trim().replace(/\s+/g, " ").replace(/^[«"“]\s*|\s*[»"”]$/g, ""), who = view.querySelector("#who").value.trim(); if (said) { store.set("lines", [...heard(), { t: said, w: who }].slice(-300)); delete bags.heard; delete bags.any; show(); } }); };
/* Course questions: drawn from the sheets of the chapters ticked, each chapter in turn. A sheet is asked by its name; a table of three lines or more, by one of its lines. The address of the screen holds the draw. */
const NATURES = [["définition", say("Définitions"), say("Définition")], ["théorème", say("Théorèmes"), say("Énoncé et hypothèses")], ["propriété", say("Propriétés"), say("Énoncé")], ["loi", say("Lois"), say("Énoncé")], ["formule", say("Formules"), say("Formule")], ["méthode", say("Techniques"), say("Méthode")]], SIZES = [3, 5, 10, 20];
const chapter = s => [s.m, s.s, s.f].join("/"), tableOf = s => s.b.filter(b => b[0] === "l"), wanted = () => { const n = store.get("asked", 5); return SIZES.includes(n) ? n : 5; };
const askable = () => { const no = struck("noNatures"), own = struck("chapters"); return listed().filter(s => own.has(chapter(s)) && !no.has(s.t)); };
const asked = s => { const n = tableOf(s).length; return n > 2 ? `${s.id}~${Math.floor(Math.random() * n)}` : s.id; };
function course(n, without = []) {
  const decks = shuffled([...group(askable().filter(s => !without.includes(s.id)), "f").values()]).map(shuffled), list = [];
  while (list.length < n && decks.some(d => d.length)) for (const d of decks) if (d.length && list.length < n) list.push(asked(d.pop()));
  return list;
}
function posed(key) { // what is asked, and the blocks that answer it
  const [id, line] = key.split("~"), s = byId.get(id), l = s && line !== undefined && tableOf(s)[line]; if (!s) return null;
  if (l) { const head = s.b.slice(0, s.b.indexOf(l)).filter(b => b[0] === "h").at(-1); return { key, s, name: say("{fiche}\u00a0: {ligne}", { fiche: s.n, ligne: l[2] ? `\\(\\displaystyle ${l[2]}\\)` : l[1] }), wants: head[2], b: [head, l] }; }
  const has = k => s.b.some(b => b[0] === k), more = s.b.filter(b => b[0] === "f").length > 1;
  return { key, s, name: s.n, wants: [s.t === "formule" && more ? say("Formules") : NATURES.find(n => n[0] === s.t)[2], has("c") && s.t !== "théorème" && say("conditions"), has("a") && s.t === "formule" && say("sens des lettres"), has("d") && say("schéma")].filter(Boolean).join(", "), b: s.b };
}
const points = figure; // a hint costs half a mark: « 7,5 »
const score = (good, of) => say("{bonnes} sur {total}", { bonnes: points(good), total: figure(of) });
const total = (good, of) => `<p class="score">${say("<b>{bonnes}</b> sur {total}", { bonnes: points(good), total: figure(of) })}</p>`;
const marks = (list, missed, helped = []) => LESSONS.map(l => { const own = list.filter(x => owner.get(x) === l); return { name: l.n, asked: own.length, good: own.reduce((n, x) => n + (missed.includes(x) ? 0 : helped.includes(x) ? .5 : 1), 0) }; }).filter(m => m.asked);
function school(marks) { // strong: four right out of five at least; weak: two out of five at most
  const total = Math.round(20 * marks.reduce((n, m) => n + m.good, 0) / marks.reduce((n, m) => n + m.asked, 0)), share = name => { const m = marks.find(m => m.name === name); return m ? m.good / m.asked : NaN; };
  return SCHOOLS.find(r => total >= r.from && total <= r.to && r.strong.every(s => share(s) >= .8) && r.weak.every(s => share(s) <= .4));
}
/* The surface of the results: one axis a subject; one subject alone, or two, an axis a chapter; too few chapters for a surface, their parts, then the kinds of exercises. */
const SPLITS = [["matière", x => owner.get(x).m], ["chapitre", x => owner.get(x).n], ["partie", x => byId.get(x.f)?.s], ["partie", x => byId.get(x.f)?.r], ["exercice", x => new Map(EXERCISES).get(family(x))]], MOST_AXES = 8;
const rank = new Map([...owner.keys()].map((x, i) => [x, i])); // the axes always in the same order, to compare two contests
function profile(asked, missed, helped) {
  const list = [...asked].sort((a, b) => rank.get(a) - rank.get(b));
  for (const [by, name] of SPLITS) {
    let axes = [...group(list.map(x => ({ x, a: name(x) || "Autres" })), "a")].map(([name, own]) => ({ name, asked: own.length, good: own.reduce((n, { x }) => n + (missed.includes(x) ? 0 : helped.includes(x) ? .5 : 1), 0) })); if (axes.length < 3) continue;
    if (axes.length > MOST_AXES) { axes.sort((a, b) => b.asked - a.asked); const rest = axes.splice(MOST_AXES - 1); axes.push(rest.reduce((n, a) => ({ name: "Autres", asked: n.asked + a.asked, good: n.good + a.good }), { asked: 0, good: 0 })); }
    return { by, axes: axes.map(a => ({ ...a, name: say(a.name) })) };
  }
  return null;
}
const lines = (text, most) => text.split(" ").reduce((all, w) => { const last = all.at(-1); if (last && (last + " " + w).length <= most) all[all.length - 1] = last + " " + w; else all.push(w); return all; }, []);
function surface({ axes }) { // the centre is zero, the edge everything right
  const n = axes.length, R = n === 3 ? 108 : 92, C = 180, at = (i, r) => { const a = 2 * Math.PI * i / n - Math.PI / 2; return [C + R * r * Math.cos(a), R * r * Math.sin(a)]; }, path = f => axes.map((a, i) => at(i, f(a)).map(v => v.toFixed(1)).join(",")).join(" "), part = a => a.good / a.asked; let top = 0, bottom = 0, wide = 190; // half of the width: more when a long name stands at a side
  const names = axes.map((a, i) => { const [x, y] = at(i, 1.1), side = Math.abs(x - C) < 20 ? "middle" : x > C ? "start" : "end", rows = [...lines(a.name, side === "middle" ? (n > 6 ? 16 : 26) : 15), score(a.good, a.asked)], tall = 15 * (rows.length - 1), first = side === "middle" ? (y < 0 ? y - tall - 2 : y + 12) : y + 4 - tall / 2 + (tall / 2 + 4) * y / R;
    if (side !== "middle") wide = Math.max(wide, Math.abs(x - C) + 7.2 * Math.max(...rows.map(w => w.length)) + 4); top = Math.min(top, first - 13); bottom = Math.max(bottom, first + 15 * (rows.length - 1) + 6); return `<text text-anchor="${side}">${rows.map((w, k) => `<tspan x="${x.toFixed(1)}" y="${(first + 15 * k).toFixed(1)}"${k === rows.length - 1 ? ' class="mark"' : ""}>${w}</tspan>`).join("")}</text>`; }).join("");
  return `<svg class="surface" viewBox="${(C - wide).toFixed(1)} ${top.toFixed(1)} ${(2 * wide).toFixed(1)} ${(bottom - top).toFixed(1)}" role="img" aria-label="${axes.map(a => `${a.name}, ${score(a.good, a.asked)}`).join(" ; ")}">${[.25, .5, .75, 1].map(r => `<polygon class="${r === 1 ? "edge" : "ring"}" points="${path(() => r)}"/>`).join("")}${axes.map((a, i) => { const [x, y] = at(i, 1); return `<path class="ring" d="M${C} 0L${x.toFixed(1)} ${y.toFixed(1)}"/>`; }).join("")}<polygon class="reached" points="${path(part)}"/>${axes.map((a, i) => { const [x, y] = at(i, part(a)); return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3"/>`; }).join("")}${names}</svg>`;
}
function ask(x) { // x: { f sheet, n level, t kind, q statement, s formula with its hole, d drawing, r right version, w wrong versions [formula, why, number of errors], m note, h drawing given as a hint, p remark of its own, g cartoon shown after the answer }
  const right = { tex: x.r, ok: true }, wrong = x.w.map(w => ({ tex: w[0], why: w[1], errors: w[2], was: original(w, 0) }));
  if (PICTURED.has(x.t) && Math.random() < .5) { const shown = Math.random() < .5 ? right : pick(wrong); return { x, shown, judged: true, options: JUDGED[x.t].map((said, i) => ({ said, yes: !i, ok: (shown === right) === !i })) }; } // one drawing, right or wrong
  if (!["erreur", "homogene", "phrase"].includes(x.t)) return { x, shown: null, options: shuffled([right, ...shuffled(wrong).slice(0, 3)]) };
  const errors = pick([0, 1, ...(wrong.some(w => w.errors === 2) ? [2] : [])]), shown = errors ? pick(wrong.filter(w => w.errors === errors)) : right, others = shuffled(wrong.filter(w => w !== shown));
  return { x, shown, options: [...(errors ? shuffled([right, ...others.slice(0, 2)]) : others.slice(0, 3)), { none: true, ok: !errors }] };
}
const ORDERS = { erreur: x => x.n > 1 ? say("Zéro, une ou deux erreurs. Quelle est la bonne formule ?") : say("Zéro ou une erreur. Quelle est la bonne formule ?"), homogene: () => say("Cette écriture est-elle homogène ? Sinon, laquelle l’est ?"), trou: () => say("Que mettre dans le cadre ?"), ordre: () => say("Quel ordre de grandeur ?"),
  dessin: (x, judged) => judged ? say("Ce dessin est-il juste ?") : say("Quel est le bon dessin ?"), nom: () => say("Qu’est-ce que c’est ?"), mot: () => say("Quel est le mot juste ?"), ecriture: () => say("Quelle est la bonne écriture ?"),
  sens: () => say("Quelle est la bonne réponse ?"), analogie: () => say("Quelle est la bonne correspondance ?"), equation: () => say("Que dit cette équation ?"), phrase: () => say("Zéro ou une erreur. Quelle est la phrase exacte ?"), graphe: (x, judged) => judged ? say("Ce graphe est-il recevable ?") : say("Quel graphe est recevable ?") };
const MARK = { yes: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 13l5 5L20 7"/></svg>`, no: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>` };
const hint = x => `<button class="drawing" aria-label="${say("Agrandir le dessin")}">${framed(x.h, 2)}</button>`;
function questionPage(q, at, total, note) {
  const { x, shown, judged, options } = q, pictures = PICTURED.has(x.t) && !judged, look = pictures && x.t === "graphe", picture = judged ? shown.tex : x.d, formula = judged ? "" : shown ? shown.tex : x.s?.replace("\\trou", HOLE);
  const answer = o => o.none ? unchanged(x) : o.said ?? (WORDED.has(x.t) ? o.tex : maths(o.tex));
  return `<div class="progress" role="img" aria-label="${say("Question {numéro} sur {total}", { numéro: at, total })}"><i style="width:${100 * at / total}%"></i></div><p class="note turn">${score(at, total)}</p>
<div class="quiz" data-math><p>${x.q}</p>${note ? `<p class="cond">${note}</p>` : ""}${formula ? written(x, formula) : ""}${picture ? `<button class="drawing" aria-label="${say("Agrandir le dessin")}">${framed(picture, 2.3)}</button>` : ""}${x.h ? `<div class="hint">${q.helped ? hint(x) : `<button data-hint>${say("Un indice, contre un demi-point")}</button>`}</div>` : ""}<p class="order">${ORDERS[x.t](x, judged)}</p>
<div role="group" aria-label="${say("Réponses")}"${pictures ? ' class="pictures"' : judged ? ' class="two"' : ""}>${options.map((o, i) => `<button class="option" data-answer="${i}"${look ? ` data-look aria-label="${say("Agrandir le graphe {numéro}", { numéro: i + 1 })}"` : pictures ? ` aria-label="${say("Dessin {numéro}", { numéro: i + 1 })}"` : ""}><span class="cell">${pictures ? framed(o.tex, 2.3) : `<span>${answer(o)}</span>`}</span></button>`).join("")}</div>
<div class="verdict" role="status"></div></div>`;
}
function verdict(q, chosen, line) {
  const { x, shown, judged, options } = q, o = options[chosen], bad = shown && !shown.ok, said = [];
  if (judged) said.push(bad ? `<p><b>${x.t === "graphe" ? say("Le graphe montré n’est pas recevable.") : say("Le dessin montré est faux.")}</b> ${shown.why}</p><p>${say("Le bon :")}</p><div class="drawing">${framed(x.r, 2.3)}</div>` : `<p><b>${x.t === "graphe" ? say("Le graphe montré est recevable.") : say("Le dessin montré est juste.")}</b></p>`);
  else if (bad) said.push(`<p><b>${shown.errors > 1 ? say("Deux erreurs.") : say("Une erreur.")}</b> ${shown.why}</p>`); else if (shown) said.push(`<p><b>${{ homogene: say("L’écriture montrée est homogène."), phrase: say("La phrase montrée est exacte.") }[x.t] ?? say("La formule montrée est juste.")}</b></p>`);
  if (o.why) said.push(`<p>${shown ? `<b>${say("Ta réponse.")}</b> ` : ""}${o.why}</p>`);
  if (x.m) said.push(`<p>${x.m}</p>`);
  return `<p class="result" data-ok="${!!o.ok}">${o.ok ? (q.helped ? say("Juste, un demi-point") : say("Juste")) : say("Faux")}</p>${x.g ? `<button class="drawing gag" aria-label="${say("Agrandir le dessin")}">${framed(x.g, 2.3)}</button>` : line ? `<p class="remark">${quote(line)}</p>` : ""}${said.join("")}<p class="see"><a href="${link("x", x.f)}">${say("Voir la fiche : {fiche}", { fiche: byId.get(x.f)?.n ?? "" })}</a></p><button class="go" data-next>${say("Suivant")}</button>`;
}
/* The meaning of the letters, under a question: only when one of those letters is in it. */
const letters = t => new Set((t.replace(/\\(?:mathrm|text|operatorname)\{[^}]*\}|\\(?:frac|sqrt|left|right|abs|e|ii|jj|propto|cdot|times|displaystyle|begin|end|quad|qquad|d)(?![a-zA-Z])/g, " ").match(/(?:\\[a-zA-Z]+|[a-zA-Z])(?:_(?:\{[^}]*\}|\\?[a-zA-Z0-9]+))?/g) ?? []).map(l => l.replace(/[{}\s]/g, "")));
const formulasIn = h => [...h.matchAll(/\\\((.*?)\\\)/gs)].map(m => m[1]).join(" ");
function reminder(x) {
  const c = owner.get(x).c; if (!c) return c;
  const answers = [x.r, ...x.w.map(w => w[0])], own = letters([formulasIn(x.q), x.s ?? "", ...(PICTURED.has(x.t) ? [] : WORDED.has(x.t) ? answers.map(formulasIn) : answers)].join(" "));
  return [...letters(formulasIn(c))].some(l => own.has(l)) ? c : "";
}
function series(view, lesson, n, kind, drill) { // ten questions at most, each exercise once; twenty for a contest, where lesson is null; drill: { first, draw, again }, exercises already chosen
  const mark = lesson ? "" : signature(), key = `${lesson?.n ?? CONTEST}/${n}/${kind}${mark && "/" + mark}`; let list, at, missed, helped, contest, own, sitting, streak = 0; // own: its question, another series may be waiting in another tab; streak: faults on end
  const render = html => { view.innerHTML = html; view.scrollTop = 0; for (const e of view.querySelectorAll("[data-math]")) waiting.add(e); flush(); };
  const start = from => { contest = !from && !lesson && !drill; list = contest ? paper(n) : from || drill ? shuffled(from ?? drill.first ?? drill.draw()) : shuffled(apart(pool(lesson, n, kind)).slice(0, 10)); if (drill) drill.first = null; sitting = PAST.open(contest ? "c" : from || drill ? "r" : "s", n, list.length); at = 0; missed = []; helped = []; next(); };
  const next = () => {
    if (at < list.length) { question = own = ask(list[at]); at++; render(questionPage(question, at, list.length, reminder(question.x))); return; }
    const good = list.length - missed.length - helped.length / 2, best = store.get("best", {}); question = own = null;
    if ((lesson || contest) && (!best[key] || good / list.length >= best[key][0] / best[key][1])) store.set("best", { ...best, [key]: [good, list.length] });
    let prize = "";
    if (contest) {
      const parts = marks(list, missed, helped), found = school(parts);
      if (found) { const name = sitting.g = pick(found.names); PAST.write(sitting); store.set("schools", [...new Set([...store.get("schools", []), name])]); prize = `<p class="school"><small>${say("Orientation")}</small><b>${name}</b>${found.line}</p>`; }
      const drawn = profile(list, missed, helped); // the list under it only when it says more than the axes
      prize += `${total(good, list.length)}${drawn ? surface(drawn) : ""}${drawn?.by === "chapitre" ? "" : `<div class="parts">${parts.map(m => `<p><span>${say(m.name)}</span><span class="count">${score(m.good, m.asked)}</span></p>`).join("")}</div>`}`;
    }
    const sheets = [...new Set(missed.map(x => x.f))].filter(id => byId.has(id));
    render(`${prize || `${total(good, list.length)}`}${contest && missed.length ? row(link("past", sitting.d), say("Les erreurs en détail"), say("Réponse donnée, bonne réponse"), missed.length) : ""}${sheets.length ? `<h2>${say("À revoir")}</h2>${sheets.map(id => row(link("x", id), byId.get(id).n)).join("")}` : ""}<div class="ends">${missed.length ? `<button class="go" data-again="missed">${many(missed.length, "Reprendre l’erreur", "Reprendre les {n} erreurs")}</button>` : ""}${!drill || drill.draw().length ? `<button class="go" data-again="all">${drill?.again ?? (lesson ? say("Nouvelle série") : say("Nouveau concours"))}</button>` : `<a class="go" href="#/analysis">${say("Analyse")}</a>`}</div>`); // no error left: nothing to begin again
  };
  view.addEventListener("click", e => {
    const again = e.target.closest("[data-again]"); if (again) { start(again.dataset.again === "missed" ? missed : undefined); return; }
    if (e.target.closest("[data-next]")) { next(); return; }
    const asked = e.target.closest("[data-hint]"); if (asked) { own.helped = true; asked.parentNode.innerHTML = hint(own.x); waiting.add(view.querySelector(".quiz")); flush(); return; }
    const b = e.target.closest("[data-answer]"); if (!b || b.disabled) return;
    const buttons = [...view.querySelectorAll("[data-answer]")]; if ("look" in b.dataset) { browse(buttons.map(o => o.querySelector("svg")), buttons.indexOf(b), view.querySelector(".result") ? null : i => reply(i, buttons)); return; } // a graph is read full size, then chosen
    reply(Number(b.dataset.answer), buttons);
  });
  const reply = (chosen, buttons) => {
    const q = own, good = q.options[chosen].ok; if (!good) missed.push(q.x); else if (q.helped) helped.push(q.x); sitting.a.push(PAST.answer(q, chosen, sitting)); PAST.write(sitting); view.querySelector("[data-hint]")?.remove();
    streak = good ? 0 : streak + 1; const line = good ? (Math.random() < .25 ? remark("juste") : "") : q.x.p ?? remark(q.helped ? "indice" : streak % 3 ? CASES[q.x.t] ?? q.x.t : "serie");
    buttons.forEach((c, i) => { c.disabled = !("look" in c.dataset); const ok = q.options[i].ok; if (ok || i === chosen) { c.dataset.state = ok ? "right" : "wrong"; c.insertAdjacentHTML("beforeend", ok ? MARK.yes : MARK.no); c.setAttribute("aria-label", ok ? say("Bonne réponse") : say("Ta réponse, fausse")); } });
    if (q.x.s?.includes("\\trou")) { const g = view.querySelector(".given>span"); g.innerHTML = maths(q.x.s.replace("\\trou", `{${q.x.r}}`)); }
    const said = view.querySelector(".verdict"); said.innerHTML = verdict(q, chosen, line); waiting.add(view.querySelector(".quiz")); flush().then(() => { if (said.isConnected) said.querySelector("[data-next]").scrollIntoView({ block: "nearest" }); }); said.querySelector("[data-next]").focus({ preventScroll: true });
  };
  start();
}

/* Screens: address → title and content */
const BOOKS = [ // the two files every published version carries, under these exact names
  ["Mordicus", say("Télécharger le livre : toutes les fiches, avec sommaire et index."), "Mordicus.pdf"],
  ["Confessions d’un taupin", say("Télécharger le guide : ce qu’est une prépa, les concours, les écoles."), "Confessions-d-un-taupin.pdf"]];
const OTHERS = [ // « Du même auteur »: name, what it is, its public page if it has one; MainActivity.kt opens these addresses and no other
  ["Lab in Pocket", say("Calculs d’optique et de photonique : fibres, lasers, impulsions, faisceaux. Android."), "lab-in-pocket"],
  ["Conduite agentique", say("Le manuel qui a servi à faire tout cela : travailler avec des agents de code. Livre."), "conduite-agentique"],
  ["Fibre Simulators", say("La lumière dans les fibres : propagation, amplification, impulsions brèves. Ordinateur, en anglais."), "fibre-simulators"],
  ["Literature Search", say("Chercher dans tous ses PDF à la fois. Ordinateur, en anglais."), "literature-search"],
  ["Observatoire", say("Cours de l’or, de l’argent, du cuivre et du pétrole, en graphes. Navigateur."), "observatoire"],
  ["Art in Pocket", say("Figures calculées à partir d’équations : fractales, attracteurs, surfaces, pavages. Android et ordinateur, en anglais."), "art-in-pocket"],
  ["TikZ drawing bank", say("Plus de 3 000 dessins en LaTeX, à reprendre librement."), "tikz-drawing-bank"]];
const screens = {
  ""() {
    if (SIDE.on) { const kinds = KINDS.map(([kind, name]) => [link("n", kind), name, listed().filter(s => s.t === kind).length]).filter(k => k[2]), off = struck("noShelves").size; return { title: say("Table des matières"), page: true, html: DAY.card() + SIDE.plan() + `<h2>${say("Par nature")}</h2><div class="plan"><section><ul>${kinds.map(([to, name, n]) => `<li><a href="${to}">${name}</a><span class="count">${n}</span></li>`).join("")}</ul></section></div>` + row("#/shelves", say("Ce qui s’affiche"), "", off ? many(off, "{n} masquée", "{n} masquées") : "") }; }
    let html = DAY.card() + levels(); const all = listed(), off = struck("noShelves").size;
    const parts = Object.entries(DATA.sections).map(([subject, sections]) => [subject, all.filter(s => s.m === subject).length, sections.map(x => { const n = all.filter(s => s.m === subject && s.s === x).length; return n ? row(link("s", subject, x), say(x), "", n) : ""; }).join("")]);
    parts.push(["Par nature", all.filter(s => KINDS.some(([kind]) => kind === s.t)).length, KINDS.map(([kind, name]) => { const n = all.filter(s => s.t === kind).length; return n ? row(link("n", kind), name, "", n) : ""; }).join("")]);
    html += fold(parts.filter(p => p[1]), false) + row("#/shelves", say("Ce qui s’affiche"), "", off ? many(off, "{n} masquée", "{n} masquées") : ""); // one panel per subject, folded
    if (!DATA.sheets.length) html += `<p class="note">${say("Aucune fiche : le contenu n’a pas été construit.")}</p>`;
    return { title: "Mordicus", html, ready(view) { const name = p => p.dataset.name; view.querySelectorAll(".part").forEach(p => { p.open = opened.has(name(p)); }); view.addEventListener("toggle", e => { if (e.target.matches(".part")) e.target.open ? opened.add(name(e.target)) : opened.delete(name(e.target)); }, true); } };
  },
  shelves() {
    const off = struck("noShelves"), size = (m, s) => DATA.sheets.filter(x => x.m === m && (!s || x.s === s)).length, some = Object.entries(DATA.sections).filter(([m]) => size(m));
    return { title: say("Ce qui s’affiche"), ready(view) { view.querySelectorAll("[data-some]").forEach(i => { i.indeterminate = true; }); }, html: `<div class="folding"><button data-shelves="${off.size ? "all" : "none"}">${off.size ? say("Tout cocher") : say("Tout décocher")}</button></div>${some.map(([m, list]) => { const on = list.filter(s => !off.has(shelf(m, s))).length; return `<div class="picks" role="group" aria-label="${say(m)}"><label class="choice subject"><input type="checkbox" data-shelved="${m}"${on === list.length ? " checked" : on ? " data-some" : ""}><span>${say(m)}</span></label>${list.map(s => `<label class="choice"><input type="checkbox" data-shelf="${shelf(m, s)}"${off.has(shelf(m, s)) ? "" : " checked"}><span>${say(s)}</span><span class="count">${size(m, s)}</span></label>`).join("")}</div>`; }).join("")}<p class="note">${say("La recherche et les favoris trouvent tout.")}</p>` };
  },
  start() { // the first screen of all, then « Profil » in the settings
    const met = store.get("met", false), who = teacher() ? "teacher" : "pupil", off = struck("noShelves"), some = Object.entries(DATA.sections).filter(([m]) => DATA.sheets.some(s => s.m === m));
    return { title: met ? say("Profil") : "Mordicus", ready(view) { view.querySelectorAll("[data-some]").forEach(i => { i.indeterminate = true; }); }, html: `<h2>${say("Je suis")}</h2><div class="levels" role="group" aria-label="${say("Je suis")}">${WHO.map(([v, l]) => `<button data-role="${v}" aria-pressed="${v === who}">${l}</button>`).join("")}</div>${teacher() ? `<p class="note">${say("Répliques et questions de cours : onglet Concours.")}</p>` : ""}
<h2>${say("Niveau")}</h2>${levels()}<h2>${say("Matières")}</h2><div class="picks" role="group" aria-label="${say("Matières")}">${some.map(([m, list]) => { const on = list.filter(s => !off.has(shelf(m, s))).length; return `<label class="choice subject"><input type="checkbox" data-shelved="${m}"${on === list.length ? " checked" : on ? " data-some" : ""}><span>${say(m)}</span></label>`; }).join("")}</div>${met ? row("#/shelves", say("Section par section")) : `<button class="go" data-met>${say("Commencer")}</button><p class="note">${say("Tout se change dans Paramètres.")}</p>`}` };
  },
  course() {
    const own = struck("chapters"), no = struck("noNatures"), n = wanted(), all = listed().filter(s => !no.has(s.t)), size = Math.min(n, askable().length);
    const tree = Object.entries(DATA.sections).map(([m, sections]) => [m, all.filter(s => s.m === m).length, sections.map(x => [x, all.filter(s => s.m === m && s.s === x)]).filter(([, l]) => l.length).map(([x, l]) => { const parts = [...group(l, "f")], on = parts.filter(([, p]) => own.has(chapter(p[0]))).length; return `<div class="picks" role="group" aria-label="${say(x)}"><label class="choice subject"><input type="checkbox" data-chapters="${shelf(m, x)}"${on === parts.length ? " checked" : on ? " data-some" : ""}><span>${say(x)}</span></label>${parts.map(([f, p]) => `<label class="choice"><input type="checkbox" data-chapter="${chapter(p[0])}"${own.has(chapter(p[0])) ? " checked" : ""}><span>${say(f)}</span><span class="count">${p.length}</span></label>`).join("")}</div>`; }).join("")]).filter(p => p[1]);
    return { title: say("Questions de cours"), html: `${levels()}<p class="note">${say("Combien de questions")}</p><div class="levels" role="group" aria-label="${say("Combien de questions")}">${SIZES.map(v => `<button data-asked="${v}" aria-pressed="${v === n}">${v}</button>`).join("")}</div><fieldset><legend>${say("Quoi demander")}</legend>${NATURES.map(([v, l]) => `<label class="choice"><input type="checkbox" data-ask="${v}"${no.has(v) ? "" : " checked"}>${l}</label>`).join("")}</fieldset>${fold(tree, false)}<div class="begin">${size ? `<button class="go" data-draw>${many(size, "Tirer {n} question", "Tirer {n} questions")}</button>` : `<p class="note" role="status">${say("Cocher au moins un chapitre.")}</p>`}</div>`,
      ready(view) { view.querySelectorAll("[data-some]").forEach(i => { i.indeterminate = true; }); const name = p => "course/" + p.dataset.name; view.querySelectorAll(".part").forEach(p => { p.open = opened.has(name(p)) || !!p.querySelector("input:checked"); }); view.addEventListener("toggle", e => { if (e.target.matches(".part")) e.target.open ? opened.add(name(e.target)) : opened.delete(name(e.target)); }, true); } };
  },
  questions(keys = "") {
    const list = keys.split(",").map(posed).filter(Boolean); if (!list.length) return screens.course();
    return { title: say("Questions de cours"), html: `<p class="printed">${say("Nom\u00a0:")}</p><ol class="asked">${list.map((q, i) => `<li><div data-math><p>${q.name}<small>${q.wants}</small></p><button data-other="${i}">${say("Changer")}</button></div></li>`).join("")}</ol>
<div class="ends"><a class="go" href="print" data-print>${say("Imprimer ou garder en PDF")}</a><button class="go" data-draw>${say("Autre tirage")}</button></div>
<details class="part key"><summary><h2>${say("Corrigé")}</h2></summary><ol class="answers">${list.map(q => `<li class="sheet" data-math><h3>${q.name}</h3><div class="body">${body({ ...q.s, b: q.b, v: [] })}</div><a class="where" href="${link("x", q.s.id)}">${say("Voir la fiche")}</a></li>`).join("")}</ol></details>`,
      ready(view) { view.querySelectorAll("[data-math]").forEach(n => waiting.add(n)); flush(); } }; // everything drawn at once: the paper has no screen to come near
  },
  lines() {
    const all = heard();
    if (teacher()) return { title: say("Répliques"), html: `<div class="heard"><p class="remark" role="status">${quote(anyLine())}</p></div><button class="go" data-line>${say("Une autre")}</button>${fold(FAULTS.filter(([k]) => REMARKS[k]?.length).map(([k, name]) => [name, REMARKS[k].length, REMARKS[k].map(l => `<div class="heard"><p class="remark">${quote(l)}</p></div>`).join("")]), false)}<h2>${say("Les miennes")}</h2>${typed(all)}`, ready: keepLine };
    return { title: say("Punchlines de profs"), html: typed(all), ready: keepLine };
  },
  m(subject, section) { return SIDE.subject(subject, section) ?? screens[""](); }, // the contents of a subject, or of one of its sections
  s(subject, section) {
    if (SIDE.on) return screens.m(subject, section);
    const html = [...group(levelled().filter(s => s.m === subject && s.s === section), "f")].map(([f, list]) => row(link("f", subject, section, f), say(f), [...group(list, "r").keys()].filter(Boolean).slice(0, 4).map(r => say(r)).join(", "), list.length)).join("");
    return { title: say(section), html };
  },
  f(subject, section, name, id, line) { // id: the sheet one comes from, shown in its unfolded part
    const from = id && level() && byId.get(id)?.lv !== level() ? DATA.sheets : levelled(), parts = [...group(from.filter(s => s.m === subject && s.s === section && s.f === name), "r")]; let first = true;
    return { title: say(name), study: true, page: true, html: fold(parts.map(([r, l]) => [r, l.length, l.map(sheet).join("")]), SIDE.on || undefined) + (SIDE.on ? SIDE.nearby(subject, section, name) : ""), shown(view) { const s = first && id && view.querySelector("#s-" + id); first = false; if (s) { s.closest("details")?.setAttribute("open", ""); const l = line !== undefined && view.querySelector(`#l-${id}-${line}`); if (SIDE.on) (l || s).classList.add(l ? "found" : "aimed"); s.scrollIntoView(); if (l && l.getBoundingClientRect().bottom > view.getBoundingClientRect().bottom) l.scrollIntoView({ block: "center" }); } } };
  },
  x(id, line) {
    const s = byId.get(id); if (!s) return screens[""](); if (SIDE.on) return screens.f(s.m, s.s, s.f, id, line); // a computer has room for the whole chapter around it
    return { title: say(s.f), study: true, html: sheet(s) + `<a class="where" href="${link("f", s.m, s.s, s.f, s.id)}">${say("Tout le formulaire")}</a>`, shown(view) { const l = line && view.querySelector(`#l-${id}-${line}`); if (l && !l.classList.contains("found")) { l.classList.add("found"); l.scrollIntoView({ block: "center" }); } } };
  },
  n(kind) { // every sheet of one nature, whatever its subject
    const list = listed().filter(s => s.t === kind);
    return { title: new Map(KINDS).get(kind) ?? say("Fiches"), html: fold([...group(list, "f")].map(([f, l]) => [f, l.length, l.map(s => row(link("x", s.id), s.n)).join("")])) };
  },
  favourites() {
    const list = DATA.sheets.filter(s => favourites.has(s.id));
    return { title: say("Favoris"), page: true, study: list.length > 0, html: list.length ? fold([...group(list, "f")].map(([f, l]) => [f, l.length, l.map(sheet).join("")]), true) : `<p class="note">${say("Toucher l’étoile d’une fiche pour la garder ici.")}</p>` };
  },
  search() {
    return { title: say("Chercher"), page: true, html: `<div class="query"><input type="search" id="q" placeholder="${say("Nom ou mot-clé")}" aria-label="${say("Chercher une fiche")}" autocomplete="off" autocapitalize="off" spellcheck="false" enterkeyhint="search"></div><div id="results"></div>`,
      ready(view) {
        const input = view.querySelector("#q"), results = view.querySelector("#results"); let timer = 0;
        input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => {
          const list = find(input.value), shown = list.slice(0, 60);
          results.innerHTML = !input.value.trim() ? "" : list.length ? `<p class="note" role="status">${list.length > 60 ? many(list.length, "{n} résultat", "{n} résultats, les 60 premiers") : many(list.length, "{n} résultat", "{n} résultats")}</p>` + shown.map(sheetRow).join("") : `<p class="note" role="status">${say("Aucun résultat.")}</p>`;
          view.scrollTop = 0; draw(results);
        }, 120); });
        input.addEventListener("keydown", e => { if (e.key === "Enter") input.blur(); });
      }, shown(view) { const q = view.querySelector("#q"); if (SIDE.on) SIDE.asked(view); else if (!q.value) q.focus(); } };
  },
  learn(name) {
    const lesson = LESSONS.find(l => l.n === name), n = effort(), best = store.get("best", {}), difficulty = `<div class="levels" role="group" aria-label="${say("Difficulté")}">${EFFORT.map(([v, l]) => `<button data-effort="${v}" aria-pressed="${v === n}">${l}</button>`).join("")}</div><p class="note">${EFFORT.find(([v]) => v === n)[2]}</p>`;
    if (name === CONTEST && SCHOOLS.length) {
      const won = store.get("schools", []).filter(s => results.has(s)), mark = signature(), b = best[`${CONTEST}/${n}/mix${mark && "/" + mark}`], size = Math.min(20, chosen(n).reduce((n, x) => n + x.length, 0)), noG = struck("noGrades"), noS = struck("noSections");
      const grades = `<div class="levels" role="group" aria-label="${say("Niveau")}">${GRADES.map(([v, l]) => `<button data-grade="${v}" aria-pressed="${graded.has(v) && !noG.has(v)}"${graded.has(v) ? "" : " disabled"}>${l}</button>`).join("")}</div>`;
      const picks = [...group(LESSONS, "m")].map(([m, list]) => { const on = list.filter(l => !noS.has(l.n)).length; return `<div class="picks" role="group" aria-label="${say(m)}"><label class="choice subject"><input type="checkbox" data-subject="${m}"${on === list.length ? " checked" : on ? " data-some" : ""}><span>${say(m)}</span></label>${list.map(l => `<label class="choice"><input type="checkbox" data-section="${l.n}"${noS.has(l.n) ? "" : " checked"}><span>${say(l.n)}</span><span class="count">${eligible(l, n).length}</span></label>`).join("")}</div>`; }).join("");
      const list = contests(), old = won.filter(name => !list.some(s => s.g === name)); // schools won before the answers were kept
      return { title: say("Concours"), ready(view) { view.querySelectorAll("[data-some]").forEach(i => { i.indeterminate = true; }); }, html: `${row("#/learn", say("Une section à la fois"), say("Séries de dix questions, par type d’exercice"))}${teacher() ? row("#/course", say("Questions de cours"), say("Tirées au sort, à imprimer avec le corrigé")) + row("#/lines", say("Répliques"), say("Si l’inspiration manque"), Object.values(REMARKS).flat().length + heard().length) : row("#/lines", say("Punchlines de profs"), say("Les vraies, entendues en khôlle"), heard().length || "")}${difficulty}${grades}${picks}<div class="begin">${size ? `${b ? `<p class="note">${say("Meilleur score, {score}", { score: score(b[0], b[1]) })}</p>` : ""}<a class="go" href="${link("lesson", CONTEST, n, "mix")}">${many(size, "Commencer, {n} question", "Commencer, {n} questions")}</a>` : `<p class="note" role="status">${say("Aucune question. C’est aussi une stratégie.")}</p>`}</div><h2>${say("Résultats")}</h2><p class="note">${many(won.length, "{n} orientation sur {total}", "{n} orientations sur {total}", { total: results.size })}</p>${list.slice(0, 5).map(pastRow).join("")}${list.length > 5 ? row("#/past", say("Tous les concours"), "", list.length) : ""}${old.map(s => `<div class="row"><span>${s}<small>${say("Avant la version 0.08, sans détail")}</small></span></div>`).join("")}` };
    }
    if (!lesson) return { title: say("Apprentissage"), html: [...group(LESSONS, "m")].map(([m, list]) => `<h2>${say(m)}</h2>${list.map(l => row(link("learn", l.n), say(l.n), l.l.replace(/master/i, say("master")), l.x.length)).join("")}`).join("") };
    const families = new Set(pool(lesson, n, "mix").map(family)), kinds = EXERCISES.filter(([k]) => k !== "mix" || families.size > 1).map(([k, label]) => { const size = Math.min(10, pool(lesson, n, k).length), b = best[`${name}/${n}/${k}`]; return size ? row(link("lesson", name, n, k), label, many(size, "{n} question", "{n} questions"), b ? score(b[0], b[1]) : "") : ""; }).join("");
    return { title: say(name), html: `${difficulty}${kinds}<a class="where" href="${link("f", lesson.m, lesson.s, lesson.f)}">${say("Le formulaire")}</a>` };
  },
  lesson(name, n, kind) {
    const lesson = LESSONS.find(l => l.n === name) ?? null; if (!EFFORT.some(([v]) => v === n) || (lesson ? !pool(lesson, n, kind).length : name !== CONTEST || !SCHOOLS.length || !chosen(n).length)) return screens.learn();
    return { title: `${lesson ? say(name) : say("Concours")}, ${EFFORT.find(([v]) => v === n)[1].toLowerCase()}`, html: "", ready(view) { series(view, lesson, n, kind); } };
  },
  settings() {
    const now = (name, options) => { const v = String(store.get(name, options[0][2])); return options.some(o => String(o[0]) === v) ? v : String(options[0][2]); }, choice = (name, legend, options) => `<fieldset><legend>${legend}</legend>${options.map(([v, l]) => `<label class="choice"><input type="radio" name="${name}" value="${v}"${now(name, options) === String(v) ? " checked" : ""}>${l}</label>`).join("")}</fieldset>`;
    const count = PAST.all().reduce((n, s) => n + s.a.length, 0), subjects = Object.entries(DATA.sections).filter(([m, l]) => l.some(s => !struck("noShelves").has(shelf(m, s)))).length;
    return { title: say("Paramètres"), html: `<h2>${say("Affichage")}</h2>` + choice("theme", say("Thème"), [["auto", say("Système"), "auto"], ["light", say("Clair")], ["dark", say("Sombre")]]) + (SIDE.on ? "" : choice("size", say("Taille du texte"), [[1, say("Normale"), 1], [1.15, say("Grande")], [1.3, say("Très grande")]])) // a computer has it in its header
      + (DAY.bank.length ? choice("picture", say("Image ou équation du jour"), DAY.themes) + `<label class="choice"><input type="checkbox" name="opening"${store.get("opening", true) ? " checked" : ""}>${say("Image du jour à l’ouverture")}</label>` + row("#/days", say("Toutes les images et équations"), "", DAY.bank.length) : "")
      + `<h2>${say("Profil")}</h2>${row("#/start", WHO.find(([v]) => v === (teacher() ? "teacher" : "pupil"))[1], `${level() ? LEVELS.find(([v]) => v === level())[1] : say("Tous niveaux")}, ${many(subjects, "{n} matière", "{n} matières")}`)}`
      + (count || store.get("schools", []).length ? `<h2>${say("Historique")}</h2><p class="note">${many(count, "{n} réponse sur cet appareil, nulle part ailleurs.", "{n} réponses sur cet appareil, nulle part ailleurs.")}</p><button class="erase" data-erase>${say("Effacer l’historique")}</button>` : "")
      + `<h2>${say("À propos")}</h2><p>${say("Version {numéro}", { numéro: DATA.version ?? "?" })}</p><p data-math>\\(\\ell\\)ouis, Apache 2.0</p>${row("#/credits", say("Licences et crédits"), say("Images calculées, images tirées d’articles"))}`
      + `<h2>${say("Autour de la prépa")}</h2><p>${say("Deux PDF gratuits, dernière version.")}</p>${BOOKS.map(([name, what, file]) => row(`https://github.com/luyi-louis/mordicus/releases/latest/download/${file}`, name, what)).join("")}<a class="where" href="https://github.com/luyi-louis/mordicus">github.com/luyi-louis/mordicus</a>`
      + `<h2>${say("Du même auteur")}</h2>${OTHERS.map(([name, what, at]) => at ? row(`https://github.com/luyi-louis/${at}`, name, what) : `<div class="row"><span>${name}<small>${what}</small></span></div>`).join("")}`, // Louis's wording: version, first name, licence; then the pointer to the other works he asked for. The licence is written here and nowhere else (his wish, 30 December 2026); third-party licences travel in the package (vendor/, fonts/)
      ready(view) { view.addEventListener("change", e => { store.set(e.target.name, e.target.type === "checkbox" ? e.target.checked : e.target.name === "size" ? Number(e.target.value) : e.target.value); applyTheme(); if (e.target.name === "size") refit(); });
        view.addEventListener("click", e => { const b = e.target.closest("[data-erase]"); if (!b) return; // two taps
          if (!b.dataset.erase) { b.dataset.erase = "sure"; b.textContent = say("Toucher encore : scores, orientations et erreurs effacés"); return; }
          for (const k of ["past", "schools", "best"]) store.set(k, undefined); for (const [a, k] of [...kept]) if (k !== current) { k.node.remove(); kept.delete(a); } Object.assign(visited, ROOT); show(); }); } };
  },
  ...HISTORY, ...DAY.screens,
};

function met() { // the end of the first screen: the contest starts from the same choices, unless it has already been composed
  const off = struck("noShelves"), last = GRADES.findIndex(([v]) => v === level());
  if (!store.get("noSections", null)) strike("noSections", LESSONS.filter(l => DATA.sections[l.m]?.every(s => off.has(shelf(l.m, s)))).map(l => l.n), true);
  if (!store.get("noGrades", null) && last >= 0) strike("noGrades", GRADES.slice(last + 1).map(([v]) => v), true);
  store.set("role", teacher() ? "teacher" : "pupil"); store.set("met", true); Object.assign(visited, ROOT); location.replace("#/");
}

/* Navigation: a screen left forwards is kept, so that coming back finds it as it was. */
const kept = new Map(); let current = null;
/* Five tabs at the bottom, as in Vers sans blason. A tab comes back where it was left, a series half-way included; touched again, it returns to its first screen. A sheet, a chapter's formulas, a drill belong to the tab they were opened from. */
const HOME = { "": "sheets", m: "sheets", s: "sheets", n: "sheets", favourites: "favourites", search: "sheets", learn: "contest", lesson: "contest", lines: "contest", course: "contest", questions: "contest", start: "settings", analysis: "analysis", kind: "analysis", effort: "analysis", faults: "analysis", settings: "settings", credits: "settings" }, ROOT = { sheets: "", favourites: "favourites", contest: link("learn", CONTEST).slice(2), analysis: "analysis", settings: "settings" }, visited = { ...ROOT }; let tab = "sheets", from = "";
const refit = () => kept.forEach(k => { k.width = 0; if (k === current) settle(k); });
function settle(k) { if (k.width !== k.node.clientWidth) { k.width = k.node.clientWidth; k.node.querySelectorAll(FITTED).forEach(fit); } } // a screen kept while the phone was turned
function show() {
  const address = location.hash.replace(/^#\/?/, ""), [name, ...parts] = address.split("/").map(decodeURIComponent);
  if (current) { current.top = current.node.scrollTop; current.node.hidden = true; }
  document.body.classList.toggle("meeting", name === "start" && !store.get("met", false));
  const live = ["", "start", "course", "shelves", "lines", "favourites", "learn", "analysis", "kind", "effort", "faults", "day", "days", "settings"].includes(name) || address === "past"; let view = live ? null : kept.get(address);
  if (!view) {
    const top = kept.get(address)?.top ?? 0; kept.get(address)?.node.remove();
    const screen = (Object.hasOwn(screens, name) ? screens[name] : screens[""])(...parts), node = document.createElement("div");
    node.className = ["view", screen.page && "page", screen.study && "study"].filter(Boolean).join(" "); node.tabIndex = -1; node.innerHTML = screen.html; views.append(node); view = { screen, node, top, tab: kept.get(address)?.tab, resumed: kept.get(address)?.resumed, day: DAY.number }; kept.delete(address); kept.set(address, view);
    screen.ready?.(node); draw(node);
    if (kept.size > 8) { const [old, v] = [...kept].find(([k, v]) => v !== view && v !== current && k !== "search" && !Object.values(visited).includes(k)) ?? []; if (v) { v.node.remove(); kept.delete(old); } }
  }
  tab = view.tab = HOME[name] ?? (SIDE.on && /^[fx]$/.test(name) ? "sheets" : view.tab) ?? tab; visited[tab] = address; for (const t in visited) if (t !== tab && visited[t] === address) visited[t] = ROOT[t]; // an address belongs to one tab only: otherwise the other tab would lead to where one already is
  document.body.dataset.tab = tab; document.body.toggleAttribute("data-first", address === ""); for (const a of document.querySelectorAll("#tabs a,#tune")) a.dataset.tab === tab ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  view.node.hidden = false; settle(view); view.node.scrollTop = view.top; current = view;
  view.node.querySelectorAll("[data-star]").forEach(b => b.setAttribute("aria-pressed", favourites.has(b.dataset.star)));
  $("title").textContent = view.screen.title; $("back").hidden = address === ROOT[tab] || document.body.classList.contains("meeting"); $("search").hidden = name === "search" || tab !== "sheets"; $("hide").hidden = !view.screen.study;
  $("hide").setAttribute("aria-pressed", view.node.classList.contains("hiding"));
  if (SIDE.on && name !== "search" && !(name === "x" && from === "search")) $("find").value = ""; from = name; // what was searched stays above the sheet it led to
  SIDE.place(name, parts, view); view.screen.shown?.(view.node);
  if (SIDE.on && document.activeElement !== $("find") && !document.activeElement?.closest("#levels,#contents")) view.node.focus({ preventScroll: true }); // the space bar moves the page at once; after a click in the contents, the arrows go through them (side.js)
}
function renew() { for (const [a, k] of [...kept]) if (!/^(lesson|drill)\//.test(a)) { k.node.remove(); kept.delete(a); } current = kept.size && current?.node.isConnected ? current : null; show(); } // every list drawn again, a series under way left alone
function setLevel(v) { store.set("level", v); renew(); }
addEventListener("hashchange", () => { if (!$("zoom").hidden) { album = null; closeZoom(); } show(); });
function readdress(to) { // the screen goes on under another address: the next picture, under the finger
  const was = location.hash.replace(/^#\/?/, ""), now = to.replace(/^#\/?/, ""); if (was === now) return; history.replaceState(history.state, "", to);
  kept.get(now)?.node.remove(); kept.delete(was); kept.set(now, current); if (visited[tab] === was) visited[tab] = now;
}
addEventListener("resize", refit);
$("back").onclick = () => current.resumed || (history.state === null && history.length < 2) ? location.replace("#/" + ROOT[tab]) : history.back();
$("tabs").onclick = $("tune").onclick = e => { const a = e.target.closest("a"); if (!a) return; e.preventDefault(); const to = a.dataset.tab, address = to === tab ? ROOT[to] : visited[to]; if (location.hash.replace(/^#\/?/, "") === address) { current.node.scrollTop = 0; return; } const k = kept.get(address); if (k) k.resumed = address !== ROOT[to]; location.hash = "#/" + address; };
$("search").onclick = () => { location.hash = "#/search"; };
$("hide").onclick = () => { const on = current.node.classList.toggle("hiding"); current.node.querySelectorAll(".shown").forEach(n => n.classList.remove("shown")); $("hide").setAttribute("aria-pressed", on); };

views.addEventListener("click", e => {
  const starred = e.target.closest("[data-star]");
  if (starred) { const id = starred.dataset.star, on = !favourites.has(id); on ? favourites.add(id) : favourites.delete(id); starred.setAttribute("aria-pressed", on); store.set("favourites", [...favourites]); return; }
  const pr = e.target.closest("[data-print]"); if (pr) { current.node.querySelector(".key").open = true; if (location.hostname !== "formulaire.invalid") { e.preventDefault(); print(); } return; } // in the application, the Android side answers this address
  const a = e.target.closest("a"); if (a) { const to = a.getAttribute("href").replace(/^#\/?/, ""); const k = kept.get(to); if (k) k.tab = k.resumed = undefined; if (/^(lesson|drill)\//.test(to) && k) { k.node.remove(); kept.delete(to); } return; } // a new series each time
  const ef = e.target.closest("[data-effort]"); if (ef) { store.set("effort", ef.dataset.effort); show(); views.querySelector(`.view:not([hidden]) [data-effort="${effort()}"]`)?.focus(); return; }
  const gr = e.target.closest("[data-grade]"); if (gr) { strike("noGrades", [gr.dataset.grade], gr.getAttribute("aria-pressed") === "true"); show(); current.node.querySelector(`[data-grade="${gr.dataset.grade}"]`)?.focus(); return; }
  const sp = e.target.closest("[data-span]"); if (sp) { store.set("span", sp.dataset.span); show(); current.node.querySelector(`[data-span="${span()}"]`)?.focus(); return; }
  const lv = e.target.closest("[data-level]"); if (lv) { setLevel(lv.dataset.level); views.querySelector(`[data-level="${level()}"]`)?.focus(); return; }
  const un = e.target.closest("[data-unsay]"); if (un) { if (!un.dataset.sure) { un.dataset.sure = 1; un.textContent = say("Toucher encore"); return; } store.set("lines", heard().filter((l, i) => i !== Number(un.dataset.unsay))); delete bags.heard; delete bags.any; show(); return; }
  const sh = e.target.closest("[data-shelves]"); if (sh) { store.set("noShelves", sh.dataset.shelves === "all" ? [] : Object.entries(DATA.sections).flatMap(([m, list]) => list.map(s => shelf(m, s)))); show(); return; }
  const ro = e.target.closest("[data-role]"); if (ro) { store.set("role", ro.dataset.role); show(); current.node.querySelector(`[data-role="${ro.dataset.role}"]`)?.focus(); return; }
  if (e.target.closest("[data-met]")) { met(); return; }
  if (e.target.closest("[data-line]")) { current.node.querySelector("[role=status]").innerHTML = quote(anyLine()); return; }
  const as = e.target.closest("[data-asked]"); if (as) { store.set("asked", Number(as.dataset.asked)); show(); current.node.querySelector(`[data-asked="${wanted()}"]`)?.focus(); return; }
  if (e.target.closest("[data-draw]")) { const to = link("questions", course(wanted()).join(",")), again = location.hash.startsWith("#/questions"); again ? location.replace(to) : location.hash = to; return; }
  const ot = e.target.closest("[data-other]"); if (ot) { const keys = decodeURIComponent(location.hash).split("/")[2].split(","), [other] = course(1, keys.map(k => k.split("~")[0])); if (!other) { ot.textContent = say("Rien d’autre"); ot.disabled = true; return; } keys[ot.dataset.other] = other; location.replace(link("questions", keys.join(","))); return; }
  const all = e.target.closest("[data-fold]"); if (all) { const parts = [...current.node.querySelectorAll(".part")], open = !parts.every(p => p.open); parts.forEach(p => { p.open = open; }); return; }
  const cell = e.target.closest(".hiding .lines tr:not(.shown)"); if (cell) { cell.classList.add("shown"); return; }
  const covered = e.target.closest(".hiding .sheet:not(.shown):not(:has(.lines))>.body"); if (covered) { covered.parentNode.classList.add("shown"); return; }
  const big = e.target.closest(".drawing,.formula>span,[data-picture]"), shown = big?.querySelector("svg,img"); if (shown) openZoom(shown);
});

views.addEventListener("change", e => { // the contest's sections, one by one or a whole subject
  const { section, subject, shelf: one, shelved, chapter: single, chapters, ask: kind } = e.target.dataset, on = e.target.checked;
  if (single || chapters || kind) { kind ? strike("noNatures", [kind], !on) : strike("chapters", single ? [single] : [...e.target.closest(".picks").querySelectorAll("[data-chapter]")].map(i => i.dataset.chapter), on); show(); [...current.node.querySelectorAll("[data-chapter],[data-chapters],[data-ask]")].find(i => single ? i.dataset.chapter === single : chapters ? i.dataset.chapters === chapters : i.dataset.ask === kind)?.focus({ preventScroll: true }); return; }
  if (one || shelved) { strike("noShelves", one ? [one] : DATA.sections[shelved].map(s => shelf(shelved, s)), !e.target.checked); show(); [...current.node.querySelectorAll("[data-shelf],[data-shelved]")].find(i => one ? i.dataset.shelf === one : i.dataset.shelved === shelved)?.focus({ preventScroll: true }); return; }
  if (!section && !subject) return;
  strike("noSections", section ? [section] : LESSONS.filter(l => l.m === subject).map(l => l.n), !e.target.checked); show();
  [...current.node.querySelectorAll("[data-section],[data-subject]")].find(i => section ? i.dataset.section === section : i.dataset.subject === subject)?.focus({ preventScroll: true });
});
views.addEventListener("toggle", e => {
  const part = e.target, view = part.closest(".view"), button = view?.querySelector("[data-fold]"); if (!view) return;
  if (button) button.textContent = [...view.querySelectorAll(".part")].every(p => p.open) ? say("Tout replier") : say("Tout déplier");
  if (part.open) part.querySelectorAll(FITTED).forEach(fit); else if (part.getBoundingClientRect().top < view.getBoundingClientRect().top) part.scrollIntoView(); // folded from its title held at the top
}, true);

/* Enlarging a drawing or a long formula: two fingers or the wheel, one finger to move; two taps to fill the screen around the finger, two more to see it whole. */
const zoomed = $("zoomed"), fingers = new Map(); let place = { x: 0, y: 0, k: 1 }, home = place, natural = [1, 1], size = [1, 1], tap = null, opener = null, album = null, decided = null; // album: the graphs of a question, one after the other
const setPlace = p => { place = p; zoomed.style.transform = `translate(${p.x}px,${p.y}px) scale(${p.k})`; };
function whole() { // the drawing whole, as large as the screen allows, upright or on its side; a photograph up to the edges, its controls over it
  const photo = !!album?.name, W = innerWidth, H = innerHeight - (photo ? 0 : $("album").offsetHeight), [w, h] = natural, k = photo ? Math.min(W / w, H / h) : Math.min((W - 32) / w, (H - (W > H ? 24 : 120)) / h, 4); size = [w * k, h * k];
  zoomed.firstElementChild.style.cssText = `width:${size[0]}px;height:${size[1]}px;max-height:none`; home = { x: (W - size[0]) / 2, y: (H - size[1]) / 2, k: 1 }; tap = null; setPlace(home);
}
function placeCopy(svg) {
  opener = svg.closest("button"); const copy = svg.cloneNode(true), r = svg.getBoundingClientRect(); natural = svg.matches("img") ? [svg.width, svg.height].every(Boolean) && svg.naturalWidth ? [svg.naturalWidth, svg.naturalHeight] : [svg.getAttribute("width"), svg.getAttribute("height")].map(Number) : [r.width, r.height];
  if (copy.loading) copy.loading = "eager"; zoomed.replaceChildren(copy); whole();
  if (copy.dataset.fine) { const fine = new Image(); fine.src = copy.dataset.fine; fine.decode().then(() => { copy.src = fine.src; }, () => {}); } // the finer one takes its place once it is there
}
function openZoom(svg) { $("zoom").hidden = false; $("zoom").classList.toggle("photo", !!album?.name); $("album").hidden = !album; placeCopy(svg); $("close").focus({ preventScroll: true }); history.pushState({ zoom: true }, ""); }
function browse(all, at, choose, { name, left } = {}) { album = { all, at, choose, name, left }; openZoom(all[at]); leaf(0); if (name) { sayTitle(natural[0] > 1.1 * natural[1] ? "wide" : "tall"); if (location.hostname !== "formulaire.invalid") document.documentElement.requestFullscreen?.().catch(() => {}); } } // name: what each is called, for photographs; left: told where one stopped
function leaf(step) { const { all, choose } = album, at = album.at = (album.at + step + all.length) % all.length; if (step) placeCopy(all[at]); if (album.name) $("which").innerHTML = album.name(at); else $("which").textContent = say("Graphe {numéro} sur {total}", { numéro: at + 1, total: all.length }); $("choose").hidden = !choose; if (album.name) { waiting.add($("which")); flush(); } }
$("before").onclick = () => leaf(-1); $("after").onclick = () => leaf(1);
$("choose").onclick = () => { const { at, choose } = album; decided = () => choose(at); history.back(); }; // answered once the drawing is closed
addEventListener("resize", () => { if (!$("zoom").hidden) whole(); });
function closeZoom() { $("zoom").hidden = true; zoomed.replaceChildren(); fingers.clear(); const was = album; album = null; if (was?.name) { sayTitle(); if (document.fullscreenElement) document.exitFullscreen(); } opener?.focus({ preventScroll: true }); const then = decided; decided = null; then?.(); was?.left?.(was.at); }
addEventListener("popstate", () => { if (!$("zoom").hidden) closeZoom(); });
$("close").onclick = () => history.back();
addEventListener("keydown", e => { if ($("zoom").hidden) return; if (e.key === "Escape") history.back(); else if (album && /^Arrow(Left|Right)$/.test(e.key)) leaf(e.key === "ArrowLeft" ? -1 : 1); });
const scaleAt = (x, y, f) => { const k = Math.min(8, Math.max(.5, place.k * f)), g = k / place.k; setPlace({ x: x - (x - place.x) * g, y: y - (y - place.y) * g, k }); };
function filled(x, y) { // the drawing covers the screen, the point touched staying under the finger as far as its edges allow
  const W = innerWidth, H = innerHeight, k = Math.min(6, Math.max(1.8, W / size[0], H / size[1])), hold = (at, start, room, length) => length < room ? (room - length) / 2 : Math.min(0, Math.max(room - length, at - (at - start) * k));
  return { x: hold(x, home.x, W, size[0] * k), y: hold(y, home.y, H, size[1] * k), k };
}
function glide(p) { zoomed.classList.add("gliding"); setPlace(p); setTimeout(() => zoomed.classList.remove("gliding"), 220); }
$("zoom").addEventListener("pointerdown", e => { if (e.target.closest("button")) return; $("zoom").setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); 
  if (fingers.size > 1) { tap = null; return; }
  const twice = tap && e.timeStamp - tap.at < 350 && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 40; tap = twice ? null : { at: e.timeStamp, x: e.clientX, y: e.clientY };
  if (twice) glide(place.k === 1 && Math.hypot(place.x - home.x, place.y - home.y) < 12 ? filled(e.clientX, e.clientY) : home); });
$("zoom").addEventListener("pointermove", e => {
  const before = fingers.get(e.pointerId); if (!before) return; if (tap && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) > 12) tap = null; // a slide is no tap
  const now = [e.clientX, e.clientY], other = [...fingers].find(([id]) => id !== e.pointerId)?.[1];
  if (!other) setPlace({ ...place, x: place.x + now[0] - before[0], y: place.y + now[1] - before[1] });
  else { const span = p => Math.hypot(p[0] - other[0], p[1] - other[1]); setPlace({ ...place, x: place.x + (now[0] - before[0]) / 2, y: place.y + (now[1] - before[1]) / 2 }); scaleAt((now[0] + other[0]) / 2, (now[1] + other[1]) / 2, span(now) / Math.max(1, span(before))); }
  fingers.set(e.pointerId, now);
});
for (const t of ["pointerup", "pointercancel"]) $("zoom").addEventListener(t, e => {
  if (!fingers.delete(e.pointerId) || fingers.size || !album || Math.abs(place.k - 1) > .02) return; const x = place.x - home.x, y = place.y - home.y; // whole, slid sideways: the next one
  if (t === "pointerup" && Math.abs(x) > Math.min(80, innerWidth / 6) && Math.abs(x) > 1.5 * Math.abs(y)) leaf(x < 0 ? 1 : -1); else glide(home);
});
$("zoom").addEventListener("wheel", e => scaleAt(e.clientX, e.clientY, Math.exp(-e.deltaY / 400)), { passive: true });
if (!store.get("met", false) && !location.hash.replace(/^#\/?/, "")) history.replaceState(null, "", "#/start"); // the very first time
SIDE.start(); show();
