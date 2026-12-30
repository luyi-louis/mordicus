// SPDX-License-Identifier: Apache-2.0
// What was answered, kept on the phone: past contests, their errors, the analysis, and the exercises to go over again. Counts and shares only, nothing is estimated beyond them.
"use strict";
/* One sitting (a contest, a series) = { d date in ms, k "c" contest | "s" series | "r" training, e effort, q questions planned, g school, a answers }.
   One answer = [exercise, mark 0, .5 or 1, what was shown, what was answered, seconds since the sitting began]. Shown and answered: for an error only. No seconds in the answers kept before 0.19.0.
   An exercise has no number: it is named by its sheet and a print of its text. Rewritten, it is another exercise, and its old answers are left out. */
const PAST = {
  most: 5000, // answers kept; the oldest sittings go first
  print(t) { let h = 0x811c9dc5; for (let i = 0; i < t.length; i++) h = Math.imul(h ^ t.charCodeAt(i), 0x01000193) >>> 0; return h.toString(36); }, // FNV-1a, 32 bits
  name: x => `${x.f}~${PAST.print(x.t + original(x, "q") + original(x, "r"))}`, // of its French text, whatever the language shown (say.js)
  get known() { return PAST._known ??= new Map([...owner.keys()].map(x => [PAST.name(x), x])); },
  all: () => store.get("past", []),
  keep(list) { let n = list.reduce((n, s) => n + s.a.length, 0); while (list.length > 1 && n > PAST.most) n -= list.shift().a.length; store.set("past", list); },
  open(kind, n, planned) { return { d: Date.now(), k: kind, e: n, q: planned, a: [] }; },
  write(sitting) { PAST.keep([...PAST.all().filter(s => s.d !== sitting.d), sitting]); }, // after every answer: a contest left half-way still counts
  code: o => !o ? "" : o.none ? "none" : o.said ? (o.yes ? "yes" : "no") : o.ok ? "=" : PAST.print(o.was ?? o.tex),
  answer(q, chosen, sitting) { const o = q.options[chosen], mark = o.ok ? (q.helped ? .5 : 1) : 0, a = mark ? [PAST.name(q.x), mark, "", ""] : [PAST.name(q.x), 0, PAST.code(q.shown), PAST.code(o)]; return sitting ? [...a, Math.round((Date.now() - sitting.d) / 1000)] : a; },
};
const when = d => new Date(d).toLocaleDateString(TONGUE.code, { day: "numeric", month: "long" }) + ", " + new Date(d).toLocaleTimeString(TONGUE.code, { hour: "numeric", minute: "2-digit" }).replace(":", TONGUE.code === "fr" ? "\u00a0h\u00a0" : ":");
const sumUp = list => ({ asked: list.length, good: list.reduce((n, a) => n + a.mark, 0) });
const percent = ({ asked, good }) => (good / asked).toLocaleString(TONGUE.code, { style: "percent", maximumFractionDigits: 0 });
const outOf = ({ asked, good }) => score(good, asked);
const partOf = x => byId.get(x.f)?.r || "Divers";

/* The answers whose exercise still exists, oldest first */
const SPANS = [["", say("Tout")], ["30", say("30 jours")], ["7", say("7 jours")]];
const span = () => SPANS.some(([v]) => v === store.get("span", "")) ? store.get("span", "") : "";
const unfold = s => s.a.flatMap(([name, mark, shown, said, after = 0]) => { const x = PAST.known.get(name); return x ? [{ x, mark, shown, said, at: s.d + 1000 * after }] : []; });
const answers = (all = false) => { const from = !all && span() ? Date.now() - 864e5 * span() : 0; return PAST.all().filter(s => s.d >= from).flatMap(unfold).sort((a, b) => a.at - b.at); }; // by the time of the answer: a contest left half-way may end after a training begun later
const latest = list => { const m = new Map(); for (const a of list) { m.delete(a.x); m.set(a.x, a); } return m; };
const unsolved = list => [...latest(list).values()].filter(a => a.mark === 0); // errors not yet put right
/* All that was not simply right, each exercise once, the newest first: still wrong, put right since, right with a hint. A share below 100 % is always accounted for by these three lists. */
function mistakes(list) {
  const last = latest(list), wrong = latest(list.filter(a => a.mark === 0)), kept = [...wrong.values()].reverse(), hinted = latest(list.filter(a => a.mark === .5));
  return [[say("À reprendre"), kept.filter(a => last.get(a.x).mark === 0)], [say("Corrigées depuis"), kept.filter(a => last.get(a.x).mark > 0)], [say("Justes avec un indice"), [...hinted.values()].filter(a => !wrong.has(a.x)).reverse()]];
}
const split = (list, key) => { const m = new Map(); for (const a of list) { const k = key(a.x); if (!m.has(k)) m.set(k, []); m.get(k).push(a); } return m; };
/* The weak points: parts of a chapter, at least three answers, less than four out of five right. (faults + 1) / (answers + 2) ranks them: one slip out of one is no weakness. */
const weakness = list => { const { asked, good } = sumUp(list); return (asked - good + 1) / (asked + 2); };
const weak = list => [...split(list, x => `${owner.get(x).n}\n${partOf(x)}`)].map(([k, l]) => ({ chapter: k.split("\n")[0], part: k.split("\n")[1], ...sumUp(l), rank: weakness(l) })).filter(p => p.asked > 2 && p.good < .8 * p.asked).sort((a, b) => b.rank - a.rank);

/* Training: ten questions, up to seven errors not put right, whatever the size of the bank, then the parts where errors are frequent */
function drill(what, a, b) {
  const list = answers(true), last = latest(list), all = [...owner.keys()];
  if (what === "past") { const s = PAST.all().find(s => s.d === Number(a)); return s ? unfold(s).filter(a => a.mark === 0).map(a => a.x) : []; }
  if (what === "faults") return shuffled(unsolved(answers()).map(a => a.x)).slice(0, 10); // those of the period shown
  const own = all.filter(x => what === "weak" || (what === "kind" ? family(x) === a : what === "effort" ? String(x.n) === a : owner.get(x).n === a && (!b || partOf(x) === b))), efforts = new Set(list.map(a => a.x.n)), parts = new Map([...split(list, x => owner.get(x).n + partOf(x))].map(([k, l]) => [k, weakness(l)]));
  const near = own.filter(x => what === "effort" || !efforts.size || efforts.has(x.n)), weight = x => { const l = last.get(x); return (l ? l.mark === 0 ? 8 : l.mark < 1 ? 2 : .3 : 1) * (parts.get(owner.get(x).n + partOf(x)) ?? .3); };
  const pool = near.length ? near : own, draw = (l, n) => l.map(x => [Math.random() ** (1 / weight(x)), x]).sort((a, b) => b[0] - a[0]).slice(0, n).map(p => p[1]); // drawn without putting back, each in proportion to its weight
  const missed = draw(pool.filter(x => last.get(x)?.mark === 0), 7); return shuffled([...missed, ...draw(pool.filter(x => !missed.includes(x)), 10 - missed.length)]);
}

/* Pieces of page */
const version = (x, tex) => PICTURED.has(x.t) ? `<span class="drawing">${framed(tex, 1.6)}</span>` : WORDED.has(x.t) ? `<span>${tex}</span>` : `<span class="formula"><span>${maths(tex)}</span></span>`;
function fault({ x, shown, said }, from = false) { // the question again, what was answered, the right answer, and why
  const wrong = c => x.w.find(w => PAST.print(original(w, 0)) === c), judged = said === "yes" || said === "no", bad = shown && shown !== "=" ? wrong(shown) : null, w = wrong(said);
  const theirs = judged ? JUDGED[x.t][said === "yes" ? 0 : 1] : said === "none" ? unchanged(x) : w ? version(x, w[0]) : "";
  const seen = shown === "=" ? x.r : bad?.[0], given = judged ? (seen ? framed(seen, 1.6) : "") : x.d ? framed(x.d, 1.6) : "", formula = !judged && shown ? seen : x.s?.replace("\\trou", HOLE); // a version rewritten since is not shown
  return `<article class="fault" data-math>${from === true ? `<p class="from">${say(owner.get(x).n)}${partOf(x) === owner.get(x).n ? "" : `, ${say(partOf(x))}`}</p>` : ""}<p>${x.q}</p>${given ? `<div class="drawing">${given}</div>` : ""}${formula ? written(x, formula) : ""}
${theirs ? `<div class="said" data-state="wrong">${MARK.no}<div><small>${say("Répondu")}</small>${theirs}</div></div>` : ""}<div class="said" data-state="right">${MARK.yes}<div><small>${say("La bonne réponse")}</small>${judged ? (shown && shown !== "=" ? `${JUDGED[x.t][1]}${version(x, x.r)}` : JUDGED[x.t][0]) : shown === "=" ? unchanged(x) : version(x, x.r)}</div></div>
${[...new Set([bad?.[1], w?.[1], x.m].filter(Boolean))].map(t => `<p>${t}</p>`).join("")}<p class="see"><a href="${link("x", x.f)}">${byId.get(x.f)?.n ?? ""}</a></p></article>`;
}
const faultsBy = list => { const m = split(list, x => owner.get(x).n); return LESSONS.filter(l => m.has(l.n)).map(l => [l.n, m.get(l.n).length, m.get(l.n).map(a => fault(a)).join("")]); };
const gauge = (href, name, total, todo = 0) => `<a class="row" data-math href="${href}"><span>${name}<small>${outOf(total)}${todo ? `, ${many(todo, "{n} à reprendre", "{n} à reprendre")}` : ""}</small><i class="gauge"><b style="width:${(100 * total.good / total.asked).toFixed(1)}%"></b></i></span><span class="count">${percent(total)}</span></a>`;
const accounted = (list, from) => mistakes(list).filter(([, l], i) => l.length || !i).map(([name, l], i) => `<h2>${name}<span class="count">${l.length}</span></h2>${l.length ? l.map(a => fault(a, from)).join("") : `<p class="note">${say("Aucune.")}</p>`}`).join("");
const tallied = list => { const t = sumUp(list), said = mistakes(list).map(([, l]) => l.length); return `<p class="note">${many(t.asked, "{n} réponse", "{n} réponses")}, ${many(t.good, "{part} juste", "{part} justes", { part: percent(t) })}. ${said.some(Boolean) ? [many(said[0], "{n} à reprendre", "{n} à reprendre"), said[1] && many(said[1], "{n} corrigée depuis", "{n} corrigées depuis"), said[2] && many(said[2], "{n} avec un indice", "{n} avec un indice")].filter(Boolean).join(", ") : say("Aucune erreur")}.</p>`; };
const spans = () => `<div class="levels" role="group" aria-label="${say("Période")}">${SPANS.map(([v, l]) => `<button data-span="${v}" aria-pressed="${v === span()}">${l}</button>`).join("")}</div>`;
const trainOn = (...on) => `<a class="go" href="${link("drill", ...on)}">${say("S’entraîner")}</a>`;
const contests = () => PAST.all().filter(s => s.k === "c" && s.a.length).reverse();
const over = s => s.a.length >= s.q, heading = s => s.g ?? (over(s) ? say("Sans orientation") : say("Abandon à la question {numéro}", { numéro: s.a.length + 1 }));
const pastRow = s => row(link("past", s.d), heading(s), `${when(s.d)}, ${EFFORT.find(([v]) => v === s.e)?.[1].toLowerCase() ?? ""}`, outOf(sumUp(s.a.map(a => ({ mark: a[1] })))));

/* The scores, contest after contest. White sheet, closed frame, both grids, round steps: rules of GRAPHS.md. */
const STEPS = n => { const p = 10 ** Math.floor(Math.log10(n / 6 || 1)), k = [1, 2, 5, 10].find(k => n / (k * p) <= 7), step = Math.max(1, k * p); return [step, String(step)[0] === "2" ? 4 : 5]; };
const STROKES = [["1", "#0072B2", "", "circle"], ["2", "#D55E00", "7 4", "square"], ["3", "#009E73", "2 3", "triangle"]];
function curve(list) { // list: finished contests, oldest first
  const W = 400, L = 52, R = 12, T = 10, H = 266, B = 48, used = STROKES.filter(([e]) => list.some(s => s.e === e)), top = used.length > 1 ? 25 : 20, last = list.length + 1, [step, small] = STEPS(last);
  const x = v => L + (W - L - R) * v / last, y = v => T + (H - T - B) * (1 - v / top), dots = list.map((s, i) => { const t = sumUp(s.a.map(a => ({ mark: a[1] }))); return { e: s.e, x: x(i + 1), y: y(20 * t.good / t.asked) }; });
  const grid = (from, to, by, f) => { let out = ""; for (let v = from; v <= to + 1e-9; v += by) out += f(v); return out; }, up = v => `M${x(v).toFixed(1)} ${T}V${H - B}`, across = v => `M${L} ${y(v).toFixed(1)}H${W - R}`;
  const mark = (shape, X, Y, c) => shape === "circle" ? `<circle cx="${X}" cy="${Y}" r="4" fill="${c}"/>` : shape === "square" ? `<rect x="${X - 3.6}" y="${Y - 3.6}" width="7.2" height="7.2" fill="${c}"/>` : `<path d="M${X} ${Y - 5}l4.7 8h-9.400z" fill="${c}"/>`;
  const alone = used.length === 1;
  return `<svg class="curve" viewBox="0 0 ${W} ${H}" role="img" aria-label="${say("Scores des concours, du plus ancien au plus récent :")} ${list.map(s => outOf(sumUp(s.a.map(a => ({ mark: a[1] }))))).join(", ")}"><rect width="${W}" height="${H}" fill="#fff"/>
<path d="${grid(0, last, step / small, up)}${grid(0, top, 1, across)}" stroke="#d2d2d2" stroke-width=".6"/><path d="${grid(0, last, step, up)}${grid(0, top, 5, across)}" stroke="#999" stroke-width=".9"/>
${used.map(([e, c, dash, shape]) => { const own = dots.filter(d => d.e === e), ink = alone ? "#000" : c; return `<polyline points="${own.map(d => `${d.x.toFixed(1)},${d.y.toFixed(1)}`).join(" ")}" fill="none" stroke="${ink}" stroke-width="1.6"${dash && !alone ? ` stroke-dasharray="${dash}"` : ""}/>${own.map(d => mark(alone ? "circle" : shape, +d.x.toFixed(1), +d.y.toFixed(1), ink)).join("")}`; }).join("")}
${alone ? "" : `<rect x="${L + 5}" y="${T + 5}" width="${108 * used.length}" height="24" fill="#fff" fill-opacity=".8" stroke="#d0d0d0"/>${used.map(([e, c, dash, shape], i) => `<path d="M${L + 9 + 108 * i} ${T + 17}h26" stroke="${c}" stroke-width="1.6"${dash ? ` stroke-dasharray="${dash}"` : ""}/>${mark(shape, L + 22 + 108 * i, T + 17, c)}<text x="${L + 39 + 108 * i}" y="${T + 21.5}">${EFFORT.find(([v]) => v === e)[1]}</text>`).join("")}`}
<rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="none" stroke="#111" stroke-width="1.2"/>
${grid(0, last, step, v => `<text class="tick" text-anchor="middle" x="${x(v).toFixed(1)}" y="${H - B + 16}">${v}</text>`)}${grid(0, 20, 5, v => `<text class="tick" text-anchor="end" x="${L - 6}" y="${(y(v) + 4.5).toFixed(1)}">${v}</text>`)}
<text class="axis" text-anchor="middle" x="${(L + W - R) / 2}" y="${H - 8}">${say("Concours [n°]")}</text><text class="axis" text-anchor="middle" transform="translate(15 ${(T + H - B) / 2}) rotate(-90)">${say("Score sur 20 [–]")}</text></svg>`;
}

/* Screens */
const nothing = () => `<p class="note">${say("Aucune réponse, donc aucune faute. C’est une stratégie, pas un résultat.")}</p>${SCHOOLS.length ? `<a class="go" href="${link("learn", CONTEST)}">${say("Passer un concours")}</a>` : ""}`;
function oneCut(name, belongs, ...on) { // the answers of one kind of exercise, or of one difficulty, all chapters together
  if (!name) return HISTORY.analysis(); const own = answers().filter(a => belongs(a.x));
  return { title: name, html: spans() + (own.length ? tallied(own) + trainOn(...on) + accounted(own, true) : nothing()) };
}
const HISTORY = {
  past(d) {
    const s = PAST.all().find(s => s.d === Number(d));
    if (!s) { const list = contests(); return { title: say("Concours passés"), html: list.length ? list.map(pastRow).join("") : nothing() }; }
    const list = unfold(s), bad = list.filter(a => a.mark === 0), helped = list.filter(a => a.mark === .5), asked = list.map(a => a.x), drawn = profile(asked, bad.map(a => a.x), helped.map(a => a.x)), lost = s.a.length - list.length;
    return { title: heading(s), html: `${total(sumUp(s.a.map(a => ({ mark: a[1] }))).good, s.a.length)}<p class="note centred">${when(s.d)}, ${EFFORT.find(([v]) => v === s.e)?.[1].toLowerCase() ?? ""}</p>${drawn ? surface(drawn) : ""}${helped.length ? `<p class="note">${many(helped.length, "{n} indice, {points} point de moins.", "{n} indices, {points} de moins.", { points: helped.length < 2 ? points(.5) : many(helped.length / 2, "{n} point", "{n} points") })}</p>` : ""}${lost ? `<p class="note">${many(lost, "{n} question de ce concours a été réécrite depuis.", "{n} questions de ce concours ont été réécrites depuis.")}</p>` : ""}${bad.length ? `<a class="go" href="${link("drill", "past", s.d)}">${many(bad.length, "Reprendre l’erreur", "Reprendre les {n} erreurs")}</a><h2>${say("Erreurs")}</h2>${fold(faultsBy(bad), bad.length < 6)}` : `<p class="note">${say("Aucune erreur.")}</p>`}${helped.length ? `<h2>${say("Justes avec un indice")}<span class="count">${helped.length}</span></h2>${helped.map(a => fault(a, true)).join("")}` : ""}` };
  },
  analysis(chapter, part) {
    const list = answers(), choice = spans(), lesson = LESSONS.find(l => l.n === chapter);
    if (lesson) { // one chapter, or one of its parts
      const own = list.filter(a => owner.get(a.x) === lesson && (!part || partOf(a.x) === part)), short = ([p, l]) => gauge(link("analysis", chapter, p), say(p), sumUp(l), unsolved(l).length);
      return { title: say(part ?? chapter), html: choice + (own.length ? tallied(own) + trainOn("chapter", chapter, ...(part ? [part] : [])) + `${part ? "" : `<h2>${say("Parties")}</h2>${[...split(own, partOf)].sort((a, b) => weakness(b[1]) - weakness(a[1])).map(short).join("")}`}${accounted(own)}` : nothing()) + `<a class="where" href="${link("f", lesson.m, lesson.s, lesson.f)}">${say("Le formulaire")}</a>` };
    }
    if (!list.length) return { title: say("Analyse"), html: (PAST.all().length ? choice : "") + nothing() };
    const t = sumUp(list), low = weak(list).slice(0, 5), by = split(list, x => owner.get(x).n), done = contests().filter(s => over(s) && (!span() || s.d >= Date.now() - 864e5 * span())).reverse(), wrong = mistakes(list).reduce((n, [, l]) => n + l.length, 0), kinds = new Map(EXERCISES);
    const cut = (name, m, screen, label) => m.size > 1 ? `<h2>${name}</h2>${[...m].sort((a, b) => weakness(b[1]) - weakness(a[1])).map(([k, l]) => gauge(link(screen, k), label(k), sumUp(l), unsolved(l).length)).join("")}` : "";
    return { title: say("Analyse"), html: `${choice}${tallied(list)}<a class="go" href="${link("drill", "weak")}">${say("S’entraîner sur les points faibles")}</a>${wrong ? row("#/faults", say("Toutes les erreurs"), say("À reprendre, corrigées depuis, avec un indice"), wrong) : ""}
<h2>${say("Points faibles")}</h2>${low.length ? low.map(p => gauge(link("analysis", p.chapter, p.part), p.part === p.chapter ? say(p.part) : `${say(p.part)}<small>${say(p.chapter)}</small>`, p, unsolved(by.get(p.chapter).filter(a => partOf(a.x) === p.part)).length)).join("") : `<p class="note">${say("Aucun pour l’instant. Il faut trois réponses au moins sur une même partie.")}</p>`}
${[...group(LESSONS, "m")].map(([m, own]) => { const rows = own.filter(l => by.has(l.n)).map(l => gauge(link("analysis", l.n), say(l.n), sumUp(by.get(l.n)), unsolved(by.get(l.n)).length)).join(""); return rows ? `<h2>${say(m)}</h2>${rows}` : ""; }).join("")}
${cut(say("Par exercice"), split(list, family), "kind", k => kinds.get(k))}${cut(say("Par difficulté"), split(list, x => String(x.n)), "effort", k => EFFORT.find(([v]) => v === k)[1])}
${done.length ? `<h2>${say("Concours")}</h2>${done.length > 1 ? curve(done) + `<p class="note">${new Set(done.map(s => s.e)).size < 2 ? say("Score ramené à 20, toutes compositions confondues, difficulté : {difficulté}.", { difficulté: EFFORT.find(([v]) => v === done[0].e)[1].toLowerCase() }) : say("Score ramené à 20, toutes compositions confondues.")}</p>` : ""}${done.slice(-3).reverse().map(pastRow).join("")}${contests().length > 3 ? row("#/past", say("Tous les concours"), "", contests().length) : ""}` : ""}` };
  },
  kind(k) { return oneCut(new Map(EXERCISES).get(k), x => family(x) === k, "kind", k); },
  effort(n) { return oneCut(EFFORT.find(([v]) => v === n)?.[1], x => String(x.n) === n, "effort", n); },
  faults() { const list = answers(); return { title: say("Toutes les erreurs"), html: spans() + (list.length ? tallied(list) + (unsolved(list).length ? trainOn("faults") : "") + accounted(list, true) : nothing()) }; },
  drill(what, a, b) {
    const names = { weak: say("Points faibles"), past: say("Erreurs du concours"), chapter: say(b ?? a ?? ""), faults: say("Toutes les erreurs"), kind: new Map(EXERCISES).get(a), effort: EFFORT.find(([v]) => v === a)?.[1] }, list = drill(what, a, b); if (!list.length) return { title: say("Analyse"), html: "", ready() { setTimeout(() => { visited[tab] = ROOT[tab]; location.replace("#/analysis"); }); } }; // nothing left to train: the real address, not its look
    return { title: names[what] ?? say("Entraînement"), html: "", ready(view) { series(view, null, "", "mix", { first: list, draw: () => drill(what, a, b), again: what === "past" || what === "faults" ? say("Recommencer") : say("Nouvelle série") }); } };
  },
};
