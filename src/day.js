// SPDX-License-Identifier: Apache-2.0
// Picture or equation of the day: one a day, the same until midnight, from the bank packaged with the application. The date chooses, nothing is drawn at random nor fetched.
"use strict";
const DAY = {
  themes: [["both", say("Optique et maths"), "both"], ["Optique", say("Optique")], ["Mathématiques", say("Maths et physique")], ["none", say("Aucune")]],
  get bank() { return DATA.pictures ?? []; },
  get theme() { return TODAY.theme; },
  get number() { return TODAY.number; },
  of: (day = TODAY.number) => TODAY.of(Object.fromEntries(TODAY.themes.map(t => [t, DAY.bank.filter(p => p.theme === t)])), day),
  licences: { "CC BY 4.0": "licenses/by/4.0/", "CC BY 3.0": "licenses/by/3.0/", CC0: "publicdomain/zero/1.0/" },
  label: p => p.e ? say("Équation du jour") : say("Image du jour"), called: t => DAY.themes.find(([v]) => v === t)[1],
  /* Where it comes from: computed by a program of the project, or taken from an article. */
  origins: [["all", say("Tout"), () => true], ["computed", say("Calculées ici"), p => p.k === "calcul"], ["published", say("Tirées d’un article"), p => p.k === "publication"], ["written", say("Équations"), p => !!p.e]],
  comes: p => p.e ? say("Équation") : p.k === "calcul" ? say("Calculée ici") : say("Tirée d’un article"),
  origin: "all",
  get listed() { // the order of the gallery: the theme chosen first, then the pictures, then the equations, by name
    const fits = DAY.origins.find(([v]) => v === DAY.origin)[2], themes = DAY.themes.map(([v]) => v).sort((a, b) => (b === DAY.theme) - (a === DAY.theme));
    return DAY.bank.filter(fits).sort((a, b) => themes.indexOf(a.theme) - themes.indexOf(b.theme) || !!a.e - !!b.e || a.n.localeCompare(b.n, TONGUE.code));
  },
  series: null, // the pictures one goes through with the finger: those of the page they were opened from
  look: {}, // the way of seeing chosen for a picture: 0 as in the gallery, 1 the field, 2 the phase
  more: [], // what else a page puts under a picture
  file: p => p.v?.[DAY.look[p.id] ?? 0]?.i ?? p.id,
  finest: p => (p.q ? "grand/" : "") + DAY.file(p), // the same on twice the points each way, when it was computed
  board: p => `<div class="board formula"><span>${maths(p.e)}</span></div>`,
  image: (p, alt = "", rest = "", file = p.id) => `<img src="content/pictures/${file}.webp" width="${p.w}" height="${p.h}" alt="${alt}"${rest}>`, // in a link, the title says it all
  card() { const p = DAY.of(); return p ? `<a class="today" data-math href="${link("day", p.id)}">${p.e ? DAY.board(p) : DAY.image(p)}<span><b><small>${DAY.label(p)}</small>${p.n}</b></span></a>` : ""; },
  slide: p => p.e ? `<div class="slide" data-id="${p.id}" data-math>${DAY.board(p)}</div>` : `<button class="slide" data-id="${p.id}" aria-label="${say("Plein écran. {image}", { image: p.alt })}">${DAY.image(p, p.alt, ` loading="lazy" decoding="async"${p.q ? ` data-fine="content/pictures/${DAY.finest(p)}.webp"` : ""}`, DAY.file(p))}</button>`,
  icon: d => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`,
  key: { Champ: `<p class="tones"><i style="background:#f39e4c"></i>${say("positif")}<i style="background:#57beff"></i>${say("négatif")}<i style="background:#000"></i>${say("nul")}</p>`,
    Phase: `<p class="tones"><i class="wheel"></i>${say("0 à droite, puis {a} en haut, {b} à gauche, {c} en bas. Sombre : amplitude faible.", { a: `<span class="nb">\\(\\frac\\pi2\\)</span>`, b: `<span class="nb">\\(\\pi\\)</span>`, c: `<span class="nb">\\(\\frac{3\\pi}2\\)</span>` })}</p>` },
  about(p) {
    const s = byId.get(p.f), { title, by, at, changed } = p.source, seen = DAY.look[p.id] ?? 0, way = p.v?.[seen]; // the licence of a picture is in the settings, not here (Louis, 30 December 2026)
    return `${p.v ? `<div class="levels ways" role="group" aria-label="${say("Ce que montre l’image")}">${p.v.map((v, i) => `<button data-look="${i}" aria-pressed="${i === seen}">${v.n}</button>`).join("")}</div>${DAY.key[way && original(way, "n")] ?? ""}` : ""}<h2>${p.n}</h2><p class="origin" data-from="${p.e ? "written" : p.k}">${DAY.comes(p)}</p><p>${p.text}</p>${way?.c || p.c ? `<p class="note">${way?.c || p.c}</p>` : ""}${DAY.more.map(f => f(p)).join("")}${s ? row(link("x", s.id), s.n, say("La fiche")) : ""}
${p.r ? `<details class="part again"${DAY.unfolded ? " open" : ""}><summary><h2>${say("Refaire cette image")}</h2></summary>${p.r.e.map(t => `<div class="formula"><span>${maths(t)}</span></div>`).join("")}<p>${p.r.t}</p>${p.r.p ? SIDE.on ? `<div class="program" data-program="${DAY.file(p)}"></div>` : `<p class="note">${say("Programme\u00a0: {nom}", { nom: p.r.p })}</p>` : ""}</details>` : ""}${row("#/days", say("Toutes les images et équations"), "", DAY.bank.length)}<p class="source">${title ? `${cited(title)}, ` : ""}${by}.${changed ? ` ${changed}.` : ""}${at ? `<br><a href="${at}">${at.replace("https://", "")}</a>` : ""}</p>`;
  },
  /* The program that draws the picture, whole and alone in one file, on a computer: content/programs.js, made by tools/picture_programs.py, read the first time one is unfolded. */
  unfolded: false, programs: null,
  needs: { "un compilateur C (cc)": say("un compilateur C (cc)"), "un navigateur": say("un navigateur") },
  program(file) { const own = DAY.programs?.of[file]; if (!own) return null; const [kind, needs, texts, at] = own, all = texts.map(i => DAY.programs.texts[i]); return { name: `${file}.${kind}`, kind, needs: needs.map(n => DAY.needs[n] ?? n), draws: all[at].trim(), whole: all.join("") + "\n" }; },
  async tellProgram(holder) {
    DAY.programs ??= await new Promise(done => { const s = document.createElement("script"); s.src = "content/programs.js"; s.onload = s.onerror = () => done(window.FORMULAIRE_PROGRAMS ?? { texts: [], of: {} }); document.head.append(s); });
    const p = DAY.program(holder.dataset.program); if (!p || !holder.isConnected || holder.firstChild) return;
    holder.innerHTML = `<header><h3>${p.name}<small>${say("Il faut\u00a0: {outils}", { outils: p.needs.join(", ") })}</small></h3><button data-copy>${say("Copier")}</button><button data-keep>${say("Enregistrer")}</button></header><p class="note">${say("La fonction qui dessine")}</p><pre tabindex="0"><code>${DAY.inked(p.draws, p.kind)}</code></pre><details><summary>${many(p.whole.split("\n").length - 1, "Le programme entier, {n} ligne", "Le programme entier, {n} lignes")}</summary></details>`;
    holder.querySelector("details").addEventListener("toggle", e => { if (e.target.open && !e.target.querySelector("pre")) e.target.insertAdjacentHTML("beforeend", `<pre tabindex="0"><code>${DAY.inked(p.whole, p.kind)}</code></pre>`); });
    holder.addEventListener("click", async e => {
      const b = e.target.closest("[data-copy],[data-keep]"); if (!b) return; const told = t => { const was = b.textContent; b.textContent = t; b.disabled = true; setTimeout(() => { b.textContent = was; b.disabled = false; }, 1600); };
      if ("keep" in b.dataset) { const url = URL.createObjectURL(new Blob([p.whole], { type: "text/plain" })), a = document.createElement("a"); a.href = url; a.download = p.name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 60000); told(say("Enregistré")); return; }
      try { await navigator.clipboard.writeText(p.whole); told(say("Copié")); } catch { const t = document.createElement("textarea"); t.value = p.whole; document.body.append(t); t.select(); const done = document.execCommand("copy"); t.remove(); told(done ? say("Copié") : say("Copie refusée")); }
    });
  },
  /* Comments, texts and words of the language told apart, as in an editor */
  inked: (code, kind) => code.replace(kind === "py" ? /("""[\s\S]*?"""|#[^\n]*)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|\b(def|return|for|in|if|elif|else|while|import|from|as|lambda|and|or|not|with|class|global|None|True|False|break|continue|yield|is)\b|[&<>]/g : /(\/\*[\s\S]*?\*\/|\/\/[^\n]*|<!--[\s\S]*?-->)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|\b(const|let|var|function|return|for|of|in|if|else|while|new|class|null|true|false|break|continue|this)\b|[&<>]/g,
    (all, note, words, key) => { const t = safe(all); return note ? `<i>${t}</i>` : words ? `<s>${t}</s>` : key ? `<b>${t}</b>` : t; }),
  /* The finest file that was computed, whole. On the phone, the shell copies it into the pictures (address save/…); on a computer, the page hands it over in PNG. */
  async save(p) {
    const file = DAY.file(p), from = `content/pictures/${DAY.finest(p)}.webp`, give = (href, name) => { const a = document.createElement("a"); a.href = href; a.download = name; a.click(); };
    try {
      const i = new Image(); i.src = from; await i.decode(); const c = document.createElement("canvas"); c.width = i.naturalWidth; c.height = i.naturalHeight; c.getContext("2d").drawImage(i, 0, 0);
      const url = URL.createObjectURL(await new Promise((yes, no) => c.toBlob(b => b ? yes(b) : no(Error("empty")), "image/png"))); give(url, `mordicus-${file}.png`); setTimeout(() => URL.revokeObjectURL(url), 60000);
    } catch { give(from, `mordicus-${file}.webp`); } // a page opened from the disk may not read its own pictures back
  },
  /* One picture at a time under the finger, its explanation below. */
  ready(node, first) {
    const strip = node.querySelector(".strip"), about = node.querySelector("[data-about]"), list = DAY.series; let at = list.indexOf(first), wait = 0;
    const slides = [...strip.children], place = smooth => strip.scrollTo({ left: at * strip.clientWidth, behavior: smooth ? "smooth" : "instant" });
    const near = () => { for (const s of slides.slice(Math.max(0, at - 1), at + 2)) { s.querySelector("img")?.setAttribute("loading", "eager"); if (s.matches("[data-math]:not([data-drawn])")) waiting.add(s); } flush(); };
    const tell = () => { const p = list[at]; about.innerHTML = `<div data-math>${DAY.about(p)}</div>`; waiting.add(about.firstElementChild); if (DAY.unfolded) unfold(); near(); // the formulas of the text at once: they are on the screen
      node.querySelector("[data-rank]").textContent = score(at + 1, list.length); node.querySelector("[data-step='-1']").disabled = !at; node.querySelector("[data-step='1']").disabled = at === list.length - 1;
      for (const b of node.querySelectorAll("[data-wide],[data-save]")) b.hidden = !!p.e; node.querySelector("[data-save]").href = `save/${DAY.finest(p)}.png`; };
    const unfold = () => { const h = about.querySelector("[data-program]"); if (h) DAY.tellProgram(h); };
    about.addEventListener("toggle", e => { if (e.target.matches(".again")) { DAY.unfolded = e.target.open; if (e.target.open) unfold(); } }, true); // open once, open for the next ones
    const settled = () => { const now = Math.min(list.length - 1, Math.max(0, Math.round(strip.scrollLeft / strip.clientWidth))); if (now === at || !strip.clientWidth) return; at = now; const p = list[at]; readdress(link("day", p.id)); $("title").textContent = current.screen.title = DAY.title(p); node.scrollTop = 0; tell(); };
    const step = by => { const to = Math.min(list.length - 1, Math.max(0, at + by)); if (to !== at) strip.scrollTo({ left: to * strip.clientWidth, behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "instant" : "smooth" }); };
    strip.addEventListener("scroll", () => { clearTimeout(wait); wait = setTimeout(settled, 90); }, { passive: true });
    let width = 0; new ResizeObserver(() => { if (strip.clientWidth && strip.clientWidth !== width) { width = strip.clientWidth; place(); } }).observe(strip); // the phone turned, the window resized, the screen shown again
    node.step = step; node.go = i => { at = i; place(); const p = list[at]; readdress(link("day", p.id)); $("title").textContent = current.screen.title = DAY.title(p); tell(); };
    node.addEventListener("click", e => {
      const p = list[at], b = e.target.closest("[data-step],[data-wide],[data-look],.slide,[data-save]"); if (!b) return;
      if (b.dataset.step) step(Number(b.dataset.step));
      else if (b.dataset.look) { DAY.look[p.id] = Number(b.dataset.look); const i = slides[at].querySelector("img"); i.src = `content/pictures/${DAY.file(p)}.webp`; if (p.q) i.dataset.fine = `content/pictures/${DAY.finest(p)}.webp`; tell(); about.querySelector(`[data-look="${b.dataset.look}"]`).focus({ preventScroll: true }); }
      else if ("save" in b.dataset) { if (location.hostname !== "formulaire.invalid") { e.preventDefault(); DAY.save(p); } }
      else if (!p.e && (b.matches(".slide") || "wide" in b.dataset)) DAY.wide(node, slides, list, at);
    });
    let from = null; // the finger may also slide on the text
    about.addEventListener("touchstart", e => { from = e.touches.length === 1 ? [e.touches[0].clientX, e.touches[0].clientY] : null; }, { passive: true });
    about.addEventListener("touchend", e => { if (!from) return; const t = e.changedTouches[0], x = t.clientX - from[0], y = t.clientY - from[1]; from = null; if (Math.abs(x) > 60 && Math.abs(x) > 2 * Math.abs(y) && !e.target.closest(".formula>.wide,.gridbox.wide")) step(x < 0 ? 1 : -1); }, { passive: true });
    place(); tell();
  },
  wide(node, slides, list, at) { // the pictures of the series alone on the screen, the equations left out
    const own = list.map((p, i) => i).filter(i => !list[i].e);
    browse(own.map(i => slides[i].querySelector("img")), own.indexOf(at), null, { name: i => list[own[i]].n, left: i => { if (own[i] !== at) node.go(own[i]); } });
  },
  title: p => p.id === DAY.of()?.id ? DAY.label(p) : DAY.called(p.theme),
  screens: {
    day(id) {
      const p = DAY.bank.find(p => p.id === id); if (!p) return DAY.screens.days(); if (!DAY.series?.includes(p)) { DAY.origin = "all"; DAY.series = DAY.listed; }
      return { title: DAY.title(p), html: `<div class="strip" tabindex="-1">${DAY.series.map(DAY.slide).join("")}</div><div class="reel"><button data-step="-1" aria-label="${say("Précédente")}">${DAY.icon("M15 5l-7 7 7 7")}</button><span data-rank role="status"></span><button data-step="1" aria-label="${say("Suivante")}">${DAY.icon("M9 5l7 7-7 7")}</button><i></i><button data-wide aria-label="${say("Plein écran")}">${DAY.icon("M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5")}</button><a data-save href="" aria-label="${say("Enregistrer l’image")}">${DAY.icon("M12 4v11M7 10.5l5 5 5-5M4.5 19.5h15")}</a></div><div data-about></div>`, ready: node => DAY.ready(node, p) };
    },
    days() {
      const list = DAY.listed, themes = [...new Set(list.map(p => p.theme))], told = p => `<small>${p.k === "publication" ? say("Article, {auteur}", { auteur: original(p.source, "by").split(",")[0] }) : DAY.comes(p)}</small>`;
      return { title: say("Images et équations"), page: true, html: `<div class="kinds" role="group" aria-label="${say("Montrer")}">${DAY.origins.map(([v, n, fits]) => `<button data-origin="${v}" aria-pressed="${v === DAY.origin}">${n}<span class="count">${DAY.bank.filter(fits).length}</span></button>`).join("")}</div>` + (themes.map(t => { const all = list.filter(p => p.theme === t), own = all.filter(p => !p.e), said = all.filter(p => p.e); return `<h2>${DAY.called(t)}<span class="count">${all.length}</span></h2>${own.length ? `<div class="gallery" data-math>${own.map(p => `<a href="${link("day", p.id)}">${DAY.image(p, "", ' loading="lazy" decoding="async"')}${p.n}${told(p)}</a>`).join("")}</div>` : ""}${said.map(p => row(link("day", p.id), p.n, say("Équation"))).join("")}`; }).join("") || `<p class="note">${say("Aucune image.")}</p>`),
        ready(node) { node.addEventListener("click", e => { const b = e.target.closest("[data-origin]"); if (b) { DAY.origin = b.dataset.origin; show(); current.node.querySelector(`[data-origin="${DAY.origin}"]`).focus({ preventScroll: true }); } else if (e.target.closest("a[href^='#/day/']")) DAY.series = DAY.listed; }); } };
    },
    credits() { // from the settings: whose are the pictures, and on what terms
      const taken = DAY.bank.filter(p => p.k === "publication").sort((a, b) => a.n.localeCompare(b.n, TONGUE.code));
      return { title: say("Licences et crédits"), html: `<h2>${say("Fait ici")}</h2><p>${say("Fiches, dessins, exercices, images calculées et leurs programmes\u00a0: {licence}.", { licence: "Apache 2.0" })}</p>${taken.length ? `<h2>${say("Images tirées d’articles")}<span class="count">${taken.length}</span></h2>${taken.map(p => { const { title, by, licence, at, changed } = p.source, terms = DAY.licences[licence]; return `<div class="credit"><p><a href="${link("day", p.id)}"><b>${p.n}</b></a></p><p class="source">${title ? `${cited(title)}, ` : ""}${by}.${changed ? ` ${changed}.` : ""}<br><a href="${at}">${at.replace("https://", "")}</a><br>${terms ? `<a href="https://creativecommons.org/${terms}">${licence}</a>` : licence}</p></div>`; }).join("")}` : ""}` };
    },
  },
};
document.addEventListener("visibilitychange", () => { // the application may stay open for days
  if (!document.hidden && current && location.hash.replace(/^#\/?/, "") === "" && current.day !== DAY.number) show();
});
addEventListener("keydown", e => { if ($("zoom").hidden && current?.node.step && !current.node.hidden && /^Arrow(Left|Right)$/.test(e.key) && !e.target.closest("input,textarea,pre")) { e.preventDefault(); current.node.step(e.key === "ArrowLeft" ? -1 : 1); } });
