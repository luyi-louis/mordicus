// SPDX-License-Identifier: Apache-2.0
// A computer's window: the table of contents stays on the left, the search in the header, and a chapter is read from one end to the other, its drawings beside the formulas, as in the book. Narrower than that, or on a phone, nothing here shows.
"use strict";
const SIDE = {
  wide: matchMedia("(min-width:960px) and (min-height:521px)"), get on() { return SIDE.wide.matches; },
  drawn: null, aimed: null, typed: null, // what the contents were drawn from; the part being read; what is being typed, until the search screen has it

  /* Subject, section, chapter, as the lists show them: the level chosen, the sections struck off left out. A section with a single chapter, whatever the level, is that chapter. */
  tree() { const all = listed(); return Object.entries(DATA.sections).map(([m, sections]) => [m, sections.map(s => [s, [...group(all.filter(x => x.m === m && x.s === s), "f")]]).filter(([, l]) => l.length)]).filter(([, l]) => l.length); },
  single: (m, s) => new Set(DATA.sheets.filter(x => x.m === m && x.s === s).map(x => x.f)).size < 2,
  count: list => list.reduce((n, [, l]) => n + l.length, 0),

  draw() {
    const now = JSON.stringify([level(), [...struck("noShelves")]]); if (SIDE.drawn === now) return; SIDE.drawn = now;
    const open = new Set([...$("contents").querySelectorAll("details[open]")].map(d => d.dataset.branch)), leaf = (m, s, f) => `<a class="leaf" href="${link("f", m, s, f)}">${say(f)}</a>`, branch = (key, href, name, inner) => `<details data-branch="${key}"${open.has(key) ? " open" : ""}><summary tabindex="-1"><a href="${href}">${say(name)}</a></summary>${inner}</details>`;
    $("levels").innerHTML = levels();
    $("contents").innerHTML = SIDE.tree().map(([m, sections]) => branch(m, link("m", m), m, sections.map(([s, chapters]) => SIDE.single(m, s) ? leaf(m, s, chapters[0][0]) : branch(shelf(m, s), link("m", m, s), s, chapters.map(([f]) => leaf(m, s, f)).join(""))).join(""))).join("");
  },

  /* Where one is: the branch opens, the chapter is marked, its parts are listed under it. */
  place(name, parts, view) {
    if (!SIDE.on) return; SIDE.draw();
    const s = name === "x" ? byId.get(parts[0]) : null, [m, section, f] = s ? [s.m, s.s, s.f] : name === "f" || name === "m" ? parts : name === "s" ? parts : [], here = f ? link("f", m, section, f) : m ? link("m", ...[m, section].filter(Boolean)) : ""; let mine = null;
    const active = document.activeElement?.closest("#contents a"); $("contents").querySelectorAll(".parts").forEach(n => n.remove()); SIDE.aimed = null; const led = [...$("contents").querySelectorAll("[data-led]")]; // opened by a page and not by the reader: closed when one leaves
    for (const a of $("contents").querySelectorAll("a")) { const own = here && a.getAttribute("href") === here; own ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"); if (!own) continue;
      for (let d = a.closest("details"); d; d = d.parentElement.closest("details")) { if (led.includes(d)) led.splice(led.indexOf(d), 1); else if (!d.open) d.dataset.led = 1; d.open = true; }
      const titles = f ? [...view.node.querySelectorAll(".part>summary>h2")] : []; if (titles.length > 1) { const list = document.createElement("div"); list.className = "parts"; list.innerHTML = titles.map((h, i) => `<a href="${here}" data-part="${i}">${h.innerHTML}</a>`).join(""); a.after(list); list.scrollIntoView({ block: "nearest" }); SIDE.follow(view.node); }
      mine = a; }
    for (const d of led) { d.open = false; delete d.dataset.led; } if (SIDE.to === mine) SIDE.to = null; if (active && !SIDE.to) mine?.focus({ preventScroll: true }); if (!SIDE.to) mine?.scrollIntoView({ block: "nearest" }); // « back » moves the mark in the contents; an arrow pressed meanwhile is already further
    $("trail").innerHTML = f || section ? [[m, link("m", m)], ...(f && !SIDE.single(m, section) ? [[section, link("m", m, section)]] : [])].map(([n, to]) => `<a href="${to}">${say(n)}</a>`).join("") : "";
  },
  follow(node) { // the part being read, marked in the contents
    const list = $("contents").querySelector(".parts"); if (!list || node !== current?.node && current) return;
    const top = node.getBoundingClientRect().top + 90, titles = [...node.querySelectorAll(".part")]; let at = 0; titles.forEach((p, i) => { if (p.getBoundingClientRect().top <= top) at = i; }); if (node.scrollTop > 0 && node.scrollTop + node.clientHeight >= node.scrollHeight - 2) at = Math.max(at, titles.findLastIndex(p => p.getBoundingClientRect().top < node.getBoundingClientRect().bottom - 60));
    if (at === SIDE.aimed) return; SIDE.aimed = at; [...list.children].forEach((a, i) => i === at ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")); list.children[at]?.scrollIntoView({ block: "nearest" });
  },

  /* The search: one field, always there; the results come in the page as one types, and leave with the last letter. */
  ask() { const q = kept.get("search")?.node.querySelector("#q"); if (!q || SIDE.typed === null) return; q.value = SIDE.typed; SIDE.typed = null; q.dispatchEvent(new Event("input")); },
  asked(view) { if (SIDE.typed !== null) SIDE.ask(); else $("find").value = view.querySelector("#q").value; },

  /* Pages of contents: every chapter at once for the home page; a subject or a section down to the parts of its chapters. */
  plan() { return SIDE.tree().map(([m, sections]) => `<h2><a href="${link("m", m)}">${say(m)}</a><span class="count">${sections.reduce((n, [, c]) => n + SIDE.count(c), 0)}</span></h2><div class="plan">${sections.map(([s, chapters]) => `<section>${SIDE.single(m, s) ? "" : `<h3><a href="${link("m", m, s)}">${say(s)}</a></h3>`}<ul>${chapters.map(([f, l]) => `<li><a href="${link("f", m, s, f)}">${say(f)}</a><span class="count">${l.length}</span></li>`).join("")}</ul></section>`).join("")}</div>`).join(""); },
  subject(m, section) {
    const own = (SIDE.tree().find(([x]) => x === m)?.[1] ?? []).filter(([s]) => !section || s === section); if (!own.length) return null;
    return { title: say(section ?? m), page: true, html: own.map(([s, chapters]) => `${section ? "" : `<h2><a href="${link("m", m, s)}">${say(s)}</a></h2>`}<div class="plan">${chapters.map(([f, l]) => { const parts = [...group(l, "r")]; return `<section><h3><a href="${link("f", m, s, f)}">${say(f)}</a><span class="count">${l.length}</span></h3>${parts.length > 1 ? `<ul>${parts.map(([r, x]) => `<li><a href="${link("f", m, s, f, x[0].id)}">${say(r)}</a><span class="count">${x.length}</span></li>`).join("")}</ul>` : ""}</section>`; }).join("")}</div>`).join("") };
  },
  nearby(m, s, f) { // the chapter before, the chapter after, in the order of the contents
    const all = SIDE.tree().flatMap(([m, sections]) => sections.flatMap(([s, chapters]) => chapters.map(([f]) => [m, s, f]))), at = all.findIndex(c => c[0] === m && c[1] === s && c[2] === f); if (at < 0) return "";
    return `<nav class="nearby" aria-label="${say("Chapitres voisins")}">${[[all[at - 1], say("Chapitre précédent")], [all[at + 1], say("Chapitre suivant")]].map(([c, what]) => c ? `<a href="${link("f", ...c)}"><small>${what}</small>${say(c[2])}</a>` : "<span></span>").join("")}</nav>`;
  },

  /* The arrows in the contents. Down and up: every subject, section and chapter in turn, the page following; right: opens, or goes into the parts; left: closes, or goes up one step. A branch opens when one comes to it and closes behind.
     What is passed quickly is not drawn: the page follows once the key rests, and takes the place of the last one, so that « back » does not go through them all. */
  wait: 0, to: null, // the entry the page is about to follow
  seen: () => [...$("contents").querySelectorAll("a")].filter(a => !a.closest(".parts,details:not([open])>:not(summary)")),
  open(d) { if (!d.open) { d.open = true; d.dataset.led = 1; delete d.dataset.shut; } },
  go(a, back) { // back: from below, a branch is entered by its end, as from above by its beginning; one the reader has shut is stepped over
    if (!a) return; for (let d; (d = a.closest("summary")?.parentElement); ) { if (back && !d.open && !d.dataset.shut) { SIDE.open(d); a = [...d.children].filter(n => !n.matches(".parts")).at(-1); a = a.matches("details") ? a.querySelector("summary>a") : a; } else { SIDE.open(d); break; } }
    a.focus({ preventScroll: true }); a.scrollIntoView({ block: "nearest" }); clearTimeout(SIDE.wait); SIDE.to = null; const to = a.getAttribute("href"); if (to === location.hash) return;
    SIDE.to = a; SIDE.wait = setTimeout(() => { if (document.activeElement === a) location.replace(to); else SIDE.to = null; }, 140);
  },
  arrows(e) { // true: the key was for the contents
    const a = e.target.closest?.("#contents a") ?? e.target.closest?.("#contents summary")?.querySelector("a"); if (!a || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return false;
    const branch = a.closest("summary")?.parentElement, parts = a.closest(".parts"), key = document.documentElement.dir === "rtl" ? { ArrowLeft: "ArrowRight", ArrowRight: "ArrowLeft" }[e.key] ?? e.key : e.key;
    if (parts) { const list = [...parts.children], at = list.indexOf(a), chapter = parts.previousElementSibling; switch (key) {
      case "ArrowDown": if (list[at + 1]) SIDE.part(list[at + 1]); else { const all = SIDE.seen(); SIDE.go(all[all.indexOf(chapter) + 1]); } return true;
      case "ArrowUp": if (at) SIDE.part(list[at - 1]); else { chapter.focus(); current.node.scrollTop = 0; } return true;
      case "ArrowLeft": chapter.focus(); return true; case "ArrowRight": return true; } }
    const all = SIDE.seen(), at = all.indexOf(a); switch (key) {
      case "ArrowDown": SIDE.go(all[at + 1]); return true;
      case "ArrowUp": SIDE.go(all[at - 1], all[at - 1] !== (branch ?? a).parentElement.closest("details")?.querySelector("summary>a")); return true;
      case "Home": SIDE.go(all[0]); return true; case "End": SIDE.go(all.at(-1), true); return true;
      case "ArrowRight": if (branch && !branch.open) { branch.open = true; delete branch.dataset.led; delete branch.dataset.shut; } else if (branch) SIDE.go(all[at + 1]); else { const p = a.nextElementSibling; if (p?.matches(".parts")) SIDE.part(p.firstElementChild); } return true;
      case "ArrowLeft": if (branch?.open) { branch.open = false; delete branch.dataset.led; branch.dataset.shut = 1; } else { const over = (branch ?? a).parentElement.closest("details"); if (over) SIDE.go(over.querySelector("summary>a")); } return true;
      case "PageDown": case "PageUp": case " ": current.node.scrollBy({ top: (key === "PageUp" ? -.85 : .85) * current.node.clientHeight }); return true;
      case "Enter": clearTimeout(SIDE.wait); SIDE.to = null; if (!parts && a.getAttribute("href") !== location.hash) location.replace(a.getAttribute("href")); current.node.focus({ preventScroll: true }); return true;
    }
    return false;
  },
  part(a) { a.focus({ preventScroll: true }); a.scrollIntoView({ block: "nearest" }); const p = current.node.querySelectorAll(".part")[a.dataset.part]; p.open = true; p.scrollIntoView(); },

  /* The header: contents folded or not, light or dark, size of the text */
  SCALES: [.85, 1, 1.15, 1.3, 1.5],
  scale(step) { const now = store.get("size", 1), at = SIDE.SCALES.indexOf(SIDE.SCALES.reduce((a, b) => Math.abs(b - now) < Math.abs(a - now) ? b : a)); store.set("size", step ? SIDE.SCALES[Math.min(SIDE.SCALES.length - 1, Math.max(0, at + step))] : 1); applyTheme(); SIDE.head(); refit(); },
  fold(on) { store.set("folded", on); SIDE.head(); refit(); },
  head() { const folded = store.get("folded", false); document.body.classList.toggle("folded", folded); $("fold").setAttribute("aria-expanded", !folded); const size = store.get("size", 1); $("mast").querySelector("[data-scale='0']").textContent = size.toLocaleString(TONGUE.code, { style: "percent" }); $("mast").querySelector("[data-scale='-1']").disabled = size <= SIDE.SCALES[0]; $("mast").querySelector("[data-scale='1']").disabled = size >= SIDE.SCALES.at(-1); },

  start() {
    SIDE.head(); $("fold").onclick = () => SIDE.fold(!store.get("folded", false)); $("light").onclick = () => { store.set("theme", document.documentElement.dataset.theme === "dark" ? "light" : "dark"); applyTheme(); if (current?.node.querySelector("[name=theme]")) show(); };
    $("mast").addEventListener("click", e => { const b = e.target.closest("[data-scale]"); if (b) SIDE.scale(Number(b.dataset.scale)); });
    SIDE.wide.addEventListener("change", () => { SIDE.drawn = null; renew(); });
    views.addEventListener("scroll", e => { if (SIDE.on && e.target === current?.node) requestAnimationFrame(() => current && SIDE.follow(current.node)); }, { capture: true, passive: true });
    $("side").addEventListener("click", e => {
      const s = e.target.closest("summary"); if (s) { delete s.parentElement.dataset.led; delete s.parentElement.dataset.shut; } // the reader has taken this branch in hand
      const lv = e.target.closest("[data-level]"); if (lv) { setLevel(lv.dataset.level); $("levels").querySelector(`[data-level="${level()}"]`)?.focus(); return; }
      const a = e.target.closest("a"); if (!a) return; clearTimeout(SIDE.wait); SIDE.to = null;
      if (a.dataset.part) { e.preventDefault(); const p = current.node.querySelectorAll(".part")[a.dataset.part]; p.open = true; p.scrollIntoView(); a.focus({ preventScroll: true }); return; }
      if (a.getAttribute("href") === location.hash) { e.preventDefault(); a.focus({ preventScroll: true }); current.node.scrollTop = 0; const d = a.closest("summary")?.parentElement; if (d) d.open = !d.open; } // touched again: from the top, and the branch closes
    });
    $("find").addEventListener("input", () => {
      const on = location.hash === "#/search", field = $("find"); SIDE.typed = field.value;
      if (!field.value.trim()) { SIDE.typed = null; if (on) { const q = current.node.querySelector("#q"); q.value = ""; q.dispatchEvent(new Event("input")); history.length > 1 ? history.back() : location.replace("#/"); } } else on ? SIDE.ask() : location.hash = "#/search";
    });
    addEventListener("keydown", e => {
      if (!SIDE.on || !$("zoom").hidden || document.body.classList.contains("meeting")) return; const field = $("find"), typing = e.target.closest?.("input:not([type=radio],[type=checkbox]),textarea"), key = e.key.toLowerCase();
      if (SIDE.arrows(e)) { e.preventDefault(); e.stopImmediatePropagation(); return; }
      if ((e.ctrlKey || e.metaKey) && !e.altKey && ["+", "=", "-", "0"].includes(e.key)) { e.preventDefault(); SIDE.scale(e.key === "0" ? 0 : e.key === "-" ? -1 : 1); return; }
      if ((e.ctrlKey || e.metaKey) && key === "b") { e.preventDefault(); SIDE.fold(!store.get("folded", false)); return; }
      if ((e.key === "/" && !typing) || ((e.ctrlKey || e.metaKey) && (key === "k" || (key === "f" && window.nw)))) { e.preventDefault(); field.focus(); field.select(); return; } // a browser keeps its own Ctrl F
      if (e.altKey && /^Arrow(Left|Right)$/.test(e.key)) { e.preventDefault(); e.key === "ArrowLeft" ? history.back() : history.forward(); return; }
      if (e.target === field && e.key === "Escape") { if (field.value) { field.value = ""; field.dispatchEvent(new Event("input")); } field.blur(); return; }
      if (location.hash !== "#/search") return; const rows = [...current.node.querySelectorAll("#results .row")], at = rows.indexOf(document.activeElement);
      if (e.target === field && e.key === "Enter") { e.preventDefault(); rows[0]?.click(); }
      else if (/^Arrow(Up|Down)$/.test(e.key) && (e.target === field || at >= 0)) { e.preventDefault(); const to = at + (e.key === "ArrowDown" ? 1 : -1); (rows[to] ?? (to < 0 ? field : rows.at(-1)))?.focus(); }
    }, true); // before the page's own arrows (day.js)
  },
};
