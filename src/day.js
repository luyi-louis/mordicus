// SPDX-License-Identifier: Apache-2.0
// Picture of the day: one a day, the same until midnight, from the bank packaged with the application. The date chooses, nothing is drawn at random nor fetched.
"use strict";
const DAY = {
  themes: [["both", "Optique et maths", "both"], ["Optique", "Optique"], ["Mathématiques", "Mathématiques"], ["none", "Aucune"]],
  get bank() { return DATA.pictures ?? []; },
  get theme() { const t = store.get("picture", "both"); return DAY.themes.some(([v]) => v === t) ? t : "both"; },
  get number() { const d = new Date(); return Math.floor(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 864e5); }, // the reader's own day, not Greenwich's
  of(day = DAY.number) { // with both themes, optics and mathematics take turns
    const there = ["Optique", "Mathématiques"].filter(t => (DAY.theme === "both" || DAY.theme === t) && DAY.bank.some(p => p.theme === t)); if (!there.length) return null;
    const list = DAY.bank.filter(p => p.theme === there[day % there.length]); return list[Math.floor(day / there.length) % list.length];
  },
  licences: { "CC BY 4.0": "licenses/by/4.0/", "CC BY 3.0": "licenses/by/3.0/", CC0: "publicdomain/zero/1.0/" },
  image: (p, alt = "", rest = "") => `<img src="content/pictures/${p.id}.webp" width="${p.w}" height="${p.h}" alt="${alt}"${rest}>`, // in a link, the title says it all
  card() { const p = DAY.of(); return p ? `<a class="today" href="${link("day", p.id)}">${DAY.image(p)}<span><b data-math><small>Image du jour</small>${p.n}</b></span></a>` : ""; },
  screens: {
    day(id) {
      const p = DAY.bank.find(p => p.id === id); if (!p) return DAY.screens.days(); const s = byId.get(p.f), { title, by, licence, at, changed } = p.source, terms = DAY.licences[licence];
      return { title: p.id === DAY.of()?.id ? "Image du jour" : p.theme, html: `<button class="seen" data-picture aria-label="Agrandir l’image. ${p.alt}">${DAY.image(p, p.alt)}</button><div data-math><h2>${p.n}</h2><p>${p.text}</p>${p.c ? `<p class="note">${p.c}</p>` : ""}${s ? row(link("x", s.id), s.n, "La fiche") : ""}</div>${row("#/days", "Toutes les images", "", DAY.bank.length)}<p class="source">${title ? `«\u00a0${title}\u00a0», ` : ""}${by}.${changed ? ` ${changed}.` : ""}${at ? `<br><a href="${at}">${at.replace("https://", "")}</a>` : ""}<br>${terms ? `<a href="https://creativecommons.org/${terms}">Licence ${licence}</a>` : licence}</p>` };
    },
    days() {
      const themes = DAY.themes.map(([v]) => v).filter(v => DAY.bank.some(p => p.theme === v)).sort((a, b) => (b === DAY.theme) - (a === DAY.theme));
      return { title: "Images", html: themes.map(t => { const own = DAY.bank.filter(p => p.theme === t).sort((a, b) => a.n.localeCompare(b.n, "fr")); return `<h2>${t}<span class="count">${own.length}</span></h2><div class="gallery" data-math>${own.map(p => `<a href="${link("day", p.id)}">${DAY.image(p, "", ' loading="lazy" decoding="async"')}${p.n}</a>`).join("")}</div>`; }).join("") || `<p class="note">Aucune image.</p>` };
    },
  },
};
document.addEventListener("visibilitychange", () => { // the application may stay open for days
  if (!document.hidden && current && location.hash.replace(/^#\/?/, "") === "" && current.day !== DAY.number) show();
});
