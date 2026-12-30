// SPDX-License-Identifier: Apache-2.0
// Runs before the first paint: stored theme and text size, so that nothing flashes; then the picture of the day, alone for one second.
"use strict";
const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem("formulaire." + key)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem("formulaire." + key, JSON.stringify(value)); } catch { /* private window: the choice lasts until the page closes */ } },
};
/* Another language than French, once there is one to choose: its words are read before the rest of the page (say.js). */
{ const chosen = store.get("language", "fr"); if (chosen !== "fr" && /^[a-z]{2,3}(-[A-Za-z]{2,4})?$/.test(chosen)) document.write(`<script src="content/language-${chosen}.js"></` + "script>"); }
const systemDark = matchMedia("(prefers-color-scheme: dark)");
function applyTheme() {
  const choice = store.get("theme", "auto"), dark = choice === "dark" || (choice === "auto" && systemDark.matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  document.documentElement.style.fontSize = 16 * store.get("size", 1) + "px";
  sayTitle();
}
/* Which of a list a day shows; with both themes, optics and mathematics take turns. The bank (day.js) and the opening ask here, so that they agree. */
const TODAY = {
  themes: ["Optique", "Mathématiques"],
  get number() { const d = new Date(); return Math.floor(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 864e5); }, // the reader's own day, not Greenwich's
  get theme() { const t = store.get("picture", "both"); return ["both", "none", ...TODAY.themes].includes(t) ? t : "both"; },
  of(lists, day = TODAY.number) { const there = TODAY.themes.filter(t => (TODAY.theme === "both" || TODAY.theme === t) && lists[t]?.length); if (!there.length) return null; const list = lists[there[day % there.length]]; return list[Math.floor(day / there.length) % list.length]; },
};
/* The opening: the whole screen for the picture of the day, no word, one second from the moment it is seen; the application gets ready behind it.
   content/opening.js holds, by theme and in the order of the bank, [file, wide or not, an object to show whole: how much larger, in %, on an upright screen; else 0], or 0 for an equation or a picture with words in it: that day, a picture of the same theme instead. */
const opening = {
  time: 1000, longest: 4000, away: 10 * 60000, cover: null, since: 0,
  get picture() { const lists = window.FORMULAIRE_OPENING ?? {}, p = TODAY.of(lists); return p === 0 ? TODAY.of(Object.fromEntries(Object.entries(lists).map(([t, l]) => [t, l.filter(Boolean)]))) : p; },
  start() {
    const p = store.get("opening", true) && !opening.cover && opening.picture; if (!p) return;
    const cover = opening.cover = document.createElement("div"), i = new Image(); cover.id = "opening"; cover.setAttribute("aria-hidden", "true"); if (p[1]) cover.classList.add("broad"); if (p[2]) { cover.classList.add("whole"); cover.style.setProperty("--grown", p[2] / 100); } document.documentElement.append(cover);
    /* the picture melts into the colour of the page, then the bars come back, of that same colour, and the page is shown once it has its final size: no frame around the picture, no jump */
    const gone = () => { removeEventListener("resize", gone); cover.remove(); }, bars = () => { if (opening.cover !== cover) return; opening.cover = null; sayTitle(); addEventListener("resize", gone); setTimeout(gone, 150); }, painted = then => requestAnimationFrame(() => requestAnimationFrame(then));
    const leave = () => { if (opening.cover !== cover || cover.classList.contains("leaving")) return; cover.classList.add("leaving"); if (matchMedia("(prefers-reduced-motion:reduce)").matches) painted(bars); else cover.addEventListener("transitionend", e => { if (e.target === cover) painted(bars); }); setTimeout(bars, 1200); /* the end seen on the screen, not a delay: a slow phone is late */ };
    i.src = `content/pictures/${p[0]}.webp`; i.decode().then(() => { cover.append(i); painted(() => setTimeout(leave, opening.time)); }, leave); setTimeout(leave, opening.longest);
  },
};
/* The Android shell reads the title: the theme colours the system bars; "wide", "tall" or "full" before it, a picture alone on the screen, hides them, turns the phone for a wide one, and goes around the camera when full. */
function sayTitle(alone = opening.cover ? "full" : undefined) { document.title = ["Mordicus", alone, document.documentElement.dataset.theme].filter(Boolean).join("|"); }
opening.start(); applyTheme();
document.addEventListener("visibilitychange", () => { if (document.hidden) opening.since = Date.now(); else if (opening.since && Date.now() - opening.since > opening.away) { opening.start(); sayTitle(); } }); // opened again after a while
systemDark.addEventListener("change", applyTheme);
