// SPDX-License-Identifier: Apache-2.0
// Runs before the first paint: stored theme and text size, so that nothing flashes.
"use strict";
const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem("formulaire." + key)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem("formulaire." + key, JSON.stringify(value)); } catch { /* private window: the choice lasts until the page closes */ } },
};
const systemDark = matchMedia("(prefers-color-scheme: dark)");
function applyTheme() {
  const choice = store.get("theme", "auto"), dark = choice === "dark" || (choice === "auto" && systemDark.matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  document.documentElement.style.fontSize = 16 * store.get("size", 1) + "px";
  sayTitle();
}
/* The Android shell reads the title: the theme colours the system bars; "wide" or "tall" before it, a picture alone on the screen, hides them, and turns the phone for a wide one. */
function sayTitle(alone) { document.title = ["Mordicus", alone, document.documentElement.dataset.theme].filter(Boolean).join("|"); }
applyTheme();
systemDark.addEventListener("change", applyTheme);
