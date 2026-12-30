// Evaluated inside the page, in a browser (check-page.cjs) or on a device (check-device.cjs): faults of the screen shown.
// SPDX-License-Identifier: Apache-2.0
(() => {
  const v = current.node, w = innerWidth, out = [], pct = x => Math.round(100 * x) + " %";
  if (v.scrollWidth > w) { const wide = [...v.querySelectorAll(".sheet *")].filter(e => !e.closest("svg svg,mjx-container") && e.getBoundingClientRect().right > w + 1 && !e.closest(".formula")).at(-1) ?? [...v.querySelectorAll(".sheet *")].filter(e => { const r = e.getBoundingClientRect(); return r.width && r.right > w && !e.closest(".formula,.gridbox"); }).at(0); out.push(`wider than the screen: ${v.scrollWidth}, ${wide?.closest(".sheet")?.id ?? "?"} ${wide?.tagName ?? ""} ${wide?.className?.baseVal ?? wide?.className ?? ""}`); }
  v.querySelectorAll("[data-drawn] [data-drawing]:empty").forEach(e => out.push("drawing not loaded: " + e.dataset.drawing));
  v.querySelectorAll("mjx-merror,[data-mjx-error]").forEach(e => out.push("refused: " + (e.getAttribute("data-mjx-error") ?? e.textContent)));
  v.querySelectorAll(".body,h3,h2,.row").forEach(e => { if (/\\\(|\\\)/.test([...e.childNodes].map(n => n.nodeType === 3 ? n.data : "").join(""))) out.push("formula left as text: " + e.textContent.slice(0, 60)); });
  [...v.querySelectorAll("button,a,label"), ...[...document.querySelectorAll("#tabs a")].filter(a => a.offsetParent)].filter(e => !e.closest("[hidden]")).forEach(e => { const r = e.getBoundingClientRect(); if (r.height < 44 || r.width < 44) out.push(`small target ${Math.round(r.width)}×${Math.round(r.height)} ${e.ariaLabel ?? e.textContent}`); });
  v.querySelectorAll("mjx-container>svg").forEach(e => { const em = parseFloat(getComputedStyle(e.parentNode).fontSize), want = e.viewBox.baseVal.width / 1000 * em, is = e.getBoundingClientRect().width; if (is && Math.abs(is - want) > 1.5) out.push(`formula drawn at ${pct(is / want)} of its size`); });
  v.querySelectorAll("[data-mml-node=msup]>:nth-child(2)").forEach(e => { const k = +(/scale\(([\d.]+)/.exec(e.getAttribute("transform")) ?? [0, 1])[1]; if (k > 0.8 /* inside a small fraction MathJax gives 0.79 */ && !e.parentElement.closest("[data-mml-node=msup]>:nth-child(2),[data-mml-node=msub]>:nth-child(2),[data-mml-node=msubsup]>:nth-child(n+2)") /* a square or a prime inside a script is already at the smallest size, as in TeX */) out.push(`script as large as its base: ${pct(k)}, ${e.closest(".sheet")?.id ?? "?"}`); });
  const long = [...v.querySelectorAll(".formula>span,.gridbox")].filter(e => e.scrollWidth > e.clientWidth + 2).map(e => e.closest(".sheet").id + " " + pct(e.scrollWidth / e.clientWidth));
  v.querySelectorAll(".grid,.listed,.lines").forEach(e => { if (e.offsetParent && e.getBoundingClientRect().height < 20) out.push("empty table in " + e.closest(".sheet").id); });
  const titles = [...v.querySelectorAll(".part>summary")].map(e => e.getBoundingClientRect()); if (titles.some(r => Math.abs(r.x - titles[0].x) > 1 || r.width < w * .8)) out.push("titles not one under the other");
  return { out: [...new Set(out)], long, formulas: v.querySelectorAll("mjx-container").length };
})()
