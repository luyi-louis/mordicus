// The opening: the picture of the day alone on the whole screen, one second, without a word, then the application.
// Usage: node tests/check-opening.cjs [--browser <path>] [--shots <folder>] [--slow <times>: a slower processor]     SPDX-License-Identifier: Apache-2.0
"use strict";
const fs = require("node:fs"), os = require("node:os"), path = require("node:path"), { spawn } = require("node:child_process");
const arg = n => { const i = process.argv.indexOf("--" + n); return i < 0 ? null : process.argv[i + 1]; }, shots = arg("shots");
const bin = arg("browser") ?? ["/usr/bin/chromium", "/snap/bin/chromium", "/usr/bin/google-chrome", "/usr/bin/brave-browser", "/snap/bin/brave"].find(p => fs.existsSync(p));
if (!bin) { console.error("No Chromium browser found: --browser <path>"); process.exit(2); }
const sleep = ms => new Promise(ok => setTimeout(ok, ms)), problems = []; let checks = 0; const check = (ok, what) => { checks++; if (!ok) problems.push(what); };
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "mordicus-"));
const browser = spawn(bin, ["--headless", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", "--disable-extensions", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--no-first-run", "--allow-file-access-from-files",
  "--remote-debugging-pipe", "--host-resolver-rules=MAP * ~NOTFOUND", "--proxy-server=http://127.0.0.1:9", "--user-data-dir=" + profile, "about:blank"], { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"] });
let seq = 0, buffer = "", session; const pending = new Map();
browser.stdio[4].setEncoding("utf8").on("data", chunk => {
  buffer += chunk; let end;
  while ((end = buffer.indexOf("\0")) !== -1) {
    const m = JSON.parse(buffer.slice(0, end)); buffer = buffer.slice(end + 1);
    if (m.method === "Runtime.exceptionThrown") problems.push("exception: " + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text));
    if (m.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(m.params.type)) problems.push("console: " + m.params.args.map(a => a.value ?? a.description).join(" "));
    const w = pending.get(m.id); if (w) { pending.delete(m.id); m.error ? w[1](Error(JSON.stringify(m.error))) : w[0](m.result); }
  }
});
const call = (method, params = {}) => new Promise((ok, no) => { const id = ++seq; pending.set(id, [ok, no]); browser.stdio[3].write(JSON.stringify({ id, method, params, sessionId: session }) + "\0"); });
const run = async e => { const r = await call("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: true, userGesture: true }); if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
const lists = new Function("window", fs.readFileSync(path.join(__dirname, "../src/content/opening.js"), "utf8") + "; return window.FORMULAIRE_OPENING;")({});
/* before any script of the page: the day wanted, the settings wanted, and a watch on what is seen, when */
const before = (day, settings) => `(() => { if (location.protocol !== "file:") return; const D = Date, off = ${day} * 864e5 + 432e5 - D.now(); window.Date = class extends D { constructor(...a) { a.length ? super(...a) : super(D.now() + off); } static now() { return D.now() + off; } };
  localStorage.clear(); for (const [k, v] of Object.entries(${JSON.stringify({ met: true, ...settings })})) localStorage.setItem("formulaire." + k, JSON.stringify(v));
  window.seen = {}; const look = () => { const e = document.getElementById("opening"), i = e?.querySelector("img"); if (e && !e.classList.contains("leaving")) { seen.cover ??= performance.now(); if (i && !seen.shown) { const r = i.getBoundingClientRect(), b = e.getBoundingClientRect(); Object.assign(seen, { shown: performance.now(), file: i.src.split("/pictures/")[1], text: e.innerText + (e.querySelector("[alt]")?.alt ?? ""), box: [r.x, r.y, r.right, r.bottom, b.x, b.y, b.right, b.bottom], view: [innerWidth, innerHeight], natural: [i.naturalWidth, i.naturalHeight], title: document.title, top: document.elementFromPoint(innerWidth / 2, innerHeight / 2)?.closest("#opening") === e, turned: Math.abs(new DOMMatrix(getComputedStyle(i).transform).b) > .9, fit: getComputedStyle(i).objectFit }); } } if (seen.shown && !seen.left && (!e || e.classList.contains("leaving"))) { seen.left = performance.now(); seen.titleLeaving = document.title; } if (seen.left && !seen.gone && !e) { seen.gone = performance.now(); seen.titleAfter = document.title; } requestAnimationFrame(look); }; requestAnimationFrame(look); })();`;
(async () => {
  const { targetId } = await call("Target.createTarget", { url: "about:blank" }); session = (await call("Target.attachToTarget", { targetId, flatten: true })).sessionId; for (const d of ["Page", "Runtime"]) await call(d + ".enable"); if (arg("slow")) await call("Emulation.setCPUThrottlingRate", { rate: +arg("slow") });
  const today = Math.floor(Date.now() / 864e5), themes = ["Optique", "Mathématiques"], entry = (day, only) => { const t = only ? lists[only] : lists[themes[day % 2]]; return t[only ? day % t.length : Math.floor(day / 2) % t.length]; }, find = (f, only) => { for (let d = today; d < today + 900; d++) if (f(entry(d, only), d)) return d; throw Error("no such day"); };
  let script; const open = async (name, day, settings, [w, h]) => {
    await call("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 2, mobile: true }); if (script) await call("Page.removeScriptToEvaluateOnNewDocument", { identifier: script }); script = (await call("Page.addScriptToEvaluateOnNewDocument", { source: before(day, settings) })).identifier;
    await call("Page.navigate", { url: "about:blank" }); await call("Page.navigate", { url: "file://" + path.resolve(__dirname, "../src/index.html") });
    for (let i = 0; i < 40 && !(await run("!!window.seen?.shown")); i++) await sleep(50); if (shots) { fs.mkdirSync(shots, { recursive: true }); fs.writeFileSync(path.join(shots, name + ".png"), Buffer.from((await call("Page.captureScreenshot", { format: "png" })).data, "base64")); }
    await sleep(1700); return run("({ ...seen, still: !!document.getElementById('opening'), ready: typeof current !== 'undefined' && !!current, today: DAY.of()?.id, equation: !!DAY.of()?.e })"); };
  const upright = [384, 832], lying = [832, 384], full = s => { const [x, y, r, b, X, Y, R, B] = s.box ?? [], [w, h] = s.view ?? []; return x <= .5 && y <= .5 && r >= w - .5 && b >= h - .5 && X === 0 && Y === 0 && R === w && B === h; };
  const whole = (name, s, turned) => { check(s.shown, `${name}: no picture`); if (!s.shown) return; check(full(s) && s.top, `${name}: it does not fill the screen: ${JSON.stringify(s)}`); check(!s.text.trim(), `${name}: words on it: ${s.text}`); check(s.title.split("|")[1] === "full", `${name}: the bars are not asked to go: ${s.title}`); check(s.turned === turned, `${name}: turned ${s.turned}`);
    const time = s.left - s.shown; check(time >= 960 && time < 1500, `${name}: seen for ${Math.round(time)} ms`); check(!s.still && s.ready, `${name}: the application does not follow`); check(s.titleAfter && s.titleAfter.split("|")[1] !== "full", `${name}: the bars stay away: ${s.titleAfter}`); check(s.titleLeaving.split("|")[1] === "full", `${name}: the bars come back around the picture`); check(s.gone - s.left < 700, `${name}: ${Math.round(s.gone - s.left)} ms to leave`); console.log(`${name}: ${s.file}, seen ${Math.round(s.shown)} ms after the start, for ${Math.round(time)} ms`); };
  const same = (name, s) => check(s.file?.replace(/^grand\//, "").replace(/\.webp$/, "") === s.today, `${name}: ${s.file} opens, the page shows ${s.today}`);
  let d = find(p => p && !p[1] && !p[2]), s = await open("narrow", d, {}, upright); whole("narrow", s, false); same("narrow", s); check(s.fit === "cover", "narrow: the screen is not filled");
  for (const [name, w] of [["object", 0], ["broad object", 1]]) { d = find(p => p && p[1] === w && p[2]); s = await open(name.replace(" ", "-"), d, {}, upright); whole(name, s, !!w); same(name, s); check(s.fit === "contain", `${name}: cut by the edges`); }
  const worded = JSON.parse(fs.readFileSync(path.join(__dirname, "../sheets/outils/images/ouverture.json"), "utf8")).mots; check(worded.length && !Object.values(lists).flat().some(p => p && worded.some(n => p[0].endsWith(n))), "a picture with words in it opens the application");
  d = find(p => p && p[1]); s = await open("broad", d, {}, upright); whole("broad", s, true); same("broad", s);
  s = await open("broad-lying", d, { theme: "light" }, lying); whole("broad, screen lying", s, false); same("broad, screen lying", s);
  d = find(p => p === 0); s = await open("equation", d, {}, upright); check(s.equation || worded.includes(s.today), "that day has a picture of its own"); whole("equation", s, s.turned); check(lists[themes[d % 2]].some(p => p && s.file === p[0] + ".webp"), "equation: a picture of the other theme");
  d = find((p, day) => p && day % 2, "Optique"); s = await open("optics", d, { picture: "Optique" }, upright); whole("optics only", s, s.turned); same("optics only", s);
  for (const [name, settings] of [["switched off", { opening: false }], ["no picture of the day", { picture: "none" }]]) { s = await open(name.replaceAll(" ", "-"), d, settings, upright); check(!s.cover && s.ready, `${name}: something covers the application`); }
  /* the setting, then the application opened again after eleven minutes, and after one */
  s = await open("again", find(p => p), {}, upright); await run("location.hash = '#/settings'"); await sleep(500);
  check(await run("(() => { const e = document.querySelector('[name=opening]'); if (!e?.checked) return false; e.click(); const off = store.get('opening') === false; e.click(); return off && store.get('opening') === true; })()"), "the box of the settings does not hold");
  const back = minutes => run(`(async () => { opening.since = Date.now() - ${minutes} * 60000; document.dispatchEvent(new Event("visibilitychange")); await new Promise(ok => setTimeout(ok, 300)); const there = !!document.getElementById("opening"); await new Promise(ok => setTimeout(ok, 1700)); return [there, !!document.getElementById("opening"), document.title]; })()`);
  let b = await back(11); check(b[0] && !b[1] && !b[2].includes("full"), "opened again after eleven minutes: " + JSON.stringify(b)); b = await back(1); check(!b[0], "opened again after one minute, it comes back");
  /* every file named is there */
  const all = Object.values(lists).flat().filter(Boolean); check(all.every(([f]) => fs.existsSync(path.join(__dirname, "../src/content/pictures", f + ".webp"))), "a file is missing"); console.log(`${all.length} pictures`);
})().catch(e => problems.push(String(e.stack))).finally(() => { browser.kill(); setTimeout(() => { fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); problems.forEach(p => console.log("  - " + p)); console.log(`${checks} checks, ${problems.length} faults`); process.exit(problems.length ? 1 : 0); }, 300); });
