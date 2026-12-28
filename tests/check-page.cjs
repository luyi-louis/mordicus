// Opens src/index.html in a headless Chromium at phone width and checks every screen: formulas drawn, nothing refused,
// nothing wider than the screen, touch targets, then search, favourites, revision, enlargement, theme and way back.
// Usage: node tests/check-page.cjs [--browser <path>] [--shots <folder>] [--only screens|use] [--at <part of an address>] [--part 1/2]
// SPDX-License-Identifier: Apache-2.0
"use strict";
const fs = require("node:fs"), os = require("node:os"), path = require("node:path"), { spawn } = require("node:child_process");
const arg = n => { const i = process.argv.indexOf("--" + n); return i < 0 ? null : process.argv[i + 1]; };
const bin = arg("browser") ?? ["/usr/bin/chromium", "/snap/bin/chromium", "/usr/bin/google-chrome", "/usr/bin/brave-browser", "/snap/bin/brave"].find(p => fs.existsSync(p)), shots = arg("shots");
const only = arg("only"); // "screens": every screen looked at; "use": every gesture; both can run at once
const [part, parts] = (arg("part") ?? "1/1").split("/").map(Number); // the screens shared between runs, one in every <parts>
if (!bin) { console.error("No Chromium browser found: --browser <path>"); process.exit(2); }
const sleep = ms => new Promise(ok => setTimeout(ok, ms)), problems = [], check = (ok, what) => { if (!ok) problems.push(what); };
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "formulaire-"));
const browser = spawn(bin, ["--headless", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", "--disable-extensions", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--no-first-run", "--allow-file-access-from-files",
  "--remote-debugging-pipe", "--host-resolver-rules=MAP * ~NOTFOUND", "--proxy-server=http://127.0.0.1:9", "--user-data-dir=" + profile, "about:blank"], { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"] });
let seq = 0, buffer = "", session; const pending = new Map();
browser.stdio[4].setEncoding("utf8").on("data", chunk => {
  buffer += chunk; let end;
  while ((end = buffer.indexOf("\0")) !== -1) {
    const m = JSON.parse(buffer.slice(0, end)); buffer = buffer.slice(end + 1);
    if (m.method === "Runtime.exceptionThrown") problems.push("exception: " + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text));
    if (m.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(m.params.type)) problems.push("console: " + m.params.args.map(a => a.value ?? a.description).join(" "));
    if (m.method === "Log.entryAdded" && m.params.entry.level === "error") problems.push("log: " + m.params.entry.text + " " + (m.params.entry.url ?? ""));
    const w = pending.get(m.id); if (w) { pending.delete(m.id); m.error ? w[1](Error(JSON.stringify(m.error))) : w[0](m.result); }
  }
});
const call = (method, params = {}) => new Promise((ok, no) => { const id = ++seq; pending.set(id, [ok, no]); browser.stdio[3].write(JSON.stringify({ id, method, params, sessionId: session }) + "\0"); });
const run = async e => { const r = await call("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
const go = async h => { await run(`location.hash = ${JSON.stringify(h)}`); await sleep(120); };
const settle = async () => { for (let i = 0; i < 150; i++) { await sleep(40); if (await run("engine && !busy && !waiting.size")) return; } problems.push("formulas never finished"); };
const shot = async name => { if (shots) { fs.mkdirSync(shots, { recursive: true }); fs.writeFileSync(path.join(shots, name + ".png"), Buffer.from((await call("Page.captureScreenshot", { format: "png" })).data, "base64")); } };
const tap = async s => { const b = await run(`(() => { const e = [...document.querySelectorAll(${JSON.stringify(s)})].find(e => e.offsetParent || e.closest("#zoom,#bar")); if (!e) return null; e.scrollIntoView({ block: "center" }); const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()`);
  if (!b) { problems.push("nothing to touch at " + s); return; } for (const type of ["mousePressed", "mouseReleased"]) await call("Input.dispatchMouseEvent", { type, x: b[0], y: b[1], button: "left", clickCount: 1 }); await sleep(200); };
(async () => {
  if (arg("sheets")) { // a look at a few sheets: --sheets id,id --shots <folder>
    const { targetId } = await call("Target.createTarget", { url: "about:blank" }); session = (await call("Target.attachToTarget", { targetId, flatten: true })).sessionId;
    await call("Emulation.setDeviceMetricsOverride", { width: 384, height: 832, deviceScaleFactor: 2, mobile: true }); await call("Page.navigate", { url: "file://" + path.resolve(__dirname, "../src/index.html") }); await sleep(600); if (arg("theme")) await run(`store.set("theme", ${JSON.stringify(arg("theme"))}); applyTheme()`);
    for (const id of arg("sheets").split(",")) { await go("#/x/" + id); await settle(); await shot("s-" + id); } return;
  }
  const { targetId } = await call("Target.createTarget", { url: "about:blank" }); session = (await call("Target.attachToTarget", { targetId, flatten: true })).sessionId;
  await call("Emulation.setDeviceMetricsOverride", { width: 384, height: 832, deviceScaleFactor: 2, mobile: true });
  for (const d of ["Page", "Runtime", "Log"]) await call(d + ".enable");
  await call("Page.navigate", { url: "file://" + path.resolve(__dirname, "../src/index.html") }); await sleep(600); await settle(); await shot("01-home");
  const size = await run("[DATA.sheets.length, Object.keys(DATA.drawings).length]"); check(size[0] > 0, "no sheet");
  const audit = fs.readFileSync(path.join(__dirname, "audit.js"), "utf8");
  const all = `current.node.querySelectorAll("[data-math]:not([data-drawn])").forEach(n => waiting.add(n)); flush()`;
  let formulas = 0; const long = [], screens = await run(`["", ...new Set(DATA.sheets.flatMap(s => [link("s", s.m, s.s).slice(2), link("f", s.m, s.s, s.f).slice(2)])), "settings", "favourites", "analysis", "learn", "learn/*", ...KINDS.map(k => link("n", k[0]).slice(2))]`);
  if (only !== "use") for (const h of screens.filter((h, i) => i % parts === part - 1 && (!arg("at") || decodeURIComponent(h).includes(arg("at"))))) { await go("#/" + h); await settle(); if (/^[fn]\//.test(h)) { const [parts, open] = await run("[current.node.querySelectorAll('.part').length, current.node.querySelectorAll('.part[open]').length]"); if (parts > 1) { check(!open, decodeURIComponent(h) + ": unfolded at first"); if (h.startsWith("f/")) await shot("02-" + decodeURIComponent(h).replace(/\W+/g, "-") + "-folded"); await tap("[data-fold]"); check(await run("[...current.node.querySelectorAll('.part')].every(p => p.open) && document.querySelector('.view:not([hidden]) [data-fold]').textContent === 'Tout replier'"), "Tout déplier leaves a part folded"); } } await run(all); await settle(); const a = await run(audit); a.out.forEach(o => problems.push(`${decodeURIComponent(h) || "home"}: ${o}`)); long.push(...a.long); if (h.startsWith("f/")) { formulas += a.formulas; await shot("02-" + decodeURIComponent(h).replace(/\W+/g, "-")); } }
  if (only !== "screens") {
  await go("#/"); await settle(); const total = await run("DATA.sheets.length"), tally = "[...current.node.querySelectorAll('.row .count')].slice(1).reduce((n, c) => n + Number(c.textContent), 0)", everything = await run(tally);
  if (await run("LEVELS.length > 2")) {
    let sum = 0; for (const v of (await run("LEVELS.map(l => l[0])")).slice(1)) { await tap(`[data-level="${v}"]`); await settle(); const n = await run(tally), one = await run("listed().length"); sum += one; check(n < everything && one < total && await run(`current.node.querySelector('[data-level="${v}"]').getAttribute("aria-pressed") === "true"`), `level ${v} does not filter`); if (v === "L2") await shot("home-L2"); }
    check(sum === total, `the levels hold ${sum} sheets out of ${total}`); await tap('[data-level=""]'); await settle(); check(await run(tally) === everything, "all the levels do not come back"); await shot("home-all");
  }
  const words = path.join(__dirname, "../private/forbidden-words.txt"); // one word a line, never in the application; the file is not published
  if (fs.existsSync(words)) check(!new RegExp(fs.readFileSync(words, "utf8").trim().split("\n").join("|"), "i").test(["index.html", "boot.js", "history.js", "app.js", "app.css", ...fs.readdirSync(path.join(__dirname, "../src/content")).map(f => "content/" + f)].map(f => fs.readFileSync(path.join(__dirname, "../src", f), "utf8")).join("")), "forbidden word in the application");
  await go("#/settings"); await settle(); check(await run("current.node.textContent.includes(DATA.version) && /^\\d+\\.\\d\\d\\.\\d+$/.test(DATA.version)"), "no version in the settings"); await shot("10-settings"); await go("#/");
  const first = screens.find(h => h.startsWith("f/")); await go("#/" + first); await settle(); if (await run("!!document.querySelector('.view:not([hidden]) [data-fold]')")) await tap("[data-fold]"); await settle();
  await run("current.node.scrollTop = 900"); await sleep(100); await run("current.node.querySelectorAll('.part[open]>summary')[0].click()"); await sleep(200); check(await run("(() => { const r = current.node.querySelector('.part:not([open])>summary').getBoundingClientRect(); return r.top >= 0 && r.top < innerHeight; })()"), "a part folded from its held title leaves the screen"); await run("current.node.querySelector('.part:not([open])>summary').click()"); await sleep(200); await settle();
  await tap(".view:not([hidden]) .star"); check(await run("favourites.size === 1 && store.get('favourites').length === 1"), "favourite not kept");
  await tap("#hide"); check(await run("[...current.node.querySelectorAll('.body>:not(table),.lines td+td>*')].every(e => getComputedStyle(e).visibility === 'hidden' || e.closest('.sheet').querySelector('.lines'))"), "revision hides nothing"); await shot("03-revision");
  await tap(".view:not([hidden]) .sheet>.body p, .view:not([hidden]) .lines tbody tr:nth-child(3)"); check(await run("current.node.querySelectorAll('.shown').length === 1"), "a touch reveals nothing"); await tap("#hide");
  await tap(".view:not([hidden]) .formula>span"); check(await run("!$('zoom').hidden"), "formula not enlarged"); await shot("04-enlarged"); await tap("#close"); check(await run(`$('zoom').hidden && location.hash === ${JSON.stringify("#/" + first)}`), "enlargement does not close in place");
  await run("current.node.scrollTop = 500"); await go("#/search"); await sleep(200); await run("(() => { const q = document.querySelector('#q'); q.value = 'developpement TANGENTE'; q.dispatchEvent(new Event('input')); })()"); await sleep(250); await settle(); check(await run("document.querySelectorAll('#results .row').length > 0"), "accent-free search finds nothing"); await shot("05-search");
  await tap("#results .row"); check(await run("location.hash.startsWith('#/x/')"), "a result does not open"); await settle(); await shot("06-sheet");
  await run("history.back()"); await sleep(200); check(await run("document.querySelectorAll('#results .row').length > 0"), "results lost on the way back"); await run("history.back()"); await sleep(200); check(await run("current.node.scrollTop > 300"), "place lost on the way back");
  await go("#/settings"); await tap("input[value=dark]"); check(await run("document.documentElement.dataset.theme === 'dark' && document.title === 'Mordicus|dark'"), "dark theme not applied"); await shot("07-settings-dark");
  await tap("input[value='1.3']"); const drawn = await run("(() => { const s = DATA.sheets.find(s => s.b.some(b => b[0] === 'd' && DATA.drawings[b[1]])); return s && s.id; })()");
  for (const h of [first, ...(drawn ? ["x/" + drawn] : [])]) { await go("#/" + h); await run(all); await settle(); (await run(audit)).out.forEach(o => problems.push(`very large text, ${decodeURIComponent(h)}: ${o}`)); await shot("08-dark-large-" + h.slice(0, 1)); }
  if (drawn) { await tap(".view:not([hidden]) .drawing"); await shot("09-drawing-enlarged");
    const twice = async (x, y) => { for (let i = 0; i < 2; i++) for (const type of ["mousePressed", "mouseReleased"]) await call("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: i + 1 }); await sleep(320); };
    const covers = "(() => { const r = zoomed.firstElementChild.getBoundingClientRect(); return r.width >= innerWidth - 1 && r.height >= innerHeight - 1 && r.left <= 1 && r.right >= innerWidth - 1 || place.k === 6; })()", whole = "place.k === 1 && place.x === home.x && place.y === home.y";
    await twice(120, 416); check(await run(covers), "two taps do not fill the screen"); await shot("11-drawing-filled"); await twice(200, 300); check(await run(whole), "two more taps do not show the whole drawing");
    for (const [type, x] of [["mousePressed", 200], ["mouseMoved", 120], ["mouseReleased", 120], ["mousePressed", 200], ["mouseReleased", 200]]) await call("Input.dispatchMouseEvent", { type, x, y: 400, button: "left", buttons: type === "mouseReleased" ? 0 : 1, clickCount: 1 }); check(await run("place.k === 1"), "a slide taken for two taps");
    const turn = (width, height) => call("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 2, mobile: true }); await turn(832, 384); await sleep(200); check(await run("(() => { const r = zoomed.firstElementChild.getBoundingClientRect(); return r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth && (r.height > innerHeight - 40 || r.width > innerWidth - 40); })()"), "the drawing is not whole once the phone is turned"); await shot("12-drawing-turned"); await turn(384, 832); await sleep(200); await tap("#close"); }
  }
  console.log(`${size[0]} sheets, ${size[1]} drawings, ${screens.length} screens, ${formulas} formulas; ${long.length} formulas scroll sideways at 65 %`); if (long.length) console.log("  " + long.slice(0, 30).join(", "));
  [...new Set(problems)].slice(0, 40).forEach(p => console.log("  - " + p)); console.log(problems.length ? `${problems.length} faults` : "0 faults");
})().catch(e => { problems.push(e.message); problems.forEach(p => console.log("  - " + p)); console.error(e); }).finally(() => { browser.kill(); setTimeout(() => { fs.rmSync(profile, { recursive: true, force: true }); process.exit(problems.length ? 1 : 0); }, 300); });
