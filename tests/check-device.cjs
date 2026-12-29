// The same audit inside the application installed on a phone or an emulator (debug package, screen unlocked, application in front).
// Usage: node --experimental-websocket tests/check-device.cjs <serial> [--part 1/2 | '<expression>'] — with an expression, evaluates it and prints it instead; a part: one screen in every two.
// SPDX-License-Identifier: Apache-2.0
"use strict";
const { execFileSync } = require("node:child_process"), fs = require("node:fs"), path = require("node:path"), [, , serial, option, share] = process.argv, expression = option === "--part" ? undefined : option, [part, parts] = (option === "--part" ? share : "1/1").split("/").map(Number);
const adb = (...a) => execFileSync("adb", ["-s", serial, ...a], { encoding: "utf8" });
(async () => {
  const port = adb("forward", "tcp:0", "localabstract:webview_devtools_remote_" + adb("shell", "pidof", "fr.labtools.formulaire").trim()).trim(); let faults = 0;
  try {
    const pages = await (await fetch(`http://127.0.0.1:${port}/json`)).json(), socket = new WebSocket(pages.find(p => p.type === "page").webSocketDebuggerUrl), pending = new Map(); let n = 0;
    await new Promise(ok => { socket.onopen = ok; }); socket.onmessage = e => { const m = JSON.parse(e.data); pending.get(m.id)?.(m); };
    let over = false; socket.onclose = () => { if (!over) { console.error("The application closed before the end: audit not finished."); try { adb("forward", "--remove", `tcp:${port}`); } catch {} process.exit(1); } };
    const call = (method, params = {}) => new Promise(ok => { const id = ++n; pending.set(id, ok); socket.send(JSON.stringify({ id, method, params })); });
    const run = async e => { const m = await call("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: true }); if (m.result.exceptionDetails) throw Error(m.result.exceptionDetails.exception?.description); return m.result.result.value; };
    if (expression) console.log(JSON.stringify(await run(expression)));
    else {
      const audit = fs.readFileSync(path.join(__dirname, "audit.js"), "utf8"), screens = (await run(`["", ...new Set(DATA.sheets.map(s => link("f", s.m, s.s, s.f).slice(2)))]`)).filter((h, i) => i % parts === part - 1); let formulas = 0, slow = 0;
      // the level chosen on the phone hides whole screens: read as "all levels" while the audit runs, in memory only, nothing stored
      await run(`(() => { const get = store.get, fresh = () => { for (const [a, k] of [...kept]) if (!/^(lesson|drill)\\//.test(a)) { k.node.remove(); kept.delete(a); } current = null; show(); };
        window.auditOver = () => { store.get = get; delete window.auditOver; location.hash = "#/"; fresh(); }; store.get = (k, ...a) => k === "level" ? "" : get.call(store, k, ...a); fresh(); })()`);
      for (const h of screens) {
        const ms = await run(`(async () => { const wait = ok => { const f = () => engine && !busy && !waiting.size && ok() ? 1 : new Promise(r => setTimeout(r, 25)).then(f); return f(); }, t = performance.now(); location.hash = "#/${h}"; await new Promise(r => setTimeout(r, 60)); await wait(() => current.node.querySelector("[data-drawn]")); const first = Math.round(performance.now() - t);
          current.node.querySelectorAll("[data-math]:not([data-drawn])").forEach(n => waiting.add(n)); flush(); await wait(() => !current.node.querySelector("[data-math]:not([data-drawn])")); return first; })()`);
        const a = await run(audit); await run(`for (const [a, k] of [...kept]) if (k !== current && !/^(lesson|drill)\\//.test(a)) { k.node.remove(); kept.delete(a); }`); await call("HeapProfiler.collectGarbage"); // one page at a time, and cleaned up: the audit draws and measures far more than a reader does, a phone has little memory
        formulas += a.formulas; slow = Math.max(slow, ms); faults += a.out.length; a.out.slice(0, 10).forEach(o => console.log(`  - ${decodeURIComponent(h) || "home"}: ${o}`));
      }
      await run("auditOver()"); console.log(`${screens.length} screens, ${formulas} formulas, first formulas shown within ${slow} ms, ${faults} faults`);
    }
    over = true; socket.close();
  } finally { adb("forward", "--remove", `tcp:${port}`); }
  process.exit(faults ? 1 : 0);
})().catch(e => { console.error(e.message); process.exit(1); });
