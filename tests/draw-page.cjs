// Open a page that draws one figure on a canvas, wait until the drawing no longer changes, write it. Usage: node tests/draw-page.cjs <page.html> <picture.png>     (tests/check-programs.py)
// SPDX-License-Identifier: Apache-2.0
"use strict";
const fs = require("node:fs"), os = require("node:os"), path = require("node:path"), { spawn } = require("node:child_process"), [page, to] = process.argv.slice(2);
const bin = ["/usr/bin/chromium", "/snap/bin/chromium", "/usr/bin/google-chrome", "/usr/bin/brave-browser", "/snap/bin/brave"].find(p => fs.existsSync(p)), profile = fs.mkdtempSync(path.join(os.tmpdir(), "mordicus-"));
const b = spawn(bin, ["--headless", "--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--disable-dev-shm-usage", "--disable-extensions", "--disable-sync", "--no-first-run", "--allow-file-access-from-files", "--remote-debugging-pipe", "--host-resolver-rules=MAP * ~NOTFOUND", "--user-data-dir=" + profile, "about:blank"], { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"] });
let seq = 0, buffer = "", session; const pending = new Map(), errors = [], sleep = ms => new Promise(ok => setTimeout(ok, ms));
b.stdio[4].setEncoding("utf8").on("data", c => { buffer += c; for (let e; (e = buffer.indexOf("\0")) !== -1;) { const m = JSON.parse(buffer.slice(0, e)); buffer = buffer.slice(e + 1); if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text); const w = pending.get(m.id); if (w) { pending.delete(m.id); m.error ? w[1](Error(JSON.stringify(m.error))) : w[0](m.result); } } });
const call = (method, params = {}) => new Promise((ok, no) => { const id = ++seq; pending.set(id, [ok, no]); b.stdio[3].write(JSON.stringify({ id, method, params, sessionId: session }) + "\0"); });
(async () => {
  const { targetId } = await call("Target.createTarget", { url: "about:blank" }); session = (await call("Target.attachToTarget", { targetId, flatten: true })).sessionId; await call("Emulation.setDeviceMetricsOverride", { width: 1200, height: 1100, deviceScaleFactor: 1, mobile: false }); await call("Page.enable"); await call("Runtime.enable"); await call("Page.navigate", { url: "file://" + path.resolve(page) });
  let last = "", still = 0; for (const end = Date.now() + 420000; still < 4 && !errors.length;) {
    if (Date.now() > end) throw Error("still drawing after seven minutes"); await sleep(1000);
    const now = (await call("Runtime.evaluate", { returnByValue: true, expression: `(() => { const c = document.querySelector("canvas"); if (!c) return ""; const d = c.getContext("2d")?.getImageData(0, 0, c.width, c.height).data; if (!d) return ""; let lit = false; for (let i = 0; i < d.length && !lit; i += 4) lit = d[i] + d[i + 1] + d[i + 2] > 60; return lit ? c.toDataURL("image/png") : ""; })()` })).result.value ?? "";
    still = now && now === last ? still + 1 : 0; last = now; }
  if (errors.length) throw Error(errors[0]); fs.writeFileSync(to, Buffer.from(last.split(",")[1], "base64"));
})().catch(e => { console.error(e.message); process.exitCode = 1; }).finally(() => { b.kill(); setTimeout(() => { fs.rmSync(profile, { recursive: true, force: true }); process.exit(); }, 500); });
