// Essaie chaque formule de donnees/formulaires.json dans MathJax 3.2.2, le moteur de Lab in Pocket (Apache 2.0). Usage : node outils/verifier_web.mjs
// SPDX-License-Identifier: Apache-2.0
import fs from 'fs'; import path from 'path'; import { createRequire } from 'module'; import { fileURLToPath } from 'url'
const R = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const lit = f => JSON.parse(fs.readFileSync(`${R}/donnees/${f}.json`, 'utf8')), M = {}
for (const [k, v] of Object.entries(lit('notations'))) { const n = Math.max(0, ...[...v.matchAll(/#(\d)/g)].map(m => +m[1])); M[k.slice(1)] = n ? [v, n] : v }
const mj = await createRequire(R + '/sandbox/work/mathjax/')('mathjax').init({ loader: { load: ['input/tex', 'output/svg'] }, tex: { macros: M, formatError: (_, e) => { throw e } } })
let n = 0, k = 0, octets = 0
const essai = (t, ou, display) => { n++; try { const s = mj.startup.adaptor.outerHTML(mj.tex2svg(t, { display })); octets += s.length; if (/data-mjx-error|merror/.test(s)) throw Error('commande refusée') } catch (e) { k++; console.log(`  - ${ou} : ${String(e.message || e).slice(0, 160)} : ${t.slice(0, 80)}`) } }
for (const f of lit('formulaires')) {
  const ou = `${f.formulaire}/${f.id}`, dans = t => { for (const m of t.matchAll(/\$([^$]*)\$/g)) essai(m[1], ou, false) }
  dans(f.nom); for (const b of f.blocs) { if (b.type === 'formule') essai(b.tex, ou, true); else if (b.type === 'ligne') { essai(b.gauche, ou, false); essai(b.droite, ou, true); dans(b.condition) } else if (b.type === 'colonnes') b.titres.forEach(dans); else if (b.type === 'valeur') { essai(b.symbole, ou, false); essai(b.valeur + '\\;\\mathrm{' + b.unite + '}', ou, false) } else if (b.tex) dans(b.tex) }
  for (const c of f.corrections) { dans(c.ancien); dans(c.raison) }
}
console.log(`${n} formules essayées, ${k} refusées, ${(octets / 1024 / Math.max(n, 1)).toFixed(1)} Ko par formule dessinée`); process.exit(k ? 1 : 0)
