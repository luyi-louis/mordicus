# Traduire Mordicus

Le français est la langue de l'application et la clé de chaque texte. Une traduction est un fichier de plus, `src/content/language-<code>.js` ; rien d'autre ne change. Il n'y a encore ni traduction, ni bouton pour choisir la langue.

## Ce qui est prêt
- **Un seul passage** : tout texte affiché passe par `say()` ou `many()` (`src/say.js`). Une phrase entière, jamais deux moitiés mises bout à bout : l'ordre des mots change d'une langue à l'autre. Ce qui varie a un nom : `say("Question {numéro} sur {total}", …)`.
- **Les nombres** : `many()` choisit la forme selon la langue (deux en français et en anglais, six en arabe) ; virgule ou point, dates et tri alphabétique suivent aussi.
- **Le sens de lecture** : arabe, hébreu, persan, de droite à gauche. La feuille de style dit « début » et « fin », jamais « gauche » et « droite ». Formules, dessins et programmes restent de gauche à droite.
- **Ce que le lecteur a gardé** (favoris, réponses, scores) ne dépend pas de la langue : matières, sections et exercices sont reconnus par leur français.
- **Pas de traduction pour un texte** : le français s'affiche.

## Traduire
1. `node --expose-internals tools/translation.mjs list` écrit `build/translation/texts.jsonl` : un texte par ligne, environ 46 000, 2,2 millions de signes. Chaque ligne : `id`, `kind` (interface, plural, name, content, formula), `fr`, `where` (chapitre et fiche), `marks`.
2. Formules, balises et valeurs à remplir sont remplacées par `⟦1⟧`, `⟦2⟧`… : le traducteur ne les voit pas et ne peut pas les abîmer. `marks` dit ce qu'elles sont, pour le contexte.
3. Rendre un fichier du même genre : `{"id": "…", "to": "…"}`, les mêmes marques, dans l'ordre voulu par la langue. Pour `plural` : `"to": {"one": "…", "other": "…"}`, avec les formes de la langue.
4. `node --expose-internals tools/translation.mjs pack en English traduction.jsonl` vérifie et écrit `src/content/language-en.js`. Marque perdue, balise ajoutée, forme absente : le texte reste en français et la ligne est signalée.
5. Pour voir : dans la console de la page, `store.set("language", "en")`, puis recharger.

Une phrase française réécrite change d'`id` : son ancienne traduction n'est plus prise, elle revient dans la liste. Seul ce qui a changé est donc à refaire.

Commencer par `interface`, `plural` et `name` : un millier de textes, et toute l'application se lit déjà. Pour `name` et les termes de physique, un glossaire relu par un humain avant le reste.

## Ce qui reste à faire ce jour-là
- Un choix de langue dans les Paramètres (clé `language`).
- **Les mots écrits dans les dessins** : ils sont tracés par LaTeX. Il faut des sources traduites (`sheets/Figures/`) et une seconde série de `drawings-<n>.js`.
- La police : CMU Bright a le latin et le cyrillique à vérifier, ni l'arabe ni le chinois ; prévoir une police pour eux.
- La recherche en chinois : `find()` cherche des débuts de mots séparés par des espaces.
- L'enveloppe Android : `res/values-<code>/strings.xml`.

## Essai
`node --expose-internals tests/check-language.cjs` ouvre chaque écran dans une langue inventée, de droite à gauche, où chaque texte est encadré : un texte sans cadre n'est pas traduisible, un texte absent de la liste serait oublié. À lancer après tout texte ajouté.
