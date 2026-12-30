# Mordicus

**Formulaire de mathématiques, de physique, de chimie, de sciences industrielles et d'informatique, de la L1 au master.**

Une application Android et un livre, gratuits. Ni publicité, ni compte, ni connexion, ni donnée recueillie.

![Une fiche, le résultat d'un concours, l'analyse, le thème sombre](docs/images/ecrans.png)

- **4 351 fiches**, 12 888 formules, 2 449 dessins : la formule, quand elle est vraie, à quoi elle ressemble. Une fiche, un écran. Sur un ordinateur, la table des matières reste à gauche et la recherche en haut.
- **Un concours** à composer : matières, chapitres, niveau. À la fin, une note, une école, et des khôlleurs qui n'ont pas été recrutés pour leur gentillesse. Prototype : 1 242 exercices, trente et un chapitres, dont sept d'optique.
- **Une image ou une équation par jour**, à l'ouverture : optique, maths, physique. Pendant une seconde, elle a tout l'écran ; puis l'application. 195 images, presque toutes calculées par les programmes de [`sheets/outils/images`](sheets/outils/images), et 50 équations. Sous chaque image calculée, les équations et les réglages pour la refaire ; les modes d'un laser ou d'une fibre se voient aussi en champ et en phase. Une image s'enregistre dans le téléphone. Le thème se choisit, et cela se coupe.
- **Pour les profs et les khôlleurs** : des questions de cours tirées au sort, par niveau et par chapitre, à imprimer avec leur corrigé.
- **Une analyse** : les erreurs, les points faibles, et de quoi les reprendre. Tout reste sur le téléphone.
- **Un livre** : les mêmes fiches en PDF, classées par matière puis par niveau, avec sommaire et index. À télécharger dans [Releases](https://github.com/luyi-louis/mordicus/releases), avec l'application.
- **Deux guides de méthode** : *Faire un graphe* et *Écrire un rapport*, une même expérience suivie de la mesure au rapport terminé. Sources et programmes : `sheets/Méthodes`.
- **Un guide, *Confessions d'un taupin*** : ce qu'est une classe préparatoire, les concours, les écoles, vus de l'intérieur. [Télécharger le PDF](https://github.com/luyi-louis/mordicus/releases/latest/download/Confessions-d-un-taupin.pdf), gratuit. Il n'est pas sous licence Apache : tous droits réservés, lecture et téléchargement libres.
- **Tous les dessins en LaTeX** (TikZ), un fichier par dessin, dans [`sheets/Figures`](sheets/Figures). Ils peuvent être repris et modifiés, y compris dans un cadre commercial, à condition de joindre la licence. Ils sont aussi réunis, avec d'autres dessins d'optique et d'électronique, dans une banque à part : [tikz-drawing-bank](https://github.com/luyi-louis/tikz-drawing-bank).

## Le livre en six pages

La couverture et cinq pages de la version 0.25.0, sur 1 466. Toucher une page ouvre le livre.

<p align="center">
  <a href="https://github.com/luyi-louis/mordicus/releases/latest/download/Mordicus.pdf"><img src="docs/images/books/mordicus-cover.png" width="32%" alt="Couverture de Mordicus"></a>
  <a href="https://github.com/luyi-louis/mordicus/releases/latest/download/Mordicus.pdf"><img src="docs/images/books/mordicus-p10.png" width="32%" alt="Ouverture du chapitre Nombres complexes"></a>
  <a href="https://github.com/luyi-louis/mordicus/releases/latest/download/Mordicus.pdf"><img src="docs/images/books/mordicus-p15.png" width="32%" alt="Mathématiques, L1 : exponentielle d'un complexe"></a>
  <a href="https://github.com/luyi-louis/mordicus/releases/latest/download/Mordicus.pdf"><img src="docs/images/books/mordicus-p1058.png" width="32%" alt="Physique, L3 : modes d'une fibre optique"></a>
  <a href="https://github.com/luyi-louis/mordicus/releases/latest/download/Mordicus.pdf"><img src="docs/images/books/mordicus-p1202.png" width="32%" alt="Chimie, L1 : orbitales moléculaires"></a>
  <a href="https://github.com/luyi-louis/mordicus/releases/latest/download/Mordicus.pdf"><img src="docs/images/books/mordicus-p1166.png" width="32%" alt="Physique, master : automodulation de phase et soliton"></a>
</p>

*Confessions d'un taupin* : la couverture et deux pages, sur 44 (tous droits réservés, comme le guide).

<p align="center">
  <a href="https://github.com/luyi-louis/mordicus/releases/latest/download/Confessions-d-un-taupin.pdf"><img src="docs/images/books/confessions-cover.png" width="32%" alt="Couverture de Confessions d'un taupin"></a>
  <a href="https://github.com/luyi-louis/mordicus/releases/latest/download/Confessions-d-un-taupin.pdf"><img src="docs/images/books/confessions-p25.png" width="32%" alt="Les voies scientifiques après le baccalauréat"></a>
  <a href="https://github.com/luyi-louis/mordicus/releases/latest/download/Confessions-d-un-taupin.pdf"><img src="docs/images/books/confessions-p31.png" width="32%" alt="Taux d'intégration à deux écoles, de 2018 à 2026"></a>
</p>

## Pourquoi c'est gratuit

Quand j'étais en classe préparatoire, j'aurais aimé que beaucoup plus d'outils soient gratuits. Je n'aurais alors eu aucune excuse pour ne pas comprendre, ni pour ne pas m'y mettre. C'est pour cette raison que Mordicus est gratuit : chacun peut le prendre, le copier, le corriger et le partager. Il ne reste plus qu'à s'y mettre.

## Avertissement

**Les formules n'ont pas toutes été vérifiées une à une. Des erreurs peuvent subsister.**

- 790 fiches sont issues de mes formulaires de classes préparatoires (2015-2017) et ont été réécrites. Les 3 561 autres ont été rédigées à ma demande par une intelligence artificielle générative, Claude, d'Anthropic.
- Le contenu a fait l'objet de contrôles par le calcul et de relectures par l'IA. Mon domaine est l'optique, et je n'ai relu qu'une partie des fiches.

Avant un examen, une publication ou un dimensionnement, il convient de se reporter à un ouvrage de référence.

## Signaler une erreur

C'est l'aide la plus utile, et elle ne demande pas de savoir programmer : onglet **Issues**, « Signaler une erreur », le nom de la fiche et ce qui ne va pas. Les suggestions, les fiches manquantes et les exercices sont bienvenus aussi. Pour proposer une correction : [CONTRIBUTING.md](CONTRIBUTING.md).

## Construire

Il faut Python 3, Node, une distribution LaTeX avec `dvisvgm`, un navigateur Chromium, Java 21 et le SDK Android.

```sh
GRADLE_FLAGS= tools/build-android.sh   # la première fois, Gradle télécharge ce qui lui manque
tools/build-android.sh                 # ensuite
```

Le premier passage dessine plus de 2 000 figures : il est long. Le livre : `python3 -B sheets/outils/compiler.py --livre`. Les deux guides : `--methodes`. Un chapitre seul : son fichier `.tex` à la place de `--livre`. Résultat dans `sheets/pdf/`, un dossier par matière.

| Dossier | Contenu |
|---|---|
| `sheets/Fiches`, `sheets/Figures` | les fiches et les dessins, en LaTeX : la seule source du contenu |
| `sheets/Méthodes` | les deux guides de méthode, leurs mesures et leurs programmes |
| `sheets/Settings` | la mise en page des fiches et du livre, les styles des dessins |
| `sheets/Exercices` | les exercices, les écoles, les répliques |
| `sheets/Images`, `sheets/outils/images` | les images et les équations du jour, et les programmes qui les calculent |
| `src` | la page de l'application |
| `android` | l'enveloppe Android, sans aucune permission |
| `tools`, `tests` | construction et essais |

## L'ensemble

Mordicus a été monté avec des agents de code, selon un manuel que j'ai écrit au fur et à mesure : [*Conduite agentique*](https://github.com/luyi-louis/conduite-agentique), un livre gratuit. Le même manuel a servi à d'autres projets, à disposition eux aussi : les calculs du labo sur le téléphone, des simulateurs de fibres optiques, une banque de dessins, la recherche dans tous ses PDF. [La liste est là](https://github.com/luyi-louis/conduite-agentique#ce-quil-a-servi-à-faire).

## Licence

L'application, les fiches, le livre et les dessins sont sous licence Apache 2.0 ([LICENSE](LICENSE)), ℓouis. MathJax 3.2.2 : Apache 2.0 (`src/vendor/LICENSE-MathJax.txt`). Police Computer Modern Unicode Bright : SIL OFL 1.1 (`src/fonts/OFL.txt`).

Exception : 9 images du jour viennent d'articles publiés sous licence Creative Commons Attribution. Elles gardent cette licence ; titre, auteurs, revue, DOI, licence et retouches sont dans [`sheets/Images/optique-publiee.json`](sheets/Images/optique-publiee.json), et, dans l'application, sous « Licences et crédits » des paramètres.

Les écoles citées par le concours le sont pour rire ; aucune n'est liée à ce projet.
