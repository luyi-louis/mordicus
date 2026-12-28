# Corriger, proposer

Le contenu mélange les notes de prépa de ℓouis et de la génération par IA ; tout n'a pas été vérifié. Une correction prouvée passe avant tout le reste.

## Signaler, sans programmer

Onglet **Issues**, « Signaler une erreur » : le nom de la fiche, ce qui est écrit, ce qui devrait l'être, et pourquoi (livre et page, démonstration courte, cas limite, unité).

## Corriger une fiche

1. Trouver la fiche dans `sheets/Fiches/<matière>/<chapitre>.tex`, son dessin dans `sheets/Figures/`.
2. La corriger. Champs permis : en tête de `sheets/Settings/Fiches.tex`. Exemple : `sheets/Settings/exemple-de-fiches.tex`. Notations communes : `sheets/Settings/Notations.tex`.
3. Contrôler : `python3 -B sheets/outils/extraire.py --verifier`, puis `python3 -B sheets/outils/compiler.py "sheets/Fiches/<matière>/<chapitre>.tex"` et regarder les pages.
4. Proposer la modification (pull request) avec sa preuve.

## Règles d'une fiche

- Un écran : la formule, quand elle est vraie, à quoi elle ressemble. Pas de cours, pas de démonstration.
- Hypothèses dans `\condition`, symboles et unités SI dans `\avec`.
- Une seule nature : formule, loi, théorème, propriété, définition ou méthode.
- L'identifiant d'une fiche ne change jamais.
- Une équivalence nomme son point, sous le signe.
- Convention des ondes : exp(+j(ωt − k·r)).
- Phrases écrites de neuf, dessins faits en TikZ : rien de recopié d'un livre ou d'un cours.
- Une aide par IA est permise : la dire, et vérifier.

## Exercices

`sheets/Exercices/`. Ton mordant, jamais méchant envers une personne. Chaque réponse fausse dit pourquoi elle l'est.

En proposant une modification, tu acceptes qu'elle soit publiée sous licence Apache 2.0.
