# Proposition pour Issue 63 statistiques et effectifs par cellule

Statut : à valider par les humains avant implémentation.

[Issue 63](https://github.com/GRID4EARTH/healpix-resample/issues/63)

**Proposition à valider.** Ajouter `var` et `std` avec correction 0 par défaut, et un champ facultatif d’effectifs à ResampleResults, sans déplacer les champs existants. Choisir explicitement si les NaN sont propagés ou ignorés ; la proposition initiale est de conserver leur propagation et d’exposer les effectifs géométriques, sans les appeler effectifs valides. Le support de cellules imposées reste séparé.

**Prompt proposé**

> Après validation des conventions statistiques, étends GroupByResampler avec var et std. Utilise un calcul stable de dispersion autour de la moyenne, avec correction approuvée et traitement explicite des cellules où n <= correction. Expose les effectifs par cellule dans un champ facultatif ajouté en fin de ResampleResults ; préserve les réductions, types et formes existants. Documente si les effectifs comptent la géométrie ou les seules valeurs valides et leur dimension en batch. Compare à NumPy avec les mêmes conventions sur cellules à 0/1/plusieurs échantillons, données constantes, grands offsets avec faible dispersion, NaN, batches, entrées NumPy/Torch et float32/64. Vérifie les types entiers des effectifs et l’absence de régression des réductions actuelles. Coordonne avec l’issue 54 ; n’implémente pas out_cell_ids sans décision distincte.

## Cadre d’exécution après validation

À joindre à chaque prompt après validation humaine :

> Travaille sur GRID4EARTH/healpix-resample. Lis les instructions du dépôt et actualise l’issue, les discussions et les PR liées. Utilise une branche dédiée depuis la base approuvée. Applique uniquement les décisions validées ci-dessous. Conserve l’API et les valeurs par défaut sauf exception explicitement approuvée. Pour toute décision restante, présente les options sans implémenter arbitrairement un changement de contrat. Ajoute les tests approuvés, montre que le test de régression échoue sur la base lorsque c’est applicable, puis qu’il passe avec la correction. Exécute les tests ciblés et la suite pertinente dans l’environnement du dépôt. Ne remplace pas une assertion par un skip et ne relâche pas une tolérance pour masquer une régression. Prépare une PR en brouillon décrivant le comportement, la validation réelle et les limites. Ne fusionne pas et ne ferme pas manuellement d’issue.

Les résultats attendus ci-dessous sont des **critères proposés**, pas des résultats déjà obtenus. Les données synthétiques doivent être déterministes, petites et indépendantes de téléchargements réseau.

## Décision de revue

- [ ] Comportement attendu et périmètre approuvés
- [ ] Modifications proposées approuvées
- [ ] Tests et critères de réussite approuvés
- [ ] Compatibilité et dépendances approuvées
- [ ] Décisions fonctionnelles restantes résolues

Responsable : à désigner. Décision : approuver, amender ou reporter.
