# Proposition pour Issue 122 biais autour des données manquantes

Statut : à valider par les humains avant implémentation.

[Issue 122](https://github.com/GRID4EARTH/healpix-resample/issues/122) — liée à PR 123, dépend de PR 120.

**Décision.** Accepter le solveur masqué, la conservation sur les cellules réellement retournées et la limite d’équivalence avec un resampler reconstruit sans NaN lorsque `lam>0`.

**Prompt proposé**

> Résous l’issue 122 via la PR 123 existante après la base de PR 120. Les échantillons NaN doivent avoir un poids nul dans le second membre et l’opérateur du CG ; renormalise le champ de référence par la couverture valide. Applique le même masque au solveur borné, à la correction conservative et au préconditionneur Jacobi. Préserve le chemin sans NaN. Valide le résultat contre des équations denses sur un champ rugueux bruité et plusieurs masques, puis contre un champ lisse connu près de trous et de frontières. Ajoute les batches à masques différents. Ne prétends pas à une égalité générale avec une reconstruction de géométrie sans NaN pour lam>0 ; documente les différences de normalisation et de régularisation approuvées. Réutilise les tests et modifications de PR 123 au lieu de les dupliquer.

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
