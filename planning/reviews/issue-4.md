# Proposition pour Issue 4 indicateur de couverture

Statut : à valider par les humains avant implémentation.

[Issue 4](https://github.com/GRID4EARTH/healpix-resample/issues/4)

**Décision préalable indispensable.** Choisir une mesure précise : effectif, somme des poids non normalisés, fraction valide, nombre effectif d’échantillons, ou incertitude issue d’un modèle de bruit. Ces grandeurs ne sont pas interchangeables. Proposition initiale : diagnostics optionnels de couverture, sans score universel 0–1 et sans promesse d’incertitude statistique.

**Prompt proposé**

> Après approbation de la définition mathématique et des resamplers concernés, ajoute un diagnostic optionnel de couverture par cellule. Réutilise les effectifs de l’issue 63 et les fractions valides de PR 120 lorsque leur définition correspond, sans recomputation du voisinage. Définis les dimensions géométriques et par batch, les unités, le traitement des trous et des NaN, et le champ facultatif de résultat. Si le nombre effectif d’échantillons est choisi, calcule (sum(w))²/sum(w²) et précise les hypothèses sur les poids ; ne l’applique pas sans justification aux poids signés d’un interpolant cubique. Tests sur une observation, poids uniformes et concentrés, doublons, trous et masques différents par bande, avec référence manuelle ou dense. Vérifie que désactiver le diagnostic conserve l’API et les valeurs existantes. N’appelle pas ce diagnostic « probabilité de confiance ».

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
