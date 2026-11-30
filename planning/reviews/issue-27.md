# Proposition pour Issue 27 évolution compatible de l’API

Statut : à valider par les humains avant implémentation.

[Issue 27](https://github.com/GRID4EARTH/healpix-resample/issues/27)

**Décision.** Choisir les noms canoniques et la prise en charge de Grid avant implémentation. Les noms historiques sont conservés. Proposition de conflit : deux arguments équivalents sont acceptés ; deux valeurs incompatibles lèvent ValueError.

**Prompt proposé**

> Implémente seulement les alias approuvés dans l’issue 27, après inventaire des signatures actuelles et des capacités de healpix-geo.Grid. Conserve les paramètres historiques, les appels positionnels et les défauts. Centralise la résolution des alias avec une sentinelle distinguant argument absent et valeur par défaut ; applique la politique de conflits validée. Si grid est accepté, traduis-le explicitement vers niveau, ordre et modèle terrestre sans réinterprétation silencieuse. Ne déprécie pas les noms historiques sans calendrier approuvé. Tests : ancien appel et nouvel alias donnent les mêmes identifiants et valeurs ; valeurs équivalentes simultanées, conflits, appels positionnels, Grid sphérique/WGS84 et rayon personnalisé. Mets à jour les exemples tout en gardant au moins un test de l’API historique. N’ajoute pas de métrique géodésique si son calcul n’est pas implémenté.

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
