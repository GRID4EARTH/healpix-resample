# Proposition pour Issue 94 stabilité du PSF en suréchantillonnage

Statut : à valider par les humains avant implémentation.

[Issue 94](https://github.com/GRID4EARTH/healpix-resample/issues/94)

**Proposition compatible.** Préserver `lam=0` et la résolution actuelle ; ajouter une détection prudente et une documentation. Le nombre de cellules supérieur au nombre d’échantillons est un indicateur de risque, pas une preuve suffisante de divergence.

**Prompt proposé**

> Reproduis le cas synthétique de l’issue 94 dans un test déterministe et documente pourquoi un problème PSF sous-déterminé sans amortissement peut diverger. Implémente uniquement la politique approuvée : avertissement ciblé si le problème est potentiellement sous-déterminé avec lam=0 et sans bornage, sans changer automatiquement lam ni les valeurs retournées. Définis et teste le déclencheur exact ; n’affirme pas détecter tous les problèmes de conditionnement. Ajoute un contrôle avec un jeu bien échantillonné, un test de l’avertissement, et des cas stabilisés par lam>0 ou par bornage, avec vérification des valeurs finies et des bornes lorsqu’elles sont demandées. Sépare les critères analytiques de la simple conformité à une ancienne sortie. Toute nouvelle valeur par défaut de lam ou stratégie automatique doit faire l’objet d’une décision et d’un changement distincts.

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
