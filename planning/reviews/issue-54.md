# Proposition pour Issue 54 contrats du découpage et de GroupBy

Statut : à valider par les humains avant implémentation.

[Issue 54](https://github.com/GRID4EARTH/healpix-resample/issues/54)

Deux tests restent marqués xfail strict sur main : réassemblage PSF et GroupBy avec out_cell_ids. Le cas bicubique est déjà corrigé. Le test GroupBy actuel attend que out_cell_ids soit ignoré ; ajouter son support est une évolution distincte à coordonner avec 63.

**Prompt proposé**

> Traite séparément les deux échecs restants de l’issue 54. Pour GroupBy, conserve le contrat approuvé : corrige l’accès à xyz_samples non initialisé et teste explicitement l’absence d’effet de out_cell_ids si ce contrat est retenu ; ne transforme pas silencieusement l’argument en filtrage. Pour le PSF par sous-domaines, mesure l’effet de la marge, du support des opérateurs, du seuil et des conditions de bord sur les cellules intérieures et de bord. Un solveur global et des résolutions locales ne sont pas nécessairement équivalents : ne force pas un test d’égalité sans contrat scientifique justifié. Corrige les cellules orphelines ou les NaN indus seulement s’ils sont reproduits, puis écris un test qui vérifie le contrat de précision approuvé sur les cellules réellement couvertes. Retire chaque xfail uniquement lorsque sa cause et son contrat sont résolus. Ne touche pas aux tolérances pour seulement rendre la suite verte.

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
