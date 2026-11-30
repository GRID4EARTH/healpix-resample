# Proposition pour Issue 119 cellules sans données valides

Statut : à valider par les humains avant implémentation.

[Issue 119](https://github.com/GRID4EARTH/healpix-resample/issues/119) — liée à PR 120.

**Décision.** Le seuil `min_valid_weight=0.5` modifie les sorties par défaut. Valider ce choix, et le fait qu’un seuil nul masque tout de même les cellules sans poids valide.

**Prompt proposé**

> Traite l’issue 119 dans la PR 120 existante, sans créer une seconde implémentation. Calcule par ligne la fraction de poids valide avec les mêmes opérateurs que le champ de référence. Masque après résolution les cellules sous le seuil approuvé et celles sans poids valide ; exclue-les des compteurs de bornage. Ajoute ou complète les tests : bloc NaN, NaN isolés, ligne entièrement NaN, batch mixte, seuils 0/0.3/0.5/1, float32/64, out_cell_ids et remplissage des cellules demandées. Compare le masque à un calcul dense indépendant. Les entrées entièrement valides doivent conserver leurs résultats. Documente que le masquage seul ne supprime pas le biais dans les cellules conservées ; renvoie à l’issue 122 et à la PR 123.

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
