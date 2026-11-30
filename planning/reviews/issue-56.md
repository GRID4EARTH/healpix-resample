# Proposition pour Issue 56 cohérence des expériences scientifiques

Statut : à valider par les humains avant implémentation.

[Issue 56](https://github.com/GRID4EARTH/healpix-resample/issues/56)

**Décisions.** Fixer les conventions sigma/FWHM, le modèle terrestre, les amortissements et les critères d’arrêt des expériences. Obtenir les données et le texte de l’article dans leur version actuelle. Les résultats publiés ne doivent pas être remplacés sans recalcul.

**Prompt proposé**

> Réconcilie la checklist de l’issue 56 avec les notebooks et l’article actuels ; ne réimplémente pas les points déjà résolus. Après approbation des paramètres scientifiques, centralise les conversions FWHM/sigma du noyau exp(-2*d²/sigma_m²), les valeurs lam, les itérations et le modèle terrestre. Fais produire tableaux et figures par une seule chaîne explicite. Corrige le backend xarray seulement après vérification de son nom dans l’environnement verrouillé. Tests : largeur à mi-hauteur du noyau, paramètres effectivement transmis aux resamplers, exécution des cellules de préparation sans cache préalable et petit parcours synthétique reproductible. Ajoute un manifeste des données, versions et paramètres ; marque clairement les expériences exigeant des accès externes. Recalcule les tableaux/figures affectés dans l’environnement approuvé, puis produis les écarts et les corrections du texte. Ne conserve pas d’anciens chiffres comme s’ils provenaient de la nouvelle chaîne. Ne modifie pas les valeurs par défaut de la bibliothèque pour aligner artificiellement l’article.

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
