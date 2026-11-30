# Proposition pour Issue 114 Clough Tocher au méridien zéro

Statut : à valider par les humains avant implémentation.

[Issue 114](https://github.com/GRID4EARTH/healpix-resample/issues/114)

**Décision.** Obtenir un petit extrait reproductible du cas pangeo-fish si le synthétique ne suffit pas. Le signalement ne prouve pas encore une erreur de convention de longitude ; une interpolation cubique peut aussi produire des dépassements.

**Prompt proposé**

> Construis une reproduction minimale du défaut de l’issue 114. Dans tests/test_clough_tocher.py, compare le même nuage et champ avec longitudes exprimées dans [-180,180] et [0,360], puis déplace le patch de part et d’autre de zéro et de l’antiméridien. Vérifie les identifiants, la localisation des triangles, le masque et les valeurs après correspondance des cellules. Ajoute des champs constant et affine dans le plan de projection, ainsi qu’un cas du signalement si disponible. Identifie si le défaut vient des candidats HEALPix, de la projection, de la triangulation ou d’un dépassement cubique attendu. Corrige uniquement la cause reproduite. N’ajoute pas de clamp ni de remplacement bilinéaire global : ils changeraient le contrat d’interpolation. Si aucun défaut du code n’est reproduit, fournis le diagnostic et les données manquantes sans introduire un correctif hypothétique.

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
