# Proposition pour Issue 64 modèle terrestre du remappage conservatif

Statut : à valider par les humains avant implémentation.

[Issue 64](https://github.com/GRID4EARTH/healpix-resample/issues/64)

**Décision.** Ajouter une option WGS84 avec défaut sphérique inchangé. Le changement du modèle par défaut est hors de cette proposition. Confirmer la convention de latitude authalique utilisée par healpix-geo et les unités des aires exposées.

**Prompt proposé**

> Ajoute à OverlapConservativeResampler une option explicite de modèle terrestre cohérente avec healpix-geo, en conservant le comportement sphérique par défaut. Remplace la transformation latitude vers sin(latitude) par la transformation authalique appropriée au modèle choisi, ainsi que l’appel de conversion de coordonnées qui impose aujourd’hui sphere. Utilise la même transformation pour la géométrie source et les cellules cibles ; ne change pas seulement le libellé. Définis les aires et normalisations dans les unités approuvées, y compris le rayon authalique si conversion en mètres carrés. Tests : identité d’un champ constant, conservation des intégrales, couverture totale et partielle, hautes latitudes, équateur et franchissement de l’antiméridien. Compare les cellules WGS84 aux conversions healpix-geo et les aires à une référence indépendante. Les sorties sphériques existantes restent inchangées dans leur tolérance actuelle. Documente explicitement le modèle des cell_ids.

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
