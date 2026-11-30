# Proposition pour Issue 125 historique CG à second membre nul

Statut : plan à valider par les humains. Exception déjà autorisée : le correctif 125 et ses tests sont préparés dans la PR 126 ; aucune fusion n’est autorisée.

[Issue 125](https://github.com/GRID4EARTH/healpix-resample/issues/125) — [PR 126 en brouillon](https://github.com/GRID4EARTH/healpix-resample/pull/126) — [Branche préparée](https://github.com/GRID4EARTH/healpix-resample/tree/fix/125-cg-zero-rhs-history)

**Modification préparée.** Dans `healpix_resample/psf.py`, le retour anticipé de `conjugate_gradient` construit `residual_norms` avec `b.new_zeros((1, *rs_old.shape))`. Cela conserve un résidu par bande et évite l’échec de reshape du solveur borné. L’itéré initial et le nombre d’itérations ne sont pas modifiés.

**Tests préparés.** `tests/test_psf_zero_rhs.py` contient 16 cas : float32/float64 ; CG sans batch, avec une et quatre lignes ; solveur borné avec une et quatre bandes, solution sur la borne basse ou à l’intérieur ; contrôle non nul comparé à la solution analytique d’un problème identité contraint. Assertions sur solution, dimensions, zéros, dtype, device et nombre d’itérations selon le chemin testé.

**État.** Commit `5821e807633afee621ffcd9f65e4ed91e3f7d737` publié sur la branche et PR 126 créée en brouillon vers main via l’interface GitHub. Syntaxe Python et `git diff --check` réussis. Pytest local est bloqué pendant la collecte par l’import de PyTorch (`DLL load failed while importing _C`) ; aucun succès d’exécution locale n’est revendiqué. La création de PR déclenche les workflows configurés pour les PR vers main. La CI du commit passe : 414 passed, 12 skipped, 6 deselected et 2 xfailed ; les 16 nouveaux cas sont tous exécutés et réussis. Les contrôles notebooks et documentation réussissent également. Le résultat rouge sur le parent reste à établir si ce critère est retenu en réunion. [Exécution des tests](https://github.com/GRID4EARTH/healpix-resample/actions/runs/46395033072).

**Prompt proposé**

> Finalise l’issue 125 sur la branche fix/125-cg-zero-rhs-history. Conserve le correctif limité à la forme de residual_norms dans le retour b_norm == 0 et les 16 cas de tests préparés. Dans un environnement PyTorch fonctionnel, exécute ces tests sur la base puis sur la branche ; constate les échecs de dimensions/crash sur la base sans changer les critères. Exécute ensuite tests/test_psf.py, tests/test_psf_clip.py et tests/test_psf_cg_transposes.py. Crée ou complète la PR en brouillon vers main avec les résultats réels. Propose séparément le report du même correctif sur production/2026-11-13 ; ne l’effectue qu’après décision humaine.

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
