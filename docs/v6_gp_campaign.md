# RPD V6 — Réponse physique non linéaire

Diagnostic et campagne de développement (32 graines 200–231, 20 splits DOE de 4 wafers puis 50 splits de 4 wafers). Données synthétiques, aucune donnée industrielle. Le nouveau RPD choisit un wafer déjà fabriqué par moyenne postérieure GP, mesure son meilleur device, apprend recette → physique par ridge standardisée, génère 276 modifications de deux paramètres (norme max 0,5) orientées vers l'écart héros–wafer, puis classe les propositions par réponse RBF approchée Nyström (128 composantes, gamma 0,05, ridge alpha 3), entraînée sur les autres wafers. Un candidat RPD + trois candidats BO par split; aucune valeur de confirmation n'entre dans les décisions. Métrologie : 100 mesures par wafer, meilleur device + un autre parmi le top 5, deux faibles et six intermédiaires; pondération inverse.

| Indicateur | BO archivé | Hybride GP |
|---|---:|---:|
| Médiane au split 0 | 0.690261 | 0.690261 |
| Médiane au split 50 | 0.740519 | 0.744831 |
| P98 au split 50 | 1.147253 | 1.151176 |
| Premier passage de la trajectoire moyenne à +5 % | 14 | 11 |
| Propositions RPD améliorant la référence | — | 84.06 % |
| Propositions RPD battant le record | — | 12.75 % |
| Splits avec nouveau record (toutes propositions) | 12,81 % | 17.25 % |

Le gain de 3 splits (12 wafers) représente 21,4 % de splits post-DOE en moins, pas 21,4 % de la campagne totale. La métrique principale est l'archive rétrospective de médiane confirmée par 128 wafers virtuels; le P98 est celui de la recette sélectionnée pour sa médiane. Le BO est celui de l'archive V5, pas une nouvelle exécution. Le modèle Nyström est une régression à noyau approchée (moyenne prédictive), pas un GP probabiliste calibré. La sélection des hyperparamètres et des variantes sur ces mêmes mondes exclut une conclusion confirmatoire. Répliquer sur de nouvelles graines et comparer à BO renforcé et à un contrôle physique sans héros.

## Reproduire
Depuis benchmarks : `python rpd_gp_campaign.py --start 200 --seeds 32 --steps 50 --workers 4 --out rpd_gp_campaign_final.csv` (numpy, scipy, pandas, scikit-learn). Le CSV archivé contient 1 632 lignes. Les trois scripts importés sont archivés avec le code. Voir [présentation V6](RPD_V6.html), [trajectoires](../benchmarks/rpd_gp_trajectories.csv), [données par campagne](../benchmarks/rpd_gp_campaign_final.csv).

## Cheminement des diagnostics
- [Modèle recette → physique et RF](../benchmarks/rpd_model_diagnostic.csv) : régression linéaire plus précise que RF sur les déplacements locaux dans ce simulateur.
- [Comparaison des processus gaussiens](../benchmarks/rpd_gp_diagnostic.csv) : GP Matérn et mixte proches du linéaire, sans le dépasser.
- [Réponse physique → performance](../benchmarks/rpd_response_diagnostic.csv) : la régression à noyau Nyström améliore fortement le classement des propositions isolées par rapport à RF. L'évaluation de propositions isolées ne préjuge pas de la convergence d'une campagne complète.
- Héros unique, filtrage physique et double RF : scripts exploratoires conservés dans benchmarks; aucun de ces essais n'avait démontré un avantage durable sur BO. L'ensemble des CSV historiques de ces trois variantes n'est pas inclus dans ce commit.
