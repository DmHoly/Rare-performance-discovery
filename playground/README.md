# RPD V6 Playground — laboratoire interactif

**Windows :** double-cliquer sur [launch.bat](../launch.bat) à la racine. Le navigateur ouvre directement le laboratoire `/lab`. Python 3.12 recommandé.

Démarrage manuel depuis la racine du dépôt (Python 3.11–3.13) :

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell : .venv\Scripts\Activate.ps1
python -m pip install -r playground/requirements.txt
python -m uvicorn playground.app:app --host 127.0.0.1 --port 8000
```

Ouvrir http://127.0.0.1:8000 ; documentation REST sur http://127.0.0.1:8000/docs. Sans CDN ni compte externe. Le serveur est prévu pour une utilisation locale, pas pour un déploiement public (pas d'authentification, sessions en mémoire, limite de 12). Ne pas exposer sur Internet sans protection.

## Utilisation

1. Choisir une graine (200–231 : mondes du benchmark de développement ; par exemple 500 : nouveau monde) et initialiser 20 splits DOE / 80 wafers.
2. Inspecter le wafer de référence GP, ses 50 devices, le héros, ses 10 métriques et la moyenne estimée du wafer. Les 40 autres devices ont uniquement une mesure de performance.
3. Préparer un split hybride (1 RPD + 3 BO) ou BO seul (4 BO). Comparer les déplacements de métriques et les paramètres de fabrication; modifier les valeurs si souhaité. Le serveur vérifie deux paramètres maximum modifiés par rapport à l'ancre, et la norme du déplacement. Une recette modifiée perd son gain prédit original.
4. Fabriquer : quatre nouveaux wafers sont simulés; un BO indépendant reçoit également quatre wafers. Les deux politiques utilisent le même DOE, même monde et mêmes graines exogènes par position. Le modèle apprend uniquement des mesures observées. Le mode automatique enchaîne cinq splits maximum par clic.
5. Examiner les wafers dans le journal, comparer les courbes par split et exporter les trajectoires CSV. Les scores confirmés rétrospectifs utilisent une banque virtuelle séparée et ne sont pas utilisés pour proposer. Un opérateur qui les consulte pour éditer manuellement bénéficie toutefois d'information privilégiée.

Le code reproduit la règle de proposition V6 (ridge + Nyström RBF), avec la même métrologie que le benchmark, mais conserve les positions des devices et expose des modifications manuelles. La confirmation virtuelle n'est pas une mesure accessible en usine. Un monde interactif ne remplace pas le benchmark apparié de 32 mondes. Le score est synthétique, pas EQE. Les sessions disparaissent au redémarrage; export CSV des trajectoires uniquement, pas de persistance de la campagne ni reprise depuis CSV.

## API

- POST /api/sessions : {"seed":200}
- GET /api/sessions/{id} : état, référence, historique
- POST /api/sessions/{id}/propose : {"method":"hybrid"} ou {"method":"BO"}
- POST /api/sessions/{id}/fabricate : {} pour valider les propositions, ou {"recipes":[...]} pour quatre vecteurs de 24 paramètres
- GET /api/sessions/{id}/wafer/{i} : performances, mesures et recette (indices zéro-based)
- GET /api/sessions/{id}/export : trajectoires CSV

[Présentation V6](../docs/RPD_V6.html) · [Protocole](../docs/v6_gp_campaign.md)

## Docker (optionnel)
Depuis la racine du dépôt :

```bash
docker build -f playground/Dockerfile -t rpd-playground .
docker run --rm -p 127.0.0.1:8000:8000 rpd-playground
```

## Tests locaux
Installer pytest via `python -m pip install pytest` dans l'environnement de test. Voir [tests/README.md](../tests/README.md).
`python -m pytest -q tests/test_benchmark_playground.py` vérifie le cycle DOE → proposition → fabrication, la validation des recettes, l'inspection, l'export et l'égalité de deux BO initialisés identiquement.

## Mode jeu R&D : /lab

Ouvrir http://127.0.0.1:8000/lab sur le même serveur. Choisir 0, 20 ou 80 wafers DOE, puis fabriquer, mesurer électriquement (50 devices), caractériser physiquement (10 devices ciblés × 10 métriques), entraîner explicitement et proposer 4 recettes RPD/BO/hybrides ou manuelles. Les mesures sont révélées à la demande, sans accès à la vérité du simulateur; elles sont reproductibles et une mesure répétée ne change pas la donnée. Les modèles sont invalidés par les nouvelles mesures. Les R²/RMSE proviennent d'une séparation par wafer, puis les modèles sont réentraînés sur toutes les données disponibles. Au moins 12 wafers électriques pour BO, 12 physiques pour RPD. Les courbes montrent les records observés, non confirmés. Ce mode libre utilise une variante interactive (GP scikit-learn à noyau fixe, classement RPD sur le modèle entraîné complet, diversification simple) et n'est pas le benchmark V6 archivé. Le mode historique reste accessible à /. Les sessions restent en mémoire, huit campagnes maximum; pas de persistance ni d'authentification. Tests : python -m pytest -q tests/test_lab.py.
