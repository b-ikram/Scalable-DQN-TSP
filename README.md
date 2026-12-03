# Passer à l'échelle quand le nombre de nœuds augmente
## Version véhicules : TSP et tournées de livraison

Ce dépôt compare trois variantes de Deep Q-Network pour une tournée de véhicule
dans un plan euclidien. Un véhicule part d'un dépôt, visite chacun des clients
exactement une fois, puis revient au dépôt. Le coût est la distance totale
parcourue.

Les cartes comprennent 10, 20 ou 50 clients, en plus du dépôt. Les méthodes
comparées sont :

| Méthode | Description |
| --- | --- |
| DQN MLP | MLP à taille fixe, sans masque d'actions |
| DQN dueling masqué | MLP dueling avec masquage des clients déjà visités |
| DQN GNN attention | Réseau de neurones sur graphe à poids partagés, indépendant du nombre de clients |
| Plus proche voisin | Heuristique déterministe de référence |

Le code utilise PyTorch sur CPU, un réseau compact, un buffer de rejeu borné et
des jeux de test fixes. Les paramètres par défaut (25 épisodes par combinaison,
3 graines et 100 cartes par taille) visent un benchmark de moins de 15 à
20 minutes sur un ordinateur portable courant. Le temps réel dépend du CPU ;
réduire `--episodes` ou `--maps` permet une vérification rapide.

## Installation

Python 3.10 ou plus récent est recommandé.

```powershell
cd dqn-vehicle-scaling
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproduction complète

À exécuter depuis la racine du dépôt :

```powershell
python scripts/generate_datasets.py
python scripts/train_all.py
python scripts/generate_report_assets.py
```

Les graines globales (Python, NumPy et PyTorch), les graines Gymnasium de chaque
épisode et celles des cartes de test sont fixées. Le script de génération
produit 100 cartes indépendantes par taille, enregistrées dans
`results/datasets/test_maps_n{N}.npz`. Ces fichiers sont partagés par toutes les
méthodes et graines pour permettre une comparaison appariée.

### Options utiles

```powershell
python scripts/generate_datasets.py --maps 100 --seed 2025
python scripts/train_all.py --episodes 25 --seeds 42 123 2024 --city-counts 10 20 50
python scripts/generate_report_assets.py
```

Pour un essai rapide, générer par exemple 5 cartes et utiliser
`--episodes 2 --seeds 42 --city-counts 10`. Le script de rapport affiche les
distances obtenues sur les cartes fournies.

## Environnement et modèles

L'observation est un dictionnaire avec les attributs des nœuds (coordonnées,
indicateur de visite, indicateur de dépôt et position actuelle) et un masque
binaire des clients encore disponibles. Une action désigne un client. Une
action invalide (client déjà visité) reçoit une pénalité et ne modifie pas la
tournée. Une limite de pas évite les épisodes infinis. L'épisode se termine
normalement après la visite de tous les clients et l'ajout du trajet de retour.

Le DQN dueling applique le masque lors du choix d'action et du calcul de la
cible. Le MLP vanilla et le GNN n'appliquent pas de masque : ils doivent donc
apprendre à éviter les actions invalides grâce à la pénalité. Le GNN encode
chaque carte par attention entre nœuds et partage ses paramètres quel que soit
le nombre de clients.

## Résultats

- `results/models/` : poids et métadonnées des modèles entraînés.
- `results/logs/entrainement.csv` : métriques par épisode.
- `results/logs/evaluation.csv` : évaluations par modèle, graine et carte fixe,
  incluant la référence « Plus proche voisin ».
- `results/report_assets/` : figures PNG et tableaux Markdown/CSV en français.

Les distances des tournées inachevées reçoivent une pénalité de 10 unités par
client restant ; le taux de réussite est également fourni afin de distinguer
les solutions valides des épisodes interrompus.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Les tests vérifient la reproductibilité, le calcul d'une tournée fermée,
les actions invalides, les tailles de sortie des modèles et l'heuristique.

## Additional baseline DQN implementation

A separate, tested fixed-size DQN and action-masked DQN comparison is available in [baseline_dqn_project](baseline_dqn_project/README.md). It includes a Gymnasium TSP environment, Nearest Neighbor reference, fixed-seed experiments, tests, and generated results. Run its commands from that folder.
