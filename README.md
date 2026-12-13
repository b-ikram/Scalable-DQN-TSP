# Passage à l'échelle du DQN pour le TSP

**Sujet 1 - version véhicules**

L'objectif est d'étudier l'effet du nombre de villes sur la qualité des tournées et sur la taille des réseaux de neurones. Un véhicule part de la ville 0, visite chaque ville une fois et revient au départ. La distance totale doit être minimale.

## Méthodes comparées

## Méthodes comparées

| Méthode                 | Principe                                                                                                                 |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| DQN classique           | Réseau MLP, une sortie par ville, sans masquage.                                                                         |
| DQN masqué              | Même réseau ; seules les villes non visitées sont autorisées.                                                            |
| DQN masqué partagé      | Un petit réseau commun calcule un score par ville.                                                                       |
| DQN partagé géométrique | Scores partagés, caractéristiques géométriques et récompense guidée pendant l'entraînement. Utilise Double DQN à un pas. |
| Plus proche voisin      | Heuristique de référence : choisir la ville non visitée la plus proche                                                   |

Les cinq méthodes construisent directement leurs tournées, sans recherche locale ni correction après le test. Le modèle géométrique choisit initialement comme le plus proche voisin, puis apprend une correction de ses scores. Le potentiel glouton ne sert que pendant l'entraînement.

## Organisation du dépôt

```text
Projet_TSP_DQN/
├── README.md
├── requirements.txt
├── main.py                    # Entraînement et évaluation
├── figures.py                 # Graphiques à partir des CSV
├── tsp_dqn/
│   ├── config.py               # Graines et hyperparamètres
│   ├── environnement.py       # TSP et plus proche voisin
│   ├── agents.py              # Réseaux, replay, cibles DQN
│   ├── entrainement.py        # Boucles d'apprentissage
│   ├── experiences.py         # Protocole et métriques
│   └── visualisation.py       # Figures
├── notebooks/
│   └── Projet_TSP_DQN.ipynb     # Synthèse interactive
├── tests/
│   └── test_tsp.py
└── resultats/
    └── standard/              # Résultats et figures
```

## Installation

Python 3.11 ou 3.12 conseillé. Le projet fonctionne sur CPU et ne nécessite ni GPU ni jeu de données externe. Depuis la racine du dépôt :

```bash
python -m venv .venv
```

Sur macOS/Linux :

```bash
source .venv/bin/activate
```

Sur Windows (PowerShell) :

```powershell
.venv\Scripts\Activate.ps1
```

Puis :

```bash
python -m pip install -r requirements.txt
```

## Exécution

Vérifier l'environnement et les agents :

```bash
python -m unittest discover -s tests -v
```

Tester rapidement les quatre agents sur les trois tailles :

```bash
python main.py --mode rapide
```

Lancer les expériences complètes :

```bash
python main.py --mode standard
```

Le mode standard entraîne chaque agent pour 20 000, 35 000 et 60 000 interactions, respectivement sur 10, 20 et 50 villes (dépôt inclus), avec les graines 11, 23 et 37. Les instances de validation (24) et de test (100 par taille) sont fixées et distinctes. Le meilleur modèle est choisi sur la validation, jamais sur le test. Toutes les méthodes sont évaluées sur les mêmes cartes de test. Les résultats peuvent varier légèrement selon les versions de bibliothèques et la machine.

Les résultats sont écrits dans `resultats/<mode>/` : distances, taux de réussite, actions invalides, nombre de paramètres, temps, gains par rapport au plus proche voisin, journaux, instances, poids et figures. Pour régénérer les graphiques à partir des tableaux déjà exportés :

```bash
python figures.py --mode standard
```

## Notebook

Le fichier notebooks/Projet_TSP_DQN.ipynb est une version autonome et synthétique du même projet. Il regroupe le code des modules, l'entraînement, l'évaluation et les graphiques. Les cinq méthodes, les hyperparamètres et le protocole standard sont identiques à ceux du dépôt ; il ne s'agit pas d'une autre approche.

Le notebook peut être téléchargé seul et exécuté dans Google Colab ou dans VS Code (Python 3.11 ou 3.12 conseillé). Il installe les dépendances manquantes, puis entraîne les agents et génère les résultats lorsque toutes les cellules sont exécutées. Il ne nécessite aucun fichier local du dépôt. Les fichiers générés sont enregistrés dans resultats_notebook/, séparément des résultats de main.py

## Lecture des résultats

- Évaluation native : chaque agent utilise sa propre politique ; une tournée incomplète est un échec, sans distance finale.
- Évaluation avec masque commun : le DQN classique est également masqué au test, uniquement pour comparer la qualité des tournées sous la même contrainte. Il ne s'agit pas d'une méthode entraînée supplémentaire.
- Les barres d'erreur de distance correspondent aux écarts-types entre les graines. Le gain moyen sur le plus proche voisin est calculé instance par instance ; il est positif lorsque la tournée est plus courte.

Dans l'exécution standard fournie, le DQN géométrique obtient les meilleures distances moyennes sur les trois tailles et conserve 9 393 paramètres. Le masquage garantit des tournées faisables dans notre environnement. Le réseau partagé limite la croissance du nombre de paramètres. Le coût d'entraînement de la variante géométrique est plus élevé ; elle n'est pas nécessairement meilleure sur chaque instance.
