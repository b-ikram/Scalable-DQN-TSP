#import "@preview/clean-esi:0.1.0": *

#show: thesis.with(
  title: "Passer à l'échelle quand le nombre de nœuds augmente",
  authors: ("Noms des membres du groupe à compléter",),
  supervisor: none,
  co-supervisor: (),
  report-type: "Rapport de projet universitaire",
  institution: "École nationale Supérieure d'Informatique (ESI), Alger",
  option: "Apprentissage par renforcement",
  degree-type: "Projet universitaire en informatique",
  host-organization: "",
  promotion: "À compléter",
  defense-date: "À compléter",
  jury: (),
  logo: none,
)

#abstract-page-fr(
  abstract-content: [
    Ce projet étudie le passage à l'échelle de trois agents Deep Q-Network
    (DQN) pour un problème de tournée de véhicule dans le plan euclidien.
    Chaque véhicule part d'un dépôt, visite les clients et revient au dépôt.
    Les expériences portent sur 10, 20 et 50 clients, 100 cartes fixes par
    taille et trois graines d'entraînement. Les méthodes apprises sont un
    DQN MLP sans masque, un DQN dueling qui masque les clients déjà visités,
    et un DQN à attention sur les nœuds (GNN). Une heuristique du plus proche
    voisin sert de référence.

    Avec 25 épisodes par graine, le GNN termine toutes les tournées testées
    et obtient les meilleures distances parmi les agents appris. À 50 clients,
    sa distance moyenne est de 13,586, contre 26,648 pour le DQN dueling masqué
    et 487,090 pour le MLP, dont les épisodes inachevés reçoivent une pénalité.
    Le plus proche voisin reste meilleur, avec une distance moyenne de 7,052.
    Les résultats soutiennent l'hypothèse qu'une représentation à attention
    améliore la faisabilité et la robustesse par rapport aux agents DQN étudiés,
    mais ne montrent pas qu'elle surpasse une heuristique déterministe.
  ],
  keywords: (
    "Apprentissage par renforcement",
    "DQN",
    "TSP",
    "Tournée de véhicules",
    "GNN",
  ),
)

#table-of-contents()
#list-of-figures()
#list-of-tables()

#main-content[
  = Problématique et hypothèse testable <ch:problematique>

  Le problème du voyageur de commerce (TSP) est une tâche de décision
  séquentielle dont l'espace des tournées augmente de façon combinatoire
  avec le nombre de clients. Un DQN classique utilise une entrée et une tête
  de sortie propres à une taille de carte, et ne signale pas nécessairement
  quels clients ont déjà été visités. Nous cherchons à savoir si une
  représentation partagée par nœud aide à conserver des tournées valides et
  à limiter la dégradation des performances lorsque le nombre de clients
  augmente.

  *Hypothèse H1.* À budget d'entraînement égal (25 épisodes par graine), sur
  100 cartes fixes par taille, le DQN GNN à attention terminera au moins
  99 % des tournées à 50 clients et obtiendra une distance moyenne pénalisée
  inférieure à celle du DQN MLP sans masque et du DQN dueling masqué. Sa
  distance moyenne devrait également croître moins vite que celle du DQN
  dueling masqué entre 10 et 50 clients.

  La métrique principale est la distance totale de la tournée. Pour une
  tournée achevée, elle correspond à la somme des distances euclidiennes
  réellement parcourues, retour au dépôt inclus. Pour un épisode interrompu,
  le journal ajoute 10 unités par client non visité : ces valeurs sont des
  *distances pénalisées*, et non des longueurs de tournées valides. Nous
  rapportons donc séparément le taux de réussite.

  = Modélisation du problème en apprentissage par renforcement <ch:modelisation>

  - *État.* Chaque nœud (dépôt et clients) est décrit par cinq caractéristiques :
    coordonnées $(x, y)$, indicateur de visite, indicateur du dépôt et indicateur
    du nœud actuellement occupé. L'observation fournit aussi un masque binaire
    des clients encore disponibles.
  - *Action.* Choisir l'indice d'un client. Le dépôt n'est pas une action :
    le véhicule y retourne automatiquement après le dernier client. Choisir
    un client déjà visité est une action invalide et ne fait pas progresser
    la tournée.
  - *Récompense.* Un déplacement valide rapporte l'opposé de sa distance
    euclidienne ; le retour au dépôt est imputé à la dernière action. Une
    action invalide reçoit une pénalité de $-3$. La récompense négative de
    déplacement minimise directement la longueur de la tournée ; la pénalité
    apprend au MLP non masqué à éviter les choix répétés.
  - *Fin d'épisode.* L'épisode se termine après la visite de tous les clients
    et le retour au dépôt. Une limite de `3 × N` actions interrompt les
    épisodes qui ne progressent pas suffisamment.

  L'état contient les informations nécessaires pour identifier la position
  du véhicule et les clients restants. Le masque permet au modèle dueling
  d'exclure les actions impossibles ; l'absence de masque dans les deux autres
  méthodes permet de mesurer si leurs réseaux apprennent à éviter ces actions.

  = Organisation : planning et rôles proposés <ch:organisation>

  Le dépôt ne précise ni le nombre ni les noms des membres du groupe. Le
  planning ci-dessous est une proposition à adapter à l'effectif réel, et non
  un historique d'activités effectivement réalisées. Les rôles peuvent être
  regroupés si le groupe est plus petit.

  #figure(
    table(
      columns: (0.8fr, 3.8fr, 1.8fr),
      table.header([Jour], [Activités proposées], [Livrable]),
      [Lundi],
      [Cadrer le TSP véhicule, préciser H1 et les métriques, définir les graines et les cartes fixes],
      [Protocole validé],
      [Mardi],
      [Implémenter l'environnement Gymnasium, le générateur de cartes et les tests de reproductibilité],
      [Environnement et jeux de test],
      [Mercredi],
      [Implémenter les DQN, le GNN à attention et l'heuristique de référence],
      [Agents vérifiés],
      [Jeudi],
      [Lancer les entraînements CPU, vérifier les journaux et analyser les erreurs],
      [Checkpoints et résultats],
      [Vendredi],
      [Générer les figures, interpréter les résultats, rédiger et relire le rapport],
      [Rapport final],
    ),
    caption: [Planning de travail proposé sur une semaine.],
  ) <tab:planning>

  #figure(
    table(
      columns: (1.7fr, 4.7fr),
      table.header([Rôle proposé], [Responsabilités principales]),
      [Modélisation RL],
      [État, actions, récompenses, terminaison et protocole d'évaluation],
      [DQN],
      [Buffer de rejeu, réseau cible, exploration et entraînement des agents],
      [GNN et baseline],
      [Architecture à attention, heuristique du plus proche voisin et comparaison],
      [Expériences et reproductibilité],
      [Graines, cartes fixes, journaux, checkpoints et contrôles CPU],
      [Analyse et rédaction],
      [Tableaux, figures, interprétation, limites et relecture],
    ),
    caption: [Répartition de rôles suggérée ; les noms sont à attribuer par le groupe.],
  ) <tab:roles>

  = Choix techniques et protocole expérimental <ch:techniques>

  L'environnement personnalisé respecte l'API Gymnasium et calcule les
  distances euclidiennes avec NumPy. Les réseaux et l'optimisation sont
  implémentés en PyTorch et configurés pour le CPU.

  #figure(
    table(
      columns: (1.7fr, 4.7fr),
      table.header([Variante], [Architecture et gestion des actions]),
      [DQN MLP],
      [MLP à deux couches cachées de 64 neurones, sortie de taille $N$, sans masque],
      [DQN dueling masqué],
      [Tronc MLP de 64 neurones, têtes valeur/avantage ; masque des clients visités à la sélection et dans la cible],
      [DQN GNN attention],
      [Projection partagée de 32 dimensions, deux blocs d'attention à quatre têtes, score partagé par client],
      [Plus proche voisin],
      [Référence déterministe : choisir le client non visité le plus proche puis retourner au dépôt],
    ),
    caption: [Méthodes comparées dans le benchmark.],
  ) <tab:methodes>

  Les agents utilisent un buffer de rejeu de 5 000 transitions, des lots de
  32, Adam avec un taux d'apprentissage de $0.001$, un facteur d'actualisation
  $gamma = 0.99$ et un réseau cible synchronisé toutes les 100 mises à jour.
  L'apprentissage commence après 64 transitions. L'exploration décroît
  linéairement de $epsilon = 1.00$ à $epsilon = 0.05$ sur 25 épisodes. Les
  paramètres sont communs aux variantes, sauf la largeur adaptée au GNN.

  Les graines d'entraînement sont 42, 123 et 2024. Les cartes de test sont
  générées une seule fois par taille avec une graine fixe et sont partagées
  entre méthodes et graines. Chaque agent est entraîné séparément pour chaque
  taille. La propriété évaluée du GNN est donc la compatibilité architecturale
  avec différents nombres de nœuds, et non le transfert zéro-shot d'un modèle
  entraîné à 10 clients vers 50 clients.

  = Expériences et résultats <ch:resultats>

  Le benchmark couvre 3 graines d'entraînement, 25 épisodes par graine et
  taille, ainsi que 100 cartes de test par taille. Chaque agent dispose donc
  de 300 évaluations par taille. L'heuristique étant déterministe, les résultats
  d'une même carte se répètent d'une graine à l'autre. L'écart-type rapporté
  est celui des évaluations enregistrées.

  #figure(
    table(
      columns: (1.8fr, 0.7fr, 1.2fr, 0.9fr, 0.8fr),
      table.header(
        [Méthode],
        [Clients],
        [Distance moyenne],
        [Écart-type],
        [Réussite],
      ),
      [Plus proche voisin], [10], [3,351], [0,471], [100 %],
      [DQN GNN attention], [10], [4,672], [0,860], [100 %],
      [DQN dueling masqué], [10], [5,813], [0,899], [100 %],
      [DQN MLP], [10], [56,040], [19,017], [2,3 %],
      [Plus proche voisin], [20], [4,585], [0,567], [100 %],
      [DQN GNN attention], [20], [6,960], [1,805], [100 %],
      [DQN dueling masqué], [20], [10,788], [1,283], [100 %],
      [DQN MLP], [20], [158,341], [17,307], [0 %],
      [Plus proche voisin], [50], [7,052], [0,558], [100 %],
      [DQN GNN attention], [50], [13,586], [4,285], [100 %],
      [DQN dueling masqué], [50], [26,648], [1,991], [100 %],
      [DQN MLP], [50], [487,090], [4,818], [0 %],
    ),
    caption: [Distance moyenne des tournées et taux de réussite. Les distances du MLP sont pénalisées pour les épisodes inachevés.],
  ) <tab:resultats>

  *Interprétation de la métrique.* La distance des tournées achevées est la
  longueur physique totale, retour au dépôt inclus. Pour le MLP, les épisodes
  inachevés incluent une pénalité de 10 unités par client non visité ; sa
  distance moyenne ne constitue donc pas une longueur de tournée valide.

  #figure(
    image("distances_moyennes.png", width: 100%),
    caption: [Distance moyenne et écart-type selon le nombre de clients.],
  ) <fig:distances>

  #figure(
    image("apprentissage.png", width: 100%),
    caption: [Évolution de la distance d'entraînement au fil des épisodes.],
  ) <fig:apprentissage>

  La distance moyenne du GNN est inférieure à celle du DQN dueling masqué de
  19,6 % à 10 clients, de 35,5 % à 20 clients et de 49,0 % à 50 clients. Par
  rapport au plus proche voisin, le GNN reste plus long de 39,4 %, 51,8 % et
  92,6 % respectivement.

  Entre 10 et 50 clients, la distance moyenne du GNN est multipliée par 2,91,
  contre 4,58 pour le DQN dueling masqué. Cela suggère une meilleure robustesse
  à la croissance de l'instance, sans démontrer que le GNN est optimal ni
  supérieur à une heuristique simple.

  Le MLP non masqué n'a terminé que 7 des 300 évaluations à 10 clients et
  aucune à 20 ou 50 clients. Le nombre moyen d'actions invalides par carte est
  respectivement de 24,9, 55,6 et 148,6. À 50 clients, les distances moyennes
  du GNN par graine sont 8,03 (graine 42), 17,13 (123) et 15,60 (2024), ce qui
  révèle une variabilité importante que la moyenne globale masque.

  = Analyse et limites <ch:analyse>

  *H1 est validée pour le budget et les instances testés.* À 50 clients, le
  GNN achève 100 % des cartes, contre 0 % pour le MLP, et atteint une distance
  moyenne pénalisée de 13,586, contre 26,648 pour le DQN dueling masqué. Il
  termine également davantage de tournées que le MLP à 10 et 20 clients ; sa
  distance moyenne augmente moins vite que celle du dueling masqué. Les
  critères définis par H1 sont ainsi atteints.

  Cette validation ne signifie pas que le GNN bat la référence classique :
  le plus proche voisin obtient les plus courtes distances à toutes les
  tailles (3,351, 4,585 et 7,052). Le GNN améliore la faisabilité et les
  distances par rapport aux autres agents appris, mais il n'apprend pas encore
  des tournées aussi courtes que cette baseline avec le budget utilisé.

  Principaux cas d'échec et limites :

  + *Actions répétées du MLP.* Sans masque, la sélection peut choisir plusieurs
    fois un client déjà desservi. La pénalité n'a pas suffi à corriger ce
    comportement en 25 épisodes ; l'arrêt après `3 × N` actions explique les
    échecs et déclenche la pénalité des clients non visités.
  + *Écart à la baseline.* Même le meilleur agent appris est nettement moins
    performant que le plus proche voisin, surtout à 50 clients. Le benchmark
    mesure la faisabilité et la comparaison de ces implémentations, pas la
    résolution optimale du TSP.
  + *Variabilité du GNN.* À 50 clients, les résultats diffèrent selon la graine
    de 8,03 à 17,13. Trois graines ne suffisent pas à caractériser précisément
    cette dispersion.
  + *Budget limité.* Vingt-cinq épisodes, un petit réseau et un buffer modéré
    peuvent sous-entraîner les agents. Les courbes ne démontrent pas une
    convergence.
  + *Généralisation non testée.* Chaque taille dispose d'un modèle entraîné
    séparément. La compatibilité de l'architecture GNN avec différentes tailles
    ne démontre pas le transfert vers une taille jamais vue à l'entraînement.
  + *Statistiques et périmètre.* Les moyennes et écarts-types sont descriptifs ;
    aucun intervalle de confiance ni test de significativité n'a été calculé.
    L'expérience porte sur des coordonnées uniformes dans $[0, 1]^2$, un seul
    véhicule et une tournée, sans fenêtres de temps, demande, capacité ni flotte.

  = Conclusion et perspectives <ch:conclusion>

  Le choix de représentation compte autant que le mécanisme de valeur. Le MLP
  à sorties fixes sans masque échoue à éviter les visites répétées, tandis que
  le dueling masqué et surtout le GNN produisent des tournées valides dans ce
  benchmark. Le GNN semble mieux résister à l'augmentation du nombre de clients,
  mais ne surpasse pas le plus proche voisin avec le budget disponible.

  Avec plus de temps, il faudrait augmenter le nombre d'épisodes et de graines,
  ajuster les hyperparamètres sur un jeu de validation distinct, rapporter des
  intervalles de confiance et le temps CPU, puis comparer à des heuristiques
  plus fortes. Une expérience dédiée devrait entraîner un GNN sur plusieurs
  tailles et tester une taille laissée de côté afin de mesurer le transfert.
  Enfin, il serait préférable de rapporter séparément la validité des tournées
  et leur longueur physique, sans mêler les pénalités d'incomplétude à la
  distance parcourue.
]
