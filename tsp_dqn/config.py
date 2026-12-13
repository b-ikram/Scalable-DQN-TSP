from dataclasses import dataclass
from pathlib import Path
import torch

RACINE = Path(__file__).resolve().parents[1]
TAILLES = [10, 20, 50]
DEVICE = torch.device("cpu")
PARAMS = dict(gamma=1.0, lr=5e-4, tau=0.01, batch=64, capacity=30000,
              warmup=500, learn_every=4, eps_min=0.05)
GEOM = "DQN partagé géométrique"
PPV = "Plus proche voisin"
METHODES = {
    "DQN classique": (False, False),
    "DQN masqué": (True, False),
    "DQN masqué partagé": (True, True),
    GEOM: (True, True),
}
NOMS = [*METHODES, PPV]
COULEURS = dict(zip(NOMS, ["#64748b", "#2563a8", "#15806b", "#be185d", "#d97706"]))

@dataclass
class Configuration:
    mode: str = "standard"

    def __post_init__(self):
        if self.mode not in {"rapide", "standard"}:
            raise ValueError("Choisir rapide ou standard.")
        rapide = self.mode == "rapide"
        self.graines = [11] if rapide else [11, 23, 37]
        self.budgets = dict(zip(TAILLES, [1200, 2000, 3500] if rapide else [20000, 35000, 60000]))
        self.n_test = 12 if rapide else 100
        self.n_validation = 6 if rapide else 24
        self.sortie = RACINE / "resultats" / self.mode
