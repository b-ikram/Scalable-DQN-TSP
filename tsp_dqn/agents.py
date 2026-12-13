import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .config import DEVICE, PARAMS, GEOM, METHODES
from .environnement import TSPCore

class QNetwork(nn.Module):
    def __init__(self, n, shared=False):
        super().__init__()
        self.shared = shared
        f = TSPCore.N_FEATURES
        if not shared:
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(n * f, 128), nn.ReLU(),
                                     nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n))
        else:
            self.encoder = nn.Sequential(nn.Linear(f, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
            self.score = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, s):
        if not self.shared:
            return self.net(s)
        h = self.encoder(s)
        contexte = h.mean(dim=1, keepdim=True).expand_as(h)
        return self.score(torch.cat((h, contexte), dim=-1)).squeeze(-1)


def nombre_parametres(q):
    return sum(p.numel() for p in q.parameters() if p.requires_grad)



class ReplayBuffer:
    def __init__(self, capacity, n, rng):
        self.capacity = capacity
        self.rng = rng
        self.pos = self.size = 0
        shape = (capacity, n, TSPCore.N_FEATURES)
        self.s = np.empty(shape, dtype=np.float32)
        self.s2 = np.empty(shape, dtype=np.float32)
        self.a = np.empty(capacity, dtype=np.int64)
        self.r = np.empty(capacity, dtype=np.float32)
        self.done = np.empty(capacity, dtype=bool)

    def add(self, s, a, r, s2, done):
        i = self.pos
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch):
        i = self.rng.choice(self.size, size=batch, replace=False)
        return tuple(torch.as_tensor(x[i], device=DEVICE) for x in (self.s, self.a, self.r, self.s2, self.done))


def epsilon(t, budget):
    return max(PARAMS["eps_min"], 1 - (1 - PARAMS["eps_min"]) * t / max(1, .7 * budget))


def choisir_action(q, s, eps, masked, rng):
    actions = np.flatnonzero(s[:, 2] < .5) if masked else np.arange(len(s))
    if len(actions) == 0:
        raise ValueError("Pas d'action disponible dans cet état terminal.")
    if rng.random() < eps:
        return int(rng.choice(actions))
    with torch.no_grad():
        valeurs = q(torch.as_tensor(s, device=DEVICE).unsqueeze(0))[0].cpu().numpy()
    return int(actions[np.argmax(valeurs[actions])])


@torch.no_grad()
def cible_dqn(r, done, q_suivant, masque_suivant=None, gamma=1.0):
    if masque_suivant is not None:
        q_suivant = q_suivant.masked_fill(~masque_suivant, -torch.inf)
    futur = q_suivant.max(dim=1).values
    # Évite notamment 0 * (-inf) dans un état terminal sans action valide.
    futur = torch.where(done, torch.zeros_like(futur), futur)
    return r + gamma * futur


def apprendre(q, cible, optim, buffer, masked):
    s, a, r, s2, done = buffer.sample(PARAMS["batch"])
    with torch.no_grad():
        masque = s2[:, :, 2] < .5 if masked else None
        y = cible_dqn(r, done, cible(s2), masque, PARAMS["gamma"])
    pred = q(s).gather(1, a[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(pred, y)
    optim.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(q.parameters(), 10.0)
    optim.step()
    with torch.no_grad():
        for p, pc in zip(q.parameters(), cible.parameters()):
            pc.lerp_(p, PARAMS["tau"])
    return float(loss.item())

class QGeometrique(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(15, 48), nn.ReLU(), nn.Linear(48, 48), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 1))
        # Au départ, la correction est nulle : choix de la ville la plus proche.
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, s):
        n = s.shape[1]
        p = s[:, :, :2]
        m = (s[:, :, 2:3] < .5).to(s.dtype)
        current = (p * s[:, :, 3:4]).sum(dim=1, keepdim=True)
        depot = (p * s[:, :, 4:5]).sum(dim=1, keepdim=True)
        centre = (p * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp_min(1)
        scale = math.sqrt(n)
        # Coordonnées relatives et distances (échelle typique entre deux voisins).
        dc, dd, dg = p-current, p-depot, p-centre
        f = torch.cat((dc*scale, dd, dg, s[:, :, 2:5],
                       s[:, :, 5:6]*math.sqrt(2)*scale,
                       s[:, :, 6:7]*math.sqrt(2),
                       s[:, :, 7:8]*math.sqrt(2)*scale,
                       s[:, :, 8:10], torch.linalg.vector_norm(dg, dim=-1, keepdim=True)), dim=-1)
        h = self.encoder(f)
        contexte = (h*m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
        correction = self.score(torch.cat((h, contexte.expand_as(h)), dim=-1)).squeeze(-1)
        return -s[:, :, 5]*math.sqrt(2)*scale + correction


def potentiel(env):
    core = getattr(env, "core", env)
    if core.finished:
        return 0.0
    # Complétion gloutonne depuis la ville courante, sans modifier l'environnement.
    restants = core.action_mask().copy()
    courant, cout = core.current, 0.0
    while restants.any():
        a = int(np.argmin(np.where(restants, core.dist[courant], np.inf)))
        cout += float(core.dist[courant, a])
        restants[a] = False
        courant = a
    cout += float(core.dist[courant, 0])
    return -cout


def nouveau_reseau(n, nom):
    return QGeometrique() if nom == GEOM else QNetwork(n, METHODES[nom][1])


def epsilon_geom(t, budget):
    return max(.02, .30 - .28*t/max(1, .45*budget))

@torch.no_grad()
def cible_double(r, done, discount, q_online, q_target, masque):
    actions = q_online.masked_fill(~masque, -torch.inf).argmax(dim=1)
    futur = q_target.gather(1, actions[:, None]).squeeze(1)
    futur = torch.where(done, torch.zeros_like(futur), futur)
    return r + discount * futur


def apprendre_geometrique(q, cible, optim, replay):
    s, a, r, s2, done = replay.sample(PARAMS["batch"])
    with torch.no_grad():
        discount = torch.full_like(r, PARAMS["gamma"])
        y = cible_double(r, done, discount, q(s2), cible(s2), s2[:, :, 2] < .5)
    pred = q(s).gather(1, a[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(pred, y)
    optim.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(q.parameters(), 10.)
    optim.step()
    with torch.no_grad():
        for p, pc in zip(q.parameters(), cible.parameters()):
            pc.lerp_(p, PARAMS["tau"])
    return float(loss.item())
