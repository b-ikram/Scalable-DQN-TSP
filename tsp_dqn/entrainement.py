import math
import time
from collections import deque
from copy import deepcopy
import numpy as np
import torch
from .config import DEVICE, PARAMS, METHODES, GEOM
from .environnement import TSPEnv, tournee_valide
from .agents import (QNetwork, ReplayBuffer, nouveau_reseau, nombre_parametres,
                     epsilon, epsilon_geom, choisir_action, apprendre,
                     apprendre_geometrique, potentiel)

def instances(n, count, seed):
    return np.random.default_rng(seed).random((count, n, 2), dtype=np.float32)


@torch.no_grad()
def evaluer(q, points_list, masked):
    """Évaluation gloutonne par lots pour limiter les appels au réseau."""
    q.eval()
    envs = [TSPEnv(len(points)) for points in points_list]
    states = [e.reset(options={"points": p})[0] for e, p in zip(envs, points_list)]
    results = [None] * len(envs)
    actifs = list(range(len(envs)))
    while actifs:
        batch = np.stack([states[i] for i in actifs])
        valeurs = q(torch.as_tensor(batch, device=DEVICE)).cpu().numpy()
        if masked:
            valeurs = np.where(batch[:, :, 2] < .5, valeurs, -np.inf)
        actions = valeurs.argmax(axis=1)
        suivants = []
        for i, a in zip(actifs, actions):
            states[i], _, fin, trunc, info = envs[i].step(int(a))
            if fin or trunc:
                info["instance"] = i
                assert not info["success"] or tournee_valide(info["tour"], len(points_list[i]))
                results[i] = info
            else:
                suivants.append(i)
        actifs = suivants
    q.train()
    return results


def bilan_validation(results):
    distances = [r["distance"] for r in results if r["success"]]
    return len(distances) / len(results), float(np.mean(distances)) if distances else float("inf")


def entrainer_classique(n, nom, seed, budget, validation):
    masked, shared = METHODES[nom]
    torch.manual_seed(seed)
    rng_actions = np.random.default_rng(seed + 100)
    rng_replay = np.random.default_rng(seed + 200)
    rng_instances = np.random.default_rng(seed + 300)
    env = TSPEnv(n)
    q = QNetwork(n, shared).to(DEVICE)
    cible = deepcopy(q).to(DEVICE).requires_grad_(False)
    opt = torch.optim.AdamW(q.parameters(), lr=PARAMS["lr"], weight_decay=0)
    replay = ReplayBuffer(min(PARAMS["capacity"], budget), n, rng_replay)
    s, _ = env.reset(seed=int(rng_instances.integers(2**31)))
    hist, validations = [], []
    losses = deque(maxlen=100)
    total_reward = 0.0
    best_key = (-1, -float("inf"), -1, -float("inf"))
    best_weights = deepcopy(q.state_dict())
    best_step = 0
    interval = max(1, budget // 8)
    start = time.perf_counter()
    for t in range(1, budget + 1):
        eps = epsilon(t-1, budget)
        a = choisir_action(q, s, eps, masked, rng_actions)
        s2, r, fin, trunc, info = env.step(a)
        replay.add(s, a, r, s2, fin)  # un TimeLimit externe serait distinct
        s = s2
        total_reward += r
        if replay.size >= max(PARAMS["warmup"], PARAMS["batch"]) and t % PARAMS["learn_every"] == 0:
            losses.append(apprendre(q, cible, opt, replay, masked))
        if fin or trunc:
            hist.append(dict(villes=n, methode=nom, graine=seed, pas=t,
                             recompense=total_reward, distance=info["distance"] if info["success"] else np.nan,
                             reussite=float(info["success"]), invalides=info["invalid"] / info["steps"],
                             epsilon=eps, perte=float(np.mean(losses)) if losses else np.nan))
            total_reward = 0.0
            s, _ = env.reset(seed=int(rng_instances.integers(2**31)))
        if t % interval == 0 or t == budget:
            valid_results = evaluer(q, validation, masked)
            succes, dist = bilan_validation(valid_results)
            validations.append(dict(villes=n, methode=nom, graine=seed, pas=t,
                                    reussite=succes, distance=dist if np.isfinite(dist) else np.nan))
            progression = np.mean([len(set(r["tour"])) / n for r in valid_results])
            taux_invalides = sum(r["invalid"] for r in valid_results) / sum(r["steps"] for r in valid_results)
            key = (succes, -dist, progression, -taux_invalides)
            if key > best_key:
                best_key, best_step = key, t
                best_weights = deepcopy(q.state_dict())
    duree = time.perf_counter() - start
    q.load_state_dict(best_weights)
    q.eval()
    return q, hist, validations, dict(villes=n, methode=nom, graine=seed, interactions=budget,
                                      secondes=duree, parametres=nombre_parametres(q),
                                      episodes=len(hist), meilleur_pas=best_step)

def entrainer_geometrique(n, nom, seed, budget, validation):
    torch.manual_seed(seed)
    rng_actions = np.random.default_rng(seed + 100)
    rng_replay = np.random.default_rng(seed + 200)
    rng_instances = np.random.default_rng(seed + 300)
    env = TSPEnv(n)
    q = nouveau_reseau(n, nom).to(DEVICE)
    cible = deepcopy(q).requires_grad_(False)
    opt = torch.optim.AdamW(q.parameters(), lr=PARAMS['lr'], weight_decay=0)
    replay = ReplayBuffer(min(PARAMS['capacity'], budget), n, rng_replay)
    s, _ = env.reset(seed=int(rng_instances.integers(2**31)))
    phi = potentiel(env)
    hist, validations = [], []
    losses = deque(maxlen=100)
    total_reward = 0.
    updates = 0
    best_key = (-1, -float('inf'), -1, -float('inf'))
    best_weights = deepcopy(q.state_dict())
    best_step = 0
    interval = max(1, budget//8)
    start = time.perf_counter()
    for t in range(1, budget+1):
        eps = epsilon_geom(t-1, budget)
        a = choisir_action(q, s, eps, True, rng_actions)
        s2, r, fin, trunc, info = env.step(a)
        done = fin or trunc
        phi2 = potentiel(env)
        r_train = math.sqrt(n)*(r + phi2 - phi)
        replay.add(s, a, r_train, s2, done)
        s, phi = s2, phi2
        total_reward += r  # courbes comparables : récompense originale uniquement
        if replay.size >= max(PARAMS['warmup'], PARAMS['batch']) and t % PARAMS['learn_every'] == 0:
            losses.append(apprendre_geometrique(q, cible, opt, replay)); updates += 1
        if done:
            hist.append(dict(villes=n, methode=nom, graine=seed, pas=t, recompense=total_reward,
                             distance=info['distance'] if info['success'] else np.nan,
                             reussite=float(info['success']), invalides=info['invalid']/info['steps'],
                             epsilon=eps, perte=float(np.mean(losses)) if losses else np.nan))
            total_reward = 0.
            s, _ = env.reset(seed=int(rng_instances.integers(2**31)))
            phi = potentiel(env)
        if t % interval == 0 or t == budget:
            res = evaluer(q, validation, True)
            succes, dist = bilan_validation(res)
            validations.append(dict(villes=n, methode=nom, graine=seed, pas=t,
                                    reussite=succes, distance=dist))
            key = (succes, -dist, 1, 0)
            if key > best_key:
                best_key, best_step = key, t
                best_weights = deepcopy(q.state_dict())
    q.load_state_dict(best_weights); q.eval()
    return q, hist, validations, dict(villes=n, methode=nom, graine=seed, interactions=budget,
            secondes=time.perf_counter()-start, parametres=nombre_parametres(q),
            episodes=len(hist), meilleur_pas=best_step, mises_a_jour=updates)


def entrainer(n, nom, seed, budget, validation):
    if nom == GEOM:
        return entrainer_geometrique(n, nom, seed, budget, validation)
    return entrainer_classique(n, nom, seed, budget, validation)
