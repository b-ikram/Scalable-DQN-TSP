import json
import sys
import numpy as np
import pandas as pd
import torch
from .config import Configuration, TAILLES, METHODES, GEOM, PPV, PARAMS, DEVICE
from .environnement import gym, plus_proche_voisin, longueur_tournee, tournee_valide
from .agents import QGeometrique
from .entrainement import instances, entrainer, evaluer, bilan_validation

def ligne_test(n, nom, seed, mode, r, reference):
    success = bool(r["success"])
    return dict(villes=n, methode=nom, graine=seed, evaluation=mode, instance=r["instance"],
                reussite=success, distance=r["distance"] if success else np.nan,
                distance_partielle=r["distance"], invalides=r["invalid"], pas=r["steps"],
                ecart_pct=100 * (r["distance"] - reference) / reference if success and reference > 0 else np.nan,
                tour=r["tour"])


def agreger_tests(df):
    par_graine = df.groupby(["villes", "methode", "graine"], sort=False).agg(
        reussite=("reussite", "mean"), distance=("distance", "mean"), ecart_pct=("ecart_pct", "mean"),
        invalides=("invalides", "sum"), pas=("pas", "sum")).reset_index()
    par_graine["reussite_pct"] = 100 * par_graine.reussite
    par_graine["invalides_pct"] = 100 * par_graine.invalides / par_graine.pas
    resume = par_graine.groupby(["villes", "methode"], sort=False).agg(
        reussite_pct=("reussite_pct", "mean"), reussite_std=("reussite_pct", "std"),
        distance=("distance", "mean"), distance_std=("distance", "std"),
        ecart_pct=("ecart_pct", "mean"), invalides_pct=("invalides_pct", "mean"),
        graines_avec_distance=("distance", "count")).reset_index()
    return par_graine, resume


def executer(config):
    torch.set_num_threads(1)
    sortie = config.sortie
    sortie.mkdir(parents=True, exist_ok=True)
    validation = {n: instances(n, config.n_validation, 10000+n) for n in TAILLES}
    test = {n: instances(n, config.n_test, 20000+n) for n in TAILLES}
    historiques, val_hist, couts, tests = [], [], [], []
    for n in TAILLES:
        tours = [plus_proche_voisin(p) for p in test[n]]
        refs = [longueur_tournee(p, t) for p, t in zip(test[n], tours)]
        for seed in config.graines:
            torch.manual_seed(seed)
            initial = evaluer(QGeometrique().to(DEVICE), test[n], True)
            assert np.allclose([r["distance"] for r in initial], refs, atol=1e-5)
            for i, tour in enumerate(tours):
                assert tournee_valide(tour, n)
                r = dict(instance=i, success=True, distance=refs[i], invalid=0, steps=n-1, tour=tour)
                tests.append(ligne_test(n, PPV, seed, "native", r, refs[i]))
            for nom, (masked, _) in METHODES.items():
                q, h, v, meta = entrainer(n, nom, seed, config.budgets[n], validation[n])
                historiques.extend(h); val_hist.extend(v); couts.append(meta)
                native = evaluer(q, test[n], masked)
                commun = native if masked else evaluer(q, test[n], True)
                for mode, resultats in [("native", native), ("masque commun", commun)]:
                    for r in resultats:
                        tests.append(ligne_test(n, nom, seed, mode, r, refs[r["instance"]]))
                assert all(r["success"] and r["invalid"] == 0 for r in commun)
                if masked:
                    assert all(r["success"] and r["invalid"] == 0 for r in native)
                slug = list(METHODES).index(nom)
                torch.save(q.state_dict(), sortie / f"modele_{n}_{slug}_{seed}.pt")
                succes, dist = bilan_validation(native)
                texte = f"{dist:.3f}" if np.isfinite(dist) else "n.d."
                print(f"{n:2d} villes | graine {seed} | {nom} | réussite {succes:.1%} | distance {texte} | {meta['secondes']:.1f} s", flush=True)
    H, V, C, T = map(pd.DataFrame, (historiques, val_hist, couts, tests))
    G, R = agreger_tests(T[T.evaluation == "native"])
    _, RC = agreger_tests(T[T.evaluation == "masque commun"])
    CT = C.groupby(["villes", "methode"], sort=False).agg(
        secondes=("secondes", "mean"), secondes_std=("secondes", "std"),
        parametres=("parametres", "first"), episodes=("episodes", "mean"),
        interactions=("interactions", "first")).reset_index()
    R = R.merge(CT, on=["villes", "methode"], how="left")
    ref = T[(T.evaluation == "native") & (T.methode == PPV)][["villes", "graine", "instance", "distance"]].rename(columns={"distance": "ref"})
    paires = T[(T.evaluation == "native") & T.methode.isin(list(METHODES)[1:])].merge(ref, on=["villes", "graine", "instance"], validate="many_to_one")
    paires["gain_pct"] = 100*(paires.ref-paires.distance)/paires.ref
    paires["victoire"] = 100*(paires.distance < paires.ref-1e-6)
    paires["egalite"] = 100*((paires.distance-paires.ref).abs() <= 1e-6)
    paires["defaite"] = 100*(paires.distance > paires.ref+1e-6)
    paires["echec"] = 100*(~paires.reussite)
    B = paires.groupby(["villes", "methode"])[["gain_pct", "victoire", "egalite", "defaite", "echec"]].mean().reset_index()
    for df, nom in [(H,"entrainement"),(V,"validation"),(C,"couts"),(T,"test_detail"),
                    (G,"resume_par_graine"),(R,"resume_natif"),(RC,"resume_masque_commun"),(B,"comparaison_appariee")]:
        df.to_csv(sortie / f"{nom}.csv", index=False)
    np.savez_compressed(sortie / "instances.npz", **{f"test_{n}": test[n] for n in TAILLES},
                        **{f"validation_{n}": validation[n] for n in TAILLES})
    with open(sortie / "configuration.json", "w", encoding="utf-8") as f:
        json.dump(dict(mode=config.mode, tailles=TAILLES, graines=config.graines, budgets=config.budgets,
                       n_test=config.n_test, n_validation=config.n_validation, params=PARAMS,
                       methodes=METHODES, versions=dict(python=sys.version, torch=torch.__version__,
                       numpy=np.__version__, gymnasium=getattr(gym, "__version__", None)),
                       origine="exécution du dépôt"), f, ensure_ascii=False, indent=2)
    return sortie
