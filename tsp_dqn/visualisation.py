import ast
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .config import TAILLES, METHODES, NOMS, COULEURS, GEOM, PPV


def charger_resultats(sortie):
    sortie = Path(sortie)
    r = pd.read_csv(sortie / 'resume_natif.csv')
    rc = pd.read_csv(sortie / 'resume_masque_commun.csv')
    b = pd.read_csv(sortie / 'comparaison_appariee.csv')
    commun = pd.concat([rc, r[r.methode == PPV]], ignore_index=True)
    return r, commun, b


def sauvegarder(fig, sortie, nom, afficher=False):
    dossier = Path(sortie) / 'figures'
    dossier.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dossier / f'{nom}.png', dpi=160, bbox_inches='tight')
    if afficher:
        plt.show()
    plt.close(fig)


def distances(df, n, titre):
    d = df[df.villes == n].set_index('methode').reindex(NOMS)
    vals = d.distance.to_numpy(float)
    errs = d.distance_std.fillna(0).to_numpy(float)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    limite = max(1, np.nanmax(vals + errs))
    for i, (nom, val, err) in enumerate(zip(NOMS, vals, errs)):
        if np.isfinite(val):
            ax.barh(i, val, color=COULEURS[nom], xerr=err, capsize=3)
            ax.text(val + err + .025*limite, i, f'{val:.3f}', va='center')
        else:
            ax.text(.025*limite, i, 'Échec (aucune tournée complète)', va='center', color='firebrick')
    ax.set_yticks(range(len(NOMS)), NOMS)
    ax.invert_yaxis()
    ax.set(xlim=(0, limite*1.25), title=f'{titre} — {n} villes',
           xlabel='Distance moyenne (plus faible = mieux)')
    ax.grid(axis='x', alpha=.2)
    return fig


def courbes_tailles(df, col, titre, ylabel, methodes, std=None):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for nom in methodes:
        d = df[df.methode == nom].set_index('villes').reindex(TAILLES)
        y = d[col].to_numpy(float)
        err = d[std].fillna(0).to_numpy(float) if std and std in d else None
        ax.errorbar(TAILLES, y, yerr=err, marker='o', capsize=3, color=COULEURS[nom], label=nom)
    ax.set(xticks=TAILLES, xlabel='Nombre de villes', ylabel=ylabel, title=titre)
    ax.legend(fontsize=9)
    ax.grid(alpha=.2)
    return fig


def figures_distances(sortie, afficher=False):
    r, commun, _ = charger_resultats(sortie)
    for n in TAILLES:
        sauvegarder(distances(r, n, 'Évaluation native'), sortie, f'distance_native_{n}', afficher)
    for n in TAILLES:
        sauvegarder(distances(commun, n, 'Évaluation avec masque commun'), sortie, f'distance_commune_{n}', afficher)
    fig = courbes_tailles(commun, 'distance', 'Passage à l’échelle (masque commun)',
                         'Distance moyenne', NOMS, 'distance_std')
    sauvegarder(fig, sortie, 'distance_echelle', afficher)


def figures_metriques(sortie, afficher=False):
    r, _, b = charger_resultats(sortie)
    for col, titre, ylabel, std in [
        ('reussite_pct', 'Tournées complètes', 'Réussite (%)', 'reussite_std'),
        ('invalides_pct', 'Actions invalides', 'Actions invalides (%)', None),
        ('parametres', 'Taille des réseaux', 'Paramètres entraînables', None),
        ('secondes', 'Temps d’entraînement et validation', 'Secondes', 'secondes_std')]:
        fig = courbes_tailles(r, col, titre, ylabel, list(METHODES), std)
        sauvegarder(fig, sortie, col, afficher)
    for col, titre in [('gain_pct', 'Gain moyen sur le plus proche voisin (%)'),
                       ('victoire', 'Tournées plus courtes que le plus proche voisin (%)')]:
        fig = courbes_tailles(b, col, titre, '%', list(METHODES)[1:])
        if col == 'gain_pct':
            fig.axes[0].axhline(0, color='gray', ls='--', lw=1)
        sauvegarder(fig, sortie, col, afficher)


def figures_apprentissage(sortie, afficher=False):
    sortie = Path(sortie)
    if not (sortie/'entrainement.csv').exists() or not (sortie/'validation.csv').exists():
        return False
    H, V = pd.read_csv(sortie/'entrainement.csv'), pd.read_csv(sortie/'validation.csv')
    config = json.loads((sortie/'configuration.json').read_text(encoding='utf-8'))
    for n in TAILLES:
        fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        largeur = max(1, config['budgets'][str(n)]//20)
        for nom in METHODES:
            h = H[(H.villes == n) & (H.methode == nom)].copy()
            h['tranche'] = (h.pas-1)//largeur
            moy = h.groupby(['graine','tranche']).recompense.mean().groupby('tranche').mean()
            axes[0].plot((moy.index+1)*largeur, moy.values, label=nom, color=COULEURS[nom])
            v = V[(V.villes == n) & (V.methode == nom)]
            for ax, col in zip(axes[1:], ['reussite','distance']):
                stat = v.groupby('pas')[col].agg(['mean','std'])
                x, y, sd = stat.index.to_numpy(), stat['mean'].to_numpy(), stat['std'].fillna(0).to_numpy()
                ax.plot(x, y, marker='o', ms=3, label=nom, color=COULEURS[nom])
                lo, hi = y-sd, y+sd
                if col == 'reussite': lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
                ax.fill_between(x, lo, hi, color=COULEURS[nom], alpha=.12)
        for ax, label in zip(axes, ['Récompense par épisode', 'Réussite (validation)', 'Distance si réussite (validation)']):
            ax.set_ylabel(label); ax.grid(alpha=.2)
        axes[0].legend(fontsize=9, ncol=2)
        axes[1].set_ylim(-.03, 1.03)
        axes[-1].set_xlabel('Interactions')
        fig.suptitle(f'Apprentissage — {n} villes')
        sauvegarder(fig, sortie, f'apprentissage_{n}', afficher)
    return True


def figures_tournees(sortie, afficher=False):
    sortie = Path(sortie)
    if not (sortie/'test_detail.csv').exists() or not (sortie/'instances.npz').exists():
        return False
    tests = pd.read_csv(sortie/'test_detail.csv')
    from .environnement import longueur_tournee, tournee_valide
    with np.load(sortie/'instances.npz') as instances:
        for n in TAILLES:
            pts = instances[f'test_{n}'][0]
            d = tests[(tests.villes == n) & (tests.instance == 0) & (tests.evaluation == 'native')]
            d = d[d.graine == d.graine.min()].set_index('methode')
            fig, axes = plt.subplots(2, 3, figsize=(12, 7))
            for ax, nom in zip(axes.flat, NOMS):
                tour = ast.literal_eval(d.loc[nom, 'tour'])
                trajet = pts[tour]
                ax.plot(trajet[:,0], trajet[:,1], color=COULEURS[nom], lw=1.5)
                ax.scatter(pts[:,0], pts[:,1], s=22, color='#334155', zorder=3)
                ax.scatter(*pts[0], marker='*', s=110, color='#dc2626', zorder=4)
                statut = f'L = {longueur_tournee(pts,tour):.3f}' if tournee_valide(tour,n) else 'Incomplète'
                ax.set(xlim=(-.05,1.05), ylim=(-.05,1.05), aspect='equal', title=nom+'\n'+statut)
                ax.grid(alpha=.15)
            axes.flat[-1].axis('off')
            fig.suptitle(f'Première instance de test — {n} villes')
            sauvegarder(fig, sortie, f'tournees_{n}', afficher)
    return True


def produire_figures(sortie, afficher=False):
    figures_distances(sortie, afficher)
    figures_metriques(sortie, afficher)
    figures_apprentissage(sortie, afficher)
    figures_tournees(sortie, afficher)
