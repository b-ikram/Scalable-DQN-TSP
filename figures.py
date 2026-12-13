import argparse
from tsp_dqn.config import Configuration
from tsp_dqn.visualisation import produire_figures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Générer les graphiques à partir des résultats CSV')
    parser.add_argument('--mode', choices=['rapide', 'standard'], default='standard')
    args = parser.parse_args()
    sortie = Configuration(args.mode).sortie
    produire_figures(sortie)
    print('Figures :', sortie / 'figures')
