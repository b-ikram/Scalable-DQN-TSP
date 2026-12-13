import argparse
from tsp_dqn.config import Configuration
from tsp_dqn.experiences import executer
from tsp_dqn.visualisation import produire_figures


def main():
    parser = argparse.ArgumentParser(description='Entraînement et évaluation des agents TSP')
    parser.add_argument('--mode', choices=['rapide', 'standard'], default='standard')
    args = parser.parse_args()
    sortie = executer(Configuration(args.mode))
    produire_figures(sortie)
    print('Résultats :', sortie)


if __name__ == '__main__':
    main()
