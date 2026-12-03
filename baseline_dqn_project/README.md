# Scalable DQN for the Traveling Salesman Problem

This project compares a fixed-size fully connected DQN, the same DQN with visited-city action masking, and the Nearest Neighbor heuristic on Euclidean TSP instances with 10, 20, and 50 cities. The environment is independent of the agents and follows the Gymnasium API.

## Install and run

Use Python 3.10 or newer:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

Run a small 10-city smoke experiment:

```bash
python main.py --quick
```

Run the configured comparison (10, 20, 50 cities; three training seeds):

```bash
python main.py
```

Override runtime settings as needed:

```bash
python main.py --cities 10 20 --seeds 7 --episodes 100 --eval-instances 20 --output results
```

The default experiment trains for 100 episodes per model and seed and evaluates each on the same 20 fixed instances for that city count. The small default is meant to keep CPU execution practical; DQN quality is not guaranteed to match a strong combinatorial optimizer. For a meaningful research comparison, increase episodes and independent seeds and record the compute budget.

## Environment and agents

`TSPEnv` observations contain city coordinates, current-city index, and a binary visited mask. Actions select a city. Valid transitions receive negative Euclidean travel distance; the last valid action also includes the return-to-start distance and terminates the tour. Invalid actions receive a configurable penalty, do not change the route, and are counted. The episode truncates after twice the number of cities in attempted actions. Reset seeds reproduce coordinates and start city.

Both agents share the same MLP and replay/target-network DQN implementation. The baseline uses epsilon-greedy selection over all cities. The masked agent restricts exploration and greedy selection to unvisited cities and masks invalid next actions in the Bellman maximum. Terminal transitions avoid bootstrapping. Input size is `4 * num_cities` (flattened coordinates plus current-city one-hot and visited mask); output size is one Q-value per city.

Nearest Neighbor starts at the same chosen start city, visits the closest remaining city (ties resolved by city index), then closes the tour.

## Algorithm and how the TSP is solved

The goal is to create a route that visits every city once and returns to its starting city with as little total Euclidean distance as possible. The agent builds a route one city at a time:

1. The environment generates city coordinates and picks a start city. The state records the coordinates, the current city, and which cities have already been visited.
2. The DQN reads that state and assigns a Q-value to every city. A Q-value estimates how useful it is to choose that city next, considering both its immediate travel cost and future choices.
3. During training, epsilon-greedy exploration sometimes tries a random action; otherwise the agent chooses the city with the highest Q-value. Epsilon gradually decreases so training begins with exploration and later relies more on what the network learned.
4. The environment gives a reward equal to the negative distance traveled. Since shorter travel produces a reward closer to zero, maximizing the sum of rewards corresponds to minimizing the tour distance. The final move also pays the distance back to the start.
5. Each transition is stored in the replay buffer. The agent samples batches of past transitions and updates its network using the Bellman target: immediate reward plus the discounted best estimated value of the next state. A separate target network provides a steadier estimate and is periodically copied from the learning network.
6. After training, evaluation turns off exploration and follows the learned Q-values. The environment ends an episode when all cities are visited; a route is therefore a sequence of distinct city choices followed by the closing edge back to the start.

### Why action masking is included

In TSP, returning to a city already in the route is never a valid next move. The baseline DQN still produces values for every city and can select a visited one. The environment penalizes that choice, leaves the route unchanged, and records the invalid action. Too many invalid choices can prevent the episode from finishing before its step limit.

The masked DQN uses the visited mask in three places: it only explores unvisited cities, it ignores visited cities when picking the highest-valued action, and it ignores them when finding the best next-state Q-value for the Bellman target. This keeps both action selection and learning targets consistent with the TSP rules. If the state is terminal and no actions remain, the target does not bootstrap from a next action.

### How the comparison is kept fair

For each city count, both DQNs and Nearest Neighbor use the same fixed evaluation coordinates and start cities. Training uses separate instances and fixed seeds. The models are trained separately for 10, 20, and 50 cities because their input and output layer sizes depend on the city count. The comparison reports completed-tour distance together with completion and invalid-action rates; this avoids treating a partial route as a finished solution. Nearest Neighbor is a simple reference method, not an optimal solver.

The approach is intentionally a basic DQN experiment. It does not use a graph neural network or a specialized TSP optimizer, and the reported training budget is modest. The measured run shows that action masking makes valid completion much more reliable, but it does not make the routes shorter than the Nearest Neighbor baseline in these experiments.

## Outputs and interpretation

`results/metrics.csv` records separate training and evaluation rows, including reward, distance, invalid-action rate, completion rate, training/evaluation time, and parameter count. Evaluation `mean_distance` averages completed tours only; it is NaN when no tour completed. `mean_observed_distance` separately reports accumulated travel for every episode, including incomplete tours. `summary.csv` aggregates final evaluation results across training seeds. The plots show episode training rewards and mean evaluation tour distances by city size. Example heuristic routes are saved as `route_<N>_nearest_neighbor.png`.

Training reward and training distance are not final test metrics. DQN evaluation instances are shared across models for each size and are generated from fixed seeds, separate from training instances. The baseline can select visited cities; its invalid rate and completion rate expose the effect of those choices. An incomplete tour's accumulated distance is reported with completion rate so it is not mistaken for a complete tour.

### Executed full run

The configured command `python main.py` was run with 100 training episodes, three training seeds (7, 17, 27), and 20 shared evaluation instances per size. The completed-tour means below are averaged across the three training seeds; the heuristic is evaluated once on the same instances. This run completed on CPU:

| Cities | Model | Mean completed-tour distance | Completion rate | Invalid-action rate |
| ---: | --- | ---: | ---: | ---: |
| 10 | Baseline DQN | 5.159 | 86.7% | 8.5% |
| 10 | Masked DQN | 5.165 | 100% | 0% |
| 10 | Nearest Neighbor | 3.355 | 100% | 0% |
| 20 | Baseline DQN | 10.483 | 1.7% | 70.9% |
| 20 | Masked DQN | 10.456 | 100% | 0% |
| 20 | Nearest Neighbor | 4.562 | 100% | 0% |
| 50 | Baseline DQN | — (no completed tours) | 0% | 94.2% |
| 50 | Masked DQN | 25.605 | 100% | 0% |
| 50 | Nearest Neighbor | 7.013 | 100% | 0% |

In this run, masking ensured the DQN completed its tours at every size. Neither DQN beat the Nearest Neighbor heuristic on mean distance, and the unmasked baseline's completed-tour means at 10 and 20 cities are based on few completed evaluation episodes. Treat these as results for this configuration, not evidence that DQN generally improves TSP solutions. The short 10-city smoke run used 10 episodes and three evaluation instances; it is superseded by the full-run files in `results/`.

## Project map

- `environments/tsp_env.py`: Gymnasium TSP environment
- `agents/dqn.py`, `agents/replay_buffer.py`: DQN, action-masked DQN, and replay
- `algorithms/`: action-mask and Nearest Neighbor utilities
- `training/`: training and evaluation loops
- `experiments/`: reproducible configs and experiment runner
- `visualization/`: route, reward, and scalability plots
- `tests/test_tsp_env.py`: environment and mask tests

The generated `results/` files correspond to the executed full run above. CPU-only runs are supported; large city sizes and longer training schedules may take substantially longer.
