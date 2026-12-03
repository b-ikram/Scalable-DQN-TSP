"""Vanilla fixed-size multilayer perceptron DQN."""

from torch import nn


class BaseDQN(nn.Module):
    """MLP mapping a flattened map and route state to customer Q-values."""

    is_gnn = False
    uses_action_mask = False

    def __init__(self, n_customers: int, hidden_size: int = 64) -> None:
        super().__init__()
        input_size = (n_customers + 1) * 5
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_customers),
        )

    def forward(self, state):
        return self.network(state)
