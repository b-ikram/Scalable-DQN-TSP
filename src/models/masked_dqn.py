"""Dueling MLP DQN; the trainer masks Q-values of visited customers."""

from torch import nn


class MaskedDuelingDQN(nn.Module):
    """Fixed-size dueling network with visited-customer action masking."""

    is_gnn = False
    uses_action_mask = True

    def __init__(self, n_customers: int, hidden_size: int = 64) -> None:
        super().__init__()
        input_size = (n_customers + 1) * 5
        self.trunk = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.value = nn.Linear(hidden_size, 1)
        self.advantage = nn.Linear(hidden_size, n_customers)

    def forward(self, state):
        features = self.trunk(state)
        advantage = self.advantage(features)
        return self.value(features) + advantage - advantage.mean(dim=-1, keepdim=True)
