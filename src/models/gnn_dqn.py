"""Size-invariant attention-based graph DQN for customer maps."""

from torch import nn


class AttentionBlock(nn.Module):
    """Self-attention message passing with residual feed-forward updates."""

    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            hidden_size, num_heads, batch_first=True
        )
        self.attention_norm = nn.LayerNorm(hidden_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.output_norm = nn.LayerNorm(hidden_size)

    def forward(self, nodes):
        attended, _ = self.attention(nodes, nodes, nodes, need_weights=False)
        nodes = self.attention_norm(nodes + attended)
        return self.output_norm(nodes + self.feed_forward(nodes))


class GNNQNetwork(nn.Module):
    """Shared node scorer; input and output node counts can vary across maps."""

    is_gnn = True
    uses_action_mask = False

    def __init__(self, hidden_size: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Linear(5, hidden_size)
        self.message_layers = nn.Sequential(
            AttentionBlock(hidden_size, num_heads),
            AttentionBlock(hidden_size, num_heads),
        )
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, nodes):
        encoded = self.message_layers(self.encoder(nodes))
        return self.action_head(encoded[:, 1:, :]).squeeze(-1)
