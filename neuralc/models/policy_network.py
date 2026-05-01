import torch
import torch.nn as nn
from neuralc.models.gnn import ProgramGNN


class PolicyNetwork(nn.Module):
    """
    Actor-Critic network: shared GNN backbone with separate policy and value heads.

    - Policy head (actor): outputs action logits for Categorical distribution
    - Value head (critic): outputs scalar state value estimate
    """

    def __init__(self, input_dim=21, gnn_hidden=64, embedding_dim=32,
                 policy_hidden=128, n_actions=4, n_heads=4, n_gnn_layers=3,
                 dropout=0.1, edge_dim=3):
        super().__init__()

        self.gnn = ProgramGNN(
            input_dim=input_dim, hidden_dim=gnn_hidden,
            embedding_dim=embedding_dim, n_heads=n_heads,
            n_layers=n_gnn_layers, dropout=dropout, edge_dim=edge_dim
        )

        # Actor: outputs action logits
        self.policy_head = nn.Sequential(
            nn.Linear(embedding_dim, policy_hidden),
            nn.ReLU(),
            nn.Linear(policy_hidden, n_actions)
        )

        # Critic: outputs scalar state value
        self.value_head = nn.Sequential(
            nn.Linear(embedding_dim, policy_hidden),
            nn.ReLU(),
            nn.Linear(policy_hidden, 1)
        )

    def forward(self, graph_data):
        """
        Args:
            graph_data: torch_geometric.data.Data with x, edge_index, edge_attr, optional batch
        Returns:
            action_logits: (batch_size, n_actions)
            state_value: (batch_size, 1)
            embedding: (batch_size, embedding_dim)
        """
        embedding = self.gnn(
            graph_data.x, graph_data.edge_index,
            edge_attr=getattr(graph_data, 'edge_attr', None),
            batch=getattr(graph_data, 'batch', None)
        )
        action_logits = self.policy_head(embedding)
        state_value = self.value_head(embedding)
        return action_logits, state_value, embedding
