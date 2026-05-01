import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, global_mean_pool, global_add_pool, BatchNorm


class ProgramGNN(nn.Module):
    """
    Graph Attention Network for encoding program CFGs.

    Architecture:
    - Input projection to hidden_dim
    - N GAT layers with multi-head attention, batch norm, residual skip connections, dropout
    - Dual readout: global_mean_pool + global_add_pool concatenated
    - Output MLP to embedding_dim
    """

    def __init__(self, input_dim=21, hidden_dim=64, embedding_dim=32,
                 n_heads=4, n_layers=3, dropout=0.1, edge_dim=3):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.dropout_rate = dropout

        # GAT layers with batch norm
        self.gat_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for _ in range(n_layers):
            self.gat_layers.append(
                GATConv(hidden_dim, hidden_dim // n_heads, heads=n_heads,
                        edge_dim=edge_dim, dropout=dropout, concat=True)
            )
            self.batch_norms.append(BatchNorm(hidden_dim))

        # Output MLP
        self.output_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        # Input projection
        x = self.input_proj(x)
        x = torch.relu(x)

        # GAT layers with residual connections
        for gat, bn in zip(self.gat_layers, self.batch_norms):
            residual = x
            x = gat(x, edge_index, edge_attr=edge_attr)
            x = bn(x)
            x = torch.relu(x)
            x = torch.nn.functional.dropout(x, p=self.dropout_rate, training=self.training)
            x = x + residual  # skip connection

        # Dual readout
        if batch is not None:
            x_mean = global_mean_pool(x, batch)
            x_sum = global_add_pool(x, batch)
        else:
            x_mean = x.mean(dim=0, keepdim=True)
            x_sum = x.sum(dim=0, keepdim=True)

        x = torch.cat([x_mean, x_sum], dim=1)

        # Output MLP
        x = self.output_mlp(x)

        return x  # shape: (batch_size, embedding_dim)
