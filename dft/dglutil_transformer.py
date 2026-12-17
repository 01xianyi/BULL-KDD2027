"""Sparse graph-transformer layers used by the DFT backbone."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def LapEig_positional_encoding(
    num_nodes,
    degree,
    adjacency,
    positional_dimension,
):
    """Compute nontrivial normalized-Laplacian eigenvectors."""
    normalized_degree = (degree.clip(1) ** -0.5).diag()
    laplacian = (
        torch.eye(
            num_nodes,
            device=adjacency.device,
            dtype=adjacency.dtype,
        )
        - normalized_degree.matmul(adjacency).matmul(normalized_degree)
    )
    eigenvalues, eigenvectors = torch.linalg.eigh(laplacian)
    eigenvectors = eigenvectors[:, eigenvalues.argsort()]
    return eigenvectors[:, 1 : positional_dimension + 1]


class SparseMHA(nn.Module):
    """Sparse multi-head attention over graph edges."""

    def __init__(self, hidden_size=80, num_heads=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dimension = hidden_size // num_heads
        self.scaling = self.head_dimension**-0.5

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)

    def forward(self, edge_index, features):
        num_nodes = len(features)
        row, col = edge_index[0], edge_index[1]
        query = self.query(features).reshape(
            num_nodes,
            self.head_dimension,
            self.num_heads,
        )
        query = query * self.scaling
        key = self.key(features).reshape(
            num_nodes,
            self.head_dimension,
            self.num_heads,
        )
        value = self.value(features).reshape(
            num_nodes,
            self.head_dimension,
            self.num_heads,
        )

        scores = (query[row] * key[col]).sum(dim=1)
        expanded_rows = row.unsqueeze(-1).expand(-1, self.num_heads)
        row_max = torch.full(
            (num_nodes, self.num_heads),
            -torch.inf,
            device=features.device,
            dtype=features.dtype,
        )
        row_max.scatter_reduce_(
            0,
            expanded_rows,
            scores,
            reduce="amax",
            include_self=True,
        )
        attention = torch.exp(scores - row_max[row])
        row_sum = torch.zeros(
            (num_nodes, self.num_heads),
            device=features.device,
            dtype=features.dtype,
        )
        row_sum.index_add_(0, row, attention)
        attention = attention / row_sum[row].clamp_min(1e-12)

        aggregated = torch.zeros(
            (num_nodes, self.head_dimension, self.num_heads),
            device=features.device,
            dtype=features.dtype,
        )
        aggregated.index_add_(
            0,
            row,
            value[col] * attention.unsqueeze(1),
        )
        return self.output(aggregated.reshape(num_nodes, -1))


class GTLayer(nn.Module):
    """One sparse graph-transformer layer."""

    def __init__(self, hidden_size=80, num_heads=8):
        super().__init__()
        self.attention = SparseMHA(hidden_size, num_heads)
        self.batch_norm_attention = nn.BatchNorm1d(hidden_size)
        self.batch_norm_output = nn.BatchNorm1d(hidden_size)
        self.feed_forward_in = nn.Linear(hidden_size, hidden_size * 2)
        self.feed_forward_out = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, edge_index, features):
        residual = features
        features = self.attention(edge_index, features)
        features = self.batch_norm_attention(features + residual)

        residual = features
        features = self.feed_forward_out(
            F.relu(self.feed_forward_in(features))
        )
        return self.batch_norm_output(features + residual)


class GTModel(nn.Module):
    """Stack sparse graph-transformer layers for DFT encoding."""

    def __init__(
        self,
        out_size,
        hidden_size=128,
        pos_enc_size=2,
        num_layers=4,
        num_heads=1,
    ):
        super().__init__()
        del out_size
        self.position_projection = nn.Linear(pos_enc_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                GTLayer(hidden_size, num_heads)
                for _ in range(num_layers)
            ]
        )

    def forward(self, num_nodes, edge_index, features, position_encoding):
        del num_nodes
        features = features + self.position_projection(position_encoding)
        for layer in self.layers:
            features = layer(edge_index, features)
        return features
