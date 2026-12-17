"""DeProp encoder used by the DFT backbone."""

import torch
import torch.nn.functional as F

from .prop import DeProp_Prop


class DeProp(torch.nn.Module):
    """Stack DeProp propagation layers into the DFT node encoder."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        dropout,
        args,
    ):
        super().__init__()
        self.num_layers = args.num_layers
        self.orth = args.orth
        self.lambda1 = args.lambda1
        self.lambda2 = args.lambda2
        self.gamma = args.dft_gamma
        self.with_bn = args.with_bn
        self.feature_normalization = args.F_norm
        self.dropout = dropout
        self.conv_in = DeProp_Prop(
            in_channels,
            hidden_channels,
            self.lambda1,
            self.lambda2,
            self.gamma,
            args.orth,
        )
        self.convs = torch.nn.ModuleList()
        if self.with_bn:
            self.bn_in = torch.nn.BatchNorm1d(hidden_channels)
            self.bns = torch.nn.ModuleList()

        for _ in range(self.num_layers - 2):
            self.convs.append(
                DeProp_Prop(
                    hidden_channels,
                    hidden_channels,
                    self.lambda1,
                    self.lambda2,
                    self.gamma,
                    args.orth,
                )
            )
            if self.with_bn:
                self.bns.append(torch.nn.BatchNorm1d(hidden_channels))

        self.conv_out = DeProp_Prop(
            hidden_channels,
            out_channels,
            self.lambda1,
            self.lambda2,
            self.gamma,
            args.orth,
        )

    def forward(
        self,
        features,
        edge_index,
        edge_weight=None,
        propagation_type=None,
    ):
        """Encode one observed or PPMI graph view."""
        features = F.dropout(
            features,
            p=self.dropout,
            training=self.training,
        )
        features = self.conv_in(
            features,
            edge_index,
            edge_weight,
            propagation_type,
        )
        if self.with_bn:
            features = self.bn_in(features)
        if self.feature_normalization:
            features = F.normalize(features, p=2, dim=0)
        features = F.relu(features)

        for layer_index, convolution in enumerate(self.convs):
            features = F.dropout(
                features,
                p=self.dropout,
                training=self.training,
            )
            features = convolution(
                features,
                edge_index,
                edge_weight,
                propagation_type,
            )
            if self.with_bn:
                features = self.bns[layer_index](features)
            if self.feature_normalization:
                features = F.normalize(features, p=2, dim=0)
            features = F.relu(features)

        features = F.dropout(
            features,
            p=self.dropout,
            training=self.training,
        )
        features = self.conv_out(
            features,
            edge_index,
            edge_weight,
            propagation_type,
        )

        return features
