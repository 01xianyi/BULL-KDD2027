"""DFT-specific graph perturbation and calibration utilities for BULL."""

import torch
import torch.nn.functional as F


def sample_feature_mask(feature_dim, mask_rate, device):
    if mask_rate <= 0:
        return torch.zeros(feature_dim, dtype=torch.bool, device=device)
    return torch.rand(feature_dim, device=device) < mask_rate


def apply_feature_mask(x, feature_mask):
    if feature_mask is None or not feature_mask.any():
        return x
    x_pert = x.clone()
    x_pert[:, feature_mask] = 0
    return x_pert


def drop_edges(edge_index, edge_attr=None, drop_rate=0.0):
    if drop_rate <= 0 or edge_index.size(1) == 0:
        return edge_index, edge_attr

    keep_mask = torch.rand(edge_index.size(1), device=edge_index.device) >= drop_rate
    if not keep_mask.any():
        keep_mask[torch.randint(edge_index.size(1), (1,), device=edge_index.device)] = True

    edge_index = edge_index[:, keep_mask]
    if edge_attr is not None:
        edge_attr = edge_attr[keep_mask]
    return edge_index, edge_attr


def perturb_graph(data, perturb_type, feature_mask=None, feat_mask_rate=0.0, edge_drop_rate=0.0):
    data_pert = data.clone()

    # Source and target share the same feature-dimension mask.
    if perturb_type in ("feature_mask", "hybrid"):
        if feature_mask is None:
            feature_mask = sample_feature_mask(data.x.size(1), feat_mask_rate, data.x.device)
        data_pert.x = apply_feature_mask(data.x, feature_mask)

    # Apply structural perturbation to both observed and PPMI edges.
    if perturb_type in ("edge_drop", "hybrid"):
        data_pert.edge_index, _ = drop_edges(data.edge_index, None, edge_drop_rate)
        data_pert.ppmi_edge_index, data_pert.ppmi_edge_attr = drop_edges(
            data.ppmi_edge_index,
            data.ppmi_edge_attr,
            edge_drop_rate,
        )

    return data_pert


def perturb_graph_pair(source_data, target_data, perturb_type, feat_mask_rate, edge_drop_rate):
    feature_mask = None
    if perturb_type in ("feature_mask", "hybrid"):
        feature_mask = sample_feature_mask(source_data.x.size(1), feat_mask_rate, source_data.x.device)

    source_pert = perturb_graph(
        source_data,
        perturb_type,
        feature_mask=feature_mask,
        feat_mask_rate=feat_mask_rate,
        edge_drop_rate=edge_drop_rate,
    )
    target_pert = perturb_graph(
        target_data,
        perturb_type,
        feature_mask=feature_mask,
        feat_mask_rate=feat_mask_rate,
        edge_drop_rate=edge_drop_rate,
    )
    return source_pert, target_pert


def row_normalized_aggregate(num_nodes, edge_index, probs, edge_attr=None, eps=1e-12):
    row, col = edge_index[0], edge_index[1]
    if edge_attr is None:
        values = torch.ones(row.size(0), device=probs.device, dtype=probs.dtype)
    else:
        values = edge_attr.to(device=probs.device, dtype=probs.dtype)

    row_sum = torch.zeros(num_nodes, device=probs.device, dtype=probs.dtype)
    row_sum.index_add_(0, row, values)
    norm_values = values / row_sum[row].clamp_min(eps)

    out = torch.zeros_like(probs)
    out.index_add_(0, row, probs[col] * norm_values.unsqueeze(-1))
    return out


def neighbor_evidence(data, probs, neighbor_type):
    if neighbor_type == "ppmi":
        return row_normalized_aggregate(
            data.num_nodes,
            data.ppmi_edge_index,
            probs,
            data.ppmi_edge_attr,
        )
    if neighbor_type == "adj":
        return row_normalized_aggregate(data.num_nodes, data.edge_index, probs)
    raise ValueError(f"Unsupported neighbor_type: {neighbor_type}")


def closed_form_pseudo_label(
    probs,
    neighbor_scores,
    lambda_nei,
    compatibility_logits=None,
    lambda_g=1.0,
):
    if compatibility_logits is None:
        compatibility_logits = torch.zeros_like(probs)

    logits = (
        torch.log(probs.clamp_min(1e-12))
        + lambda_nei * neighbor_scores
        + lambda_g * compatibility_logits
    )
    return F.softmax(logits, dim=-1)


def response_compatibility_logits(
    target_response,
    source_response_proto,
    temperature=1.0,
):
    """Compare target responses with source class prototypes."""
    target_norm = F.normalize(target_response, p=2, dim=-1)
    proto_norm = F.normalize(source_response_proto, p=2, dim=-1)
    return torch.matmul(target_norm, proto_norm.t()) / max(temperature, 1e-6)


def source_response_prototypes(source_response, source_labels, num_classes):
    prototypes = []
    for class_id in range(num_classes):
        mask = source_labels == class_id
        if mask.any():
            prototypes.append(source_response[mask].mean(dim=0))
        else:
            prototypes.append(
                torch.zeros(
                    source_response.size(1),
                    device=source_response.device,
                    dtype=source_response.dtype,
                )
            )
    return torch.stack(prototypes, dim=0)


def credibility_weights(
    pseudo_labels,
    target_response,
    source_response_proto,
    gamma,
    eta,
    use_alignment=True,
):
    instability = target_response.pow(2).mean(dim=1)
    confidence = pseudo_labels.max(dim=1).values
    stability_weight = torch.exp(-gamma * instability)

    pseudo_class = pseudo_labels.argmax(dim=1)
    proto = source_response_proto[pseudo_class]
    alignment_gap = (target_response - proto).pow(2).mean(dim=1)
    if use_alignment:
        align_weight = torch.exp(-eta * alignment_gap)
    else:
        align_weight = torch.ones_like(stability_weight)

    weights = confidence * stability_weight * align_weight
    return weights, instability, alignment_gap


def global_response_alignment_loss(source_response, target_response):
    return (
        source_response.mean(dim=0) - target_response.mean(dim=0)
    ).pow(2).mean()


def weighted_kl_loss(pseudo_labels, student_logits, weights, conf_threshold):
    log_student = F.log_softmax(student_logits, dim=-1)
    kl = (pseudo_labels * (torch.log(pseudo_labels.clamp_min(1e-12)) - log_student)).sum(dim=1)
    conf_mask = (pseudo_labels.max(dim=1).values >= conf_threshold).to(kl.dtype)
    return (conf_mask * weights * kl).mean()
