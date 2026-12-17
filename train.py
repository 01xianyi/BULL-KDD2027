"""Train BULL with the DFT backbone for graph domain adaptation."""

from __future__ import annotations

import itertools
import json
import random
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn
try:
    from torch.func import functional_call
except ImportError:
    from torch.nn.utils.stateless import functional_call

from bull.calibration import (
    closed_form_pseudo_label,
    credibility_weights,
    global_response_alignment_loss,
    neighbor_evidence,
    perturb_graph_pair,
    response_compatibility_logits,
    source_response_prototypes,
    weighted_kl_loss,
)
from data.nc_dataloader import dataloader_nc
from dft.dglutil_transformer import GTModel, LapEig_positional_encoding
from dft.prop_model import DeProp
from dft.util import gradient_penalty, str2bool


PROJECT_ROOT = Path(__file__).resolve().parent
# Each task identifies the dataset, source domain, and target domain.
TASKS = {
    "D_to_C": ("citation", "dblp", "citation"),
    "C_to_D": ("citation", "citation", "dblp"),
    "A_to_C": ("citation", "acm", "citation"),
    "C_to_A": ("citation", "citation", "acm"),
    "D_to_A": ("citation", "dblp", "acm"),
    "A_to_D": ("citation", "acm", "dblp"),
    "Blog1_to_Blog2": ("blog", "Blog1", "Blog2"),
    "Blog2_to_Blog1": ("blog", "Blog2", "Blog1"),
    "Pubmed1_to_Pubmed2": ("pubmed", "Pubmed1", "Pubmed2"),
    "Pubmed2_to_Pubmed1": ("pubmed", "Pubmed2", "Pubmed1"),
}

parser = ArgumentParser(description=__doc__)
parser.add_argument("--task", choices=TASKS, required=True)
parser.add_argument("--seed", type=int, default=200)
parser.add_argument("--encoder_dim", type=int, default=128)
parser.add_argument('--dropout', type=float, default=0.5)
parser.add_argument('--num_layers', type=int, default=3)
parser.add_argument('--orth', type=str2bool, default=True)
parser.add_argument('--lambda1', type=float, default=100)
parser.add_argument('--lambda2', type=float, default=0.001)
parser.add_argument('--dft_gamma', type=float, default=0.01)
parser.add_argument('--with_bn', type=str2bool, default=True)
parser.add_argument('--F_norm', type=str2bool, default=False)
parser.add_argument('--lambda_gp', type=int, default=10)
parser.add_argument('--lambda_b', type=float, default=1)
parser.add_argument('--lr', type=float, default=0.003)
parser.add_argument('--pos_enc_size', type=int, default=2)
parser.add_argument('--epochs', type=int, default=500)
parser.add_argument('--entropy_ramp_epochs', type=int,
                    help='Number of epochs for the DFT entropy weight to reach 0.01.')
parser.add_argument('--neighbor_type', type=str, default='ppmi', choices=['ppmi', 'adj'])
parser.add_argument('--perturb_type', type=str, default='hybrid', choices=['feature_mask', 'edge_drop', 'hybrid'])
parser.add_argument('--feat_mask_rate', type=float, default=0.2)
parser.add_argument('--edge_drop_rate', type=float, default=0.2)
parser.add_argument('--lambda_nei', type=float, default=1.0)
parser.add_argument('--lambda_g', type=float, default=1.0)
parser.add_argument('--lambda_pl', type=float, default=0.1)
parser.add_argument('--lambda_align', type=float, default=0.01)
parser.add_argument('--gamma', type=float, default=1.0)
parser.add_argument('--eta', type=float, default=1.0)
parser.add_argument('--pl_warmup', type=int, default=50)
parser.add_argument('--pl_conf_threshold', type=float, default=0.0)
parser.add_argument('--use_align_weight', type=str2bool, default=True)
parser.add_argument('--use_align_loss', type=str2bool, default=True)
parser.add_argument('--blog_use_pca', type=str2bool, default=True)
parser.add_argument('--use_bull', type=str2bool, default=True)
parser.add_argument('--lambda_meta', type=float, default=0.01)
parser.add_argument('--meta_lr', type=float, default=0.1)
parser.add_argument('--meta_warmup', type=int, default=50)
parser.add_argument('--beta_s', type=float, default=0.2)
parser.add_argument('--beta_e', type=float, default=0.01)
parser.add_argument('--meta_second_order', type=str2bool, default=False)
parser.add_argument('--meta_inner_clean_weight', type=float, default=1.0)
parser.add_argument('--meta_inner_pert_weight', type=float, default=1.0)
parser.add_argument('--meta_inner_cons_weight', type=float, default=0.1)
parser.add_argument('--meta_temperature', type=float, default=1.0)
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--data-root', type=Path, default=PROJECT_ROOT / 'data')
parser.add_argument('--output-root', type=Path, default=PROJECT_ROOT / 'outputs')

args = parser.parse_args()
if args.entropy_ramp_epochs is None:
    args.entropy_ramp_epochs = args.epochs
if args.epochs < 1 or args.entropy_ramp_epochs < 1:
    parser.error("--epochs and --entropy_ramp_epochs must be positive.")
args.dataset_name, args.source, args.target = TASKS[args.task]
if args.use_bull:
    if args.lambda_meta <= 0:
        raise ValueError("BULL requires --lambda_meta to be positive.")
    if args.feat_mask_rate <= 0 and args.edge_drop_rate <= 0:
        raise ValueError("BULL requires a nonzero feature or edge perturbation.")
    if args.meta_inner_clean_weight <= 0 or args.meta_inner_pert_weight <= 0:
        raise ValueError("Both source inner objectives must be active.")

device = torch.device(args.device)
seed = args.seed
encoder_dim = args.encoder_dim


run_id = "source: {}, target: {}, seed: {}, encoder_dim: {}"\
    .format(args.source, args.target, seed, encoder_dim)

print(run_id)


def edge_index_to_adjacency_matrix(edge_index, num_nodes):

    adj_matrix = torch.zeros((num_nodes, num_nodes), device=edge_index.device)

    for i in range(edge_index.shape[1]):
        src_node = edge_index[0, i]
        tgt_node = edge_index[1, i]
        adj_matrix[src_node, tgt_node] = 1
        adj_matrix[tgt_node, src_node] = 1  # delete when directed

    return adj_matrix



random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

dataset = dataloader_nc(
    dataset_name=args.dataset_name,
    collection_name=args.source,
    blog_use_pca=args.blog_use_pca,
    data_root=args.data_root,
)

source_data = dataset[0].to(device)
source_adj_matrix = edge_index_to_adjacency_matrix(
    source_data.edge_index, source_data.num_nodes)

source_vec_degree = source_adj_matrix.sum(dim=-1)

source_pos_enc = LapEig_positional_encoding(
    source_data.x.shape[0], source_vec_degree, source_adj_matrix, args.pos_enc_size
)
print(source_data)
dataset = dataloader_nc(
    dataset_name=args.dataset_name,
    collection_name=args.target,
    blog_use_pca=args.blog_use_pca,
    data_root=args.data_root,
)
target_data = dataset[0].to(device)
target_adj_matrix = edge_index_to_adjacency_matrix(
    target_data.edge_index, target_data.num_nodes)
target_vec_degree = target_adj_matrix.sum(dim=-1)

target_pos_enc = LapEig_positional_encoding(
    target_data.x.shape[0], target_vec_degree, target_adj_matrix, args.pos_enc_size
)
print(target_data)

if len(dataset[0].y.shape) == 2:
    source_data.y = source_data.y.argmax(dim=-1)
    target_data.y = target_data.y.argmax(dim=-1)
source_data = source_data.to(device)
target_data = target_data.to(device)

# The shared data loader fixes preprocessing/split randomness at seed 200.
# Restore the run seed before initializing trainable modules.
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

loss_func = nn.CrossEntropyLoss().to(device)


encoder = DeProp(dataset.num_features, hidden_channels=64,
                 out_channels=encoder_dim, dropout=args.dropout, args=args,).to(device)


cls_model = nn.Sequential(
    nn.Linear(encoder_dim, encoder_dim//2),
    nn.ReLU(),
    nn.Linear(encoder_dim//2, encoder_dim//4),
    nn.ReLU(),
    nn.Linear(encoder_dim//4, dataset.num_classes)
).to(device)


def classifier_forward(encoded_output, params=None):
    if params is None:
        return cls_model(encoded_output)
    return functional_call(cls_model, params, (encoded_output,))


def source_perturb_consistency_loss(clean_logits, pert_logits):
    clean_probs = F.softmax(clean_logits.detach(), dim=-1)
    return F.kl_div(
        F.log_softmax(pert_logits, dim=-1),
        clean_probs,
        reduction="batchmean",
    )


def meta_adapt_classifier(encoded_source_clean, encoded_source_pert):
    cls_params = dict(cls_model.named_parameters())
    source_logits_clean_inner = classifier_forward(encoded_source_clean, cls_params)
    source_logits_pert_inner = classifier_forward(encoded_source_pert, cls_params)
    loss_meta_inner = (
        args.meta_inner_clean_weight * loss_func(source_logits_clean_inner, source_data.y)
        + args.meta_inner_pert_weight * loss_func(source_logits_pert_inner, source_data.y)
    )
    if args.meta_inner_cons_weight > 0:
        loss_meta_inner = loss_meta_inner + (
            args.meta_inner_cons_weight
            * source_perturb_consistency_loss(
                source_logits_clean_inner,
                source_logits_pert_inner,
            )
        )
    grads = torch.autograd.grad(
        loss_meta_inner,
        tuple(cls_params.values()),
        create_graph=args.meta_second_order,
        retain_graph=True,
    )
    adapted_params = {
        name: param - args.meta_lr * grad
        for (name, param), grad in zip(cls_params.items(), grads)
    }
    return adapted_params, loss_meta_inner


def adapted_response_outputs(
    encoded_source_clean,
    encoded_source_pert,
    encoded_target_clean,
    encoded_target_pert,
    adapted_params,
):
    source_logits_clean_meta = classifier_forward(encoded_source_clean, adapted_params)
    source_logits_pert_meta = classifier_forward(encoded_source_pert, adapted_params)
    target_logits_clean_meta = classifier_forward(encoded_target_clean, adapted_params)
    target_logits_pert_meta = classifier_forward(encoded_target_pert, adapted_params)

    source_response = source_logits_clean_meta - source_logits_pert_meta
    target_response = target_logits_clean_meta - target_logits_pert_meta
    source_response_proto = source_response_prototypes(
        source_response,
        source_data.y,
        dataset.num_classes,
    )
    compatibility_logits = response_compatibility_logits(
        target_response,
        source_response_proto,
        temperature=args.meta_temperature,
    )
    return {
        "compatibility_logits": compatibility_logits,
        "source_response_proto": source_response_proto,
        "target_response": target_response,
        "target_logits_clean": target_logits_clean_meta,
        "target_logits_pert": target_logits_pert_meta,
        "source_logits_clean": source_logits_clean_meta,
    }

domain_model = nn.Sequential(
    nn.Linear(encoder_dim, 1),
    nn.Sigmoid()
).to(device)


class Attention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.dense_weight = nn.Linear(in_channels, 1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, inputs):
        stacked = torch.stack(inputs, dim=1)
        weights = F.softmax(self.dense_weight(stacked), dim=1)
        outputs = torch.sum(stacked * weights, dim=1)
        return outputs


Gtransformer = GTModel(out_size=encoder_dim,
                       hidden_size=encoder_dim,
                       pos_enc_size=args.pos_enc_size).to(device)
att_model = Attention(encoder_dim).to(device)

models = [encoder,  Gtransformer, cls_model]

models.extend([att_model])
params = itertools.chain(*[model.parameters() for model in models])
optimizer = torch.optim.Adam(params, lr=args.lr)
optimizer_critic = torch.optim.Adam(domain_model.parameters(), lr=args.lr)
models.extend(domain_model)


def gcn_encode(data, cache_name, mask=None):
    encoded_output = encoder(data.x, data.edge_index, None, "gcn")
    encoder.loss_corr = 0
    if mask is not None:
        encoded_output = encoded_output[mask]
    return encoded_output


def ppmi_encode(data, cache_name, mask=None):
    encoded_output = encoder(
        data.x, data.ppmi_edge_index, data.ppmi_edge_attr, "ppmi")
    if mask is not None:
        encoded_output = encoded_output[mask]
    return encoded_output


def encode(data, cache_name, mask=None):
    gcn_output = gcn_encode(data, cache_name, mask)
    ppmi_output = ppmi_encode(data, cache_name, mask)
    outputs = att_model([gcn_output, ppmi_output])
    if cache_name == 'source':
        return Gtransformer(
            outputs.shape[0], data.edge_index.to(device), outputs, source_pos_enc.to(device))
    else:
        return Gtransformer(
            outputs.shape[0], data.edge_index.to(device), outputs, target_pos_enc.to(device))


def predict(data, cache_name, mask=None):
    encoded_output = encode(data, cache_name, mask)
    logits = cls_model(encoded_output)
    return logits, encoded_output


def evaluate(preds, labels):
    corrects = preds.eq(labels)
    accuracy = corrects.float().mean()
    micro_f1 = f1_score(labels.detach().cpu().numpy(),
                        preds.detach().cpu().numpy(), average="micro")
    macro_f1 = f1_score(labels.detach().cpu().numpy(),
                        preds.detach().cpu().numpy(), average="macro")
    return accuracy, micro_f1, macro_f1


def test(data, cache_name, mask=None):
    for model in models:
        model.eval()
    logits, encoded_output = predict(data, cache_name, mask)
    preds = logits.argmax(dim=1)
    labels = data.y if mask is None else data.y[mask]
    accuracy, micro_f1, macro_f1 = evaluate(preds, labels)
    return micro_f1, macro_f1, encoded_output, accuracy


def train(epoch):
    for model in models:
        model.train()
    optimizer.zero_grad()
    optimizer_critic.zero_grad()


    encoded_source = encode(source_data, "source")
    encoded_target = encode(target_data, "target")

    source_logits = classifier_forward(encoded_source)
    target_logits = classifier_forward(encoded_target)


    CRITIC_ITERATIONS = 10
    for inner_iter in range(CRITIC_ITERATIONS):

        source_domain_preds = domain_model(encoded_source).reshape(-1)
        target_domain_preds = domain_model(encoded_target).reshape(-1)
        gp = gradient_penalty(
            domain_model, encoded_source, encoded_target, 'gpu')
        loss_critic = (
            -torch.abs(torch.mean(source_domain_preds) -
                       torch.mean(target_domain_preds))+args.lambda_gp*gp
        )
        optimizer_critic.zero_grad()
        loss_critic.backward(retain_graph=True)
        optimizer_critic.step()

    source_domain_preds_1 = domain_model(encoded_source).reshape(-1)
    target_domain_preds_1 = domain_model(encoded_target).reshape(-1)
    loss_grl = torch.abs(torch.mean(source_domain_preds_1) -
                         torch.mean(target_domain_preds_1))
    cls_loss = loss_func(source_logits, source_data.y)

    for model in models:
        for name, param in model.named_parameters():
            if "weight" in name:
                cls_loss = cls_loss + param.mean() * 3e-3
    loss = cls_loss + loss_grl*args.lambda_b

    target_probs = F.softmax(target_logits, dim=-1)
    target_probs = torch.clamp(target_probs, min=1e-9, max=1.0)

    loss_entropy = torch.mean(
        torch.sum(-target_probs * torch.log(target_probs), dim=-1))

    entropy_weight = min(epoch / args.entropy_ramp_epochs, 1.0) * 0.01
    loss = loss + loss_entropy * entropy_weight

    calibration_active = (
        args.use_bull
        and epoch >= args.pl_warmup
        and (
            args.lambda_pl > 0
            or (args.use_align_loss and args.lambda_align > 0)
        )
    )
    bilevel_active = (
        args.use_bull
        and epoch >= args.meta_warmup
        and args.lambda_meta > 0
    )

    if calibration_active or bilevel_active:
        source_pert, target_pert = perturb_graph_pair(
            source_data,
            target_data,
            args.perturb_type,
            args.feat_mask_rate,
            args.edge_drop_rate,
        )
        encoded_source_pert = encode(source_pert, "source")
        encoded_target_pert = encode(target_pert, "target")
        target_logits_pert = classifier_forward(encoded_target_pert)

        source_response = encoded_source - encoded_source_pert
        target_response = encoded_target - encoded_target_pert
        adapted_params = None
        adapted_outputs = None

        if bilevel_active:
            adapted_params, _ = meta_adapt_classifier(
                encoded_source,
                encoded_source_pert,
            )
            adapted_outputs = adapted_response_outputs(
                encoded_source,
                encoded_source_pert,
                encoded_target,
                encoded_target_pert,
                adapted_params,
            )

        if calibration_active and args.lambda_pl > 0:
            # Pseudo-labels and credibility weights are stop-gradient teachers.
            with torch.no_grad():
                teacher_probs = target_probs.detach()
                neighbor_scores = neighbor_evidence(
                    target_data,
                    teacher_probs,
                    args.neighbor_type,
                )
                source_proto = source_response_prototypes(
                    source_response.detach(),
                    source_data.y,
                    dataset.num_classes,
                )
                compatibility_logits = (
                    adapted_outputs["compatibility_logits"].detach()
                    if adapted_outputs is not None
                    else None
                )
                pseudo_labels = closed_form_pseudo_label(
                    teacher_probs,
                    neighbor_scores,
                    args.lambda_nei,
                    compatibility_logits=compatibility_logits,
                    lambda_g=args.lambda_g,
                ).detach()
                pl_weights, _, _ = credibility_weights(
                    pseudo_labels,
                    target_response.detach(),
                    source_proto,
                    args.gamma,
                    args.eta,
                    use_alignment=args.use_align_weight,
                )
                pl_weights = pl_weights.detach()

            loss_pl = weighted_kl_loss(
                pseudo_labels,
                target_logits_pert,
                pl_weights,
                args.pl_conf_threshold,
            )
            loss = loss + args.lambda_pl * loss_pl

        if calibration_active and args.use_align_loss and args.lambda_align > 0:
            loss_align = global_response_alignment_loss(
                source_response,
                target_response,
            )
            loss = loss + args.lambda_align * loss_align

        if bilevel_active:
            meta_target_probs = F.softmax(
                adapted_outputs["target_logits_clean"],
                dim=-1,
            )
            meta_target_probs = torch.clamp(meta_target_probs, min=1e-9, max=1.0)
            meta_neighbor_scores = neighbor_evidence(
                target_data,
                meta_target_probs,
                args.neighbor_type,
            )
            meta_pseudo_labels = closed_form_pseudo_label(
                meta_target_probs,
                meta_neighbor_scores,
                args.lambda_nei,
                compatibility_logits=adapted_outputs["compatibility_logits"],
                lambda_g=args.lambda_g,
            )
            meta_pl_weights, _, _ = credibility_weights(
                meta_pseudo_labels.detach(),
                adapted_outputs["target_response"].detach(),
                adapted_outputs["source_response_proto"].detach(),
                args.gamma,
                args.eta,
                use_alignment=args.use_align_weight,
            )
            loss_meta_pl = weighted_kl_loss(
                meta_pseudo_labels.detach(),
                adapted_outputs["target_logits_pert"],
                meta_pl_weights.detach(),
                args.pl_conf_threshold,
            )
            loss_meta_source = loss_func(
                adapted_outputs["source_logits_clean"],
                source_data.y,
            )
            loss_meta_entropy = torch.mean(
                torch.sum(
                    -meta_target_probs * torch.log(meta_target_probs.clamp_min(1e-9)),
                    dim=-1,
                )
            )
            loss_meta = (
                loss_meta_pl
                + args.beta_s * loss_meta_source
                + args.beta_e * loss_meta_entropy
            )
            loss = loss + args.lambda_meta * loss_meta

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


profile_start = time.perf_counter()
for epoch in range(1, args.epochs + 1):
    train(epoch)

with torch.no_grad():
    src_micro_f1, src_macro_f1, _, source_acc = test(source_data, "source")
    tgt_micro_f1, tgt_macro_f1, _, target_acc = test(target_data, "target")

elapsed_seconds = time.perf_counter() - profile_start
output_dir = args.output_root / args.task / f"seed_{args.seed}"
output_dir.mkdir(parents=True, exist_ok=True)
result = {
    "backbone": "DFT",
    "method": "BULL" if args.use_bull else "DFT",
    "source": args.source,
    "target": args.target,
    "seed": args.seed,
    "epochs_completed": args.epochs,
    "source_accuracy": float(source_acc),
    "source_micro_f1": float(src_micro_f1),
    "source_macro_f1": float(src_macro_f1),
    "target_accuracy": float(target_acc),
    "target_micro_f1": float(tgt_micro_f1),
    "target_macro_f1": float(tgt_macro_f1),
    "elapsed_seconds": elapsed_seconds,
}
(output_dir / "result.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8",
)
print(json.dumps(result, indent=2))
