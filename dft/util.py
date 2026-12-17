"""Small utilities required by the DFT training entry point."""

import argparse

import torch


def str2bool(value):
    """Parse common command-line representations of Boolean values."""
    if isinstance(value, bool):
        return value
    if value.lower() in {"yes", "true", "t", "y", "1"}:
        return True
    if value.lower() in {"no", "false", "f", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError(f"Unsupported Boolean value: {value}")


def gradient_penalty(critic, source, target, device=None):
    """Compute the WGAN gradient penalty on source and target embeddings."""
    del device
    inputs = torch.vstack([source, target])
    scores = critic(inputs)
    gradient = torch.autograd.grad(
        inputs=inputs,
        outputs=scores,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradient = gradient.view(gradient.shape[0], -1)
    gradient_norm = gradient.norm(2, dim=1)
    return torch.mean((gradient_norm - 1) ** 2)
