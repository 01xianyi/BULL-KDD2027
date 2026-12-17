"""PPMI preprocessing utilities for the graph-domain datasets."""

import numpy as np
import scipy.sparse as sp


def MyScaleSimMat(matrix):
    """Apply L1 row normalization to a dense or sparse matrix."""
    row_sum = np.asarray(matrix.sum(axis=1), dtype=np.float32)
    inverse = np.power(row_sum, -1).flatten()
    inverse[np.isinf(inverse)] = 0.0
    return sp.diags(inverse).dot(matrix)


def AggTranProbMat(graph, steps):
    """Aggregate transition probabilities over multiple graph steps."""
    transition = MyScaleSimMat(graph)
    transition = sp.csc_matrix.toarray(transition)
    running = transition
    aggregate = transition
    for step in np.arange(2, steps + 1):
        running = np.matmul(running, transition)
        aggregate = aggregate + running / step
    return aggregate


def ComputePPMI(transition):
    """Compute the positive pointwise mutual information matrix."""
    np.fill_diagonal(transition, 0)
    transition = MyScaleSimMat(transition)
    num_rows = transition.shape[0]
    column_sum = np.sum(transition, axis=0)
    column_sum[column_sum == 0] = 1
    ppmi = np.log((float(num_rows) * transition) / column_sum[None, :])
    ppmi[np.isnan(ppmi)] = 0
    ppmi[ppmi < 0] = 0
    return ppmi
