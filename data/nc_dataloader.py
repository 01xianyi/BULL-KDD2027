"""Node classification datasets adapted from https://github.com/Skyorca/OpenGDA."""

import torch
import numpy as np
import scipy.sparse as sp
import scipy.io as sio
from sklearn.decomposition import PCA
from torch_geometric.data import InMemoryDataset, Data
from torch_geometric.datasets import Planetoid
from data.utils import AggTranProbMat, ComputePPMI, MyScaleSimMat
import os


MAT_NAME_ALIASES = {
    "dblp": "dblpv7.mat",
    "citation": "citationv1.mat",
    "acm": "acmv9.mat",
    "Blog1": "Blog1.mat",
    "Blog2": "Blog2.mat",
}


def resolve_mat_path(raw_dir, name):
    nested_path = os.path.join(raw_dir, f"{name}.mat")
    if os.path.exists(nested_path):
        return nested_path

    # Also accept the flat MATLAB layout used by the original benchmark.
    data_dir = os.path.abspath(os.path.join(raw_dir, os.pardir, os.pardir, os.pardir))
    candidates = [os.path.join(data_dir, f"{name}.mat")]
    if name in MAT_NAME_ALIASES:
        candidates.append(os.path.join(data_dir, MAT_NAME_ALIASES[name]))

    for path in candidates:
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        f"Cannot find {name}.mat under {raw_dir} or flat data directory {data_dir}."
    )


class CitationDomainData(InMemoryDataset):

    def __init__(self, root, name, use_pca=False, pca_dim=1000, transform=None, pre_transform=None, pre_filter=None):
        self.name = name
        self.use_pca = use_pca
        self.dim = pca_dim
        super(CitationDomainData, self).__init__(
            root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return [f'{self.name}.mat']

    @property
    def processed_file_names(self):
        if self.use_pca:
            return [f'data_pca_{self.dim}.pt']
        else:
            return ['data.pt']

    def feature_compression(self, features):
        """Compress node features with PCA."""
        features = features.toarray()
        feat = sp.lil_matrix(
            PCA(n_components=self.dim, random_state=0).fit_transform(features))
        return feat.toarray()

    def process(self):
        net = sio.loadmat(resolve_mat_path(self.raw_dir, self.name))
        features, adj, labels = net['attrb'], net['network'], net['group']
        if not isinstance(features, sp.lil_matrix):
            features = sp.lil_matrix(features)
        # citation networks do not use PCA, but blog networks use
        if self.use_pca:
            features = self.feature_compression(features)
            features = torch.from_numpy(features).to(torch.float)
        else:
            features = torch.from_numpy(features.todense()).to(torch.float)
        if not isinstance(adj, sp.coo_matrix):
            adj = sp.coo_matrix(adj)

        indices = np.vstack([adj.row, adj.col])
        edge_index = torch.tensor(indices, dtype=torch.long)

        A_k = AggTranProbMat(adj, 3)
        PPMI_ = ComputePPMI(A_k)
        n_PPMI_ = MyScaleSimMat(PPMI_)  # row normalized PPMI
        n_PPMI_mx = sp.coo_matrix(n_PPMI_)
        ppmi_edge_index = torch.tensor(
            np.vstack([n_PPMI_mx.row, n_PPMI_mx.col]), dtype=torch.long)
        ppmi_edge_attr = torch.tensor(n_PPMI_mx.data, dtype=torch.float32)
        # label is float: to support BCEWithLogits loss
        y = torch.from_numpy(np.array(labels)).to(torch.float)
        data_list = []
        graph = Data(x=features, edge_index=edge_index,
                     ppmi_edge_index=ppmi_edge_index, ppmi_edge_attr=ppmi_edge_attr, y=y)
        # train-val-test split
        random_node_indices = np.random.permutation(y.shape[0])
        train_size = int(len(random_node_indices) * 0.7)
        val_size = int(len(random_node_indices) * 0.1)
        train_node_indices = random_node_indices[:train_size]
        val_node_indices = random_node_indices[train_size:train_size+val_size]
        test_node_indices = random_node_indices[train_size+val_size:]
        train_mask = torch.zeros([y.shape[0]], dtype=torch.uint8)
        train_mask[train_node_indices] = 1
        train_mask = train_mask.bool()
        val_mask = torch.zeros([y.shape[0]], dtype=torch.uint8)
        val_mask[val_node_indices] = 1
        val_mask = val_mask.bool()
        test_mask = torch.zeros([y.shape[0]], dtype=torch.uint8)
        test_mask[test_node_indices] = 1
        test_mask = test_mask.bool()
        graph.train_mask = train_mask
        graph.val_mask = val_mask
        graph.test_mask = test_mask
        if self.pre_transform is not None:
            graph = self.pre_transform(graph)
        data_list.append(graph)
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


class BlogDomainData(InMemoryDataset):
    def __init__(self, root, name, use_pca=False, pca_dim=1000, transform=None, pre_transform=None, pre_filter=None):
        self.name = name
        self.use_pca = use_pca
        self.dim = pca_dim
        super(BlogDomainData, self).__init__(
            root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return [f'{self.name}.mat']

    @property
    def processed_file_names(self):
        if self.use_pca:
            return [f'data_pca_{self.dim}.pt']
        else:
            return ['data.pt']

    def feature_compression(self, features):
        """Compress node features with PCA."""
        features = features.toarray()
        feat = sp.lil_matrix(
            PCA(n_components=self.dim, random_state=0).fit_transform(features))
        return feat.toarray()

    def process(self):
        net = sio.loadmat(resolve_mat_path(self.raw_dir, self.name))
        features, adj, labels = net['attrb'], net['network'], net['group']
        if not isinstance(features, sp.lil_matrix):
            features = sp.lil_matrix(features)
        # citation networks do not use PCA, but blog networks use
        if self.use_pca:
            features = self.feature_compression(features)
            features = torch.from_numpy(features).to(torch.float)
        else:
            features = features.todense().astype(float)
            features = torch.from_numpy(features).to(torch.float)
        if not isinstance(adj, sp.coo_matrix):
            adj = sp.coo_matrix(adj)
        # PyG expects a long COO edge-index tensor.
        indices = np.vstack([adj.row, adj.col])
        edge_index = torch.tensor(indices, dtype=torch.long)
        A_k = AggTranProbMat(adj, 3)
        PPMI_ = ComputePPMI(A_k)
        n_PPMI_ = MyScaleSimMat(PPMI_)  # row normalized PPMI
        n_PPMI_mx = sp.coo_matrix(n_PPMI_)
        ppmi_edge_index = torch.tensor(
            np.vstack([n_PPMI_mx.row, n_PPMI_mx.col]), dtype=torch.long)
        ppmi_edge_attr = torch.tensor(n_PPMI_mx.data, dtype=torch.float32)
        # label is float: to support BCEWithLogits loss
        y = torch.from_numpy(np.array(labels)).to(torch.float)
        data_list = []
        graph = Data(x=features, edge_index=edge_index,
                     ppmi_edge_index=ppmi_edge_index, ppmi_edge_attr=ppmi_edge_attr, y=y)
        # train-val-test split
        random_node_indices = np.random.permutation(y.shape[0])
        train_size = int(len(random_node_indices) * 0.7)
        val_size = int(len(random_node_indices) * 0.1)
        train_node_indices = random_node_indices[:train_size]
        val_node_indices = random_node_indices[train_size:train_size+val_size]
        test_node_indices = random_node_indices[train_size+val_size:]
        train_mask = torch.zeros([y.shape[0]], dtype=torch.uint8)
        train_mask[train_node_indices] = 1
        train_mask = train_mask.bool()
        val_mask = torch.zeros([y.shape[0]], dtype=torch.uint8)
        val_mask[val_node_indices] = 1
        val_mask = val_mask.bool()
        test_mask = torch.zeros([y.shape[0]], dtype=torch.uint8)
        test_mask[test_node_indices] = 1
        test_mask = test_mask.bool()
        graph.train_mask = train_mask
        graph.val_mask = val_mask
        graph.test_mask = test_mask
        if self.pre_transform is not None:
            graph = self.pre_transform(graph)
        data_list.append(graph)
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


class PubmedDomainData(InMemoryDataset):
    def __init__(self, root, name, split_seed=1735, transform=None, pre_transform=None, pre_filter=None):
        self.name = name
        self.split_seed = split_seed
        super(PubmedDomainData, self).__init__(
            root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [f'data_split{self.split_seed}.pt']

    def process(self):
        # Use the fixed benchmark split for Pubmed1 and Pubmed2.
        planetoid_root = os.path.abspath(os.path.join(self.root, os.pardir, "planetoid"))
        full_data = Planetoid(root=planetoid_root, name="PubMed")[0]
        num_nodes = full_data.num_nodes
        split_size = num_nodes // 2
        rng = np.random.RandomState(self.split_seed)
        perm = rng.permutation(num_nodes)
        selected = perm[:split_size] if self.name == "Pubmed1" else perm[split_size:]
        selected = np.sort(selected)

        old_to_new = -np.ones(num_nodes, dtype=np.int64)
        old_to_new[selected] = np.arange(selected.shape[0])
        src = full_data.edge_index[0].cpu().numpy()
        dst = full_data.edge_index[1].cpu().numpy()
        edge_mask = (old_to_new[src] >= 0) & (old_to_new[dst] >= 0)
        row = old_to_new[src[edge_mask]]
        col = old_to_new[dst[edge_mask]]
        edge_index = torch.tensor(np.vstack([row, col]), dtype=torch.long)

        features = full_data.x[selected].to(torch.float)
        labels = full_data.y[selected].to(torch.long)
        y = torch.eye(int(full_data.y.max().item()) + 1)[labels].to(torch.float)

        adj = sp.coo_matrix((np.ones_like(row), (row, col)), shape=(selected.shape[0], selected.shape[0]))
        A_k = AggTranProbMat(adj, 3)
        PPMI_ = ComputePPMI(A_k)
        n_PPMI_ = MyScaleSimMat(PPMI_)
        n_PPMI_mx = sp.coo_matrix(n_PPMI_)
        ppmi_edge_index = torch.tensor(
            np.vstack([n_PPMI_mx.row, n_PPMI_mx.col]), dtype=torch.long)
        ppmi_edge_attr = torch.tensor(n_PPMI_mx.data, dtype=torch.float32)

        graph = Data(x=features, edge_index=edge_index,
                     ppmi_edge_index=ppmi_edge_index, ppmi_edge_attr=ppmi_edge_attr, y=y)
        random_node_indices = np.random.permutation(y.shape[0])
        train_size = int(len(random_node_indices) * 0.7)
        val_size = int(len(random_node_indices) * 0.1)
        train_node_indices = random_node_indices[:train_size]
        val_node_indices = random_node_indices[train_size:train_size+val_size]
        test_node_indices = random_node_indices[train_size+val_size:]
        train_mask = torch.zeros([y.shape[0]], dtype=torch.uint8)
        train_mask[train_node_indices] = 1
        graph.train_mask = train_mask.bool()
        val_mask = torch.zeros([y.shape[0]], dtype=torch.uint8)
        val_mask[val_node_indices] = 1
        graph.val_mask = val_mask.bool()
        test_mask = torch.zeros([y.shape[0]], dtype=torch.uint8)
        test_mask[test_node_indices] = 1
        graph.test_mask = test_mask.bool()
        if self.pre_transform is not None:
            graph = self.pre_transform(graph)
        data, slices = self.collate([graph])
        torch.save((data, slices), self.processed_paths[0])


def dataloader_nc(
    dataset_name,
    collection_name,
    blog_use_pca=True,
    data_root="data",
):

    np.random.seed(200)
    torch.manual_seed(200)
    if dataset_name == "citation":
        dataloader = CitationDomainData
    elif dataset_name == 'blog':
        dataloader = BlogDomainData
    elif dataset_name == 'pubmed':
        dataloader = PubmedDomainData
    else:
        raise NotImplementedError
    dataset_kwargs = {}
    if dataset_name == 'blog' and blog_use_pca:
        # Match the PCA preprocessing used by the benchmark implementation.
        dataset_kwargs["use_pca"] = True
    dataset = dataloader(
        root=os.path.join(data_root, dataset_name, collection_name),
        name=collection_name,
        **dataset_kwargs,
    )
    return dataset
