import torch
import json
from torch_geometric.data import Data


# V1 features (9-dim, for backward compatibility)
FEATURE_KEYS = [
    "n_instructions", "n_arithmetic", "n_memory", "n_branches",
    "n_calls", "n_comparisons", "n_phi", "n_cast", "has_return"
]

# V2 features (21-dim, with loop/dataflow/structural features + function_id)
FEATURE_KEYS_V2 = [
    "n_instructions", "n_arithmetic", "n_memory", "n_branches",
    "n_calls", "n_comparisons", "n_phi", "n_cast", "has_return",
    "n_defs", "n_uses", "n_live_in_estimate",
    "loop_depth", "loop_body_size", "n_loop_exits", "is_loop_header",
    "n_successors", "n_predecessors", "n_select", "n_gep",
    "function_id"
]

EDGE_TYPE_MAP = {"tree": 0, "forward": 1, "back": 2, "cross": 3}

# Current input dimension (number of node features)
INPUT_DIM = len(FEATURE_KEYS_V2)  # 21


def load_graph(cfg_path="cfg.json"):
    """
    Load CFG from JSON and build a PyTorch Geometric Data object.
    Supports both v1 (9-dim, no edge features) and v2 (20-dim + edge features) formats.
    """

    with open(cfg_path) as f:
        data = json.load(f)

    nodes = data["nodes"]
    cfg_version = data.get("cfg_version", 1)

    # Select feature keys based on version
    feature_keys = FEATURE_KEYS_V2 if cfg_version >= 2 else FEATURE_KEYS

    label_to_idx = {node["label"]: i for i, node in enumerate(nodes)}

    # Build node features
    features = []
    for node in nodes:
        feat = node.get("features", {})
        vec = [feat.get(k, 0) for k in feature_keys]
        features.append(vec)

    x = torch.tensor(features, dtype=torch.float)

    # Normalize features per-column
    if x.shape[0] > 1:
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True).clamp(min=1e-6)
        x = (x - mean) / std

    # Build edge index and edge features
    src_list, dst_list = [], []
    edge_features = []

    if cfg_version >= 2:
        # V2: edges are dicts with {src, dst, type, features}
        for edge in data["edges"]:
            src_label = edge["src"]
            dst_label = edge["dst"]
            if src_label in label_to_idx and dst_label in label_to_idx:
                src_list.append(label_to_idx[src_label])
                dst_list.append(label_to_idx[dst_label])
                edge_features.append(edge.get("features", [0, 0, 0]))
    else:
        # V1: edges are [src, dst] pairs
        for src_label, dst_label in data["edges"]:
            if src_label in label_to_idx and dst_label in label_to_idx:
                src_list.append(label_to_idx[src_label])
                dst_list.append(label_to_idx[dst_label])

    if src_list:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    # Build edge_attr tensor
    if edge_features:
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
    else:
        edge_attr = None

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
