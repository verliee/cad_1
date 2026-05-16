import os
import json
import math
import random
from glob import glob
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(BASE_DIR, "data", "samples_v1")
SPLIT_DIR = os.path.join(BASE_DIR, "data", "splits")
TRAIN_SPLIT_PATH = os.path.join(SPLIT_DIR, "train.txt")
VAL_SPLIT_PATH = os.path.join(SPLIT_DIR, "val.txt")
TEST_SPLIT_PATH = os.path.join(SPLIT_DIR, "test.txt")
SAVE_DIR = os.path.join(BASE_DIR, "runs", "lesson7_face_gnn_v1")

SEED = 42
NUM_EPOCHS = 180
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 5e-5
HIDDEN_DIM = 128
DROPOUT = 0.12
VAL_RATIO = 0.2
PRINT_EVERY = 1
USE_MANUAL_SPLIT = True
SHUFFLE_TRAIN_SAMPLES = True
EARLY_STOP_PATIENCE = 35
MODEL_NAME = "best_face_gnn.pt"
MODEL_VARIANT = "residual_edge_local_fusion_v1_augmented_cad_features"
PREVIEW_SAMPLE_COUNT = 10
FEATURE_MODE = "drop_orientation"
METRIC_MIN_DELTA = 1e-4
LOSS_MIN_DELTA = 1e-5
PERFECT_VAL_PATIENCE = 5
CLASS_WEIGHT_MODE = "sqrt_balanced"
CLASS_WEIGHT_MAX_RATIO = 40.0
CLASS_WEIGHT_MULTIPLIER = {
    "through_hole": 1.35,
    "blind_hole": 1.35,
    "fillet": 1.25,
    "chamfer": 1.50,
}
CHAMFER_BACKGROUND_MARGIN = 1.0
CHAMFER_MARGIN_LOSS_WEIGHT = 0.35
FEATURE_BACKGROUND_MARGIN = 0.6
FEATURE_MARGIN_LOSS_WEIGHT = 0.2
BACKGROUND_NEGATIVE_MARGIN = 0.35
BACKGROUND_NEGATIVE_MARGIN_LOSS_WEIGHT = 0.12
BACKGROUND_FP_PENALTY = 0.35
USE_FEATURE_DECISION_FILTER = True
FEATURE_MIN_PROB = {
    "through_hole": 0.45,
    "blind_hole": 0.45,
    "fillet": 0.45,
    "chamfer": 0.55,
}
FEATURE_MIN_MARGIN_OVER_BACKGROUND = {
    "through_hole": 0.02,
    "blind_hole": 0.02,
    "fillet": 0.02,
    "chamfer": 0.08,
}
USE_FEATURE_NORMALIZATION = True
FEATURE_NORM_EPS = 1e-6
USE_AUTO_DECISION_CALIBRATION = True
CALIBRATION_TARGET_CLASS_ACC = 0.99
CALIBRATION_TARGET_BACKGROUND_ACC = 0.995
CALIBRATION_BACKGROUND_FP_PENALTY = 0.65
USE_MIXED_PRECISION = False
GRAD_CLIP_NORM = 2.0
MAX_NONFINITE_BATCHES_PER_EPOCH = 8

FEATURE_MODE_RAW = "raw"
FEATURE_MODE_DROP_ORIENTATION = "drop_orientation"


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: str, verbose=True):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"已保存: {path}")


def find_all_sample_paths(samples_dir: str):
    sample_paths = sorted(glob(os.path.join(samples_dir, "*_sample.json")))
    if len(sample_paths) == 0:
        raise RuntimeError(f"目录 {samples_dir} 下没有找到任何 sample json 文件")
    return sample_paths


def normalize_edge_index(edge_index):
    edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)

    if edge_index_tensor.ndim == 2 and edge_index_tensor.shape[0] == 2:
        return edge_index_tensor

    if edge_index_tensor.ndim == 2 and edge_index_tensor.shape[1] == 2:
        return edge_index_tensor.t().contiguous()

    raise ValueError(f"edge_index 形状不合法: {tuple(edge_index_tensor.shape)}")


def load_one_sample(path: str):
    data = load_json(path)

    x = torch.tensor(data["x"], dtype=torch.float32)
    edge_index = normalize_edge_index(data["edge_index"])
    edge_attr = torch.tensor(data["edge_attr"], dtype=torch.float32)
    y_face = torch.tensor(data["y_face"], dtype=torch.long)
    feature_instance_id = torch.tensor(data["feature_instance_id"], dtype=torch.long)

    return {
        "sample_name": data["sample_name"],
        "path": path,
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "y_face": y_face,
        "feature_instance_id": feature_instance_id,
        "meta": data["meta"],
        "face_metadata": data["face_metadata"],
    }


def load_one_sample_for_model(path: str, feature_mode: str, norm_stats=None):
    sample = load_one_sample(path)
    sample["x"] = transform_node_features(sample["x"], feature_mode)
    if norm_stats is not None:
        sample["x"] = apply_tensor_norm(sample["x"], norm_stats["x_mean"], norm_stats["x_std"])
        sample["edge_attr"] = apply_tensor_norm(
            sample["edge_attr"],
            norm_stats["edge_mean"],
            norm_stats["edge_std"],
        )
    return sample


def build_sample_index(samples_dir: str):
    sample_paths = find_all_sample_paths(samples_dir)

    samples = []
    for path in sample_paths:
        data = load_json(path)
        samples.append({
            "sample_name": data["sample_name"],
            "path": path,
            "meta": data["meta"],
        })

    return samples


def check_dataset_consistency(samples):
    if len(samples) == 0:
        raise RuntimeError("没有样本可检查")

    first_meta = samples[0]["meta"]
    first_node_dim = first_meta["node_feature_dim"]
    first_edge_dim = first_meta["edge_feature_dim"]
    first_label_vocab = first_meta["label_vocab"]

    for sample in samples:
        sample_meta = sample["meta"]
        if sample_meta["node_feature_dim"] != first_node_dim:
            raise ValueError(f"{sample['sample_name']} 的 node_feature_dim 不一致")
        if sample_meta["edge_feature_dim"] != first_edge_dim:
            raise ValueError(f"{sample['sample_name']} 的 edge_feature_dim 不一致")
        if sample_meta["label_vocab"] != first_label_vocab:
            raise ValueError(f"{sample['sample_name']} 的 label_vocab 不一致")

    return {
        "node_feature_dim": first_node_dim,
        "edge_feature_dim": first_edge_dim,
        "label_vocab": first_label_vocab,
    }


def read_name_list(path):
    if not os.path.exists(path):
        raise RuntimeError(f"找不到划分文件: {path}")

    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line)
    return names


def split_train_val(samples, val_ratio=0.2, seed=42):
    if len(samples) < 2:
        raise RuntimeError("样本数量少于 2，没法做训练/验证划分")

    indices = list(range(len(samples)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    if len(samples) == 2:
        train_indices = indices[:1]
        val_indices = indices[1:]
    else:
        val_count = max(1, int(math.ceil(len(samples) * val_ratio)))
        val_indices = indices[:val_count]
        train_indices = indices[val_count:]
        if len(train_indices) == 0:
            raise RuntimeError("划分后训练集为空，请检查样本数量")

    train_samples = [samples[i] for i in train_indices]
    val_samples = [samples[i] for i in val_indices]
    return train_samples, val_samples


def manual_split_train_val(samples, train_split_path, val_split_path):
    train_names = set(read_name_list(train_split_path))
    val_names = set(read_name_list(val_split_path))

    if len(train_names & val_names) > 0:
        raise RuntimeError(f"train.txt 和 val.txt 有重复样本: {sorted(train_names & val_names)}")

    name_to_sample = {sample["sample_name"]: sample for sample in samples}

    missing_train = sorted(name for name in train_names if name not in name_to_sample)
    missing_val = sorted(name for name in val_names if name not in name_to_sample)

    if missing_train:
        raise RuntimeError(f"train.txt 中这些样本不存在于 {SAMPLES_DIR}: {missing_train}")
    if missing_val:
        raise RuntimeError(f"val.txt 中这些样本不存在于 {SAMPLES_DIR}: {missing_val}")

    train_samples = [name_to_sample[name] for name in sorted(train_names)]
    val_samples = [name_to_sample[name] for name in sorted(val_names)]

    if len(train_samples) == 0 or len(val_samples) == 0:
        raise RuntimeError("手动划分后 train 或 val 为空")

    return train_samples, val_samples


def manual_split_train_val_test(samples, train_split_path, val_split_path, test_split_path):
    train_names = set(read_name_list(train_split_path))
    val_names = set(read_name_list(val_split_path))
    test_names = set(read_name_list(test_split_path)) if os.path.exists(test_split_path) else set()

    if len(train_names & val_names) > 0:
        raise RuntimeError(f"train.txt 和 val.txt 有重复样本: {sorted(train_names & val_names)}")
    if len(train_names & test_names) > 0:
        raise RuntimeError(f"train.txt 和 test.txt 有重复样本: {sorted(train_names & test_names)}")
    if len(val_names & test_names) > 0:
        raise RuntimeError(f"val.txt 和 test.txt 有重复样本: {sorted(val_names & test_names)}")

    name_to_sample = {sample["sample_name"]: sample for sample in samples}

    def check_missing(names, split_name):
        missing = sorted(name for name in names if name not in name_to_sample)
        if missing:
            raise RuntimeError(f"{split_name} 中这些样本不存在于 {SAMPLES_DIR}: {missing}")

    check_missing(train_names, "train.txt")
    check_missing(val_names, "val.txt")
    check_missing(test_names, "test.txt")

    train_samples = [name_to_sample[name] for name in sorted(train_names)]
    val_samples = [name_to_sample[name] for name in sorted(val_names)]

    if len(train_samples) == 0 or len(val_samples) == 0:
        raise RuntimeError("手动划分后 train 或 val 为空")

    if test_names:
        test_samples = [name_to_sample[name] for name in sorted(test_names)]
    else:
        used_names = train_names | val_names
        leftover_names = sorted(name for name in name_to_sample.keys() if name not in used_names)
        test_samples = [name_to_sample[name] for name in leftover_names]

    return train_samples, val_samples, test_samples


def transform_node_features(x, feature_mode):
    if feature_mode == FEATURE_MODE_RAW:
        return x

    if feature_mode != FEATURE_MODE_DROP_ORIENTATION:
        raise ValueError(f"未知 feature_mode: {feature_mode}")

    x = x.clone()

    orientation_indices = [
        20, 21, 22,  # sample_normal
        33, 34, 35,  # axis_dir
        36, 37, 38,  # plane_normal
    ]
    for idx in orientation_indices:
        if idx < x.shape[1]:
            x[:, idx] = 0.0

    return x


def apply_tensor_norm(tensor, mean, std):
    return (tensor - mean.to(tensor.device)) / torch.clamp(std.to(tensor.device), min=FEATURE_NORM_EPS)


def compute_feature_norm_stats(train_samples, feature_mode):
    node_tensors = []
    edge_tensors = []

    for sample_meta in train_samples:
        sample = load_one_sample(sample_meta["path"])
        node_tensors.append(transform_node_features(sample["x"], feature_mode))
        edge_tensors.append(sample["edge_attr"])

    x_all = torch.cat(node_tensors, dim=0)
    edge_all = torch.cat(edge_tensors, dim=0)

    return {
        "x_mean": x_all.mean(dim=0),
        "x_std": torch.clamp(x_all.std(dim=0, unbiased=False), min=FEATURE_NORM_EPS),
        "edge_mean": edge_all.mean(dim=0),
        "edge_std": torch.clamp(edge_all.std(dim=0, unbiased=False), min=FEATURE_NORM_EPS),
    }


def tensor_norm_stats_to_json(norm_stats):
    if norm_stats is None:
        return None
    return {
        "x_mean": norm_stats["x_mean"].cpu().tolist(),
        "x_std": norm_stats["x_std"].cpu().tolist(),
        "edge_mean": norm_stats["edge_mean"].cpu().tolist(),
        "edge_std": norm_stats["edge_std"].cpu().tolist(),
    }


def compute_class_weights(
    train_samples,
    num_classes,
    id_to_label_name=None,
    mode=CLASS_WEIGHT_MODE,
    max_ratio=CLASS_WEIGHT_MAX_RATIO,
):
    counter = Counter()
    for sample in train_samples:
        data = load_json(sample["path"])
        counter.update(data["y_face"])

    weights = []
    total = sum(counter.values())

    for class_id in range(num_classes):
        count = counter.get(class_id, 0)
        if count == 0:
            weights.append(0.0)
        else:
            balanced = total / (num_classes * count)
            if mode == "balanced":
                weight = balanced
            elif mode == "sqrt_balanced":
                # 标准 inverse-frequency 对 chamfer 这种小类太激进，容易把背景误报成 chamfer。
                # 开平方保留少数类补偿，但降低假阳性压力。
                weight = math.sqrt(balanced)
            elif mode == "none":
                weight = 1.0
            else:
                raise ValueError(f"未知 CLASS_WEIGHT_MODE: {mode}")
            weights.append(weight)

    if id_to_label_name is not None:
        for class_id, weight in enumerate(weights):
            label_name = id_to_label_name.get(class_id)
            if label_name in CLASS_WEIGHT_MULTIPLIER:
                weights[class_id] = weight * float(CLASS_WEIGHT_MULTIPLIER[label_name])

    positive_weights = [w for w in weights if w > 0.0]
    if positive_weights:
        mean_weight = sum(positive_weights) / len(positive_weights)
        weights = [(w / mean_weight if w > 0.0 else 0.0) for w in weights]

        min_positive = min(w for w in weights if w > 0.0)
        max_allowed = min_positive * max_ratio
        weights = [min(w, max_allowed) if w > 0.0 else 0.0 for w in weights]

    return torch.tensor(weights, dtype=torch.float32), counter


def aggregate_mean(messages, edge_index, num_nodes):
    feat_dim = messages.shape[1]

    dst = edge_index[1]

    agg = torch.zeros((num_nodes, feat_dim), dtype=messages.dtype, device=messages.device)
    deg = torch.zeros((num_nodes, 1), dtype=messages.dtype, device=messages.device)

    agg.index_add_(0, dst, messages)
    ones = torch.ones((dst.shape[0], 1), dtype=messages.dtype, device=messages.device)
    deg.index_add_(0, dst, ones)

    deg = torch.clamp(deg, min=1.0)
    return agg / deg


def aggregate_max(messages, edge_index, num_nodes):
    feat_dim = messages.shape[1]
    dst = edge_index[1]
    sentinel = torch.finfo(messages.dtype).min

    max_values = torch.full(
        (num_nodes, feat_dim),
        sentinel,
        dtype=messages.dtype,
        device=messages.device,
    )
    if hasattr(max_values, "scatter_reduce_"):
        index = dst[:, None].expand(-1, feat_dim)
        max_values.scatter_reduce_(0, index, messages, reduce="amax", include_self=True)
    else:
        for edge_i, node_i in enumerate(dst.tolist()):
            max_values[node_i] = torch.maximum(max_values[node_i], messages[edge_i])
    return torch.where(max_values == sentinel, torch.zeros_like(max_values), max_values)


def aggregate_min(messages, edge_index, num_nodes):
    feat_dim = messages.shape[1]
    dst = edge_index[1]
    sentinel = torch.finfo(messages.dtype).max

    min_values = torch.full(
        (num_nodes, feat_dim),
        sentinel,
        dtype=messages.dtype,
        device=messages.device,
    )
    if hasattr(min_values, "scatter_reduce_"):
        index = dst[:, None].expand(-1, feat_dim)
        min_values.scatter_reduce_(0, index, messages, reduce="amin", include_self=True)
    else:
        for edge_i, node_i in enumerate(dst.tolist()):
            min_values[node_i] = torch.minimum(min_values[node_i], messages[edge_i])
    return torch.where(min_values == sentinel, torch.zeros_like(min_values), min_values)


def aggregate_edge_stats(edge_index, edge_attr, num_nodes):
    dst = edge_index[1]

    mean = aggregate_mean(edge_attr, edge_index, num_nodes)
    max_values = aggregate_max(edge_attr, edge_index, num_nodes)
    min_values = aggregate_min(edge_attr, edge_index, num_nodes)
    degree = torch.zeros((num_nodes, 1), dtype=edge_attr.dtype, device=edge_attr.device)
    ones = torch.ones((dst.shape[0], 1), dtype=edge_attr.dtype, device=edge_attr.device)
    degree.index_add_(0, dst, ones)
    degree = torch.log1p(degree)
    return torch.cat([mean, max_values, min_values, degree], dim=1)


class EdgeAwareGraphConv(nn.Module):
    def __init__(self, in_dim, edge_dim, out_dim):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.message_mlp = nn.Sequential(
            nn.Linear(in_dim + edge_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.edge_gate = nn.Sequential(
            nn.Linear(edge_dim, out_dim),
            nn.Sigmoid(),
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(out_dim * 3, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x, edge_index, edge_attr):
        src = edge_index[0]
        num_nodes = x.shape[0]

        src_msg = self.message_mlp(torch.cat([x[src], edge_attr], dim=1))
        gate = self.edge_gate(edge_attr)
        messages = src_msg * gate

        neigh_mean = aggregate_mean(messages, edge_index, num_nodes)
        neigh_max = aggregate_max(messages, edge_index, num_nodes)
        self_x = self.self_linear(x)
        return self.out_mlp(torch.cat([self_x, neigh_mean, neigh_max], dim=1))


class ResidualEdgeBlock(nn.Module):
    def __init__(self, hidden_dim, edge_dim, dropout=0.2):
        super().__init__()
        self.conv = EdgeAwareGraphConv(hidden_dim, edge_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        x = self.norm1(x + self.dropout(self.conv(x, edge_index, edge_attr)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class FaceGNNClassifier(nn.Module):
    def __init__(self, in_dim, edge_dim, hidden_dim, num_classes, dropout=0.2):
        super().__init__()
        self.input_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.blocks = nn.ModuleList([
            ResidualEdgeBlock(hidden_dim, edge_dim, dropout=dropout),
            ResidualEdgeBlock(hidden_dim, edge_dim, dropout=dropout),
            ResidualEdgeBlock(hidden_dim, edge_dim, dropout=dropout),
        ])
        self.local_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.edge_summary_mlp = nn.Sequential(
            nn.Linear(edge_dim * 3 + 1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x, edge_index, edge_attr):
        x0 = x
        graph_x = self.input_mlp(x)
        for block in self.blocks:
            graph_x = block(graph_x, edge_index, edge_attr)

        local_x = self.local_mlp(x0)
        edge_x = self.edge_summary_mlp(aggregate_edge_stats(edge_index, edge_attr, x0.shape[0]))
        return self.classifier(torch.cat([graph_x, local_x, edge_x], dim=1))


def build_id_to_label_name(label_vocab):
    id_to_name = {}
    for name, idx in label_vocab.items():
        id_to_name[int(idx)] = name
    return id_to_name


def apply_feature_decision_filter(logits, label_vocab, filter_config=None):
    probs = torch.softmax(logits, dim=1)
    preds = logits.argmax(dim=1)

    if not USE_FEATURE_DECISION_FILTER:
        return preds

    if filter_config is None:
        filter_config = {
            "feature_min_prob": FEATURE_MIN_PROB,
            "feature_min_margin_over_background": FEATURE_MIN_MARGIN_OVER_BACKGROUND,
        }

    feature_min_prob = filter_config.get("feature_min_prob", FEATURE_MIN_PROB)
    feature_min_margin = filter_config.get(
        "feature_min_margin_over_background",
        FEATURE_MIN_MARGIN_OVER_BACKGROUND,
    )

    background_id = label_vocab.get("background", 0)
    background_probs = probs[:, background_id]
    filtered_preds = preds.clone()

    for label_name, min_prob in feature_min_prob.items():
        if label_name not in label_vocab:
            continue

        label_id = int(label_vocab[label_name])
        label_probs = probs[:, label_id]
        min_margin = feature_min_margin.get(label_name, 0.0)
        weak_feature_mask = (
            (preds == label_id) &
            (
                (label_probs < float(min_prob)) |
                ((label_probs - background_probs) < float(min_margin))
            )
        )
        filtered_preds[weak_feature_mask] = background_id

    return filtered_preds


def compute_confusion_matrix(all_targets, all_preds, num_classes):
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for t, p in zip(all_targets, all_preds):
        cm[t, p] += 1
    return cm


def compute_macro_acc(cm):
    num_classes = cm.shape[0]
    class_accs = []
    for cid in range(num_classes):
        total = cm[cid].sum().item()
        correct = cm[cid, cid].item()
        class_accs.append(0.0 if total == 0 else correct / total)
    return sum(class_accs) / len(class_accs)


def compute_per_class_accuracy(cm, id_to_label_name):
    result = {}
    for cid in sorted(id_to_label_name.keys()):
        total = cm[cid].sum().item()
        correct = cm[cid, cid].item()
        result[id_to_label_name[cid]] = {
            "correct": int(correct),
            "total": int(total),
            "acc": 0.0 if total == 0 else correct / total,
        }
    return result


def format_per_class_accuracy(cm, id_to_label_name):
    per_class = compute_per_class_accuracy(cm, id_to_label_name)
    parts = [
        f"{name}={stats['acc']:.4f}"
        for name, stats in per_class.items()
    ]
    return " | ".join(parts)


def compute_background_feature_fp_rate(cm, background_id=0):
    if background_id >= cm.shape[0]:
        return 0.0
    total_bg = cm[background_id].sum().item()
    if total_bg == 0:
        return 0.0
    bg_correct = cm[background_id, background_id].item()
    return (total_bg - bg_correct) / total_bg


def compute_selection_score(macro_acc, cm):
    bg_fp_rate = compute_background_feature_fp_rate(cm)
    return macro_acc - BACKGROUND_FP_PENALTY * bg_fp_rate


def evaluate(model, samples, criterion, device, num_classes, feature_mode, label_vocab, norm_stats=None, filter_config=None):
    model.eval()

    total_loss = 0.0
    total_faces = 0
    total_correct = 0
    all_targets = []
    all_preds = []
    use_amp = device.type == "cuda" and USE_MIXED_PRECISION

    with torch.no_grad():
        for sample_meta in samples:
            sample = load_one_sample_for_model(sample_meta["path"], feature_mode, norm_stats=norm_stats)
            x = sample["x"].to(device)
            edge_index = sample["edge_index"].to(device)
            edge_attr = sample["edge_attr"].to(device)
            y = sample["y_face"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x, edge_index, edge_attr)
                loss = criterion(logits, y)
            preds = apply_feature_decision_filter(logits, label_vocab, filter_config=filter_config)

            total_loss += loss.item() * y.shape[0]
            total_faces += y.shape[0]
            total_correct += (preds == y).sum().item()
            all_targets.extend(y.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_faces, 1)
    acc = total_correct / max(total_faces, 1)
    cm = compute_confusion_matrix(all_targets, all_preds, num_classes)
    macro_acc = compute_macro_acc(cm)
    return avg_loss, acc, macro_acc, cm


def collect_logits_and_targets(model, samples, device, feature_mode, norm_stats=None):
    model.eval()
    all_logits = []
    all_targets = []
    use_amp = device.type == "cuda" and USE_MIXED_PRECISION

    with torch.no_grad():
        for sample_meta in samples:
            sample = load_one_sample_for_model(sample_meta["path"], feature_mode, norm_stats=norm_stats)
            x = sample["x"].to(device)
            edge_index = sample["edge_index"].to(device)
            edge_attr = sample["edge_attr"].to(device)
            y = sample["y_face"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x, edge_index, edge_attr)

            all_logits.append(logits.detach().float().cpu())
            all_targets.append(y.detach().cpu())

    return torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0)


def evaluate_logits_with_filter(logits, targets, num_classes, label_vocab, filter_config):
    preds = apply_feature_decision_filter(logits, label_vocab, filter_config=filter_config)
    cm = compute_confusion_matrix(targets.tolist(), preds.tolist(), num_classes)
    acc = (preds == targets).float().mean().item()
    macro_acc = compute_macro_acc(cm)
    per_class_acc = compute_per_class_accuracy(cm, build_id_to_label_name(label_vocab))
    return acc, macro_acc, cm, per_class_acc


def score_filter_config(macro_acc, cm, per_class_acc):
    min_class_acc = min(stats["acc"] for stats in per_class_acc.values())
    bg_acc = per_class_acc.get("background", {}).get("acc", 0.0)
    bg_fp_rate = compute_background_feature_fp_rate(cm)
    target_bonus = 0.0
    if min_class_acc >= CALIBRATION_TARGET_CLASS_ACC:
        target_bonus += 1.0
    if bg_acc >= CALIBRATION_TARGET_BACKGROUND_ACC:
        target_bonus += 0.5
    return target_bonus + 2.0 * min_class_acc + macro_acc - CALIBRATION_BACKGROUND_FP_PENALTY * bg_fp_rate


def calibrate_decision_filter(model, val_samples, device, num_classes, feature_mode, label_vocab, norm_stats=None):
    base_config = {
        "feature_min_prob": dict(FEATURE_MIN_PROB),
        "feature_min_margin_over_background": dict(FEATURE_MIN_MARGIN_OVER_BACKGROUND),
    }
    if not USE_AUTO_DECISION_CALIBRATION:
        return base_config

    logits, targets = collect_logits_and_targets(
        model,
        val_samples,
        device,
        feature_mode,
        norm_stats=norm_stats,
    )

    feature_names = [name for name in label_vocab.keys() if name != "background"]
    prob_candidates = [0.0, 0.25, 0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    margin_candidates = [0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.24, 0.32, 0.45]

    best_config = base_config
    _, best_macro_acc, best_cm, best_per_class_acc = evaluate_logits_with_filter(
        logits,
        targets,
        num_classes,
        label_vocab,
        best_config,
    )
    best_score = score_filter_config(best_macro_acc, best_cm, best_per_class_acc)

    for _ in range(3):
        changed = False
        for label_name in feature_names:
            local_best_config = best_config
            local_best_score = best_score
            for min_prob in prob_candidates:
                for min_margin in margin_candidates:
                    candidate = {
                        "feature_min_prob": dict(best_config["feature_min_prob"]),
                        "feature_min_margin_over_background": dict(best_config["feature_min_margin_over_background"]),
                    }
                    candidate["feature_min_prob"][label_name] = min_prob
                    candidate["feature_min_margin_over_background"][label_name] = min_margin
                    _, macro_acc, cm, per_class_acc = evaluate_logits_with_filter(
                        logits,
                        targets,
                        num_classes,
                        label_vocab,
                        candidate,
                    )
                    score = score_filter_config(macro_acc, cm, per_class_acc)
                    if score > local_best_score + 1e-9:
                        local_best_score = score
                        local_best_config = candidate
            if local_best_score > best_score + 1e-9:
                best_score = local_best_score
                best_config = local_best_config
                changed = True
        if not changed:
            break

    _, macro_acc, cm, per_class_acc = evaluate_logits_with_filter(
        logits,
        targets,
        num_classes,
        label_vocab,
        best_config,
    )
    print("\n自动校准后的验证集后处理阈值:")
    print(f"feature_min_prob = {best_config['feature_min_prob']}")
    print(f"feature_min_margin_over_background = {best_config['feature_min_margin_over_background']}")
    print(f"calibrated_val_macro_acc = {macro_acc:.4f}")
    print(f"calibrated_val_class_acc: {format_per_class_accuracy(cm, build_id_to_label_name(label_vocab))}")
    return best_config


def compute_chamfer_margin_loss(logits, y, label_vocab):
    chamfer_id = label_vocab.get("chamfer")
    background_id = label_vocab.get("background")
    if chamfer_id is None or background_id is None:
        return logits.new_tensor(0.0)

    chamfer_mask = y == int(chamfer_id)
    if not bool(chamfer_mask.any()):
        return logits.new_tensor(0.0)

    chamfer_logits = logits[chamfer_mask, int(chamfer_id)]
    background_logits = logits[chamfer_mask, int(background_id)]
    return F.relu(CHAMFER_BACKGROUND_MARGIN - (chamfer_logits - background_logits)).mean()


def compute_feature_margin_loss(logits, y, label_vocab):
    background_id = label_vocab.get("background")
    if background_id is None:
        return logits.new_tensor(0.0)

    losses = []
    background_logits = logits[:, int(background_id)]
    for label_name, label_id in label_vocab.items():
        label_id = int(label_id)
        if label_name == "background":
            continue
        mask = y == label_id
        if bool(mask.any()):
            label_logits = logits[mask, label_id]
            bg_logits = background_logits[mask]
            losses.append(F.relu(FEATURE_BACKGROUND_MARGIN - (label_logits - bg_logits)).mean())

    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def compute_background_negative_margin_loss(logits, y, label_vocab):
    background_id = label_vocab.get("background")
    if background_id is None:
        return logits.new_tensor(0.0)

    background_id = int(background_id)
    background_mask = y == background_id
    if not bool(background_mask.any()):
        return logits.new_tensor(0.0)

    bg_logits = logits[background_mask, background_id]
    feature_logits = logits[background_mask].clone()
    feature_logits[:, background_id] = torch.finfo(feature_logits.dtype).min
    hardest_feature_logits = feature_logits.max(dim=1).values
    return F.relu(BACKGROUND_NEGATIVE_MARGIN - (bg_logits - hardest_feature_logits)).mean()


def print_confusion_matrix(cm, id_to_label_name):
    print("\n混淆矩阵（行=真值, 列=预测）")
    class_ids = sorted(id_to_label_name.keys())
    header = "true\\pred".ljust(14)
    for cid in class_ids:
        header += id_to_label_name[cid].ljust(12)
    print(header)

    for row_id in class_ids:
        row_text = id_to_label_name[row_id].ljust(14)
        for col_id in class_ids:
            row_text += str(int(cm[row_id, col_id].item())).ljust(12)
        print(row_text)


def print_per_class_accuracy(cm, id_to_label_name):
    print("\n每类准确率")
    for cid in sorted(id_to_label_name.keys()):
        total = cm[cid].sum().item()
        correct = cm[cid, cid].item()
        acc = 0.0 if total == 0 else correct / total
        print(f"{id_to_label_name[cid]:<12} : {acc:.4f}   ({correct}/{total})")


def print_background_false_positive_summary(cm, id_to_label_name):
    background_id = None
    for cid, name in id_to_label_name.items():
        if name == "background":
            background_id = cid
            break

    if background_id is None:
        return

    total_bg = cm[background_id].sum().item()
    if total_bg == 0:
        return

    print("\nbackground 误报为特征")
    for cid in sorted(id_to_label_name.keys()):
        if cid == background_id:
            continue
        count = cm[background_id, cid].item()
        rate = count / total_bg
        print(f"background -> {id_to_label_name[cid]:<8}: {count:<6} rate={rate:.4f}")
    print(f"background 总误报率: {compute_background_feature_fp_rate(cm, background_id):.4f}")


def print_split_overlap(train_samples, val_samples, test_samples):
    train_names = {s["sample_name"] for s in train_samples}
    val_names = {s["sample_name"] for s in val_samples}
    test_names = {s["sample_name"] for s in test_samples}

    overlaps = {
        "train_val": sorted(train_names & val_names),
        "train_test": sorted(train_names & test_names),
        "val_test": sorted(val_names & test_names),
    }
    bad = {k: v for k, v in overlaps.items() if v}
    if bad:
        raise RuntimeError(f"数据划分存在重叠: {bad}")


def train_one_epoch(model, train_samples, optimizer, criterion, device, feature_mode, label_vocab, norm_stats=None, shuffle_samples=True):
    model.train()

    total_loss = 0.0
    total_faces = 0
    total_correct = 0
    use_amp = device.type == "cuda" and USE_MIXED_PRECISION
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    skipped_nonfinite = 0

    epoch_samples = list(train_samples)
    if shuffle_samples:
        random.shuffle(epoch_samples)

    for sample_meta in epoch_samples:
        sample = load_one_sample_for_model(sample_meta["path"], feature_mode, norm_stats=norm_stats)
        x = sample["x"].to(device)
        edge_index = sample["edge_index"].to(device)
        edge_attr = sample["edge_attr"].to(device)
        y = sample["y_face"].to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x, edge_index, edge_attr)
            loss = criterion(logits, y)
            margin_loss = compute_chamfer_margin_loss(logits, y, label_vocab)
            feature_margin_loss = compute_feature_margin_loss(logits, y, label_vocab)
            background_margin_loss = compute_background_negative_margin_loss(logits, y, label_vocab)
            loss = (
                loss
                + CHAMFER_MARGIN_LOSS_WEIGHT * margin_loss
                + FEATURE_MARGIN_LOSS_WEIGHT * feature_margin_loss
                + BACKGROUND_NEGATIVE_MARGIN_LOSS_WEIGHT * background_margin_loss
            )

        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            if skipped_nonfinite <= MAX_NONFINITE_BATCHES_PER_EPOCH:
                print(
                    f"[警告] 跳过非有限 batch: sample={sample_meta['sample_name']}, "
                    f"loss={float(loss.detach().cpu()) if torch.isfinite(loss.detach()).item() else 'nan/inf'}"
                )
            if skipped_nonfinite >= MAX_NONFINITE_BATCHES_PER_EPOCH:
                print(f"[警告] 本 epoch 非有限 batch 已达到 {MAX_NONFINITE_BATCHES_PER_EPOCH} 个，提前结束 epoch")
                break
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        if not torch.isfinite(grad_norm):
            skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"[警告] 跳过非有限梯度 batch: sample={sample_meta['sample_name']}")
            if skipped_nonfinite >= MAX_NONFINITE_BATCHES_PER_EPOCH:
                print(f"[警告] 本 epoch 非有限 batch 已达到 {MAX_NONFINITE_BATCHES_PER_EPOCH} 个，提前结束 epoch")
                break
            continue
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=1)
        total_loss += loss.item() * y.shape[0]
        total_faces += y.shape[0]
        total_correct += (preds == y).sum().item()

    avg_loss = total_loss / max(total_faces, 1)
    acc = total_correct / max(total_faces, 1)
    if skipped_nonfinite > 0:
        print(f"[警告] 本 epoch 跳过非有限 batch 数: {skipped_nonfinite}")
    return avg_loss, acc


def save_training_meta(save_dir, config_dict, label_vocab, train_sample_names, val_sample_names, test_sample_names):
    meta = {
        "model_type": "FaceGNNClassifier",
        "config": config_dict,
        "label_vocab": label_vocab,
        "train_sample_names": train_sample_names,
        "val_sample_names": val_sample_names,
        "test_sample_names": test_sample_names,
    }
    save_json(meta, os.path.join(save_dir, "training_meta.json"))


def print_sample_preview(title, samples, limit=10):
    print(f"\n{title}: {len(samples)}")
    for sample in samples[:limit]:
        print(f"  - {sample['sample_name']}")
    if len(samples) > limit:
        print(f"  ... 其余 {len(samples) - limit} 个样本已省略")


def main():
    set_seed(SEED)
    ensure_dir(SAVE_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前设备: {device}")

    samples = build_sample_index(SAMPLES_DIR)
    print(f"总样本数: {len(samples)}")

    info = check_dataset_consistency(samples)
    node_feature_dim = info["node_feature_dim"]
    edge_feature_dim = info["edge_feature_dim"]
    label_vocab = info["label_vocab"]
    num_classes = max(label_vocab.values()) + 1

    print(f"node_feature_dim = {node_feature_dim}")
    print(f"edge_feature_dim = {edge_feature_dim}")
    print(f"label_vocab = {label_vocab}")
    print(f"num_classes = {num_classes}")

    id_to_label_name = build_id_to_label_name(label_vocab)

    if USE_MANUAL_SPLIT:
        train_samples, val_samples, test_samples = manual_split_train_val_test(
            samples,
            TRAIN_SPLIT_PATH,
            VAL_SPLIT_PATH,
            TEST_SPLIT_PATH,
        )
    else:
        train_samples, val_samples = split_train_val(samples, val_ratio=VAL_RATIO, seed=SEED)
        test_samples = []

    print_split_overlap(train_samples, val_samples, test_samples)

    print_sample_preview("训练集样本", train_samples, limit=PREVIEW_SAMPLE_COUNT)
    print_sample_preview("验证集样本", val_samples, limit=PREVIEW_SAMPLE_COUNT)
    if test_samples:
        print_sample_preview("测试集样本", test_samples, limit=PREVIEW_SAMPLE_COUNT)

    norm_stats = None
    if USE_FEATURE_NORMALIZATION:
        norm_stats = compute_feature_norm_stats(train_samples, FEATURE_MODE)
        save_json(tensor_norm_stats_to_json(norm_stats), os.path.join(SAVE_DIR, "feature_norm_stats.json"))
        print("\n已启用训练集特征标准化: feature_norm_stats.json")

    class_weights, train_counter = compute_class_weights(
        train_samples,
        num_classes,
        id_to_label_name=id_to_label_name,
    )
    class_weights = class_weights.to(device)

    print(f"\n训练集标签统计: {dict(train_counter)}")
    print(f"class_weight_mode = {CLASS_WEIGHT_MODE}, class_weight_max_ratio = {CLASS_WEIGHT_MAX_RATIO}")
    print(f"class_weight_multiplier = {CLASS_WEIGHT_MULTIPLIER}")
    print(f"class_weights = {class_weights.tolist()}")

    missing_classes = [cid for cid in range(num_classes) if train_counter.get(cid, 0) == 0]
    if missing_classes:
        missing_names = [id_to_label_name[cid] for cid in missing_classes]
        print(f"[警告] 训练集缺少这些类别: {missing_names}")

    model = FaceGNNClassifier(
        in_dim=node_feature_dim,
        edge_dim=edge_feature_dim,
        hidden_dim=HIDDEN_DIM,
        num_classes=num_classes,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=NUM_EPOCHS,
        eta_min=LEARNING_RATE * 0.05,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    config_dict = {
        "samples_dir": SAMPLES_DIR,
        "save_dir": SAVE_DIR,
        "seed": SEED,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "hidden_dim": HIDDEN_DIM,
        "model_variant": MODEL_VARIANT,
        "dropout": DROPOUT,
        "val_ratio": VAL_RATIO,
        "use_manual_split": USE_MANUAL_SPLIT,
        "shuffle_train_samples": SHUFFLE_TRAIN_SAMPLES,
        "feature_mode": FEATURE_MODE,
        "use_feature_normalization": USE_FEATURE_NORMALIZATION,
        "feature_norm_eps": FEATURE_NORM_EPS,
        "metric_min_delta": METRIC_MIN_DELTA,
        "loss_min_delta": LOSS_MIN_DELTA,
        "perfect_val_patience": PERFECT_VAL_PATIENCE,
        "class_weight_mode": CLASS_WEIGHT_MODE,
        "class_weight_max_ratio": CLASS_WEIGHT_MAX_RATIO,
        "class_weight_multiplier": CLASS_WEIGHT_MULTIPLIER,
        "chamfer_background_margin": CHAMFER_BACKGROUND_MARGIN,
        "chamfer_margin_loss_weight": CHAMFER_MARGIN_LOSS_WEIGHT,
        "feature_background_margin": FEATURE_BACKGROUND_MARGIN,
        "feature_margin_loss_weight": FEATURE_MARGIN_LOSS_WEIGHT,
        "background_negative_margin": BACKGROUND_NEGATIVE_MARGIN,
        "background_negative_margin_loss_weight": BACKGROUND_NEGATIVE_MARGIN_LOSS_WEIGHT,
        "background_fp_penalty": BACKGROUND_FP_PENALTY,
        "use_feature_decision_filter": USE_FEATURE_DECISION_FILTER,
        "use_auto_decision_calibration": USE_AUTO_DECISION_CALIBRATION,
        "calibration_target_class_acc": CALIBRATION_TARGET_CLASS_ACC,
        "calibration_target_background_acc": CALIBRATION_TARGET_BACKGROUND_ACC,
        "feature_min_prob": FEATURE_MIN_PROB,
        "feature_min_margin_over_background": FEATURE_MIN_MARGIN_OVER_BACKGROUND,
        "node_feature_dim": node_feature_dim,
        "edge_feature_dim": edge_feature_dim,
        "use_edge_attr": True,
        "num_classes": num_classes,
        "train_split_path": TRAIN_SPLIT_PATH,
        "val_split_path": VAL_SPLIT_PATH,
        "test_split_path": TEST_SPLIT_PATH if os.path.exists(TEST_SPLIT_PATH) else None,
        "mixed_precision": device.type == "cuda" and USE_MIXED_PRECISION,
        "grad_clip_norm": GRAD_CLIP_NORM,
        "max_nonfinite_batches_per_epoch": MAX_NONFINITE_BATCHES_PER_EPOCH,
    }
    save_training_meta(
        SAVE_DIR,
        config_dict,
        label_vocab,
        [s["sample_name"] for s in train_samples],
        [s["sample_name"] for s in val_samples],
        [s["sample_name"] for s in test_samples],
    )

    best_val_macro_acc = -1.0
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_val_score = -float("inf")
    history = []
    patience = 0
    perfect_val_streak = 0

    try:
        for epoch in range(1, NUM_EPOCHS + 1):
            train_loss, train_acc = train_one_epoch(
                model=model,
                train_samples=train_samples,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                feature_mode=FEATURE_MODE,
                label_vocab=label_vocab,
                norm_stats=norm_stats,
                shuffle_samples=SHUFFLE_TRAIN_SAMPLES,
            )

            val_loss, val_acc, val_macro_acc, val_cm = evaluate(
                model=model,
                samples=val_samples,
                criterion=criterion,
                device=device,
                num_classes=num_classes,
                feature_mode=FEATURE_MODE,
                label_vocab=label_vocab,
                norm_stats=norm_stats,
            )
            val_bg_fp_rate = compute_background_feature_fp_rate(val_cm)
            val_score = compute_selection_score(val_macro_acc, val_cm)
            val_per_class_acc = compute_per_class_accuracy(val_cm, id_to_label_name)
            metrics_are_finite = all(
                math.isfinite(float(v))
                for v in [train_loss, train_acc, val_loss, val_acc, val_macro_acc, val_bg_fp_rate, val_score]
            )
            if not metrics_are_finite:
                print("[警告] 本 epoch 出现 NaN/Inf 指标，不参与最佳模型选择")

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_acc": val_macro_acc,
                "val_bg_fp_rate": val_bg_fp_rate,
                "val_selection_score": val_score,
                "val_per_class_accuracy": val_per_class_acc,
                "val_confusion_matrix": val_cm.tolist(),
            }
            history.append(record)
            save_json(history, os.path.join(SAVE_DIR, "train_history.json"), verbose=False)

            if epoch % PRINT_EVERY == 0:
                print(
                    f"Epoch {epoch:03d} | "
                    f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
                    f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | "
                    f"val_macro_acc={val_macro_acc:.4f} | val_bg_fp={val_bg_fp_rate:.4f} | "
                    f"val_score={val_score:.4f} | "
                    f"val_class_acc: {format_per_class_accuracy(val_cm, id_to_label_name)}"
                )

            improved = False
            if metrics_are_finite:
                if val_score > best_val_score + METRIC_MIN_DELTA:
                    improved = True
                elif abs(val_score - best_val_score) <= METRIC_MIN_DELTA and val_macro_acc > best_val_macro_acc + METRIC_MIN_DELTA:
                    improved = True
                elif (
                    abs(val_score - best_val_score) <= METRIC_MIN_DELTA
                    and abs(val_macro_acc - best_val_macro_acc) <= METRIC_MIN_DELTA
                    and val_acc > best_val_acc + METRIC_MIN_DELTA
                ):
                    improved = True
                elif (
                    abs(val_score - best_val_score) <= METRIC_MIN_DELTA
                    and abs(val_macro_acc - best_val_macro_acc) <= METRIC_MIN_DELTA
                    and abs(val_acc - best_val_acc) <= METRIC_MIN_DELTA
                    and val_loss < best_val_loss - LOSS_MIN_DELTA
                ):
                    improved = True

            if improved:
                best_val_macro_acc = val_macro_acc
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_val_score = val_score
                torch.save(model.state_dict(), os.path.join(SAVE_DIR, MODEL_NAME))
                save_json(
                    {
                        "epoch": epoch,
                        "best_val_loss": val_loss,
                        "best_val_acc": val_acc,
                        "best_val_macro_acc": val_macro_acc,
                        "best_val_bg_fp_rate": val_bg_fp_rate,
                        "best_val_selection_score": val_score,
                        "best_val_per_class_accuracy": val_per_class_acc,
                        "best_val_confusion_matrix": val_cm.tolist(),
                    },
                    os.path.join(SAVE_DIR, "best_metrics.json"),
                )
                print(
                    f"[保存最佳模型] epoch={epoch}, val_acc={val_acc:.4f}, "
                    f"val_macro_acc={val_macro_acc:.4f}, val_bg_fp={val_bg_fp_rate:.4f}, "
                    f"val_score={val_score:.4f}"
                )
                patience = 0
            else:
                patience += 1

            scheduler.step()

            if val_acc >= 1.0 - METRIC_MIN_DELTA and val_macro_acc >= 1.0 - METRIC_MIN_DELTA:
                perfect_val_streak += 1
            else:
                perfect_val_streak = 0

            if perfect_val_streak >= PERFECT_VAL_PATIENCE:
                print(f"\nEarly stopping: 验证集连续 {PERFECT_VAL_PATIENCE} 个 epoch 饱和")
                break

            if patience >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping: 连续 {EARLY_STOP_PATIENCE} 个 epoch 没有明显提升")
                break
    except KeyboardInterrupt:
        print("\n训练被手动中断，开始保存当前历史并评估已保存的最佳模型。")

    save_json(history, os.path.join(SAVE_DIR, "train_history.json"))

    print("\n========== 最佳验证集结果 ==========")
    print(f"best_val_loss = {best_val_loss:.4f}")
    print(f"best_val_acc = {best_val_acc:.4f}")
    print(f"best_val_macro_acc = {best_val_macro_acc:.4f}")

    best_model = FaceGNNClassifier(
        in_dim=node_feature_dim,
        edge_dim=edge_feature_dim,
        hidden_dim=HIDDEN_DIM,
        num_classes=num_classes,
        dropout=DROPOUT,
    ).to(device)
    best_model.load_state_dict(torch.load(os.path.join(SAVE_DIR, MODEL_NAME), map_location=device))

    decision_filter_config = calibrate_decision_filter(
        best_model,
        val_samples,
        device,
        num_classes,
        FEATURE_MODE,
        label_vocab,
        norm_stats=norm_stats,
    )
    save_json(decision_filter_config, os.path.join(SAVE_DIR, "decision_filter_config.json"))

    _, _, _, best_cm = evaluate(
        best_model,
        val_samples,
        criterion,
        device,
        num_classes,
        FEATURE_MODE,
        label_vocab,
        norm_stats=norm_stats,
        filter_config=decision_filter_config,
    )

    print_confusion_matrix(best_cm, id_to_label_name)
    print_per_class_accuracy(best_cm, id_to_label_name)
    print_background_false_positive_summary(best_cm, id_to_label_name)

    if test_samples:
        test_loss, test_acc, test_macro_acc, test_cm = evaluate(
            best_model,
            test_samples,
            criterion,
            device,
            num_classes,
            FEATURE_MODE,
            label_vocab,
            norm_stats=norm_stats,
            filter_config=decision_filter_config,
        )
        test_metrics = {
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_macro_acc": test_macro_acc,
            "num_test_samples": len(test_samples),
            "test_per_class_accuracy": compute_per_class_accuracy(test_cm, id_to_label_name),
            "test_confusion_matrix": test_cm.tolist(),
            "decision_filter_config": decision_filter_config,
        }
        save_json(test_metrics, os.path.join(SAVE_DIR, "test_metrics.json"))

        print("\n========== 测试集结果 ==========")
        print(f"test_loss = {test_loss:.4f}")
        print(f"test_acc = {test_acc:.4f}")
        print(f"test_macro_acc = {test_macro_acc:.4f}")
        print_confusion_matrix(test_cm, id_to_label_name)
        print_per_class_accuracy(test_cm, id_to_label_name)
        print_background_false_positive_summary(test_cm, id_to_label_name)


if __name__ == "__main__":
    main()
