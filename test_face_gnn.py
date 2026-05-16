import os
import json

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_DIR = "runs/lesson7_face_gnn"
MODEL_PATH = os.path.join(MODEL_DIR, "best_face_gnn.pt")
META_PATH = os.path.join(MODEL_DIR, "training_meta.json")

SAMPLES_DIR = "data/samples"
SPLIT_DIR = "data/splits"
TEST_SPLIT_PATH = os.path.join(SPLIT_DIR, "test.txt")

OUTPUT_JSON = os.path.join(MODEL_DIR, "test_metrics.json")
OUTPUT_PER_SAMPLE_JSON = os.path.join(MODEL_DIR, "test_per_sample_metrics.json")
OUTPUT_PER_SAMPLE_CSV = os.path.join(MODEL_DIR, "test_per_sample_metrics.csv")

FEATURE_MODE_RAW = "raw"
FEATURE_MODE_DROP_ORIENTATION = "drop_orientation"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已保存: {path}")


def save_csv(rows, path):
    import csv

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_name", "num_faces", "num_correct", "num_wrong", "acc"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"已保存: {path}")


def read_name_list(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 split 文件: {path}")

    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                names.append(line)
    return names


def normalize_edge_index(edge_index):
    edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)

    if edge_index_tensor.ndim == 2 and edge_index_tensor.shape[0] == 2:
        return edge_index_tensor
    if edge_index_tensor.ndim == 2 and edge_index_tensor.shape[1] == 2:
        return edge_index_tensor.t().contiguous()

    raise ValueError(f"edge_index 形状不合法: {tuple(edge_index_tensor.shape)}")


def transform_node_features(x, feature_mode):
    if feature_mode == FEATURE_MODE_RAW:
        return x

    if feature_mode != FEATURE_MODE_DROP_ORIENTATION:
        raise ValueError(f"未知 feature_mode: {feature_mode}")

    x = x.clone()
    for idx in [20, 21, 22, 33, 34, 35, 36, 37, 38]:
        if idx < x.shape[1]:
            x[:, idx] = 0.0
    return x


def load_one_sample(path, feature_mode):
    data = load_json(path)
    x = torch.tensor(data["x"], dtype=torch.float32)
    x = transform_node_features(x, feature_mode)
    return {
        "sample_name": data["sample_name"],
        "x": x,
        "edge_index": normalize_edge_index(data["edge_index"]),
        "edge_attr": torch.tensor(data["edge_attr"], dtype=torch.float32),
        "y_face": torch.tensor(data["y_face"], dtype=torch.long),
    }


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


def aggregate_edge_stats(edge_index, edge_attr, num_nodes):
    feat_dim = edge_attr.shape[1]
    dst = edge_index[1]

    mean = aggregate_mean(edge_attr, edge_index, num_nodes)
    max_values = torch.full(
        (num_nodes, feat_dim),
        -1.0e9,
        dtype=edge_attr.dtype,
        device=edge_attr.device,
    )
    if hasattr(max_values, "scatter_reduce_"):
        index = dst[:, None].expand(-1, feat_dim)
        max_values.scatter_reduce_(0, index, edge_attr, reduce="amax", include_self=True)
    else:
        for edge_i, node_i in enumerate(dst.tolist()):
            max_values[node_i] = torch.maximum(max_values[node_i], edge_attr[edge_i])
    max_values = torch.where(max_values < -1.0e8, torch.zeros_like(max_values), max_values)
    return torch.cat([mean, max_values], dim=1)


class EdgeAwareGraphConv(nn.Module):
    def __init__(self, in_dim, edge_dim, out_dim):
        super().__init__()
        self.linear_self = nn.Linear(in_dim, out_dim)
        self.linear_src = nn.Linear(in_dim, out_dim)
        self.linear_edge = nn.Linear(edge_dim, out_dim)
        self.edge_gate = nn.Sequential(
            nn.Linear(edge_dim, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x, edge_index, edge_attr):
        src = edge_index[0]
        num_nodes = x.shape[0]

        src_msg = self.linear_src(x[src])
        edge_msg = self.linear_edge(edge_attr)
        gate = self.edge_gate(edge_attr)
        messages = (src_msg + edge_msg) * gate

        neigh_mean = aggregate_mean(messages, edge_index, num_nodes)
        return self.linear_self(x) + neigh_mean


class FaceGNNClassifier(nn.Module):
    def __init__(self, in_dim, edge_dim, hidden_dim, num_classes, dropout=0.2):
        super().__init__()
        self.conv1 = EdgeAwareGraphConv(in_dim, edge_dim, hidden_dim)
        self.conv2 = EdgeAwareGraphConv(hidden_dim, edge_dim, hidden_dim)
        self.local_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.edge_summary_mlp = nn.Sequential(
            nn.Linear(edge_dim * 2, hidden_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(hidden_dim * 3, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        x0 = x
        graph_x = self.conv1(x, edge_index, edge_attr)
        graph_x = F.relu(graph_x)
        graph_x = self.dropout(graph_x)
        graph_x = self.conv2(graph_x, edge_index, edge_attr)
        graph_x = F.relu(graph_x)
        graph_x = self.dropout(graph_x)

        local_x = self.local_mlp(x0)
        edge_x = self.edge_summary_mlp(aggregate_edge_stats(edge_index, edge_attr, x0.shape[0]))
        return self.classifier(torch.cat([graph_x, local_x, edge_x], dim=1))


def build_id_to_label_name(label_vocab):
    id_to_name = {}
    for name, idx in label_vocab.items():
        id_to_name[int(idx)] = name
    return id_to_name


def compute_confusion_matrix(all_targets, all_preds, num_classes):
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for t, p in zip(all_targets, all_preds):
        cm[t, p] += 1
    return cm


def compute_macro_acc(cm):
    class_accs = []
    for cid in range(cm.shape[0]):
        total = cm[cid].sum().item()
        correct = cm[cid, cid].item()
        class_accs.append(0.0 if total == 0 else correct / total)
    return sum(class_accs) / max(len(class_accs), 1)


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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前设备: {device}")

    meta = load_json(META_PATH)
    config = meta["config"]
    label_vocab = meta["label_vocab"]
    id_to_label_name = build_id_to_label_name(label_vocab)
    feature_mode = config.get("feature_mode", FEATURE_MODE_RAW)

    model = FaceGNNClassifier(
        in_dim=config["node_feature_dim"],
        edge_dim=config["edge_feature_dim"],
        hidden_dim=config["hidden_dim"],
        num_classes=config["num_classes"],
        dropout=config["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    sample_names = read_name_list(TEST_SPLIT_PATH)
    print(f"测试样本数: {len(sample_names)}")

    all_targets = []
    all_preds = []
    sample_stats = []

    with torch.no_grad():
        for sample_name in sample_names:
            sample_path = os.path.join(SAMPLES_DIR, f"{sample_name}_sample.json")
            if not os.path.exists(sample_path):
                print(f"[跳过] 找不到样本: {sample_path}")
                continue

            sample = load_one_sample(sample_path, feature_mode)
            x = sample["x"].to(device)
            edge_index = sample["edge_index"].to(device)
            edge_attr = sample["edge_attr"].to(device)
            y = sample["y_face"].to(device)

            logits = model(x, edge_index, edge_attr)
            preds = logits.argmax(dim=1)

            num_faces = y.shape[0]
            num_correct = int((preds == y).sum().item())
            sample_stat = {
                "sample_name": sample_name,
                "num_faces": num_faces,
                "num_correct": num_correct,
                "num_wrong": num_faces - num_correct,
                "acc": 0.0 if num_faces == 0 else num_correct / num_faces,
            }
            sample_stats.append(sample_stat)

            print(
                f"{sample_name}: "
                f"face数 {sample_stat['num_faces']} | "
                f"正确 {sample_stat['num_correct']} | "
                f"错误 {sample_stat['num_wrong']} | "
                f"acc {sample_stat['acc']:.4f}"
            )

            all_targets.extend(y.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    num_classes = config["num_classes"]
    cm = compute_confusion_matrix(all_targets, all_preds, num_classes)
    macro_acc = compute_macro_acc(cm)
    total = len(all_targets)
    correct = sum(int(t == p) for t, p in zip(all_targets, all_preds))
    acc = 0.0 if total == 0 else correct / total

    print(f"\n测试 face 总数: {total}")
    print(f"测试准确率: {acc:.4f}")
    print(f"测试集平均准确率: {macro_acc:.4f}")
    print_confusion_matrix(cm, id_to_label_name)

    per_class_accuracy = {}
    for cid, name in id_to_label_name.items():
        row_total = int(cm[cid].sum().item())
        row_correct = int(cm[cid, cid].item())
        per_class_accuracy[name] = {
            "correct": row_correct,
            "total": row_total,
            "acc": 0.0 if row_total == 0 else row_correct / row_total,
        }

    summary = {
        "test_split_path": TEST_SPLIT_PATH,
        "num_test_samples": len(sample_names),
        "num_test_faces": total,
        "test_acc": acc,
        "test_macro_acc": macro_acc,
        "label_vocab": label_vocab,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": cm.tolist(),
        "sample_stats": sample_stats,
    }
    save_json(summary, OUTPUT_JSON)
    save_json(sample_stats, OUTPUT_PER_SAMPLE_JSON)
    save_csv(sample_stats, OUTPUT_PER_SAMPLE_CSV)


if __name__ == "__main__":
    main()
