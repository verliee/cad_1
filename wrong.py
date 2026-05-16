import os
import json
import csv

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. 路径配置
# =========================================================
MODEL_DIR = "runs/lesson7_face_gnn"
MODEL_PATH = os.path.join(MODEL_DIR, "best_face_gnn.pt")
META_PATH = os.path.join(MODEL_DIR, "training_meta.json")

SAMPLES_DIR = "data/samples"
SPLIT_DIR = "data/splits"

# 读取哪个 split
TARGET_SPLIT = "val"   # 可改成 "train" / "val" / "test"

# 输出文件
OUTPUT_ALL_JSON = os.path.join(MODEL_DIR, f"{TARGET_SPLIT}_prediction_errors.json")
OUTPUT_ALL_CSV = os.path.join(MODEL_DIR, f"{TARGET_SPLIT}_prediction_errors.csv")

OUTPUT_BG_JSON = os.path.join(MODEL_DIR, f"{TARGET_SPLIT}_wrong_background_faces.json")
OUTPUT_BG_CSV = os.path.join(MODEL_DIR, f"{TARGET_SPLIT}_wrong_background_faces.csv")

OUTPUT_CHAMFER_JSON = os.path.join(MODEL_DIR, f"{TARGET_SPLIT}_missed_chamfer_faces.json")
OUTPUT_CHAMFER_CSV = os.path.join(MODEL_DIR, f"{TARGET_SPLIT}_missed_chamfer_faces.csv")


# =========================================================
# 2. 基础工具函数
# =========================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已保存: {path}")


def save_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    header = [
        "sample_name",
        "face_id",
        "true_label_name",
        "pred_label_name",
        "confidence",
        "surface_type",
        "area",
        "boundary_length",
        "mean_edge_length",
        "wire_count",
        "inner_wire_count",
        "adjacency_degree",
        "rel_area_to_total",
        "neighbor_angle_mean",
        "neighbor_angle_max",
        "note",
    ]

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()

        for row in rows:
            out_row = {k: row.get(k, "") for k in header}
            writer.writerow(out_row)

    print(f"已保存: {path}")


def load_split_names(split_name):
    split_path = os.path.join(SPLIT_DIR, f"{split_name}.txt")
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"找不到 split 文件: {split_path}")

    with open(split_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def normalize_edge_index(edge_index):
    edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)

    if edge_index_tensor.ndim == 2 and edge_index_tensor.shape[0] == 2:
        return edge_index_tensor

    if edge_index_tensor.ndim == 2 and edge_index_tensor.shape[1] == 2:
        return edge_index_tensor.t().contiguous()

    raise ValueError(f"edge_index 形状不合法: {tuple(edge_index_tensor.shape)}")


def build_id_to_label_name(label_vocab):
    id_to_name = {}
    for name, idx in label_vocab.items():
        id_to_name[int(idx)] = name
    return id_to_name


# =========================================================
# 3. 模型定义（要和训练脚本保持一致）
# =========================================================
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


# =========================================================
# 4. 单样本找错
# =========================================================
def infer_one_sample(model, sample_path, id_to_label_name, device):
    sample = load_json(sample_path)

    x = torch.tensor(sample["x"], dtype=torch.float32).to(device)
    edge_index = normalize_edge_index(sample["edge_index"]).to(device)
    edge_attr = torch.tensor(sample["edge_attr"], dtype=torch.float32).to(device)
    y_true = torch.tensor(sample["y_face"], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model(x, edge_index, edge_attr)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

    preds_cpu = preds.cpu().tolist()
    probs_cpu = probs.cpu().tolist()
    y_true_cpu = y_true.cpu().tolist()

    all_errors = []
    wrong_background_rows = []
    missed_chamfer_rows = []

    for i, face_meta in enumerate(sample["face_metadata"]):
        true_id = y_true_cpu[i]
        pred_id = preds_cpu[i]

        true_name = id_to_label_name[true_id]
        pred_name = id_to_label_name[pred_id]
        confidence = max(probs_cpu[i])

        if true_name != pred_name:
            row = {
                "sample_name": sample["sample_name"],
                "face_id": face_meta["face_id"],
                "true_label_name": true_name,
                "pred_label_name": pred_name,
                "confidence": round(confidence, 6),
                "surface_type": face_meta.get("surface_type", ""),
                "area": face_meta.get("area", 0.0),
                "boundary_length": face_meta.get("boundary_length", 0.0),
                "mean_edge_length": face_meta.get("mean_edge_length", 0.0),
                "wire_count": face_meta.get("wire_count", 0),
                "inner_wire_count": face_meta.get("inner_wire_count", 0),
                "adjacency_degree": face_meta.get("adjacency_degree", 0),
                "rel_area_to_total": face_meta.get("rel_area_to_total", 0.0),
                "neighbor_angle_mean": face_meta.get("neighbor_angle_mean", 0.0),
                "neighbor_angle_max": face_meta.get("neighbor_angle_max", 0.0),
                "note": face_meta.get("note", ""),
            }
            all_errors.append(row)

            # 1) 真值是 background，但预测成别的
            if true_name == "background" and pred_name != "background":
                wrong_background_rows.append(row)

            # 2) 真值是 chamfer，但预测成了 background
            if true_name == "chamfer" and pred_name == "background":
                missed_chamfer_rows.append(row)

    return all_errors, wrong_background_rows, missed_chamfer_rows


# =========================================================
# 5. 主函数
# =========================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前设备: {device}")

    meta = load_json(META_PATH)

    # 兼容两种 meta 写法
    if "config" in meta:
        config = meta["config"]
        label_vocab = meta["label_vocab"]
        in_dim = config["node_feature_dim"]
        edge_dim = config["edge_feature_dim"]
        hidden_dim = config["hidden_dim"]
        num_classes = config["num_classes"]
        dropout = config["dropout"]
    else:
        label_vocab = meta["label_vocab"]
        in_dim = meta["node_feature_dim"]
        edge_dim = meta.get("edge_feature_dim", 16)
        hidden_dim = meta.get("hidden_dim", 64)
        num_classes = len(label_vocab)
        dropout = meta.get("dropout", 0.2)

    id_to_label_name = build_id_to_label_name(label_vocab)

    model = FaceGNNClassifier(
        in_dim=in_dim,
        edge_dim=edge_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        dropout=dropout,
    ).to(device)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    sample_names = load_split_names(TARGET_SPLIT)

    all_errors = []
    wrong_backgrounds = []
    missed_chamfers = []

    print(f"\n========== 开始检查 {TARGET_SPLIT} 集中的预测错误 ==========")

    for sample_name in sample_names:
        sample_path = os.path.join(SAMPLES_DIR, f"{sample_name}_sample.json")

        if not os.path.exists(sample_path):
            print(f"[跳过] 找不到文件: {sample_path}")
            continue

        errors_1, errors_2, errors_3 = infer_one_sample(
            model=model,
            sample_path=sample_path,
            id_to_label_name=id_to_label_name,
            device=device,
        )

        print(
            f"{sample_name}: "
            f"全部错误 {len(errors_1)} 个 | "
            f"background错分 {len(errors_2)} 个 | "
            f"chamfer漏判 {len(errors_3)} 个"
        )

        all_errors.extend(errors_1)
        wrong_backgrounds.extend(errors_2)
        missed_chamfers.extend(errors_3)

    # 保存
    save_json(all_errors, OUTPUT_ALL_JSON)
    save_csv(all_errors, OUTPUT_ALL_CSV)

    save_json(wrong_backgrounds, OUTPUT_BG_JSON)
    save_csv(wrong_backgrounds, OUTPUT_BG_CSV)

    save_json(missed_chamfers, OUTPUT_CHAMFER_JSON)
    save_csv(missed_chamfers, OUTPUT_CHAMFER_CSV)

    # 统计
    print("\n========== 汇总 ==========")
    print(f"全部错误 face 数         : {len(all_errors)}")
    print(f"background 错分 face 数 : {len(wrong_backgrounds)}")
    print(f"chamfer 漏判 face 数    : {len(missed_chamfers)}")

    true_pred_counter = {}
    for row in all_errors:
        key = f"{row['true_label_name']} -> {row['pred_label_name']}"
        true_pred_counter[key] = true_pred_counter.get(key, 0) + 1

    print("\n错误类型统计：")
    for k, v in sorted(true_pred_counter.items()):
        print(f"{k:<28} : {v}")

    print("\n完成。")
    print("你现在可以打开这些文件：")
    print(f"- {OUTPUT_ALL_JSON}")
    print(f"- {OUTPUT_ALL_CSV}")
    print(f"- {OUTPUT_BG_JSON}")
    print(f"- {OUTPUT_BG_CSV}")
    print(f"- {OUTPUT_CHAMFER_JSON}")
    print(f"- {OUTPUT_CHAMFER_CSV}")


if __name__ == "__main__":
    main()
