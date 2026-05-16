"""
把 train_history.json 导出成 Origin 方便读取的 CSV 文件。

默认运行方式：
    cd /home/zq/cad
    /home/zq/miniconda3/envs/cad_gpu/bin/python export_training_history_for_origin.py

默认读取：
    /home/zq/cad/runs/lesson7_face_gnn/train_history.json
    /home/zq/cad/runs/lesson7_face_gnn/best_metrics.json

默认输出目录：
    /home/zq/cad/paper/origin_data

输出文件说明：
    1. training_history_for_origin.csv
       每一行是一个 epoch，适合在 Origin 中画 loss、accuracy、score、background FP rate 曲线。

    2. per_class_accuracy_for_origin.csv
       每一行是一个 epoch，每一列是一个类别的验证准确率，适合画类别准确率趋势曲线。

    3. best_epoch_per_class_accuracy_for_origin.csv
       只包含 best epoch 的各类别准确率，适合画柱状图。

    4. best_val_confusion_matrix_counts_for_origin.csv
       best epoch 的验证集混淆矩阵原始计数，适合画 heatmap 或表格。

    5. best_val_confusion_matrix_percent_for_origin.csv
       best epoch 的验证集混淆矩阵按真实类别归一化后的百分比，适合画论文中的归一化 heatmap。

如果你的训练目录不同，可以指定：
    python export_training_history_for_origin.py --run-dir runs/lesson7_face_gnn_v1
"""

import argparse
import csv
import json
from pathlib import Path


DEFAULT_CLASS_ORDER = ["background", "hole", "fillet", "chamfer"]


def parse_args():
    """解析命令行参数，方便之后复用到别的训练结果目录。"""
    parser = argparse.ArgumentParser(
        description="Export train_history.json to Origin-friendly CSV files."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=(
            "训练结果目录，里面应该有 train_history.json 和 best_metrics.json。"
            "默认使用 /home/zq/cad/runs/lesson7_face_gnn。"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "CSV 输出目录。默认使用 /home/zq/cad/paper/origin_data。"
        ),
    )
    return parser.parse_args()


def resolve_paths(args):
    """
    确定训练目录和输出目录。

    这里默认写死 /home/zq/cad，是因为你的项目就在这个 WSL 路径下；
    如果以后项目移动，只需要改这里的 project_dir，或者通过命令行传绝对路径。
    """
    project_dir = Path("/home/zq/cad")

    run_dir = args.run_dir
    if run_dir is None:
        run_dir = project_dir / "runs" / "lesson7_face_gnn"
    elif not run_dir.is_absolute():
        run_dir = project_dir / run_dir

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = project_dir / "data" / "origin_data"
    elif not out_dir.is_absolute():
        out_dir = project_dir / out_dir

    return run_dir, out_dir


def load_json(path):
    """读取 JSON 文件；如果文件不存在，直接报出清楚路径。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path, fieldnames, rows):
    """
    写 CSV 文件。

    newline='' 可以避免 Windows/Origin 读取时出现多余空行；
    encoding='utf-8-sig' 会写入 BOM，Origin 和 Excel 更容易正确识别 UTF-8。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def get_class_order(history):
    """
    获取类别顺序。

    如果 JSON 里包含 background/hole/fillet/chamfer，就固定用这个顺序；
    这样 Origin 图中的颜色和图例顺序会比较稳定。
    """
    classes = list(history[0]["val_per_class_accuracy"].keys())
    if all(cls in classes for cls in DEFAULT_CLASS_ORDER):
        return DEFAULT_CLASS_ORDER
    return classes


def find_best_row(history, best_metrics):
    """
    找到 best epoch 对应的那一行训练历史。

    优先使用 best_metrics.json 里的 epoch，因为这对应训练脚本实际保存的 best model；
    如果 best_metrics.json 不存在，则用 val_selection_score 最大的 epoch。
    """
    if best_metrics and "epoch" in best_metrics:
        best_epoch = int(best_metrics["epoch"])
        for row in history:
            if int(row["epoch"]) == best_epoch:
                return row

    return max(history, key=lambda row: row.get("val_selection_score", row["val_acc"]))


def export_training_history(history, out_dir):
    """
    导出主训练历史表。

    这个 CSV 是 Origin 里最常用的一个：
    - 用 epoch 作为 X；
    - train_loss 和 val_loss 画 loss 曲线；
    - val_acc、val_macro_acc、val_selection_score 画验证指标曲线；
    - val_bg_fp_rate 单独画背景误报率曲线。

    这里额外导出了 percent 后缀的列，值已经乘以 100。
    在 Origin 里如果想 y 轴直接显示 99.8 这种百分数，使用这些 percent 列会更方便。
    """
    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "train_acc",
        "train_acc_percent",
        "val_acc",
        "val_acc_percent",
        "val_macro_acc",
        "val_macro_acc_percent",
        "val_selection_score",
        "val_selection_score_percent",
        "val_bg_fp_rate",
        "val_bg_fp_rate_percent",
    ]

    rows = []
    for row in history:
        rows.append(
            {
                "epoch": row["epoch"],
                "train_loss": row["train_loss"],
                "val_loss": row["val_loss"],
                "train_acc": row["train_acc"],
                "train_acc_percent": row["train_acc"] * 100,
                "val_acc": row["val_acc"],
                "val_acc_percent": row["val_acc"] * 100,
                "val_macro_acc": row["val_macro_acc"],
                "val_macro_acc_percent": row["val_macro_acc"] * 100,
                "val_selection_score": row["val_selection_score"],
                "val_selection_score_percent": row["val_selection_score"] * 100,
                "val_bg_fp_rate": row["val_bg_fp_rate"],
                "val_bg_fp_rate_percent": row["val_bg_fp_rate"] * 100,
            }
        )

    write_csv(out_dir / "training_history_for_origin.csv", fieldnames, rows)


def export_per_class_accuracy(history, class_order, out_dir):
    """
    导出每个 epoch 的各类别准确率。

    这个表适合在 Origin 中画多条折线：
    X = epoch；
    Y = background_acc_percent / hole_acc_percent / fillet_acc_percent / chamfer_acc_percent。
    """
    fieldnames = ["epoch"]
    for cls in class_order:
        fieldnames.extend([f"{cls}_acc", f"{cls}_acc_percent"])

    rows = []
    for row in history:
        out_row = {"epoch": row["epoch"]}
        for cls in class_order:
            acc = row["val_per_class_accuracy"][cls]["acc"]
            out_row[f"{cls}_acc"] = acc
            out_row[f"{cls}_acc_percent"] = acc * 100
        rows.append(out_row)

    write_csv(out_dir / "per_class_accuracy_for_origin.csv", fieldnames, rows)


def export_best_epoch_per_class_accuracy(best_row, class_order, out_dir):
    """
    导出 best epoch 的各类别准确率。

    Origin 中可以用这个文件画柱状图：
    X = class；
    Y = accuracy_percent。
    """
    fieldnames = ["epoch", "class", "correct", "total", "accuracy", "accuracy_percent"]
    rows = []

    for cls in class_order:
        item = best_row["val_per_class_accuracy"][cls]
        rows.append(
            {
                "epoch": best_row["epoch"],
                "class": cls,
                "correct": item["correct"],
                "total": item["total"],
                "accuracy": item["acc"],
                "accuracy_percent": item["acc"] * 100,
            }
        )

    write_csv(out_dir / "best_epoch_per_class_accuracy_for_origin.csv", fieldnames, rows)


def export_confusion_matrix(best_row, class_order, out_dir):
    """
    导出 best epoch 的混淆矩阵。

    输出两个版本：
    1. counts：原始数量；
    2. percent：每一行按真实类别归一化后的百分比。

    论文中更推荐用 percent 版本画 heatmap，因为不同类别的样本数不一样，
    用百分比更容易比较各类别内部的识别效果。
    """
    matrix = best_row.get("val_confusion_matrix")
    if matrix is None:
        print("skip: best row does not contain val_confusion_matrix")
        return

    count_fieldnames = ["true_class"] + [f"pred_{cls}" for cls in class_order]
    count_rows = []
    percent_rows = []

    for true_cls, row in zip(class_order, matrix):
        count_row = {"true_class": true_cls}
        percent_row = {"true_class": true_cls}
        row_sum = sum(row) or 1

        for pred_cls, count in zip(class_order, row):
            count_row[f"pred_{pred_cls}"] = count
            percent_row[f"pred_{pred_cls}"] = count / row_sum * 100

        count_rows.append(count_row)
        percent_rows.append(percent_row)

    write_csv(
        out_dir / "best_val_confusion_matrix_counts_for_origin.csv",
        count_fieldnames,
        count_rows,
    )
    write_csv(
        out_dir / "best_val_confusion_matrix_percent_for_origin.csv",
        count_fieldnames,
        percent_rows,
    )


def export_best_epoch_summary(best_row, out_dir):
    """
    导出 best epoch 的摘要指标。

    这个文件不一定用来画图，但写论文表格、记录模型选择结果时很方便。
    """
    fieldnames = [
        "epoch",
        "val_loss",
        "val_acc",
        "val_acc_percent",
        "val_macro_acc",
        "val_macro_acc_percent",
        "val_selection_score",
        "val_selection_score_percent",
        "val_bg_fp_rate",
        "val_bg_fp_rate_percent",
    ]
    rows = [
        {
            "epoch": best_row["epoch"],
            "val_loss": best_row["val_loss"],
            "val_acc": best_row["val_acc"],
            "val_acc_percent": best_row["val_acc"] * 100,
            "val_macro_acc": best_row["val_macro_acc"],
            "val_macro_acc_percent": best_row["val_macro_acc"] * 100,
            "val_selection_score": best_row["val_selection_score"],
            "val_selection_score_percent": best_row["val_selection_score"] * 100,
            "val_bg_fp_rate": best_row["val_bg_fp_rate"],
            "val_bg_fp_rate_percent": best_row["val_bg_fp_rate"] * 100,
        }
    ]
    write_csv(out_dir / "best_epoch_summary_for_origin.csv", fieldnames, rows)


def main():
    args = parse_args()
    run_dir, out_dir = resolve_paths(args)

    history = load_json(run_dir / "train_history.json")
    best_metrics_path = run_dir / "best_metrics.json"
    best_metrics = load_json(best_metrics_path) if best_metrics_path.exists() else None

    class_order = get_class_order(history)
    best_row = find_best_row(history, best_metrics)

    export_training_history(history, out_dir)
    export_per_class_accuracy(history, class_order, out_dir)
    export_best_epoch_per_class_accuracy(best_row, class_order, out_dir)
    export_confusion_matrix(best_row, class_order, out_dir)
    export_best_epoch_summary(best_row, out_dir)

    print()
    print("Origin 绘图建议：")
    print("1. training_history_for_origin.csv: 用 epoch 作 X，画 loss/acc/score/background FP rate。")
    print("2. best_epoch_per_class_accuracy_for_origin.csv: 用 class 作 X，accuracy_percent 作 Y，画柱状图。")
    print("3. best_val_confusion_matrix_percent_for_origin.csv: 用百分比矩阵画 heatmap。")


if __name__ == "__main__":
    main()
