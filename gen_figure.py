"""
根据 train_history.json 生成论文中适合使用的训练过程图。

默认用途：
    在 WSL 项目目录 /home/zq/cad 中运行：
        /home/zq/miniconda3/envs/cad_gpu/bin/python generate_paper_training_figures.py

会读取：
    /home/zq/cad/runs/lesson7_face_gnn/train_history.json
    /home/zq/cad/runs/lesson7_face_gnn/best_metrics.json   # 如果存在就读取

会输出：
    /home/zq/cad/paper/figures/paper_training_summary.png
    /home/zq/cad/paper/figures/paper_per_class_accuracy_trends.png
    /home/zq/cad/paper/figures/paper_best_val_confusion_matrix.png

如果你以后换了训练目录，可以用命令行参数指定：
    python generate_paper_training_figures.py --run-dir runs/lesson7_face_gnn_v1 --out-dir paper/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

# 使用 Agg 后端可以在没有图形界面的服务器 / WSL 里直接保存图片。
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# 这几个类别名来自你的训练历史。如果以后类别改了，脚本会从 JSON 自动读取，
# 这里主要用于决定绘图顺序，让柱状图和混淆矩阵的类别顺序保持稳定。
DEFAULT_CLASS_ORDER = ["background", "hole", "fillet", "chamfer"]


def parse_args():
    """解析命令行参数，方便以后复用同一个脚本绘制不同实验的图。"""
    parser = argparse.ArgumentParser(
        description="Generate paper-ready training figures from train_history.json."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=(
            "训练结果目录，里面应该包含 train_history.json。"
            "如果不填，默认使用 /home/zq/cad/runs/lesson7_face_gnn。"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "图片输出目录。如果不填，默认使用 /home/zq/cad/paper/figures。"
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="图片分辨率。论文一般建议 300 dpi，默认就是 300。",
    )
    parser.add_argument(
        "--format",
        choices=["png", "pdf", "svg"],
        default="png",
        help="输出格式。投稿论文常用 png/pdf/svg，默认 png。",
    )
    parser.add_argument(
        "--show-train-acc",
        action="store_true",
        help=(
            "是否在主图的验证指标子图中额外显示 train_acc。"
            "默认不显示，因为 train_acc 信息量较低，容易让图显得拥挤。"
        ),
    )
    return parser.parse_args()


def resolve_default_paths(args):
    """
    确定输入输出路径。

    这里没有简单地用当前工作目录，是因为你经常从 Windows 侧调用 WSL 脚本；
    使用固定的 /home/zq/cad 默认路径会更稳。
    """
    project_dir = Path("/home/zq/cad")

    run_dir = args.run_dir
    if run_dir is None:
        run_dir = project_dir / "runs" / "lesson7_face_gnn"
    elif not run_dir.is_absolute():
        run_dir = project_dir / run_dir

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = project_dir / "data" / "figure"
    elif not out_dir.is_absolute():
        out_dir = project_dir / out_dir

    return run_dir, out_dir


def load_json(path):
    """读取 JSON 文件，并在文件不存在时给出清楚的错误信息。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_best_epoch(history, best_metrics):
    """
    找出论文图中要标注的 best epoch。

    优先使用 best_metrics.json 中记录的 epoch，因为这通常对应训练脚本实际保存模型的标准；
    如果 best_metrics.json 不存在，就退回到 train_history.json 里 val_selection_score 最大的 epoch。
    这样做的原因是：论文图最好和你实际采用的 best model 保持一致。
    """
    if best_metrics and "epoch" in best_metrics:
        best_epoch = int(best_metrics["epoch"])
        for row in history:
            if int(row["epoch"]) == best_epoch:
                return row, best_epoch

    # 如果没有 best_metrics.json，默认按 selection score 选模型。
    # selection score 同时考虑整体准确率、宏平均准确率和背景误报，更符合你的任务目标。
    best_row = max(history, key=lambda row: row.get("val_selection_score", row["val_acc"]))
    return best_row, int(best_row["epoch"])


def get_class_order(history):
    """
    从 train_history.json 中读取类别顺序。

    如果 JSON 里包含 DEFAULT_CLASS_ORDER 的所有类别，就使用默认顺序；
    否则按 JSON 中实际出现的顺序绘制，避免类别名变化时脚本报错。
    """
    classes = list(history[0]["val_per_class_accuracy"].keys())
    if all(cls in classes for cls in DEFAULT_CLASS_ORDER):
        return DEFAULT_CLASS_ORDER
    return classes


def metric_list(history, key):
    """把某个指标从每个 epoch 的记录中取出来，组成绘图用的列表。"""
    return [row[key] for row in history]


def setup_paper_style():
    """
    设置论文图的整体风格。

    字体选择 DejaVu Sans，是 matplotlib 默认字体，WSL 中基本一定可用；
    标题和坐标轴使用英文，避免中文字体缺失导致方框字符。
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig, out_dir, stem, image_format, dpi):
    """保存图片，并统一处理输出目录和文件名。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}.{image_format}"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out_path}")


def add_best_epoch_line(ax, best_epoch):
    """
    在曲线图中画出 best epoch 的竖线。

    这条线对论文很有用：读者能立刻看到最终模型不是最后一轮，
    而是根据验证集指标选择出来的最佳 checkpoint。
    """
    ax.axvline(
        best_epoch,
        color="#111827",
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        label=f"Best epoch {best_epoch}",
    )


def plot_training_summary(history, best_row, best_epoch, class_order, out_dir, image_format, dpi, show_train_acc):
    """
    生成论文最推荐使用的 2x2 主图。

    这张图包含四个信息层次：
    1. Loss curve：证明模型训练收敛；
    2. Validation metrics：展示验证集性能和模型选择指标；
    3. Background FP rate：展示背景面误报率，这是 CAD 特征识别里的关键错误类型；
    4. Per-class accuracy：展示 best epoch 下各类别是否均衡。
    """
    epochs = metric_list(history, "epoch")
    train_loss = metric_list(history, "train_loss")
    val_loss = metric_list(history, "val_loss")
    train_acc = metric_list(history, "train_acc")
    val_acc = metric_list(history, "val_acc")
    val_macro_acc = metric_list(history, "val_macro_acc")
    val_score = metric_list(history, "val_selection_score")
    bg_fp_rate = metric_list(history, "val_bg_fp_rate")

    colors = {
        "train": "#2563eb",
        "val": "#dc2626",
        "macro": "#059669",
        "score": "#7c3aed",
        "bg_fp": "#ea580c",
        "bar": "#0f766e",
    }

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), constrained_layout=True)

    # --- 子图 1：训练/验证 loss ---
    # 论文中 loss 曲线主要用于说明训练过程是否稳定、是否明显过拟合。
    # 你的 val_loss 最低点不等于最终 best epoch，这正好说明模型选择不是单纯看 loss。
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, color=colors["train"], linewidth=1.7, label="Train loss")
    ax.plot(epochs, val_loss, color=colors["val"], linewidth=1.7, label="Val loss")
    add_best_epoch_line(ax, best_epoch)
    ax.scatter([best_epoch], [best_row["val_loss"]], color=colors["val"], s=24, zorder=5)
    ax.set_title("(a) Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.22)
    ax.legend(frameon=False)

    # --- 子图 2：验证集核心指标 ---
    # 准确率接近 100% 时，y 轴需要放大到 99% 附近，否则曲线会挤在顶部看不清。
    # val_selection_score 是你训练脚本实际用来选模型的综合指标，应重点展示。
    ax = axes[0, 1]
    if show_train_acc:
        ax.plot(epochs, train_acc, color=colors["train"], linewidth=1.4, label="Train acc")
    ax.plot(epochs, val_acc, color=colors["val"], linewidth=1.7, label="Val acc")
    ax.plot(epochs, val_macro_acc, color=colors["macro"], linewidth=1.7, label="Val macro acc")
    ax.plot(epochs, val_score, color=colors["score"], linewidth=1.7, label="Selection score")
    add_best_epoch_line(ax, best_epoch)
    ax.scatter([best_epoch], [best_row["val_selection_score"]], color=colors["score"], s=24, zorder=5)
    ax.set_title("(b) Validation metrics")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Metric value")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    shown_values = val_acc + val_macro_acc + val_score + (train_acc if show_train_acc else [])
    ax.set_ylim(max(0.99, min(shown_values) - 0.0015), 1.0003)
    ax.grid(True, alpha=0.22)
    ax.legend(frameon=False)

    # --- 子图 3：背景误报率 ---
    # 背景面误报成 hole/fillet/chamfer 会直接影响 CAD 特征识别的可用性，
    # 所以这张图比单纯训练准确率更有论文价值。
    ax = axes[1, 0]
    ax.plot(epochs, bg_fp_rate, color=colors["bg_fp"], linewidth=1.9, label="Background FP rate")
    add_best_epoch_line(ax, best_epoch)
    ax.scatter([best_epoch], [best_row["val_bg_fp_rate"]], color=colors["bg_fp"], s=24, zorder=5)
    ax.set_title("(c) Background false-positive rate")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("False-positive rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, max(bg_fp_rate) * 1.12)
    ax.grid(True, alpha=0.22)
    ax.legend(frameon=False)

    # --- 子图 4：best epoch 的各类别准确率 ---
    # 柱状图比四条类别曲线更适合放在正文，因为它能直接说明最终模型对各类别是否均衡。
    ax = axes[1, 1]
    class_acc = [best_row["val_per_class_accuracy"][cls]["acc"] for cls in class_order]
    bars = ax.bar(class_order, class_acc, color=colors["bar"], width=0.62)
    ax.set_title("(d) Per-class accuracy at best epoch")
    ax.set_xlabel("Class")
    ax.set_ylabel("Accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(max(0.99, min(class_acc) - 0.0015), 1.0003)
    ax.grid(axis="y", alpha=0.22)

    # 在柱子上标数值，论文读者不用对着坐标轴估读。
    for bar, value in zip(bars, class_acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.00012,
            f"{value * 100:.3f}%",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    # 总标题里只放最关键的结果，避免图上信息过载。
    fig.suptitle(
        (
            f"Training summary at best epoch {best_epoch}: "
            f"Val acc={best_row['val_acc'] * 100:.3f}%, "
            f"Score={best_row['val_selection_score'] * 100:.3f}%"
        ),
        fontsize=11,
        fontweight="bold",
    )
    save_figure(fig, out_dir, "paper_training_summary", image_format, dpi)


def plot_per_class_accuracy_trends(history, best_epoch, class_order, out_dir, image_format, dpi):
    """
    生成每个类别验证准确率随 epoch 变化的趋势图。

    这张图适合放在附录或补充材料中：
    如果审稿人关心某类特征是否不稳定，可以用它说明四个类别都保持在较高水平。
    """
    epochs = metric_list(history, "epoch")
    colors = {
        "background": "#64748b",
        "hole": "#2563eb",
        "fillet": "#059669",
        "chamfer": "#dc2626",
    }

    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    all_values = []

    for cls in class_order:
        values = [row["val_per_class_accuracy"][cls]["acc"] for row in history]
        all_values.extend(values)
        ax.plot(
            epochs,
            values,
            linewidth=1.7,
            label=cls,
            color=colors.get(cls, None),
        )

    add_best_epoch_line(ax, best_epoch)
    ax.set_title("Per-class validation accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(max(0.985, min(all_values) - 0.0015), 1.0005)
    ax.grid(True, alpha=0.22)
    ax.legend(frameon=False, ncol=3)
    save_figure(fig, out_dir, "paper_per_class_accuracy_trends", image_format, dpi)


def plot_best_confusion_matrix(best_row, class_order, out_dir, image_format, dpi):
    """
    生成 best epoch 的验证集混淆矩阵。

    混淆矩阵建议使用“按真实类别归一化”的百分比形式：
    每一行相加为 100%，这样不同类别样本数量不均衡时也能公平比较。
    """
    matrix = best_row.get("val_confusion_matrix")
    if matrix is None:
        print("skip: best row does not contain val_confusion_matrix")
        return

    # 计算每一行的归一化结果。row_sum 为 0 的行用 1 兜底，避免除零。
    normalized = []
    for row in matrix:
        row_sum = sum(row) or 1
        normalized.append([value / row_sum for value in row])

    fig, ax = plt.subplots(figsize=(4.8, 4.2), constrained_layout=True)
    im = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)

    ax.set_title("Normalized validation confusion matrix at best epoch")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(range(len(class_order)))
    ax.set_yticks(range(len(class_order)))
    ax.set_xticklabels(class_order, rotation=35, ha="right")
    ax.set_yticklabels(class_order)

    # 每个格子同时标注百分比和原始计数。
    # 对角线通常接近 100%，用白色字；非对角线用深色字，保证可读。
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            percent = normalized[i][j] * 100
            text_color = "white" if normalized[i][j] > 0.55 else "#111827"
            ax.text(
                j,
                i,
                f"{percent:.2f}%\n({count})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    cbar.set_label("Row-normalized percentage")
    save_figure(fig, out_dir, "paper_best_val_confusion_matrix", image_format, dpi)


def main():
    args = parse_args()
    run_dir, out_dir = resolve_default_paths(args)
    history_path = run_dir / "train_history.json"
    best_metrics_path = run_dir / "best_metrics.json"

    history = load_json(history_path)
    best_metrics = load_json(best_metrics_path) if best_metrics_path.exists() else None
    best_row, best_epoch = find_best_epoch(history, best_metrics)
    class_order = get_class_order(history)

    setup_paper_style()

    plot_training_summary(
        history=history,
        best_row=best_row,
        best_epoch=best_epoch,
        class_order=class_order,
        out_dir=out_dir,
        image_format=args.format,
        dpi=args.dpi,
        show_train_acc=args.show_train_acc,
    )
    plot_per_class_accuracy_trends(
        history=history,
        best_epoch=best_epoch,
        class_order=class_order,
        out_dir=out_dir,
        image_format=args.format,
        dpi=args.dpi,
    )
    plot_best_confusion_matrix(
        best_row=best_row,
        class_order=class_order,
        out_dir=out_dir,
        image_format=args.format,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
