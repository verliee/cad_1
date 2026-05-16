import os
import sys
import json
import io
import math
import random
from glob import glob
import importlib.util
from contextlib import redirect_stdout, redirect_stderr

# 路径配置
STEP_DIR = "data/step_test"
GRAPH_DIR = "data/graphs_test"
ANNOTATION_DIR = "data/annotations_test"
SAMPLE_DIR = "data/samples_test"
SPLIT_DIR = "data/splits_test"


LESSON5_PATH = "lesson_5.py"
LESSON6_AUTO_CANDIDATES = [
    "lesson_6.auto.py",
    "lesson_6_auto.py",
    "lesson_6_make_annotation_template_auto_v2.py",
    "lesson_6_make_annotation_template.py",
]
LESSON6_BUILD_PATH = "lesson_6_build_training_sample.py"


STEP_PATTERNS = ["*.step", "*.stp", "*.STEP", "*.STP"]

FORCE_REBUILD_ANNOTATION = True

TRAIN_RATIO = 0.75
SPLIT_SEED = 42


SUMMARY_PATH = os.path.join(SAMPLE_DIR, "batch_step_to_sample_summary.json")
TRAIN_TXT_PATH = os.path.join(SPLIT_DIR, "train.txt")
VAL_TXT_PATH = os.path.join(SPLIT_DIR, "val.txt")
TEST_TXT_PATH = os.path.join(SPLIT_DIR, "test.txt")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json_quiet(data, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_lines_quiet(lines, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(str(line).strip() + "\n")


def find_existing_file(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "找不到 lesson_6 auto 脚本，请确认以下文件之一存在:\n"
        + "\n".join(candidates)
    )


def load_module_from_path(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_step_files(step_dir: str):
    files = []
    for pattern in STEP_PATTERNS:
        files.extend(glob(os.path.join(step_dir, pattern)))
    files = sorted(set(files))
    if len(files) == 0:
        raise RuntimeError(f"在目录 {step_dir} 下没有找到任何 STEP 文件")
    return files


def base_name_from_step(step_path: str):
    return os.path.splitext(os.path.basename(step_path))[0]


def silent_call(func, *args, **kwargs):
    fake_out = io.StringIO()
    with redirect_stdout(fake_out), redirect_stderr(fake_out):
        return func(*args, **kwargs)


def progress(message: str):
    print(message, flush=True)


def split_sample_names(sample_names, train_ratio=0.75, seed=42):
    names = sorted(set(sample_names))
    if len(names) == 0:
        raise RuntimeError("没有成功生成任何 sample，无法创建 train.txt 和 val.txt")

    rng = random.Random(seed)
    rng.shuffle(names)

    if len(names) == 1:
        train_names = names[:]
        val_names = []
        return train_names, val_names

    train_count = int(math.floor(len(names) * train_ratio))
    train_count = max(1, train_count)
    if train_count >= len(names):
        train_count = len(names) - 1

    train_names = sorted(names[:train_count])
    val_names = sorted(names[train_count:])
    return train_names, val_names


def load_existing_split(path: str):
    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def step_to_graph(lesson5_module, step_path: str):
    base_name = base_name_from_step(step_path)

    if hasattr(lesson5_module, "GRAPH_DIR"):
        lesson5_module.GRAPH_DIR = GRAPH_DIR

    ensure_dir(GRAPH_DIR)

    result = silent_call(lesson5_module.process_one_step, step_path)

    graph_path = result.get("graph_file", os.path.join(GRAPH_DIR, f"{base_name}_graph.json"))
    pyg_path = result.get("pyg_like_file", os.path.join(GRAPH_DIR, f"{base_name}_pyg_like.json"))

    return {
        "base_name": base_name,
        "graph_path": graph_path,
        "pyg_like_path": pyg_path,
    }


def graph_to_annotation(auto_module, graph_path: str):
    base_name = os.path.basename(graph_path).replace("_graph.json", "")
    annotation_path = os.path.join(ANNOTATION_DIR, f"{base_name}_annotation.json")

    if hasattr(auto_module, "GRAPH_DIR"):
        auto_module.GRAPH_DIR = GRAPH_DIR
    if hasattr(auto_module, "ANNOTATION_DIR"):
        auto_module.ANNOTATION_DIR = ANNOTATION_DIR
    if hasattr(auto_module, "OVERWRITE"):
        auto_module.OVERWRITE = FORCE_REBUILD_ANNOTATION

    ensure_dir(ANNOTATION_DIR)

    if (not FORCE_REBUILD_ANNOTATION) and os.path.exists(annotation_path):
        return annotation_path

    if hasattr(auto_module, "process_one_graph"):
        silent_call(auto_module.process_one_graph, graph_path)
    else:
        raise RuntimeError("lesson_6 auto 脚本里没有找到 process_one_graph(graph_path) 函数")

    if not os.path.exists(annotation_path):
        raise RuntimeError(f"auto annotation 运行后未找到输出文件: {annotation_path}")

    return annotation_path


def graph_and_annotation_to_sample(build_module, graph_path: str):
    base_name = os.path.basename(graph_path).replace("_graph.json", "")
    sample_path = os.path.join(SAMPLE_DIR, f"{base_name}_sample.json")

    if hasattr(build_module, "GRAPH_DIR"):
        build_module.GRAPH_DIR = GRAPH_DIR
    if hasattr(build_module, "ANNOTATION_DIR"):
        build_module.ANNOTATION_DIR = ANNOTATION_DIR
    if hasattr(build_module, "SAMPLE_DIR"):
        build_module.SAMPLE_DIR = SAMPLE_DIR

    ensure_dir(SAMPLE_DIR)

    if hasattr(build_module, "process_one_pair"):
        silent_call(build_module.process_one_pair, graph_path)
    else:
        raise RuntimeError("lesson_6_build_training_sample.py 里没有找到 process_one_pair(graph_path) 函数")

    if not os.path.exists(sample_path):
        raise RuntimeError(f"sample 构建后未找到输出文件: {sample_path}")

    return sample_path

def main():
    if len(sys.argv) > 1:
        step_dir = sys.argv[1]
    else:
        step_dir = STEP_DIR

    step_dir = os.path.abspath(step_dir)
    lesson6_auto_path = find_existing_file(LESSON6_AUTO_CANDIDATES)

    lesson5 = load_module_from_path("lesson5_module", LESSON5_PATH)
    lesson6_auto = load_module_from_path("lesson6_auto_module", lesson6_auto_path)
    lesson6_build = load_module_from_path("lesson6_build_module", LESSON6_BUILD_PATH)

    step_files = find_step_files(step_dir)

    summary = {
        "step_dir": step_dir,
        "num_total": len(step_files),
        "num_success": 0,
        "num_failed": 0,
        "train_ratio": TRAIN_RATIO,
        "split_seed": SPLIT_SEED,
        "train_txt_path": TRAIN_TXT_PATH,
        "val_txt_path": VAL_TXT_PATH,
        "test_txt_path": TEST_TXT_PATH,
        "items": [],
    }

    successful_sample_names = []

    total = len(step_files)
    progress(f"开始批量处理，共 {total} 个 STEP 文件")

    for idx, step_path in enumerate(step_files, start=1):
        base_name = base_name_from_step(step_path)
        progress(f"[{idx}/{total}] {base_name}")

        item = {
            "step_path": step_path,
            "base_name": base_name,
            "status": "unknown",
            "graph_path": "",
            "annotation_path": "",
            "sample_path": "",
            "error": "",
        }

        try:
            r1 = step_to_graph(lesson5, step_path)
            graph_path = r1["graph_path"]

            annotation_path = graph_to_annotation(lesson6_auto, graph_path)
            sample_path = graph_and_annotation_to_sample(lesson6_build, graph_path)

            item["status"] = "success"
            item["graph_path"] = graph_path
            item["annotation_path"] = annotation_path
            item["sample_path"] = sample_path
            summary["num_success"] += 1
            successful_sample_names.append(base_name)

        except Exception as e:
            item["status"] = "failed"
            item["error"] = str(e)
            summary["num_failed"] += 1
            progress(f"[{idx}/{total}] 失败: {base_name}")

        summary["items"].append(item)

    existing_train = load_existing_split(TRAIN_TXT_PATH)
    existing_val = load_existing_split(VAL_TXT_PATH)
    existing_test = load_existing_split(TEST_TXT_PATH)

    if existing_train is not None and existing_val is not None and existing_test is not None:
        train_names = existing_train
        val_names = existing_val
        test_names = existing_test
        summary["split_source"] = "reused_existing_train_val_test"
    else:
        train_names, val_names = split_sample_names(
            successful_sample_names,
            train_ratio=TRAIN_RATIO,
            seed=SPLIT_SEED,
        )
        test_names = []
        save_lines_quiet(train_names, TRAIN_TXT_PATH)
        save_lines_quiet(val_names, VAL_TXT_PATH)
        summary["split_source"] = "generated_train_val_only_fallback"

    summary["num_train"] = len(train_names)
    summary["num_val"] = len(val_names)
    summary["num_test"] = len(test_names)
    summary["train_names"] = train_names
    summary["val_names"] = val_names
    summary["test_names"] = test_names

    save_json_quiet(summary, SUMMARY_PATH)

    if test_names:
        progress(f"已使用/保留划分：train {len(train_names)}，val {len(val_names)}，test {len(test_names)}")
    else:
        progress(f"已生成兜底划分：train {len(train_names)}，val {len(val_names)}")
    progress(f"处理完成：成功 {summary['num_success']}，失败 {summary['num_failed']}，总数 {summary['num_total']}")


if __name__ == "__main__":
    main()
