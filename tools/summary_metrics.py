# -*- coding: utf-8 -*-
"""从 ultralytics 训练输出目录生成指标摘要。

用法: python tools/summary_metrics.py --run runs/detect/baseline
产出: 控制台打印 markdown 指标表 + 复制关键图表到 docs/ + 生成 docs/metrics.md
"""
import argparse
import csv
import shutil
from pathlib import Path


def load_best_row(results_csv: Path):
    """取 mAP50-95 最高的一行作为报告行。"""
    with open(results_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r.get("metrics/mAP50-95(B)")]
    if not rows:
        raise SystemExit(f"{results_csv} 中没有有效指标行")
    return max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="ultralytics 训练输出目录，如 runs/detect/baseline")
    args = ap.parse_args()
    run = Path(args.run)
    results_csv = run / "results.csv"
    if not results_csv.exists():
        raise SystemExit(f"找不到 {results_csv}，请确认 --run 指向训练输出目录")

    row = load_best_row(results_csv)
    p, r = float(row["metrics/precision(B)"]), float(row["metrics/recall(B)"])
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    mAP50 = float(row["metrics/mAP50(B)"])
    mAP5095 = float(row["metrics/mAP50-95(B)"])
    epoch = row["epoch"]

    md_lines = [
        "# 训练指标摘要",
        "",
        f"> 数据行: epoch {epoch}（按 mAP50-95 最优选取）",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| mAP50 | {mAP50:.4f} |",
        f"| mAP50-95 | {mAP5095:.4f} |",
        f"| Precision | {p:.4f} |",
        f"| Recall | {r:.4f} |",
        f"| F1 | {f1:.4f} |",
    ]
    print("\n".join(md_lines))

    # 复制关键图表到 docs/
    docs = run.parent.parent.parent / "docs"  # runs/detect/<name> -> 仓库根/docs
    docs.mkdir(exist_ok=True)
    for name in ("results.png", "confusion_matrix.png", "PR_curve.png", "val_batch0_pred.jpg"):
        src = run / name
        if src.exists():
            shutil.copy(src, docs / name)
            print(f"已复制图表: docs/{name}")
    (docs / "metrics.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"指标已写入: docs/metrics.md")


if __name__ == "__main__":
    main()
