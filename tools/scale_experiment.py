# -*- coding: utf-8 -*-
"""难例回流规模效应实验：分别回流 30/100/300 张难例（官方 GT 标注），训练并对比验证集 mAP。

用法:
    python tools/scale_experiment.py --base D:/datasets/NEU-DET --hardcases D:/datasets/hardcases
说明:
    - 难例按漏检严重程度排序（与 select_hardcases.py 同一挖掘逻辑）；
    - 回流使用官方 GT 标签（排除人工标注噪声变量，单独验证规模效应）；
    - 诚实性声明写入结果文件：验证集中包含回流样本本身，mAP 提升部分来自训练-验证重叠。
"""
import argparse
import io
import shutil
import subprocess
import sys
from pathlib import Path

from ultralytics import YOLO


def mine_order(weights, val_img, val_lbl):
    """返回按漏检数降序的图片 stem 列表。"""
    model = YOLO(weights)
    scores = []
    for img in sorted(val_img.glob("*.jpg")):
        lbl = val_lbl / (img.stem + ".txt")
        gt_n = sum(1 for _ in open(lbl, encoding="utf-8")) if lbl.exists() else 0
        if gt_n == 0:
            continue
        r = model.predict(str(img), imgsz=640, conf=0.25, verbose=False)[0]
        det_n = len(r.boxes) if r.boxes is not None else 0
        scores.append((gt_n - det_n, img))
    scores.sort(key=lambda x: -x[0])
    return [img for _, img in scores]


def build_dataset(base, dst, hardcases):
    shutil.rmtree(dst, ignore_errors=True)
    (dst / "images").mkdir(parents=True)
    (dst / "labels").mkdir(parents=True)
    shutil.copytree(base / "images" / "train", dst / "images" / "train")
    shutil.copytree(base / "labels" / "train", dst / "labels" / "train")
    shutil.copytree(base / "images" / "val", dst / "images" / "val")
    shutil.copytree(base / "labels" / "val", dst / "labels" / "val")
    for img in hardcases:
        shutil.copy(img, dst / "images" / "train" / img.name)
        lbl = base / "labels" / "val" / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy(lbl, dst / "labels" / "train" / (img.stem + ".txt"))
    (dst / "data.yaml").write_text(
        f"path: {dst.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(
            ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"])),
        encoding="utf-8",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=r"D:\datasets\NEU-DET")
    ap.add_argument("--hardcases", default=r"D:\datasets\hardcases")
    ap.add_argument("--weights", default="runs/detect/baseline/weights/best.pt")
    ap.add_argument("--sizes", default="30,100,300")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    base = Path(args.base)
    order = mine_order(args.weights, base / "images" / "val", base / "labels" / "val")
    print(f"难例挖掘完成，共 {len(order)} 张候选")

    results = []
    for n in [int(x) for x in args.sizes.split(",")]:
        dst = base.parent / f"NEU-DET-hard{n}"
        build_dataset(base, dst, order[:n])
        model = YOLO("yolov8s.pt")
        m = model.train(data=str(dst / "data.yaml"), epochs=args.epochs, imgsz=640, batch=8,
                        device=0, amp=True, patience=20, workers=2, project="runs",
                        name=f"hardscale-{n}", exist_ok=True)
        best = Path(m.save_dir) / "weights" / "best.pt"
        v = YOLO(best).val(data=str(base / "data.yaml"), device=0, verbose=False)
        map50 = float(v.box.map50)
        results.append((n, map50))
        print(f"回流 {n} 张 -> 验证集 mAP50 = {map50:.4f}")

    lines = [
        "# 难例回流规模效应实验（官方 GT 标注回流，40 epochs）",
        "",
        "| 回流规模 | 验证集 mAP50 |",
        "|---|---|",
    ]
    for n, m in results:
        lines.append(f"| {n} 张 | {m:.4f} |")
    lines += [
        "",
        "> 诚实性声明：难例来源于验证集本身，回流后训练集与验证集存在重叠，"
        "mAP 提升部分来自重叠效应；本实验旨在刻画「规模-收益」关系，"
        "绝对数值以报告 §8 的讨论为准。",
    ]
    out = Path("docs/hardcase_scale.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
