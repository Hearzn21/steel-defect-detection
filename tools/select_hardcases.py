# -*- coding: utf-8 -*-
"""难例挖掘：找出验证集中模型漏检最严重的图，复制到待标注目录（Labelme 难例回流）。

用法:
    python tools/select_hardcases.py --out D:/datasets/hardcases --top 30
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/baseline/weights/best.pt")
    ap.add_argument("--data", default=r"D:\datasets\NEU-DET\data.yaml")
    ap.add_argument("--out", default=r"D:\datasets\hardcases")
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    root = Path(args.data).parent
    val_img = root / "images" / "val"
    val_lbl = root / "labels" / "val"
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    scores = []
    for img in sorted(val_img.glob("*.jpg")):
        lbl = val_lbl / (img.stem + ".txt")
        gt_n = 0
        if lbl.exists():
            gt_n = sum(1 for _ in open(lbl, encoding="utf-8"))
        if gt_n == 0:
            continue
        r = model.predict(str(img), imgsz=640, conf=0.25, verbose=False)[0]
        det_n = len(r.boxes) if r.boxes is not None else 0
        scores.append((gt_n - det_n, img))

    scores.sort(key=lambda x: -x[0])
    for miss, img in scores[:args.top]:
        shutil.copy(img, out / img.name)
        print(f"漏检 {miss} 个目标: {img.name}")
    print(f"\n已选 {min(args.top, len(scores))} 张难例 -> {out}")


if __name__ == "__main__":
    main()
