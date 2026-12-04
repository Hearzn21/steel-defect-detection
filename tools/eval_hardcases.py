# -*- coding: utf-8 -*-
"""难例子集检出率对比: 基线权重 vs 回流重训权重（检测框 vs 官方 GT 的 IoU>=0.5 匹配）。

用法:
    python tools/eval_hardcases.py --w1 runs/detect/baseline/weights/best.pt --w2 runs/detect/runs/hardcycle/weights/best.pt
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def bbox_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / uni if uni > 1e-6 else 0.0


def recall_on_hardcases(weights, imgs, gt_dir, conf=0.25, iou_thr=0.5):
    model = YOLO(weights)
    total_gt, total_hit = 0, 0
    per_img = {}
    for img in sorted(imgs):
        gt_file = Path(gt_dir) / (img.stem + ".txt")
        gt_boxes = []
        for line in gt_file.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if not p:
                continue
            cx, cy, w, h = float(p[1]), float(p[2]), float(p[3]), float(p[4])
            gt_boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        r = model.predict(str(img), imgsz=640, conf=conf, verbose=False)[0]
        det_boxes = []
        if r.boxes is not None:
            det_boxes = [b.tolist() for b in r.boxes.xyxyn]
        used = set()
        hit = 0
        for g in gt_boxes:
            for i, d in enumerate(det_boxes):
                if i in used:
                    continue
                if bbox_iou(g, d) >= iou_thr:
                    hit += 1
                    used.add(i)
                    break
        per_img[img.name] = (len(gt_boxes), hit)
        total_gt += len(gt_boxes)
        total_hit += hit
    return total_hit, total_gt, per_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1", default="runs/detect/baseline/weights/best.pt", help="回流前权重")
    ap.add_argument("--w2", default="runs/detect/runs/hardcycle/weights/best.pt", help="回流后权重")
    ap.add_argument("--imgs", default=r"D:\datasets\hardcases")
    ap.add_argument("--gt", default=r"D:\datasets\NEU-DET\labels\val")
    args = ap.parse_args()

    imgs = sorted(Path(args.imgs).glob("*.jpg"))
    print(f"难例子集: {len(imgs)} 张\n")
    for tag, w in (("回流前(基线)", args.w1), ("回流后(重训)", args.w2)):
        hit, total, per_img = recall_on_hardcases(w, imgs, args.gt)
        print(f"{tag} {w}: 检出 {hit}/{total} = {hit/total:.1%}")
    print("\n说明: 检出定义 = 检测框与官方 GT 的 IoU >= 0.5")


if __name__ == "__main__":
    main()
