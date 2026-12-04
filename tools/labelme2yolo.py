# -*- coding: utf-8 -*-
"""Labelme json -> YOLO 格式 + 标注质量评估（用户框 vs 官方 GT 的 IoU）。

用法:
    python tools/labelme2yolo.py --src D:/datasets/hardcases --gt D:/datasets/NEU-DET/labels/val --out D:/datasets/hardcases_yolo
"""
import argparse
import json
from pathlib import Path

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def bbox_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / uni if uni > 1e-6 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\datasets\hardcases")
    ap.add_argument("--gt", default=r"D:\datasets\NEU-DET\labels\val")
    ap.add_argument("--out", default=r"D:\datasets\hardcases_yolo")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, total_gt, total_match, total_iou, total_extra = [], 0, 0, 0.0, 0
    for jp in sorted(Path(args.src).glob("*.json")):
        data = json.loads(jp.read_text(encoding="utf-8"))
        W, H = data.get("imageWidth", 200), data.get("imageHeight", 200)
        # 用户框（像素 xyxy）
        user_boxes = []
        for shape in data.get("shapes", []):
            label = shape.get("label", "")
            pts = shape.get("points", [])
            if not pts or label not in CLASSES:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            user_boxes.append((x1, y1, x2, y2, label))
        # 官方 GT 框
        gt_file = Path(args.gt) / (jp.stem + ".txt")
        gt_boxes = []
        if gt_file.exists():
            for line in gt_file.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if not p:
                    continue
                cx, cy, w, h = float(p[1]) * W, float(p[2]) * H, float(p[3]) * W, float(p[4]) * H
                gt_boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, int(p[0])))
        # 贪心匹配: 每个 GT 找 IoU 最大的用户框
        matched = 0
        iou_sum = 0.0
        used = set()
        for g in gt_boxes:
            best_i, best_iou = -1, 0.0
            for i, u in enumerate(user_boxes):
                if i in used:
                    continue
                iou = bbox_iou(g, u)
                if iou > best_iou:
                    best_i, best_iou = i, iou
            if best_iou > 0.3:
                matched += 1
                iou_sum += best_iou
                used.add(best_i)
        extra = len(user_boxes) - len(used)
        rows.append((jp.stem, len(gt_boxes), matched, len(user_boxes), extra,
                     iou_sum / matched if matched else 0.0))
        total_gt += len(gt_boxes)
        total_match += matched
        total_iou += iou_sum
        total_extra += extra
        # 写 YOLO 标签
        lines = []
        for x1, y1, x2, y2, label in user_boxes:
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            w, h = (x2 - x1) / W, (y2 - y1) / H
            lines.append(f"{CLASSES.index(label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (out / (jp.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")

    print("\n===== 标注质量评估（用户 vs 官方 GT）=====")
    print(f"{'图片':<30} {'GT':>4} {'命中':>4} {'用户框':>6} {'多余':>4} {'平均IoU':>8}")
    for stem, gt, match, ub, extra, iou in rows:
        print(f"{stem:<30} {gt:>4} {match:>4} {ub:>6} {extra:>4} {iou:>7.1%}")
    print(f"\n总计: GT {total_gt} 个, 命中 {total_match} 个 (召回 {total_match/total_gt:.1%}), "
          f"平均 IoU {total_iou/total_match:.1%}, 多余框 {total_extra} 个")
    print(f"YOLO 标签已写入: {out}")


if __name__ == "__main__":
    main()
