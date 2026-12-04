# -*- coding: utf-8 -*-
"""生成六类缺陷对照图鉴（每类 3 张带 GT 红框示例），Labelme 标注参考用。"""
from pathlib import Path
import random

import cv2

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
TRAIN_IMG = Path(r"D:\datasets\NEU-DET\images\train")
TRAIN_LBL = Path(r"D:\datasets\NEU-DET\labels\train")
# 注意: cv2.imwrite 在 Windows 上不支持中文路径, 必须用英文目录名
OUT = Path(r"D:\datasets\hardcases\class_cards")
OUT.mkdir(parents=True, exist_ok=True)

random.seed(42)
for ci, cls in enumerate(CLASSES):
    samples = []
    for lbl in TRAIN_LBL.glob("*.txt"):
        lines = [l for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines and int(lines[0].split()[0]) == ci:
            samples.append(lbl.stem)
    random.shuffle(samples)

    imgs = []
    for stem in samples[:3]:
        img = cv2.imread(str(TRAIN_IMG / f"{stem}.jpg"))
        if img is None:
            continue
        H, W = img.shape[:2]
        for line in (TRAIN_LBL / f"{stem}.txt").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if int(parts[0]) != ci:
                continue
            cx, cy, w, h = float(parts[1]) * W, float(parts[2]) * H, float(parts[3]) * W, float(parts[4]) * H
            x1, y1, x2, y2 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        imgs.append(img)

    if imgs:
        canvas = cv2.hconcat(imgs)
        ok = cv2.imwrite(str(OUT / f"{ci}_{cls}.jpg"), canvas)
        print(f"{cls}: {len(imgs)} 张示例, 写入成功={ok}")
    else:
        print(f"{cls}: 无样本")
