# -*- coding: utf-8 -*-
"""CLAHE 预处理对比实验：对雨雾/逆光退化验证集做 CLAHE 增强，验证预处理挽救效果。

用法:
    python tools/clahe_experiment.py --data D:/datasets/NEU-DET/data.yaml
产出:
    images/val_hard_clahe + data_hard_clahe.yaml
"""
import argparse
import shutil
from pathlib import Path

import cv2

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\datasets\NEU-DET\data.yaml")
    args = ap.parse_args()

    root = Path(args.data).parent
    src = root / "images" / "val_hard"
    if not src.exists():
        raise SystemExit(f"hard 验证集不存在: {src}（先运行 augment_weather.py）")
    dst = root / "images" / "val_hard_clahe"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    n = 0
    for p in sorted(src.glob("*.jpg")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        lab2 = cv2.merge((clahe.apply(l), a, b))
        cv2.imwrite(str(dst / p.name), cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR))
        n += 1

    shutil.copytree(root / "labels" / "val_hard", root / "labels" / "val_hard_clahe",
                    dirs_exist_ok=True)
    yaml = root / "data_hard_clahe.yaml"
    yaml.write_text(
        f"path: {root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val_hard_clahe\n"
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        encoding="utf-8",
    )
    print(f"CLAHE 处理完成: {n} 张 -> {dst}")
    print(f"评估命令: yolo val model=runs/detect/baseline/weights/best.pt data={yaml}")


if __name__ == "__main__":
    main()
