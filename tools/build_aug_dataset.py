# -*- coding: utf-8 -*-
"""雨/雾/逆光增强训练集构建：保留原图 + 按比例生成退化版本。

用法:
    python tools/build_aug_dataset.py --src D:/datasets/NEU-DET --out D:/datasets/NEU-DET-aug
"""
import argparse
import random
import shutil
from pathlib import Path

import albumentations as A
import cv2

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\datasets\NEU-DET")
    ap.add_argument("--out", default=r"D:\datasets\NEU-DET-aug")
    ap.add_argument("--aug-ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "train").mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / "images" / "val", out / "images" / "val")
    shutil.copytree(src / "labels" / "val", out / "labels" / "val")

    rng = random.Random(args.seed)
    transforms = [
        A.RandomRain(blur_value=3, brightness_coefficient=0.8, drop_width=1, drop_length=20, p=1.0),
        A.RandomFog(fog_coef_range=(0.2, 0.6), alpha_coef=0.08, p=1.0),
        A.RandomBrightnessContrast(brightness_limit=(-0.5, 0.4), contrast_limit=0.3, p=1.0),
    ]

    n_orig, n_aug = 0, 0
    for img in sorted((src / "images" / "train").glob("*.jpg")):
        shutil.copy(img, out / "images" / "train" / img.name)
        lbl = src / "labels" / "train" / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy(lbl, out / "labels" / "train" / (img.stem + ".txt"))
        n_orig += 1
        if rng.random() < args.aug_ratio:
            im = cv2.imread(str(img))
            if im is None:
                continue
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            aug = rng.choice(transforms)(image=im)["image"]
            cv2.imwrite(str(out / "images" / "train" / (img.stem + "_aug.jpg")), aug)
            if lbl.exists():
                shutil.copy(lbl, out / "labels" / "train" / (img.stem + "_aug.txt"))
            n_aug += 1

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        encoding="utf-8",
    )
    print(f"完成: 原图 {n_orig} 张 + 退化增强 {n_aug} 张 -> {out}")


if __name__ == "__main__":
    main()
