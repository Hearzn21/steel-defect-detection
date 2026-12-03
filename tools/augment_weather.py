# -*- coding: utf-8 -*-
"""雨雾/逆光模拟数据增强：生成 hard 验证集，验证模型鲁棒性。

背景: 岗位 JD 明确要求解决「逆光/雨雾鲁棒性」问题。本脚本在验证集上
合成雨、雾、逆光三种退化样本，标签不变，用于对比原始验证集上的 mAP 掉点。

用法:
    .venv\\Scripts\\python.exe tools/augment_weather.py \
        --data D:/datasets/NEU-DET-YOLO/data.yaml

产出:
    images/val_hard/ + labels/val_hard/ + data_hard.yaml
评估:
    .venv\\Scripts\\python.exe -m ultralytics yolo val \
        model=runs/detect/baseline/weights/best.pt data=<out>/data_hard.yaml
    # 或者: yolo val model=runs/detect/baseline/weights/best.pt data=.../data_hard.yaml
"""
import argparse
import random
import shutil
from pathlib import Path

import albumentations as A
import cv2


def build_transform(seed: int):
    """每张图随机选一种退化：雨 / 雾 / 逆光(亮度对比度扰动)。"""
    return A.Compose([
        A.OneOf([
            A.RandomRain(blur_value=3, brightness_coefficient=0.8,
                         drop_width=1, drop_length=20, p=1.0),
            A.RandomFog(fog_coef_lower=0.25, fog_coef_upper=0.75,
                        alpha_coef=0.08, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=(-0.55, 0.45),
                                       contrast_limit=0.35, p=1.0),
        ], p=1.0),
    ], p=1.0, seed=seed)


def main():
    ap = argparse.ArgumentParser(description="雨雾/逆光 hard 验证集生成")
    ap.add_argument("--data", required=True, help="data.yaml 路径")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_yaml = Path(args.data)
    root = data_yaml.parent
    cfg = {}
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        cfg[k.strip()] = v.strip()

    val_dir = root / "images" / "val"
    if not val_dir.exists():
        raise SystemExit(f"找不到验证集目录: {val_dir}")

    out_img = root / "images" / "val_hard"
    out_lbl = root / "labels" / "val_hard"
    out_img.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root / "labels" / "val", out_lbl, dirs_exist_ok=True)

    imgs = sorted(list(val_dir.glob("*.jpg")) + list(val_dir.glob("*.bmp")) + list(val_dir.glob("*.png")))
    rng = random.Random(args.seed)
    for img_path in imgs:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"警告: 无法读取 {img_path.name}，跳过")
            continue
        if img.ndim == 2:  # 灰度图转 3 通道
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        augmented = build_transform(rng.randint(0, 10**6))(image=img)["image"]
        cv2.imwrite(str(out_img / (img_path.stem + ".jpg")), augmented)
    print(f"hard 验证集生成完成: {len(imgs)} 张 -> {out_img}")

    # 生成 data_hard.yaml
    names_block = "\n".join(
        line for line in data_yaml.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith(tuple(f"{i}:" for i in range(20)))
        or (line.strip() and line.strip()[0].isdigit() and ":" in line)
    )
    hard_yaml = out_img.parent.parent / "data_hard.yaml"
    hard_yaml.write_text(
        f"path: {root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val_hard\n"
        "names:\n" + names_block,
        encoding="utf-8",
    )
    print(f"评估配置已生成: {hard_yaml}")
    print("评估命令:")
    print(f"  yolo val model=runs/detect/baseline/weights/best.pt data={hard_yaml}")


if __name__ == "__main__":
    main()
