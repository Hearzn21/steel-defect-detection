# -*- coding: utf-8 -*-
"""
NEU-DET（VOC XML 格式）-> YOLO txt 格式转换 + 训练/验证集划分 + data.yaml 生成

用法:
    python tools/xml2yolo.py --src D:/datasets/NEU-DET --out D:/datasets/NEU-DET-YOLO --val 0.2

说明:
    - 自动递归查找图片（.jpg/.jpeg/.png/.bmp）与同名 .xml 标注，对目录结构不敏感
      （官方 zip 是 IMAGES/ + ANNOTATIONS/，Kaggle 版是 images/ + annotations/，都能处理）；
    - 官方原图是 200x200 灰度 .bmp，脚本会自动兼容；
    - 输出目录直接可用于 ultralytics 训练。
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# NEU-DET 六类缺陷，顺序固定
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")


def parse_xml(xml_path: Path, img_path: Path):
    """解析 VOC XML，返回 [(class_id, cx, cy, w, h)]，坐标已归一化。

    <size> 缺失或异常时回退用图片实际尺寸（部分镜像版本标注不完整）。
    """
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is not None and size.find("width") is not None:
        try:
            img_w = int(float(size.find("width").text))
            img_h = int(float(size.find("height").text))
        except (TypeError, ValueError):
            img_w = img_h = 0
    else:
        img_w = img_h = 0
    if img_w <= 0 or img_h <= 0:
        from PIL import Image
        with Image.open(img_path) as im:
            img_w, img_h = im.size
        print(f"提示: {xml_path.name} 的 <size> 缺失/异常，已用图片尺寸 {img_w}x{img_h}")
    boxes = []
    for obj in root.findall("object"):
        cls = obj.find("name").text.strip()
        if cls not in CLASSES:
            print(f"警告: {xml_path.name} 含未知类别 '{cls}'，已跳过该目标")
            continue
        b = obj.find("bndbox")
        x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
        x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
        cx = ((x1 + x2) / 2) / img_w
        cy = ((y1 + y2) / 2) / img_h
        w = (x2 - x1) / img_w
        h = (y2 - y1) / img_h
        boxes.append((CLASSES.index(cls), cx, cy, w, h))
    return boxes


def main():
    ap = argparse.ArgumentParser(description="NEU-DET VOC -> YOLO 转换")
    ap.add_argument("--src", required=True, help="NEU-DET 数据集根目录")
    ap.add_argument("--out", required=True, help="输出 YOLO 格式根目录")
    ap.add_argument("--val", type=float, default=0.2, help="验证集比例（默认 0.2）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子，保证可复现")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)

    images = []
    for ext in IMG_EXTS:
        images.extend(sorted(src.rglob(ext)))
    xmls = {p.stem: p for p in src.rglob("*.xml")}

    if not images:
        raise SystemExit(f"错误: {src} 下没有找到图片")
    if not xmls:
        raise SystemExit(f"错误: {src} 下没有找到 XML 标注")

    pairs = []
    for img in images:
        if img.stem not in xmls:
            print(f"警告: {img.name} 没有同名 XML，已跳过")
            continue
        pairs.append((img, xmls[img.stem]))
    print(f"找到 {len(images)} 张图片，其中 {len(pairs)} 张有标注")

    random.seed(args.seed)
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val))
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]

    for split, plist in (("train", train_pairs), ("val", val_pairs)):
        img_dir = out / "images" / split
        lbl_dir = out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for img, xml in plist:
            shutil.copy(img, img_dir / img.name)
            boxes = parse_xml(xml, img)
            with open(lbl_dir / (img.stem + ".txt"), "w", encoding="utf-8") as f:
                for c, cx, cy, w, h in boxes:
                    f.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        print(f"{split}: {len(plist)} 张")

    yaml_path = out / "data.yaml"
    yaml_path.write_text(
        f"path: {out.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        encoding="utf-8",
    )
    print(f"完成! data.yaml 已生成: {yaml_path}")
    print("训练命令:")
    print(f"  yolo train model=yolov8s.pt data={yaml_path} epochs=100 imgsz=640 "
          "batch=8 device=0 amp=True workers=2 cache=ram")


if __name__ == "__main__":
    main()
