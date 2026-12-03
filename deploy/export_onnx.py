# -*- coding: utf-8 -*-
"""导出 ONNX 并做端到端一致性校验（torch 权重 vs ONNX 推理）。

用法:
    python deploy/export_onnx.py --weights runs/detect/train/weights/best.pt \
        --sample D:/datasets/NEU-DET-YOLO/images/val/xxx.jpg
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="导出 ONNX 并校验")
    ap.add_argument("--weights", required=True, help="训练好的 .pt 权重路径")
    ap.add_argument("--sample", default=None, help="用于校验的样例图片（可选）")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    model = YOLO(args.weights)
    onnx_path = model.export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=True)
    print(f"ONNX 已导出: {onnx_path}")

    if args.sample:
        # 端到端校验: 同一张图上 .pt 与 .onnx 的检测结果对比
        pt_model = YOLO(args.weights)
        onnx_model = YOLO(onnx_path, task="detect")
        r_pt = pt_model(args.sample, imgsz=args.imgsz, verbose=False)[0]
        r_onnx = onnx_model(args.sample, imgsz=args.imgsz, verbose=False)[0]
        n_pt, n_onnx = len(r_pt.boxes), len(r_onnx.boxes)
        print(f".pt 检出 {n_pt} 个目标, ONNX 检出 {n_onnx} 个目标")
        if n_pt and abs(n_pt - n_onnx) / n_pt < 0.1:
            print("一致性校验通过 (检出数偏差 <10%)")
        else:
            print("提示: 检出数差异较大，请检查置信度阈值设置（两者默认阈值相同，一般应接近）")


if __name__ == "__main__":
    main()
