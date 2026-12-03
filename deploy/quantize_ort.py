# -*- coding: utf-8 -*-
"""ONNX Runtime 静态 INT8 量化（TensorRT 11 移除校准器 API 后的替代方案）。

用训练集子集做校准，产出 QDQ 格式 INT8 ONNX，随后可用 ultralytics 验证精度、
用 benchmark_compare.py 测速。

用法:
    .venv\\Scripts\\python.exe deploy/quantize_ort.py \
        --onnx runs/detect/baseline/weights/best.onnx \
        --calib-dir D:/datasets/NEU-DET/images/train \
        --out runs/detect/baseline/weights/best_int8.onnx
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

INPUT_SIZE = 640


def preprocess(path):
    """与 ultralytics 对齐: letterbox -> RGB -> /255 -> NCHW。"""
    img = cv2.imread(str(path))
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    r = INPUT_SIZE / max(h, w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
    dy, dx = (INPUT_SIZE - nh) // 2, (INPUT_SIZE - nw) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


class Reader(CalibrationDataReader):
    def __init__(self, img_dir, n=300):
        files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            files.extend(Path(img_dir).glob(ext))
        self.files = files[:n]
        if not self.files:
            raise SystemExit(f"校准目录 {img_dir} 下没有图片")
        self.idx = 0
        print(f"校准集: {len(self.files)} 张")

    def get_next(self):
        if self.idx >= len(self.files):
            return None
        data = preprocess(self.files[self.idx])
        self.idx += 1
        if data is None:
            return self.get_next()
        return {"images": data}


def main():
    ap = argparse.ArgumentParser(description="ORT 静态 INT8 量化")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-size", type=int, default=300)
    args = ap.parse_args()

    reader = Reader(args.calib_dir, args.calib_size)
    print("开始静态量化 ...")
    quantize_static(args.onnx, args.out, calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ, weight_type=QuantType.QInt8)
    print(f"INT8 模型已保存: {args.out}")


if __name__ == "__main__":
    main()
