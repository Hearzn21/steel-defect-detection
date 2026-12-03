# -*- coding: utf-8 -*-
"""后端横向对比: PyTorch FP32 / ONNX Runtime / TensorRT FP16+INT8 → markdown 表。

用法（先按 build_engine.py 生成 engine）:
    .venv\\Scripts\\python.exe deploy/benchmark_compare.py ^
        --weights runs/detect/baseline/weights/best.pt ^
        --onnx runs/detect/baseline/weights/best.onnx ^
        --fp16-engine best_fp16.engine --int8-engine best_int8.engine

说明:
    - 纯推理耗时: 输入为 640x640 张量, 各后端 100 次取均值, 不含前后处理;
    - 结果同时写入 docs/benchmark.md（实验报告第 5 节直接引用）。
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_engine import benchmark as bench_trt  # noqa: E402


def bench_torch(weights: str, iters=100, warmup=10):
    import torch
    from ultralytics import YOLO
    model = YOLO(weights)
    net = model.model.eval().cuda()
    x = torch.rand(1, 3, 640, 640, device="cuda")
    with torch.no_grad():
        for _ in range(warmup):
            net(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            net(x)
        torch.cuda.synchronize()
    return iters / (time.perf_counter() - t0)


def bench_ort(onnx_path: str, iters=100, warmup=10):
    import numpy as np
    import onnxruntime as ort
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    device = "CUDA" if sess.get_providers()[0] == "CUDAExecutionProvider" else "CPU"
    x = np.random.rand(1, 3, 640, 640).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"images": x})
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, {"images": x})
    return iters / (time.perf_counter() - t0), device


def main():
    ap = argparse.ArgumentParser(description="部署后端横向对比")
    ap.add_argument("--weights", required=True, help="训练好的 .pt")
    ap.add_argument("--onnx", default=None, help="导出的 .onnx（可选）")
    ap.add_argument("--fp16-engine", default=None)
    ap.add_argument("--int8-engine", default=None)
    ap.add_argument("--int8-onnx", default=None, help="ORT 静态量化的 INT8 ONNX（可选）")
    args = ap.parse_args()

    rows = []  # (name, fps)
    print("测试 PyTorch FP32 ...")
    fps = bench_torch(args.weights)
    rows.append(("PyTorch FP32 (.pt)", fps))
    print(f"  {fps:.1f} FPS")

    if args.onnx and Path(args.onnx).exists():
        print("测试 ONNX Runtime ...")
        fps, dev = bench_ort(args.onnx)
        rows.append((f"ONNX Runtime FP32 ({dev})", fps))
        print(f"  {fps:.1f} FPS ({dev})")

    if args.int8_onnx and Path(args.int8_onnx).exists():
        print("测试 ONNX Runtime INT8 ...")
        fps, dev = bench_ort(args.int8_onnx)
        rows.append((f"ONNX Runtime INT8 ({dev})", fps))
        print(f"  {fps:.1f} FPS ({dev})")

    for name, path in (("TensorRT FP16", args.fp16_engine), ("TensorRT INT8", args.int8_engine)):
        if path and Path(path).exists():
            print(f"测试 {name} ...")
            fps = bench_trt(path)
            rows.append((name, fps))

    if not rows:
        raise SystemExit("没有可测的后端")

    base = rows[0][1]
    md = [
        "# 部署后端对比（640×640，纯推理耗时，100 次均值）",
        "",
        "| 后端 | FPS | 单帧耗时(ms) | 相对加速 |",
        "| --- | --- | --- | --- |",
    ]
    for name, fps in rows:
        md.append(f"| {name} | {fps:.1f} | {1000 / fps:.2f} | {fps / base:.2f}× |")
    out = Path("docs/benchmark.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md))
    print(f"\n已写入: {out}")


if __name__ == "__main__":
    main()
