# -*- coding: utf-8 -*-
"""TensorRT engine 构建（FP32 / FP16 / INT8）+ 吞吐测速。

用法:
    python deploy/build_engine.py --onnx best.onnx --out best_fp16.engine --fp16
    python deploy/build_engine.py --onnx best.onnx --out best_int8.engine --int8 --calib-dir D:/datasets/NEU-DET/images/train
    python deploy/build_engine.py --benchmark-only --out best_fp16.engine
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
INPUT_SIZE = 640


# ---------- INT8 校准 ----------
def letterbox(img, size=INPUT_SIZE):
    """等比缩放 + 灰色填充，与 ultralytics 预处理对齐。"""
    if img.ndim == 2:  # 灰度图
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dy, dx = (size - nh) // 2, (size - nw) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas


class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, img_dir, size=INPUT_SIZE, n=300):
        super().__init__()
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        files = []
        for ext in exts:
            files.extend(Path(img_dir).glob(ext))
        self.files = files[:n]
        if not self.files:
            raise SystemExit(f"校准目录 {img_dir} 下没有图片")
        print(f"校准集: {len(self.files)} 张")
        self.size = size
        self.idx = 0
        self.cache = None
        # ultralytics 输入是 RGB、CHW、/255 归一化
        self.host_batch = np.zeros((1, 3, size, size), dtype=np.float32)
        # 关键: get_batch 必须返回【设备指针】，用 torch 在显存上分配
        self.dev_batch = torch.zeros((1, 3, size, size), device="cuda", dtype=torch.float32)

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self.idx >= len(self.files):
            return None
        img = cv2.imread(str(self.files[self.idx]))
        img = letterbox(img, self.size)                     # HxWx3 BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)          # RGB
        img = img.astype(np.float32) / 255.0
        self.host_batch[0] = img.transpose(2, 0, 1)         # CHW
        self.dev_batch.copy_(torch.from_numpy(self.host_batch))
        self.idx += 1
        return [int(self.dev_batch.data_ptr())]

    def read_calibration_cache(self):
        return self.cache

    def write_calibration_cache(self, cache):
        self.cache = cache


# ---------- 构建 ----------
def build_engine(onnx_path, out_path, fp16=False, int8=False,
                 calib_dir=None, calib_size=300, workspace_gb=2):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"ONNX 解析错误 {i}: {parser.get_error(i)}")
            raise SystemExit("ONNX 解析失败")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if int8:
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = EntropyCalibrator(calib_dir, n=calib_size)

    profile = builder.create_optimization_profile()
    inp = network.get_input(0)
    profile.set_shape(inp.name, (1, 3, INPUT_SIZE, INPUT_SIZE),
                      (1, 3, INPUT_SIZE, INPUT_SIZE), (1, 3, INPUT_SIZE, INPUT_SIZE))
    config.add_optimization_profile(profile)

    print(f"开始构建 engine (fp16={fp16}, int8={int8})，约需几分钟...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("构建失败")
    Path(out_path).write_bytes(serialized)
    print(f"engine 已保存: {out_path} ({Path(out_path).stat().st_size / 1e6:.1f} MB)")


# ---------- 测速 ----------
def benchmark(engine_path, iters=100, warmup=10):
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
    ctx = engine.create_execution_context()

    inp_name = engine.get_tensor_name(0)
    out_name = engine.get_tensor_name(1)
    out_shape = tuple(engine.get_tensor_shape(out_name))

    d_inp = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), device="cuda")
    d_out = torch.zeros(out_shape, device="cuda")
    ctx.set_tensor_address(inp_name, d_inp.data_ptr())
    ctx.set_tensor_address(out_name, d_out.data_ptr())
    stream = torch.cuda.current_stream().cuda_stream

    for _ in range(warmup):
        ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    fps = iters / (time.perf_counter() - t0)
    print(f"{engine_path}: {fps:.1f} FPS ({1000 / fps:.2f} ms/帧, 共 {iters} 次)")
    return fps


def main():
    ap = argparse.ArgumentParser(description="TensorRT engine 构建与测速")
    ap.add_argument("--onnx", default=None, help="构建模式必填；benchmark-only 模式忽略")
    ap.add_argument("--out", default="best_fp16.engine")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib-dir", default=None, help="INT8 校准图片目录")
    ap.add_argument("--calib-size", type=int, default=300)
    ap.add_argument("--benchmark-only", action="store_true", help="只测已有 engine")
    args = ap.parse_args()

    if args.benchmark_only:
        if not Path(args.out).exists():
            raise SystemExit(f"找不到 engine 文件: {args.out}")
        benchmark(args.out)
    else:
        if not args.onnx:
            raise SystemExit("构建模式需要 --onnx")
        if args.int8 and not args.calib_dir:
            raise SystemExit("INT8 需要 --calib-dir")
        build_engine(args.onnx, args.out, fp16=args.fp16, int8=args.int8,
                     calib_dir=args.calib_dir, calib_size=args.calib_size)
        benchmark(args.out)


if __name__ == "__main__":
    main()
