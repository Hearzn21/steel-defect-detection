# -*- coding: utf-8 -*-
"""TensorRT engine 视频流推理 demo（本周快速版）。

用法:
    python deploy/infer_video.py --engine best_fp16.engine --source demo_input.mp4 --save demo_out.mp4
    python deploy/infer_video.py --engine best_int8.engine --source 0   # 摄像头实时

说明:
    - 用 ultralytics 原生加载 .engine（内部走 TensorRT python API，自动完成前后处理）；
    - 输出带检测框和类名的视频，并实时打印单帧推理耗时与目标数；
    - 第 4 周会升级为独立前后处理版本（拆出 ONNX Runtime / OpenVINO 对比 + C++ 版本）。
"""
import argparse
import sys

import cv2
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="TensorRT 视频流推理 demo")
    ap.add_argument("--engine", required=True, help=".engine 文件路径")
    ap.add_argument("--source", default="0", help="视频路径或摄像头编号（默认 0）")
    ap.add_argument("--save", default="demo_out.mp4", help="输出视频路径")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    model = YOLO(args.engine, task="detect")
    writer = None
    total_frames = 0

    results = model.predict(source=args.source, imgsz=args.imgsz, conf=args.conf,
                            stream=True, verbose=False)
    for r in results:
        frame = r.plot()
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
        writer.write(frame)
        total_frames += 1
        inf_ms = r.speed.get("inference", 0)
        print(f"帧 {total_frames}: 推理 {inf_ms:.1f} ms | 检出 {len(r.boxes)} 个目标", end="\r")
        sys.stdout.flush()

    if writer is not None:
        writer.release()
    print(f"\n完成! 共 {total_frames} 帧, 输出: {args.save}")


if __name__ == "__main__":
    main()
