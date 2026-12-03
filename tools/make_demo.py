# -*- coding: utf-8 -*-
"""用 TensorRT engine 批量推理验证集图片，合成 demo 视频/gif（README 素材）。

用法:
    .venv\\Scripts\\python.exe tools/make_demo.py --engine best_fp16.engine
产出:
    assets/demo.mp4 + assets/demo.gif
"""
import argparse
from pathlib import Path

import cv2
import imageio
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="生成检测 demo 视频/gif")
    ap.add_argument("--engine", default="best_fp16.engine")
    ap.add_argument("--img-dir", default=r"D:\datasets\NEU-DET\images\val")
    ap.add_argument("--max-frames", type=int, default=60)
    args = ap.parse_args()

    Path("assets").mkdir(exist_ok=True)
    model = YOLO(args.engine, task="detect")
    imgs = sorted(Path(args.img_dir).glob("*.jpg"))[:args.max_frames]
    if not imgs:
        raise SystemExit(f"{args.img_dir} 下没有图片")

    writer = None
    frames = []
    for i, p in enumerate(imgs, 1):
        r = model.predict(str(p), imgsz=640, conf=0.25, verbose=False)[0]
        frame = r.plot()
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter("assets/demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
        writer.write(frame)
        print(f"处理中 {i}/{len(imgs)}", end="\r")

    writer.release()
    imageio.mimsave("assets/demo.gif", frames, duration=0.15, loop=0)
    print(f"\n完成: assets/demo.mp4 + assets/demo.gif ({len(frames)} 帧)")


if __name__ == "__main__":
    main()
