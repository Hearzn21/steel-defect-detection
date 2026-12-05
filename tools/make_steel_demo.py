# -*- coding: utf-8 -*-
"""真实钢厂产线视频 demo：用 TensorRT INT8 engine 对视频抽帧推理，合成 gif。

用法:
    python tools/make_steel_demo.py --engine best_int8.engine --video assets/steel_line.mp4
"""
import argparse
from pathlib import Path

import cv2
import imageio
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="best_int8.engine")
    ap.add_argument("--video", default="assets/steel_line.mp4")
    ap.add_argument("--max-frames", type=int, default=40)
    ap.add_argument("--out", default="assets/steel_demo.gif")
    args = ap.parse_args()

    model = YOLO(args.engine, task="detect")
    cap = cv2.VideoCapture(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // args.max_frames)
    frames, idx, saved = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0 and saved < args.max_frames:
            r = model.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
            frames.append(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB))
            saved += 1
        idx += 1
    cap.release()

    if not frames:
        raise SystemExit("视频没读到帧")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, frames, duration=0.2, loop=0)
    print(f"完成: {args.out}（{saved} 帧, 视频总长 {total} 帧）")


if __name__ == "__main__":
    main()
