# -*- coding: utf-8 -*-
"""P1 训练入口（替代 yolo CLI）：训练结束后自动输出指标摘要。

用法（在仓库根目录，且已按 setup_env.ps1 装好 .venv）:
    .venv\\Scripts\\python.exe train.py --data D:/datasets/NEU-DET-YOLO/data.yaml
常用参数:
    --model yolov8s.pt (默认) / yolov8n.pt / yolo11s.pt
    --epochs 100  --batch 8  --imgsz 640
"""
import argparse
import subprocess
import sys
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="YOLOv8 训练入口（NEU-DET）")
    ap.add_argument("--data", required=True, help="data.yaml 路径")
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="baseline", help="runs/detect/<name>")
    ap.add_argument("--metrics-label", default="metrics", help="指标输出文件名 docs/<label>.md")
    ap.add_argument("--resume", action="store_true", help="从上次中断处续训（自动找 last.pt）")
    args = ap.parse_args()

    if args.resume:
        last = Path("runs") / "detect" / args.name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"找不到断点: {last}。首次训练不要加 --resume。")
        print(f"从断点续训: {last}")
        model = YOLO(last)
        results = model.train(data=args.data, resume=True, epochs=args.epochs,
                              device=0, workers=2, project="runs", name=args.name,
                              exist_ok=True)
        run_dir = Path(results.save_dir)
        best = run_dir / "weights" / "best.pt"
        print(f"\n===== 续训完成 =====\n输出目录: {run_dir}\n最优模型: {best}")
        return

    model = YOLO(args.model)
    # RTX 3060 Laptop 6GB 推荐参数
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        amp=True,
        patience=20,
        workers=2,
        cache="ram",
        project="runs",
        name=args.name,
        exist_ok=True,
    )

    run_dir = Path(results.save_dir)
    best = run_dir / "weights" / "best.pt"
    print(f"\n===== 训练完成 =====\n输出目录: {run_dir}\n最优模型: {best}")
    print("下一步: 把下面「指标摘要」截图保存（招聘会用），并运行:")
    print(f"  .venv\\Scripts\\python.exe tools/summary_metrics.py --run {run_dir}")
    subprocess.run([sys.executable, "tools/summary_metrics.py", "--run", str(run_dir),
                    "--label", args.metrics_label])


if __name__ == "__main__":
    main()
