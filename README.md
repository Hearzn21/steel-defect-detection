# steel-defect-detection

基于 YOLOv8 的钢材表面缺陷检测与 TensorRT 边缘部署项目（核心功能已完成，持续优化中）。

> 仓库：https://github.com/Hearzn21/steel-defect-detection
> 数据集：[NEU-DET](http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm)（东北大学公开数据集，1800 张 200×200 灰度图，6 类缺陷）。

## 结果速览

| 指标 | 数值 |
| --- | --- |
| mAP50（yolov8s baseline） | **0.768** |
| F1 | 0.731 |
| TensorRT FP16 加速比 | **2.79×**（271.4 FPS） |
| TensorRT INT8 加速比 | **3.76×**（365.7 FPS，mAP50 0.739） |
| 雨雾增强训练后退化场景 mAP50 | **0.641**（基线 0.328，+31 点，正常场景无损） |
| 难例回流规模效应 | 30/100/300 张 → mAP50 0.777/0.810/0.846 |
| 架构对比（RT-DETR vs YOLOv8） | 小数据集上 CNN 更优：yolov8s 0.768（97 FPS）vs RT-DETR-l 0.726（19 FPS），见报告 §10 |

![demo](assets/demo.gif)

## Roadmap

- [x] 仓库骨架 + VOC→YOLO 转换脚本 + 一键环境脚本
- [x] YOLOv8s 训练基线（mAP50 0.768 / F1 0.731，见 docs/metrics.md）
- [x] 难例挖掘 + Labelme 人工标注（30 张）+ 标注质检 + 回流重训闭环（见实验报告 §8）
- [x] 难例分析与雨雾/逆光鲁棒性实验（hard val 掉点 -0.44 mAP50，见 docs/experiment_report.md §4）
- [x] INT8 量化：TensorRT INT8 掉点 0.029 mAP50（0.739），体积 -40%
- [x] 模型选型：yolov8n 参数量 -72% 精度持平（mAP50 0.776）
- [x] ONNX 导出 + TensorRT FP16/INT8 部署（FP16 2.79× / INT8 3.76×，见 docs/benchmark.md）
- [x] C++ ONNX Runtime 推理 demo（cpp_infer/，CUDA EP 83 FPS，与 Python 管线交叉验证一致）
- [x] demo 视频与 gif（assets/demo.*）
- [x] 实验报告与踩坑记录（docs/experiment_report.md）
- [ ] 雨雾/逆光增强训练闭环（✅ 完成：退化场景 mAP50 0.328→0.641，见报告 §4.1）
- [ ] 难例回流规模效应实验（30/100/300 张分档，✅ 完成：mAP50 0.777/0.810/0.846，见报告 §8.1）
- [ ] 真实钢厂产线视频 demo（✅ 完成：assets/steel_demo.gif）

## 目录结构

```
steel-defect-detection/
├─ train.py           # 训练入口（内置 3060 6GB 推荐参数）
├─ configs/           # 数据集与训练配置
├─ tools/             # 数据下载/转换/增强/指标摘要
├─ deploy/            # ONNX 导出、TensorRT 构建、视频推理
├─ setup/             # 一键环境检查/安装、GitHub 指南
├─ docs/              # 实验报告、指标表、踩坑记录
└─ assets/            # demo gif、混淆矩阵、PR 曲线
```

## 快速开始

```bash
# 0. 环境体检 + 一键安装（Python 3.10~3.12 + 驱动 >= 550 为前提）
powershell -ExecutionPolicy Bypass -File setup/check_env.ps1
powershell -ExecutionPolicy Bypass -File setup/setup_env.ps1

# 1. 数据下载（自动试 HF 国内镜像 → Google Drive → 手动指引）
.venv\Scripts\python.exe tools/download_neu_det.py --out D:/datasets
#    HF 镜像版本已是 YOLO 格式（images/labels/data.yaml），直接用其 data.yaml 训练；
#    若走 Kaggle 原版（VOC XML），再执行转换:
.venv\Scripts\python.exe tools/xml2yolo.py --src D:/datasets/NEU-DET --out D:/datasets/NEU-DET-YOLO --val 0.2

# 2. 训练 baseline（yolov8s, 100 epochs, RTX 3060 Laptop 6GB）
.venv\Scripts\python.exe train.py --data D:/datasets/NEU-DET-YOLO/data.yaml

# 3. 雨雾/逆光鲁棒性实验（可选，生成 hard 验证集并评估）
.venv\Scripts\python.exe tools/augment_weather.py --data D:/datasets/NEU-DET-YOLO/data.yaml
yolo val model=runs/detect/baseline/weights/best.pt data=D:/datasets/NEU-DET-YOLO/data_hard.yaml

# 4. ONNX 导出 + TensorRT FP16 / INT8 + 后端横向对比
.venv\Scripts\python.exe deploy/export_onnx.py --weights runs/detect/baseline/weights/best.pt
.venv\Scripts\python.exe deploy/build_engine.py --onnx runs/detect/baseline/weights/best.onnx --fp16
.venv\Scripts\python.exe deploy/build_engine.py --onnx runs/detect/baseline/weights/best.onnx --int8 --calib-dir D:/datasets/NEU-DET/images/train
.venv\Scripts\python.exe deploy/benchmark_compare.py --weights runs/detect/baseline/weights/best.pt --onnx runs/detect/baseline/weights/best.onnx --fp16-engine best_fp16.engine --int8-engine best_int8.engine

# 5. 视频推理 demo（0 = 摄像头，或传视频路径）
.venv\Scripts\python.exe deploy/infer_video.py --engine best_fp16.engine --source 0
```

## 环境

Windows 10/11 · Python 3.10 · PyTorch 2.x (cu124) · ultralytics · TensorRT 10.x · RTX 3060 Laptop 6GB
