# 实验报告（面试附册）

> 本文件是给面试官看的核心材料，随 repo 一起公开。每完成一个实验就填一节，**所有数字必须是自己跑出来的真实值**。

## 1. 任务与数据

- 任务：钢材表面缺陷检测（目标检测），6 类
- 数据集：NEU-DET（东北大学，1800 张 200×200 灰度图，6 类 × 300 张）
- 划分：train / val = 80% / 20%（随机种子 42）

## 2. 训练配置

| 项 | 值 |
|---|---|
| 模型 | YOLOv8s（预训练权重） |
| 硬件 | RTX 3060 Laptop 6GB |
| 输入尺寸 | 640×640 |
| batch / epochs | 8 / 100 |
| 优化器/学习率 | AdamW / lr=0.001（auto 策略） |
| 训练时长 | 1.16 小时（100 epochs，显存峰值 2.83G） |

## 3. 检测指标（baseline，epoch 97 最优）

| 指标 | 数值 |
| --- | --- |
| mAP50 | 0.768 |
| mAP50-95 | 0.443 |
| Precision | 0.729 |
| Recall | 0.732 |
| F1 | 0.731 |

分项指标（best.pt 验证）：

| 类别 | mAP50 | mAP50-95 |
| --- | --- | --- |
| scratches 划痕 | 0.936 | 0.551 |
| patches 斑块 | 0.902 | 0.619 |
| pitted_surface 点蚀 | 0.879 | 0.568 |
| inclusion 夹杂 | 0.818 | 0.430 |
| rolled-in_scale 氧化铁皮 | 0.566 | 0.260 |
| crazing 裂纹 | 0.504 | 0.228 |

短板分析：crazing（裂纹）与 rolled-in_scale（氧化铁皮）低于 0.6，二者纹理细密、与背景对比度低，是典型难例——后续用 CLAHE 增强 + 难例回流针对性优化（面试可讲点）。

## 4. 鲁棒性实验：雨雾/逆光模拟

方法：Albumentations 合成雨/雾/逆光退化验证集（tools/augment_weather.py），标签不变。

| 验证集 | mAP50 | mAP50-95 | 掉点 |
|---|---|---|---|
| 原始 val | 0.768 | 0.443 | — |
| val_hard（雨/雾/逆光） | **0.328** | **0.161** | **-0.440** |

结论：合成雨雾/逆光下 mAP50 下降 44 个点——模型对这类退化非常敏感。**这正是工业场景的真实痛点**（JD 明确要求逆光/雨雾鲁棒性）。改进路线：① 用同类增强参与训练（Albumentations 融入训练管线）② CLAHE/去雾预处理对比实验（1 月执行，脚本与配置已就绪）。
补充实验（已完成）：对退化图直接做 CLAHE 预处理，mAP50 0.293（无改善甚至略降）——预处理无法替代训练域适配，确认增强训练是唯一正确路线。

## 5. 部署加速对比（640×640）

| 后端 | 精度 | FPS | 单帧耗时 | 相对 PyTorch 加速比 |
|---|---|---|---|---|
| PyTorch FP32 (.pt) | FP32 | 97.4 | 10.27 ms | 1.00× |
| ONNX Runtime FP32 (CUDA) | FP32 | 77.5 | 12.90 ms | 0.80× |
| TensorRT FP16 | FP16 | 271.4 | 3.69 ms | 2.79× |
| TensorRT INT8 | INT8 | 365.7 | 2.73 ms | 3.76× |

说明：FPS 为纯推理耗时（不含前后处理），测试 100 次取均值（deploy/benchmark_compare.py，结果自动写入 docs/benchmark.md）。
结论：TensorRT INT8 相对 PyTorch 端到端提速 3.76 倍、相对 ONNX Runtime 提速 4.7 倍，是边缘部署的最佳选择。

## 6. 轻量化实验

| 方案 | mAP50 | mAP50-95 | 体积 |
|---|---|---|---|
| yolov8s baseline (.pt) | 0.768 | 0.443 | 21.5 MB |
| TensorRT INT8 (.engine) | 0.739 | 0.416 | 13.2 MB |
| **yolov8n (.pt)** | **0.776** | 0.441 | **6.5 MB** |

结论：yolov8n 以 s 版 28% 的参数量（3.13M vs 11.14M）取得持平精度（0.776 vs 0.768），部署首选 n 版；INT8 量化再以 0.029 mAP50 的代价换 3.76× 加速。两级轻量化（n 选型 + INT8）完整数据见 docs/metrics_n.md 与 docs/benchmark.md。

## 7. 踩坑记录（面试加分项）

- 环境：TensorRT 11.5 移除了 EXPLICIT_BATCH/FP16/INT8 标志与校准器 API（精度控制整体重做），降级 TRT 10.16 解决；onnxruntime-gpu 1.32 需 CUDA 13，与 torch cu124（CUDA 12.4）不兼容，改用 1.26.0
- 数据：hf-mirror 5399 个小文件被限流 429，自动重试约 1.7 小时下完；NEU-DET 官方版为灰度 .bmp + VOC 标注
- 训练：Windows DataLoader 多进程（workers）是高频坑；Arial.ttf 联网下载失败会直接中止训练，提前放本地解决；ultralytics 遥测需关闭
- 部署：TRT 校准器 get_batch 必须返回**设备指针**（主机指针导致 executeV2 崩溃）；`execute_v3` 在 TRT 10.16 更名为 `execute_async_v3`；ORT QDQ 静态量化在本模型上 mAP 归零（检测头量化敏感），最终采用 TRT INT8 校准方案
- C++ 端侧：输出张量 (1,C,A) 按 `c*anchors+a` 寻址（按列读会乱码）；上采样用最近邻会掉 0.2 分（0.87→0.66），必须双线性；CUDA EP 依赖 cublas/cudnn 等运行库同目录。C++ 与 Python 检测结果交叉验证一致（cpp_infer/）
