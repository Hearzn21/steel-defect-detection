# C++ ONNX Runtime 推理 demo（端侧部署示例）

与 Python 管线完全对齐的 C++ 推理实现：
letterbox（双线性插值，灰边 114）→ RGB → /255 → NCHW → ONNX Runtime（CUDA EP）→ 解码 → 逐类 NMS。

## 构建（需 VS2022 Build Tools C++ 工作负载）

依赖：
- onnxruntime win-x64 C++ 包（NuGet `Microsoft.ML.OnnxRuntime` 或官方 zip，含 include/lib/dll）
- stb_image.h（已随仓库提供）

```bat
build.bat   # 自动进入 vcvars64 环境并调用 cl 编译
```

## 运行

```
cpp_demo.exe best.onnx input.jpg [iters]
```

## 验证结果（RTX 3060 Laptop）

- CUDA EP 纯推理 **83 FPS**（CPU EP 12 FPS，GPU 提速约 7×）
- 与 Python（ultralytics）在同一图片上检测**完全一致**：cls 5、conf 0.871、框坐标一致

## 踩坑记录（面试可讲）

1. 输出张量布局是 (1, C, A)，元素 (c, a) 位于 `c*anchors + a`——误按 (1, A, C) 寻址会读出乱码分数（数百量级）；
2. 上采样必须双线性：最近邻的锯齿使最高分从 0.87 掉到 0.66，直接改变检测结果（预处理是模型质量的一部分）；
3. CUDA EP 运行需要 cublas/cudnn/cufft 等 CUDA 12 运行库与 onnxruntime_providers_cuda.dll 同目录（pip 轮子不带这些）。
