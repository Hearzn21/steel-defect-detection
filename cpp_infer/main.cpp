// steel-defect-detection: C++ ONNX Runtime 推理 demo（端侧部署示例）
//
// 构建（在 vcvars64 环境下）:
//   cl /EHsc /std:c++17 /O2 /I<ort>/include main.cpp <ort>/lib/onnxruntime.lib
//       /Fe:cpp_demo.exe /Fo:cpp_demo.obj
// 运行:
//   cpp_demo.exe best.onnx input.jpg [iters]
//
// 说明: 与 Python 管线完全对齐 —— letterbox(640, 灰边114) -> RGB -> /255 -> NCHW。
// 输出为像素坐标 [cx, cy, w, h]（ultralytics 导出图已内嵌 DFL+stride 解码），
// 这里做逐类贪心 NMS 后打印结果与吞吐。
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static constexpr int kInputSize = 640;
static constexpr int kNumClasses = 6;
static constexpr int kOutputChannels = 4 + kNumClasses;  // 10
static constexpr float kConfThr = 0.25f;
static constexpr float kIouThr = 0.45f;

struct Box {
    float x1, y1, x2, y2, score;
    int cls;
};

static float IoU(const Box& a, const Box& b) {
    float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
    float iw = std::max(0.f, ix2 - ix1), ih = std::max(0.f, iy2 - iy1);
    float inter = iw * ih;
    float uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return uni > 1e-6f ? inter / uni : 0.f;
}

static std::vector<Box> NMS(std::vector<Box>& boxes) {
    std::sort(boxes.begin(), boxes.end(),
              [](const Box& a, const Box& b) { return a.score > b.score; });
    std::vector<Box> keep;
    std::vector<bool> removed(boxes.size(), false);
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (removed[i]) continue;
        keep.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (!removed[j] && boxes[j].cls == boxes[i].cls && IoU(boxes[i], boxes[j]) > kIouThr) {
                removed[j] = true;
            }
        }
    }
    return keep;
}

static std::vector<float> Preprocess(const std::string& path, int& orig_w, int& orig_h) {
    int w = 0, h = 0, ch = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &ch, 3);  // 强制 RGB
    if (!data) {
        fprintf(stderr, "无法读取图片: %s\n", path.c_str());
        std::exit(1);
    }
    orig_w = w;
    orig_h = h;
    float r = static_cast<float>(kInputSize) / std::max(w, h);
    int nw = static_cast<int>(std::round(w * r));
    int nh = static_cast<int>(std::round(h * r));
    int pad_x = (kInputSize - nw) / 2;
    int pad_y = (kInputSize - nh) / 2;

    std::vector<float> input(1 * 3 * kInputSize * kInputSize, 114.0f / 255.0f);  // 灰边
    // 双线性插值, 与 cv2.INTER_LINEAR 的半像素中心对齐 (ultralytics 预处理)
    for (int y = 0; y < nh; ++y) {
        float fy = (y + 0.5f) / r - 0.5f;
        int y0 = std::max(static_cast<int>(std::floor(fy)), 0);
        float dy = fy - y0;
        int y1 = std::min(y0 + 1, h - 1);
        for (int x = 0; x < nw; ++x) {
            float fx = (x + 0.5f) / r - 0.5f;
            int x0 = std::max(static_cast<int>(std::floor(fx)), 0);
            float dx = fx - x0;
            int x1 = std::min(x0 + 1, w - 1);
            for (int c = 0; c < 3; ++c) {
                float v00 = data[(y0 * w + x0) * 3 + c];
                float v01 = data[(y0 * w + x1) * 3 + c];
                float v10 = data[(y1 * w + x0) * 3 + c];
                float v11 = data[(y1 * w + x1) * 3 + c];
                float top = v00 * (1 - dx) + v01 * dx;
                float bot = v10 * (1 - dx) + v11 * dx;
                input[(c * kInputSize + (pad_y + y)) * kInputSize + (pad_x + x)] =
                    (top * (1 - dy) + bot * dy) / 255.0f;
            }
        }
    }
    stbi_image_free(data);
    return input;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "用法: cpp_demo.exe <model.onnx> <input.jpg> [iters]\n");
        return 1;
    }
    std::string model_path = argv[1], img_path = argv[2];
    int iters = argc > 3 ? std::atoi(argv[3]) : 50;

    // ---- 1. 会话创建（优先 CUDA EP，回退 CPU）----
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cpp_demo");
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    try {
        opts.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
        printf("使用 CUDAExecutionProvider\n");
    } catch (const Ort::Exception&) {
        printf("CUDA EP 不可用，回退 CPUExecutionProvider\n");
    }
    Ort::Session session(env, std::wstring(model_path.begin(), model_path.end()).c_str(), opts);
    Ort::AllocatorWithDefaultOptions alloc;

    auto input_name = session.GetInputNameAllocated(0, alloc);
    auto output_name = session.GetOutputNameAllocated(0, alloc);
    Ort::MemoryInfo mem(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));

    // ---- 2. 预处理 ----
    int orig_w = 0, orig_h = 0;
    auto input = Preprocess(img_path, orig_w, orig_h);
    std::vector<int64_t> in_shape{1, 3, kInputSize, kInputSize};
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(mem, input.data(), input.size(), in_shape.data(), in_shape.size());

    // ---- 3. 推理（预热 + 计时）----
    const char* in_names[] = {input_name.get()};
    const char* out_names[] = {output_name.get()};
    auto run_once = [&]() {
        return session.Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
    };
    run_once();
    auto t0 = std::chrono::steady_clock::now();
    std::vector<Ort::Value> outs;
    for (int i = 0; i < iters; ++i) outs = run_once();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    printf("纯推理: %.2f ms/帧 (%.1f FPS, %d 次均值)\n", ms, 1000.0 / ms, iters);

    // ---- 4. 解码 + NMS ----
    // 注意布局: (1, C, A) 连续存储, 元素(c, a) 在 c*anchors + a。
    // 导出图已内嵌 DFL+stride 解码与 sigmoid: box 为像素坐标 [cx,cy,w,h], score 已归一化。
    const float* out = outs[0].GetTensorData<float>();
    auto out_info = outs[0].GetTensorTypeAndShapeInfo();
    auto shape = out_info.GetShape();  // 1 x 10 x 8400
    int64_t anchors = shape[2];
    std::vector<Box> boxes;
    for (int64_t a = 0; a < anchors; ++a) {
        float cx = out[a];
        float cy = out[anchors + a];
        float w = out[2 * anchors + a];
        float h = out[3 * anchors + a];
        float best = 0;
        int best_cls = -1;
        for (int c = 0; c < kNumClasses; ++c) {
            float s = out[(4 + c) * anchors + a];
            if (s > best) {
                best = s;
                best_cls = c;
            }
        }
        if (best < kConfThr) continue;
        Box b{cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best, best_cls};
        boxes.push_back(b);
    }
    auto kept = NMS(boxes);
    printf("原图尺寸: %dx%d, 检出 %zu 个目标:\n", orig_w, orig_h, kept.size());
    for (const auto& b : kept) {
        printf("  [cls %d | %.3f] box=(%.1f, %.1f, %.1f, %.1f)\n",
               b.cls, b.score, b.x1, b.y1, b.x2, b.y2);
    }
    return 0;
}
