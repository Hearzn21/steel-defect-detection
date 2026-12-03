# Step 2-4 一键安装：venv(Python) + PyTorch cu124 + ultralytics/TensorRT 全家桶
# 前置: 先跑 setup/check_env.ps1，确认显卡驱动 >= 550 且系统有 Python 3.10~3.12
# 用法: powershell -ExecutionPolicy Bypass -File setup/setup_env.ps1
$ErrorActionPreference = "Stop"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "没有找到 Python。请先安装 Python 3.10:" -ForegroundColor Red
    Write-Host "  https://www.python.org/downloads/release/python-31011/" -ForegroundColor Yellow
    Write-Host "安装时务必勾选 'Add Python to PATH'。" -ForegroundColor Yellow
    exit 1
}

$pyVer = (python --version 2>&1) -replace "Python ", ""
Write-Host "检测到 Python $pyVer"
if ($pyVer -notmatch "^3\.(10|11|12)") {
    Write-Host "Python 版本不合适（需要 3.10~3.12）。请安装 Python 3.10:" -ForegroundColor Red
    Write-Host "  https://www.python.org/downloads/release/python-31011/" -ForegroundColor Yellow
    exit 1
}

Write-Host "`n[1/4] 创建虚拟环境 .venv ..." -ForegroundColor Cyan
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip -q

Write-Host "[2/4] 安装 PyTorch (cu124, 约 2.5GB, 视网速 5~20 分钟) ..." -ForegroundColor Cyan
& .\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu124

Write-Host "[3/4] 安装 ultralytics / TensorRT / OpenCV 全家桶 ..." -ForegroundColor Cyan
& .\.venv\Scripts\pip.exe install ultralytics onnx onnxruntime-gpu tensorrt opencv-python albumentations labelme

Write-Host "[4/4] 验证 ..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
& .\.venv\Scripts\python.exe -c "import tensorrt as trt; print('tensorrt', trt.__version__)"
& .\.venv\Scripts\python.exe -c "import ultralytics; print('ultralytics', ultralytics.__version__)"

Write-Host "`n安装完成。" -ForegroundColor Green
Write-Host "通过标准: 上面输出 cuda: True + RTX 3060 Laptop GPU，且 tensorrt 显示 10.x。" -ForegroundColor Green
Write-Host "以后所有命令都在本目录下用  .venv\Scripts\python.exe  运行。" -ForegroundColor Green
