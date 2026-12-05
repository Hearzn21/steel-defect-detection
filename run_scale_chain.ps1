# P1 后续链（增强训练完成后执行）: 回流规模实验 -> 钢厂 demo
$env:NO_PROXY = "*"
$env:HTTP_PROXY = ""
$env:HTTPS_PROXY = ""
$py = "D:\cv\steel-defect-detection\.venv\Scripts\python.exe"
Set-Location "D:\cv\steel-defect-detection"
Write-Output "[1/2] 难例回流规模效应实验 (30/100/300 张, 3 次训练, 约 2 小时) ..."
& $py tools/scale_experiment.py --base D:/datasets/NEU-DET --hardcases D:/datasets/hardcases --sizes 30,100,300 --epochs 40
if ($LASTEXITCODE -ne 0) { Write-Output "SCALE FAILED"; exit 1 }
Write-Output "[2/2] 真实钢厂视频 demo (INT8 engine) ..."
& $py tools/make_steel_demo.py --engine best_int8.engine --video assets/steel_line.mp4 --out assets/steel_demo.gif
Write-Output "P1 SCALE CHAIN DONE"