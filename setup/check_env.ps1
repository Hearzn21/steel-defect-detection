# Step 1 机器体检：一键检查并输出可粘贴的报告
# 用法: powershell -ExecutionPolicy Bypass -File setup/check_env.ps1
Write-Host "===== [1/4] 显卡驱动（重点看 Driver Version 是否 >= 550）=====" -ForegroundColor Cyan
nvidia-smi
Write-Host "`n===== [2/4] Python =====" -ForegroundColor Cyan
python --version 2>&1
py --list 2>&1
Write-Host "===== [3/4] Git =====" -ForegroundColor Cyan
git --version 2>&1
Write-Host "===== [4/4] conda =====" -ForegroundColor Cyan
conda --version 2>&1
Write-Host "`n检查完成。把上面所有输出整段复制发给教练。" -ForegroundColor Green
