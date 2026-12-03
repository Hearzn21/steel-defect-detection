# Step 5：GitHub 建仓与首次推送指南

> 目标：把 steel-defect-detection 项目推上 GitHub，产生第一个公开 commit。
> 时间：约 20 分钟（含注册）。

## 1. 注册账号（已有则跳过）

- 打开 https://github.com 注册；用户名建议用 `名字拼音`（如 heyaxing），**它会出现在您的项目链接里，会被 HR 看到**。

## 2. 配置 SSH（一次配置，永久免密）

在 PowerShell 执行：

```powershell
git config --global user.name "He Yaxing"
git config --global user.email "hearzn21@163.com"
ssh-keygen -t ed25519 -C "hearzn21@163.com"   # 一路回车即可
```

然后打印公钥并复制：

```powershell
Get-Content ~\.ssh\id_ed25519.pub
```

在 GitHub 网页：右上角头像 → Settings → SSH and GPG keys → New SSH key → 粘贴保存。

## 3. 在网页上建仓库

- 右上角 `+` → New repository
- Repository name：`steel-defect-detection`
- 选 **Public**（HR 要能直接看到）
- **不要**勾选 "Add a README"（本地已有）
- Create repository

## 4. 本地推送（在项目文件夹内执行）

```powershell
cd C:\路径\steel-defect-detection
git init -b main
git add .
git commit -m "init: 项目骨架与数据/训练/部署脚本"
git remote add origin git@github.com:你的用户名/steel-defect-detection.git
git push -u origin main
```

## 5. 常见问题

| 现象 | 解决 |
|---|---|
| `git` 不是内部或外部命令 | `winget install Git.Git` 后重开 PowerShell |
| push 报 `Permission denied (publickey)` | SSH key 没加成功，重做第 2 节，或把 remote 换成 https：`git remote set-url origin https://github.com/你的用户名/steel-defect-detection.git` |
| 首次 push 弹 GitHub 登录窗口 | 正常，登录并授权 |
| 忘了用户名 | GitHub 网页右上角头像下拉菜单里能看到 `@用户名` |

## 6. 验收标准

- 浏览器打开 `https://github.com/你的用户名/steel-defect-detection` 能看到 README 和代码树；
- 把简历里的 GitHub 占位行补成这个地址。
