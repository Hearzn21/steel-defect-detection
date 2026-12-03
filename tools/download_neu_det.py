# -*- coding: utf-8 -*-
"""下载 NEU-DET 数据集并解压（自动试多个镜像）。

用法: python tools/download_neu_det.py --out D:/datasets
成功: D:/datasets/NEU-DET/{IMAGES,ANNOTATIONS}
失败: 打印 Kaggle 手动下载指引（Google Drive 被墙时用）
"""
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

GDRIVE_ID = "1qrdZlaDi272eA79b0uCwwqPrm2Q_WI3k"
GDRIVE_URLS = [
    f"https://drive.usercontent.google.com/download?id={GDRIVE_ID}&confirm=t",
    f"https://docs.google.com/uc?export=download&id={GDRIVE_ID}",
]
KAGGLE_URL = "https://www.kaggle.com/datasets/kaustubhdikshit/neu-surfacedefect-database"
HF_REPO = "KeenForgeAI/NEU-DET-corrected"   # 已转好 YOLO 格式（images/labels/data.yaml）
ZENODO_URL = "https://zenodo.org/records/16882077"


def try_hf_mirror(out: Path) -> bool:
    """方案 A：HuggingFace 国内镜像下载已转好 YOLO 格式的版本。"""
    try:
        import os
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from huggingface_hub import snapshot_download
        print(f"尝试 HF 镜像下载: {HF_REPO} ...")
        snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=str(out))
        return (out / "images").exists() and (out / "data.yaml").exists()
    except ImportError:
        print("未安装 huggingface_hub，跳过 HF 方案（可执行: pip install huggingface_hub -i https://pypi.tuna.tsinghua.edu.cn/simple）")
        return False
    except Exception as e:
        print(f"HF 镜像失败: {e}")
        return False


def download(url: str, dest: Path, timeout=90):
    print(f"尝试: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"下载完成: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="数据集存放根目录，如 D:/datasets")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / "NEU-DET.zip"
    target = out / "NEU-DET"

    if target.exists() and ((target / "IMAGES").exists() or (target / "images").exists()):
        print(f"已存在: {target}，跳过下载。")
        if (target / "images").exists() and (target / "labels").exists():
            print("这是 YOLO 格式版本（HF 镜像），无需转换，直接用其 data.yaml 训练。")
        return

    if not zip_path.exists():
        # 方案 A: HF 镜像（YOLO 格式，无需转换）
        if try_hf_mirror(target):
            print(f"\n下载完成（YOLO 格式）: {target}")
            print("已含 images/labels/data.yaml，直接训练:")
            print(f"  .venv\\Scripts\\python.exe train.py --data {target / 'data.yaml'}")
            return
        # 方案 B: Google Drive 原版（VOC 格式，需转换）
        ok = False
        for url in GDRIVE_URLS:
            try:
                download(url, zip_path)
                ok = True
                break
            except Exception as e:
                print(f"该镜像失败: {e}")
        if not ok:
            print("\n自动下载失败。手动方案（三选一）:")
            print(f"  A. HF 镜像: 先执行 pip install huggingface_hub，再重跑本脚本（会自动走 HF 通道）")
            print(f"  B. Kaggle（需登录）: {KAGGLE_URL}")
            print(f"  C. Zenodo: {ZENODO_URL}（YOLO 格式但图像加了噪声，仅兜底）")
            print(f"  下载 zip 后放到: {zip_path}，重跑本脚本自动解压")
            raise SystemExit(1)

    print("解压中 ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)
    if not target.exists():
        # Kaggle 版 zip 解压后可能是 neu-surface-defect-database 之类的名字，自动改名
        for d in out.iterdir():
            if d.is_dir() and (d / "IMAGES").exists():
                shutil.move(str(d), str(target))
                break
    if not (target / "IMAGES").exists():
        raise SystemExit(f"解压完成但没找到 IMAGES 目录，请检查 {out} 下的内容并告诉我")

    n_img = len(list((target / "IMAGES").glob("*.bmp"))) + len(list((target / "IMAGES").glob("*.jpg")))
    n_xml = len(list((target / "ANNOTATIONS").glob("*.xml")))
    print(f"就绪: {target}")
    print(f"  图片 {n_img} 张, 标注 {n_xml} 个（应各 1800）")
    print("下一步: python tools/xml2yolo.py --src "
          f"{target} --out {target.parent}/NEU-DET-YOLO --val 0.2")


if __name__ == "__main__":
    main()
