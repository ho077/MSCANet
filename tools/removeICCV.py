# 修复脚本（需安装Pillow：pip install Pillow）
from PIL import Image
import os

def fix_png_icc(root_dir):
    for root, _, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith(".png"):
                path = os.path.join(root, file)
                try:
                    img = Image.open(path)
                    img.save(path, icc_profile=None)  # 关键：删除ICC配置
                    print(f"Fixed: {path}")
                except Exception as e:
                    print(f"Error {path}: {e}")

# 指定数据集路径
fix_png_icc("/hy-tmp/RAT")