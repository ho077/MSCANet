import os
from PIL import Image
import numpy as np
from collections import defaultdict

def analyze_segmentation_classes(folder_path):
    """
    分析语义分割标签图片的类别信息
    :param folder_path: 包含标签图片的文件夹路径
    """
    # 支持图片格式
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    
    # 存储所有唯一像素值（类别）
    class_counter = defaultdict(int)
    unique_values = set()
    
    print(f"正在扫描文件夹: {folder_path}")
    
    # 遍历文件夹
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(valid_extensions):
                img_path = os.path.join(root, file)
                try:
                    # 打开图片并转换为numpy数组
                    img = Image.open(img_path)
                    arr = np.array(img)
                    
                    # 更新统计信息
                    unique_vals = np.unique(arr)
                    unique_values.update(unique_vals)
                    
                    for val in unique_vals:
                        class_counter[val] += 1
                        
                except Exception as e:
                    print(f"处理图片失败: {img_path} - {str(e)}")
    
    # 输出结果
    if not unique_values:
        print("未找到有效标签图片或文件夹为空")
        return
    
    print("\n分析结果:")
    print(f"总类别数量: {len(unique_values)}")
    print("所有标签值:", sorted(unique_values))
    
    print("\n各标签值出现的文件数量:")
    for val, count in sorted(class_counter.items()):
        print(f"标签值 {val}: 出现在 {count} 个文件中")

if __name__ == "__main__":
    # 替换为您的文件夹路径
    folder_path = r"E:\BaiduNetdiskDownload\29476610 (1)\Seg_annos"
    analyze_segmentation_classes(folder_path)