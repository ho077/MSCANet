import os
import numpy as np
from PIL import Image


def calculate_iou(y_true, y_pred):
    """
    计算交并比（IoU）
    :param y_true: 真实标签图
    :param y_pred: 预测推理图
    :return: IoU值
    """
    intersection = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()
    if union == 0:
        return 0
    return intersection / union


# 标签文件夹路径
label_folder = r"E:\SAO\inference\UBC\label"
# 模型文件夹列表
model_folders = [r"E:\SAO\inference\UBC\Ours",r"E:\SAO\inference\UBC\ABCNet",r"E:\SAO\inference\UBC\ASMFNet",
                 r"E:\SAO\inference\UBC\CEN",r"E:\SAO\inference\UBC\CMFNet",r"E:\SAO\inference\UBC\CMFTNet",
                 r"E:\SAO\inference\UBC\FCN",r"E:\SAO\inference\UBC\FTransUnet",r"E:\SAO\inference\UBC\MMSFormer",
                 r"E:\SAO\inference\UBC\TokenFusion",r"E:\SAO\inference\UBC\UNet1",
                 ]

# 获取图片文件名列表
image_files = sorted(os.listdir(label_folder))
num_images = len(image_files)
num_models = len(model_folders)

# 存储每张图在所有模型中的IoU分数
image_iou_scores = []

for image_file in image_files:
    # 读取标签图
    label_image_path = os.path.join(label_folder, image_file)
    label_image = np.array(Image.open(label_image_path).convert('1'))

    scores = []
    for model_folder in model_folders:
        # 读取模型推理图
        inference_image_path = os.path.join(model_folder, image_file.split('_label')[0]+'.png')
        inference_image = np.array(Image.open(inference_image_path).convert('1'))

        # 计算IoU
        score = calculate_iou(label_image, inference_image)
        scores.append(score)

    image_iou_scores.append(scores)

# 存储模型 1 比其他模型都好的图片的索引和 IoU 分数
model1_better_images = []
for i in range(num_images):
    model1_score = image_iou_scores[i][0]
    if all(model1_score > score for j, score in enumerate(image_iou_scores[i]) if j != 0):
        model1_better_images.append((i, model1_score))

# 按 IoU 分数排序
model1_better_images.sort(key=lambda x: x[1], reverse=True)

# 取前 5 张图片
top_5_images = model1_better_images[:10]

# 输出最好推理结果图片的名称
best_image_names = [image_files[i] for i, _ in top_5_images]
print("模型 1 推理结果比其他模型推理结果都好的前 5 张图的名称：", best_image_names)
    