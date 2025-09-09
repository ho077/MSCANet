# import torch

# # 检查 CUDA 是否可用
# if torch.cuda.is_available():
#     print("CUDA is available. You have a GPU version of PyTorch.")
# else:
#     print("CUDA is not available. You have a CPU version of PyTorch.")





# from PIL import Image
# from collections import Counter

# def count_colors(image_path):
#     # 打开图像
#     img = Image.open(image_path)
    
#     # 将图像转换为RGB模式
#     img = img.convert('RGB')
    
#     # 获取图像中的所有像素
#     pixels = list(img.getdata())
    
#     # 统计每种颜色的出现次数
#     color_count = Counter(pixels)
    
#     # 获取不同颜色的数量和RGB值
#     unique_colors = list(color_count.keys())
#     num_colors = len(unique_colors)
    
#     print(f"Number of unique colors: {num_colors}")
#     print("RGB values of unique colors:")
#     for color in unique_colors:
#         print(color)

# # 使用示例
# image_path = 'F:\\DataSet\\WHU-OPT-SAR\\predict\\NH50E011002.tif'  # 替换为你的图片路径
# count_colors(image_path)





# import matplotlib.pyplot as plt
# import matplotlib.colors as mcolors

# # 定义颜色的RGB值
# colors = [
#     (204/255, 102/255, 0/255),
#     (0/255, 0/255, 255/255),
#     (255/255, 255/255, 0/255),
#     (85/255, 167/255, 0/255),
#     (0/255, 255/255, 255/255),
#     (255/255, 0/255, 0/255),
#     (153/255, 102/255, 153/255),
#     (0/255, 0/255, 0/255)
# ]

# # 创建一个颜色条
# plt.figure(figsize=(8, 2))
# plt.axis('off')  # 不显示坐标轴
# for i, color in enumerate(colors):
#     plt.plot([i, i], [0, 1], color=color, linewidth=20)

# # 添加颜色标签（可选）
# for i, color in enumerate(colors):
#     plt.text(i, 1.05, '{:.0f}, {:.0f}, {:.0f}'.format(*color), ha='center')

# plt.show()




# import os
# import random

# # 设置图片所在的目录
# image_directory = 'F:\\DataSet\\WHU-OPT-SAR\\optical_splited'  # 请将此路径替换为你的图片文件夹路径
# # 设置图片文件的扩展名
# image_extensions = ['.tif']

# # 获取所有图片文件名
# image_files = [f for f in os.listdir(image_directory) 
#                if os.path.splitext(f)[1].lower() in image_extensions]

# # 确保图片数量至少为29400
# assert len(image_files) >= 29400, "Not enough images in the directory."

# # # 随机打乱图片文件名
# # random.shuffle(image_files)
# odd_files=[]
# for file_name in image_files:
#     parts = file_name.split('_')
#     index = int(parts[1].split('.')[0])
#     # if index % 2!= 0:
#     odd_files.append(file_name)

# # 按照7:2:1的比例分配文件名
# train_size = int(0.7 * len(odd_files))
# test_size = int(0.2 * len(odd_files))
# val_size = len(odd_files) - train_size - test_size

# # 创建文件并写入数据
# with open('train.txt', 'w') as f_train, \
#      open('test.txt', 'w') as f_test, \
#      open('val.txt', 'w') as f_val, \
#      open('all.txt', 'w') as f_all:

#     # 写入训练集文件名
#     for image_file in odd_files[:train_size]:
#         f_train.write(image_file + '\n')
#         f_all.write(image_file + '\n')

#     # 写入测试集文件名
#     for image_file in odd_files[train_size:train_size + test_size]:
#         f_test.write(image_file + '\n')
#         f_all.write(image_file + '\n')

#     # 写入验证集文件名
#     for image_file in odd_files[train_size + test_size:]:
#         f_val.write(image_file + '\n')
#         f_all.write(image_file + '\n')

# print("Files have been created successfully.")




# import cv2

# # 读取 SAR 图像
# sar_image = cv2.imread('F:\\DataSet\\WHU-OPT-SAR\\lbl_splited\\NH49E001013_23.tif', cv2.IMREAD_UNCHANGED)

# # 打印图像的维度
# print(f"SAR 图像维度：{sar_image.shape}")


# from PIL import Image
# import os

# # 图片所在的文件夹路径
# input_folder = 'F:\\DataSet\\WHU-OPT-SAR\\predict'
# # 分割后的图片保存的文件夹路径
# output_folder = 'F:\\DataSet\\WHU-OPT-SAR\\predict_splited'

# # 确保输出文件夹存在
# if not os.path.exists(output_folder):
#     os.makedirs(output_folder)

# # 每张图片的尺寸
# width, height = 5556, 3704
# # 需要裁剪的区域尺寸
# crop_width, crop_height = 5376, 3584
# # 小图片的尺寸
# small_width, small_height = crop_width // 21, crop_height // 14

# # 遍历文件夹中的所有 .tif 文件
# for filename in os.listdir(input_folder):
#     if filename.endswith(".tif"):
#         # 打开图片
#         img = Image.open(os.path.join(input_folder, filename))
        
#         # 计算中心区域的起始点
#         start_x = (width - crop_width) // 2
#         start_y = (height - crop_height) // 2
        
#         # 裁剪中心区域
#         img_cropped = img.crop((start_x, start_y, start_x + crop_width, start_y + crop_height))
        
#         # 分割图片
#         for i in range(14):
#             for j in range(21):
#                 # 计算小图片的区域
#                 crop_box = (j * small_width, i * small_height, (j + 1) * small_width, (i + 1) * small_height)
#                 # 裁剪小图片
#                 img_small = img_cropped.crop(crop_box)
                
#                 # 构建新的文件名
#                 new_filename = f"{os.path.splitext(filename)[0]}_{i*21+j+1}.tif"
#                 # 保存小图片
#                 img_small.save(os.path.join(output_folder, new_filename))

# print("图片处理完成！")


# from PIL import Image
# import numpy as np

# # 读取 TIFF 图片
# img_path = 'F:\\DataSet\\WHU-OPT-SAR\\lbl\\NH50E011004.tif'  # 替换为你的图片文件路径
# img = Image.open(img_path)


# # 将图片数据转换为 NumPy 数组
# img_array = np.array(img)

# # 获取所有唯一的像素值
# unique_values = np.unique(img_array)

# # 统计每个唯一像素值出现的次数
# counts = np.bincount(img_array.flatten())

# print(counts)

# # 打印唯一的像素值及其出现的次数
# for value, count in zip(unique_values, counts):
#     print(f"Value {value} appears {count} times")


# import cv2
# import numpy as np
# import os


# def calculate_image_mean_std(image_folder_path, batch_size=100):
#     """
#     Calculate the mean and standard deviation for all channels of all IRRGB format remote sensing images in the given folder path.

#     Args:
#         image_folder_path (str): The path to the folder containing images.
#         batch_size (int, optional): The number of images to process in each batch. Defaults to 100.

#     Returns:
#         tuple: A tuple containing the mean and standard deviation for all channels.
#     """
#     channel_count = 4  # 因为是IRRGB格式，共4个通道
#     sum_per_channel = np.zeros(channel_count, dtype=np.float32)  # 用于累加每个通道的像素值总和
#     square_sum_per_channel = np.zeros(channel_count, dtype=np.float32)  # 用于累加每个通道的像素值平方总和
#     image_count = 0  # 统计有效图像的数量

#     for root, dirs, files in os.walk(image_folder_path):
#         batch_images = []
#         for file in files:
#             file_path = os.path.join(root, file)
#             # 读取图像，这里先以彩色模式读取，后续再判断通道等是否符合要求
#             img = cv2.imread(file_path, -1)[:,:,::-1]
#             if img is not None and img.shape[2] == 4:
#                 # 假设 IRRGB 格式下，通道顺序需要调整为红外、红、绿、蓝（可根据实际情况调整）
#                 # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
#                 # img = img[:, :, [3, 2, 1, 0]]  # 调整通道顺序，这里将顺序调整为红外、红、绿、蓝

#                 img = img.astype(np.float32)
#                 batch_images.append(img)
#                 image_count += 1

#             if len(batch_images) == batch_size:
#                 batch_images_np = np.array(batch_images)
#                 # 计算当前批次图像每个通道的像素值总和
#                 sum_per_channel_batch = np.sum(batch_images_np, axis=(0, 1, 2))
#                 # 计算当前批次图像每个通道的像素值平方总和
#                 square_sum_per_channel_batch = np.sum(batch_images_np ** 2, axis=(0, 1, 2))
#                 sum_per_channel += sum_per_channel_batch
#                 square_sum_per_channel += square_sum_per_channel_batch
#                 batch_images = []

#         # 处理剩余不足一批次的图像
#         if len(batch_images) > 0:
#             print("?????????????")
#             batch_images_np = np.array(batch_images)
#             sum_per_channel_batch = np.sum(batch_images_np, axis=(0, 1, 2))
#             square_sum_per_channel_batch = np.sum(batch_images_np ** 2, axis=(0, 1, 2))
#             sum_per_channel += sum_per_channel_batch
#             square_sum_per_channel += square_sum_per_channel_batch

#     if image_count == 0:
#         raise ValueError("No valid IRRGB format remote sensing images found in the specified folder.")

#     # 计算均值
#     mean = sum_per_channel / (image_count * 256 * 256)  # 这里假设图像尺寸是256x256，可根据实际修改

#     # 计算标准差，使用方差公式变形后的无偏估计方式
#     variance = (square_sum_per_channel / (image_count * 256 * 256) - mean ** 2) * (image_count * 256 * 256 / (image_count * 256 * 256 - 1))
#     std = np.sqrt(variance)

#     return mean, std

# # 替换为你实际的图片所在文件夹路径
# image_folder_path = "F:\\DataSet\\WHU-OPT-SAR\\optical_splited"
# mean, std = calculate_image_mean_std(image_folder_path)
# print("Mean:", mean)
# print("Standard Deviation:", std)


# import zipfile
# import os


# def zip_files_according_to_list(txt_file_path, target_path, zip_file_name='lbl_val.zip'):
#     """
#     根据给定的.txt文件中的文件名列表，将指定路径下对应的文件打包成一个zip文件。

#     :param txt_file_path: 记录文件名的.txt文件的路径
#     :param target_path: 存放需要被打包文件的目标路径
#     :param zip_file_name: 生成的zip文件的名称，默认为'a.zip'
#     """
#     file_names_to_zip = []
#     # 读取.txt文件中的文件名列表
#     with open(txt_file_path, 'r') as file:
#         for line in file:
#             file_names_to_zip.append(line.strip())

#     # 创建ZIP文件对象，使用 'w' 模式表示写入新的ZIP文件
#     with zipfile.ZipFile(zip_file_name, 'w') as zipf:
#         for file_name in file_names_to_zip:
#             file_path = os.path.join(target_path, file_name)
#             if os.path.exists(file_path):
#                 # 将文件写入ZIP文件中，第二个参数是在ZIP文件中的保存名称，可以和原文件名一致
#                 zipf.write(file_path, file_name)
#             else:
#                 print(f"文件 {file_name} 在目标路径 {target_path} 下不存在，已跳过。")


# if __name__ == "__main__":
#     # 替换成你实际的记录文件名的.txt文件的路径
#     txt_file_path = 'F:\\DataSet\\WHU-OPT-SAR\\list_folder\\val.txt'
#     # 替换成存放需要被打包文件的实际目标路径
#     your_target_path = 'F:\\DataSet\\WHU-OPT-SAR\\lbl_splited'
#     zip_files_according_to_list(txt_file_path, your_target_path)

# train_ids = [
#     "NH49E004021.tif",
#     "NH49E005014.tif",
#     "NH49E005023.tif",
#     "NH49E005024.tif",
#     "NH49E006011.tif",
#     "NH49E006022.tif",
#     "NH49E006024.tif",
#     "NH49E007013.tif",
#     "NH49E007023.tif",
#     "NH49E007024.tif",
#     "NH49E008014.tif",
#     "NH49E008017.tif",
#     "NH49E008024.tif",
#     "NH49E009014.tif",
#     "NH49E009023.tif",
#     "NH49E009024.tif",
#     "NH49E010014.tif",
#     "NH49E010015.tif",
#     "NH49E012017.tif",
#     "NH49E012018.tif",
#     "NH49E012022.tif",
#     "NH49E013018.tif",
#     "NH49E013023.tif",
#     "NH49E014007.tif",
#     "NH49E014017.tif",
#     "NH49E014021.tif",
#     "NH49E014024.tif",
#     "NH50E003001.tif",
#     "NH50E006001.tif",
#     "NH50E006007.tif",
#     "NH50E007001.tif",
#     "NH50E007003.tif",
#     "NH50E007004.tif",
#     "NH50E008003.tif",
#     "NH50E009001.tif",
#     "NH50E009003.tif",
#     "NH50E009004.tif",
#     "NH50E009006.tif",
#     "NH50E010001.tif",
#     "NH50E010003.tif",
#     "NH50E010004.tif",
#     "NH50E011002.tif",
#     "NH50E011004.tif",
#     "NH50E012001.tif",
#     "NH50E012004.tif",
#     "NH50E012005.tif",
#     "NH50E012008.tif",
#     "NH50E013001.tif",
#     "NH50E013002.tif",
#     "NH50E013005.tif",
#     "NI49E021010.tif",
#     "NI49E022010.tif",
#     "NI49E022011.tif",
#     "NI49E022013.tif",
#     "NI49E022015.tif",
#     "NI49E023017.tif",
#     "NI49E024017.tif",
#     "NI49E024018.tif",
#     "NI49E024019.tif",
#     "NI49E024020.tif",
#     "NH49E001013.tif",
#     "NH49E002014.tif",
#     "NH49E004013.tif",
#     "NH49E006014.tif",
#     "NH49E006017.tif",
#     "NH49E007017.tif",
#     "NH49E009012.tif",
#     "NH49E010016.tif",
#     "NH49E010022.tif",
#     "NH49E011011.tif",
#     "NH49E011017.tif",
#     "NH49E012009.tif",
#     "NH49E013007.tif",
#     "NH49E013021.tif",
#     "NH49E014022.tif",
#     "NH50E016002.tif",
#     "NI49E021011.tif",
#     "NI49E021012.tif",
#     "NI49E022014.tif",
#     "NI49E024013.tif",
# ]

# test_ids = [
#     "NH49E001014.tif",
#     "NH49E001017.tif",
#     "NH49E002012.tif",
#     "NH49E002016.tif",
#     "NH49E003014.tif",
#     "NH49E003024.tif",
#     "NH49E004011.tif",
#     "NH49E005011.tif",
#     "NH49E005019.tif",
#     "NH49E006019.tif",
#     "NH49E007014.tif",
#     "NH49E008013.tif",
#     "NH49E009017.tif",
#     "NH49E010020.tif",
#     "NH49E011024.tif",
#     "NH49E012020.tif",
#     "NH49E013010.tif",
#     "NH50E007002.tif",
#     "NH50E011005.tif",
#     "NH50E014003.tif",
# ]

# # # 处理训练集图片切割后的名称写入train.txt
# # with open('train.txt', 'w') as train_file:
# #     for big_image_name in train_ids:
# #         for i in range(1, 295):  # 生成1到294的编号
# #             small_image_name = f"{big_image_name[:-4]}_{i}.tif"
# #             train_file.write(small_image_name + '\n')

# # # 处理测试集图片切割后的名称写入test.txt
# # with open('test.txt', 'w') as test_file:
# #     for big_image_name in test_ids:
# #         for i in range(1, 295):
# #             small_image_name = f"{big_image_name[:-4]}_{i}.tif"
# #             test_file.write(small_image_name + '\n')


# print("训练集图片数量:", len(train_ids))
# print("测试集图片数量:", len(test_ids))
import os
import torch
from PIL import Image
import numpy as np

PALETTE = torch.tensor([
    [220, 20, 60],      # flat_roof 对应红色
    [119, 11, 32],      # gable_roof 对应深红色
    [0, 0, 142],      # gambrel_roof 对应深蓝色
    [0, 0, 230],      # row_roof 对应蓝色
    [106, 0, 228],    # multiple_eave_roof 对应紫色
    [0, 60, 100],    # hipped_roof_v1 对应深青绿色
    [0, 80, 100],    # hipped_roof_v2 对应青绿色
    [0, 0, 70],      # mansard_roof 对应深蓝色（稍浅于gambrel_roof）
    [0, 0, 192],      # pyramid_roof 对应蓝色
    [250, 130, 30],    # arched_roof 对应橙色
    [100, 170, 30],      # revolved 对应绿色
    [220, 220, 0]     # other 对应黄色
])

# 加入背景色
PALETTE = torch.cat([torch.tensor([[0, 0, 0]]), PALETTE])


def convert_single_to_color(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        if filename.endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            # 读取单通道图片
            img = Image.open(input_path).convert('L')
            # 先将 PIL 图像转换为 numpy 数组
            img_np = np.array(img)
            img_array = torch.tensor(img_np, dtype=torch.long)  # 确保索引为整数类型

            # 根据调色板转换颜色
            color_img_array = PALETTE[img_array]

            # 转换为 PIL 图像
            color_img = Image.fromarray(color_img_array.numpy().astype('uint8'))

            # 保存彩色图片
            color_img.save(output_path)


if __name__ == "__main__":
    input_folder = r'F:\DataSet\UBCv2\label'
    output_folder = r'F:\DataSet\UBCv2\predict'
    convert_single_to_color(input_folder, output_folder)