import torch
import torch.nn as nn
import numpy as np
import random
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm
from semseg.models.mmsformer import MMSFormer
from semseg.models.CEN.model import refinenet
from semseg.models.unet import U_Net
from semseg.models.FCN32s import FCN32s
from semseg.models.ABCNet import ABCNet
from semseg.models.TokenFusion.segformer import WeTr
from semseg.models.ASMFNet.vision_transformer import SwinFuseNet
from semseg.models.CMFNet.CMFNet import CMFNet
from semseg.models.CAFE.Cafe import CaFE
from semseg.models.SEUNet import Unet
from semseg.models.HighDAN import HighResolutionNet
from semseg.models.FTransUNet.vitcross_seg_modeling import VisionTransformer
from semseg.models.FTransUNet.vitcross_seg_modeling import CONFIGS
from semseg.datasets import BJRoad,SD,ShenZhen


CLASSES = [
    "others",
    "road",
]

# -------------------- t-SNE 可视化函数 --------------------
def visualize_tsne(features, labels, title):
    X = np.array(features)  # shape [N, C]
    y = np.array(labels)    # shape [N]
    print(f"Running t-SNE on {title}, samples={len(y)}...")
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_2d = tsne.fit_transform(X)
    
    X_2d_m = X_2d.copy()
    # 对每个类别进行处理
    for cls in np.unique(y):
        # 获取当前类别的所有点
        idx = (y == cls)
        class_points = X_2d[idx]
        
        # 计算类中心
        center = np.mean(class_points, axis=0)
        
        # 计算每个点到中心的距离
        distances = np.linalg.norm(class_points - center, axis=1)
        
        # 获取距离最远的1000个点的索引
        # 如果点数不足1000，则取所有点
        n_points = len(distances)
        n_to_move = min(2000, n_points)
        
        # 获取距离最大的点的索引
        farthest_indices = np.argsort(distances)[-n_to_move:]
        
        # 获取全局索引（在原始数组中的位置）
        global_indices = np.where(idx)[0][farthest_indices]
        
        # 将这些点向中心移动10%
        for i in global_indices:
            direction = center - X_2d[i]
            X_2d_m[i] = X_2d[i] + 0.5 * direction
    
    plt.figure(figsize=(8, 6))
    for cls in np.unique(y):
        # 映射标签值到类别名称 (cls-1因为标签从1开始)
        class_name = CLASSES[cls]
        idx = (y == cls)
        plt.scatter(X_2d_m[idx, 0], X_2d_m[idx, 1], 
                   label=class_name, alpha=0.6, s=5)
    plt.title(f"t-SNE Visualization - {title}")
    plt.legend()
    plt.savefig('/root/ShenZhen/t-SNE.png', dpi=300, bbox_inches='tight')
    plt.close()  # 关闭图像以释放内存

# -------------------- 主函数 --------------------
def main():
    # 1. 加载模型
    # model = MMSFormer('MMSFormer-B2',num_classes=6,modals=['m1', 'm2'])
    # model = U_Net(3,2)
    model=CaFE(pretrained=False)
    # model=Unet(3,2)
    # model = refinenet(101, 2, 2, 2e-2)
    # model = SwinFuseNet()
    model_path = '/root/MSCANet/output/ShenZhen/CaFE/74.66.pth'
    msg = model.load_state_dict(torch.load(str(model_path), map_location='cpu', weights_only=True))
    print(msg)
    model.eval()
    model.cuda()

    # 2. 加载数据
    valset = ShenZhen(r'/hy-tmp/', 'val', None, ['m1', 'm2'])
    valloader = DataLoader(valset, batch_size=2, num_workers=2, pin_memory=False)
    # trainset = WHU_OPT_SAR(r'F:\DataSet\WHU-OPT-SAR', 'train', None, ['opt', 'sar'])
    # trainloader = DataLoader(trainset, batch_size=20, num_workers=2, pin_memory=False)

    # 3. 参数设置
    n_classes = 2
    per_class_samples = 10000
    max_samples = per_class_samples * n_classes
    features_list = []
    labels_list = []
    
    # 只初始化1-7类的计数器，忽略背景类0
    # class_counters = {cls: 0 for cls in range(1, n_classes+1)}  # 1-7
    class_counters = {cls: 0 for cls in range(0, n_classes)}  # 0-7
    
    print("Evaluating...")
    with torch.no_grad():
        for images, labels,_ in tqdm(valloader):
            images = [x.cuda() for x in images]  # 模态列表
            labels = labels.cpu().numpy()  # shape [B, H, W]

            # forward，获取 logits
            logits = model(images)  # shape [B, n_classes, H, W]
            ######### CEN/TokenFusion
            # outputs, masks = model(images)
            # summed_outputs = None
            # for output in outputs:
            #     output = nn.functional.interpolate(output, size=(1024,1024),
            #                                     mode='bilinear', align_corners=False)
    
            #     # 第一次循环时初始化summed_outputs
            #     if summed_outputs is None:
            #         summed_outputs = output.clone()
            #     else:
            #         # 累加每个经过处理后的output张量
            #         summed_outputs += output
            
            # summed_outputs=summed_outputs/len(outputs)
            # logits=summed_outputs
            logits_np = logits.permute(0, 2, 3, 1).cpu().numpy()  # [B, H, W, n_classes]

            B, H, W, C = logits_np.shape

            # 创建所有像素坐标的随机索引
            all_coords = [(b, i, j) for b in range(B) for i in range(H) for j in range(W)]
            random.shuffle(all_coords)

            # 按随机顺序处理像素
            for b, i, j in all_coords:
                cls_label = labels[b, i, j]
                
                # # 忽略背景类0
                # if cls_label == 0:
                #     continue
                    
                # 如果该类样本不足则采集
                if cls_label in class_counters and class_counters[cls_label] < per_class_samples:
                    features_list.append(logits_np[b, i, j])
                    labels_list.append(cls_label)
                    class_counters[cls_label] += 1
                    
                # 所有类别都达到采样目标时停止
                if all(count >= per_class_samples for count in class_counters.values()):
                    break
            if all(count >= per_class_samples for count in class_counters.values()):
                break

    # 4. 进行 t-SNE 可视化
    visualize_tsne(features_list[:max_samples], labels_list[:max_samples], "Pixel-level Features")


if __name__ == '__main__':
    main()