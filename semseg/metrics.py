import torch
from torch import Tensor
from typing import Tuple


class Metrics:
    def __init__(self, num_classes: int, ignore_label: int, device) -> None:
        self.ignore_label = ignore_label
        self.num_classes = num_classes
        self.hist = torch.zeros(num_classes, num_classes).to(device)

    def update(self, pred: Tensor, target: Tensor) -> None:
        pred = pred.argmax(dim=1)
        keep = target != self.ignore_label
        # print(self.num_classes)
        self.hist += torch.bincount(target[keep] * self.num_classes + pred[keep], minlength=self.num_classes**2).view(self.num_classes, self.num_classes)

    def compute_iou(self) -> Tuple[Tensor, Tensor]:
        ious = self.hist.diag() / (self.hist.sum(0) + self.hist.sum(1) - self.hist.diag())
        ious[ious.isnan()]=0.
        miou = ious.mean().item()
        # miou = ious[~ious.isnan()].mean().item()
        ious *= 100
        miou *= 100
        return ious.cpu().numpy().round(2).tolist(), round(miou, 2)

    def compute_f1(self) -> Tuple[Tensor, Tensor]:
        f1 = 2 * self.hist.diag() / (self.hist.sum(0) + self.hist.sum(1))
        f1[f1.isnan()]=0.
        mf1 = f1.mean().item()
        # mf1 = f1[~f1.isnan()].mean().item()
        f1 *= 100
        mf1 *= 100
        return f1.cpu().numpy().round(2).tolist(), round(mf1, 2)

    def compute_pixel_acc(self) -> Tuple[Tensor, Tensor]:
        acc = self.hist.diag() / self.hist.sum(1)
        acc[acc.isnan()]=0.
        macc = acc.mean().item()
        # macc = acc[~acc.isnan()].mean().item()
        acc *= 100
        macc *= 100
        return acc.cpu().numpy().round(2).tolist(), round(macc, 2)
    
    # def compute_oa(self) -> tuple[torch.Tensor, float]:
    #     correct_predictions = self.hist.diag().sum().item()
    #     total_predictions = self.hist.sum().item()
    #     oa = correct_predictions / total_predictions
    #     oa *= 100
    #     return oa, round(oa, 2)

    # def compute_kappa(self) -> tuple[torch.Tensor, float]:
    #     n = self.hist.sum().item()
    #     observed_agreement = self.hist.diag().sum().item() / n
    #     expected_agreement = (self.hist.sum(0) * self.hist.sum(1)).sum().item() / (n * n)
    #     kappa = (observed_agreement - expected_agreement) / (1 - expected_agreement)
    #     kappa *= 100
    #     return kappa, round(kappa, 2)
    def compute_oa(self) -> float:
        """计算 Overall Accuracy (OA, 总体准确率)"""
        correct = self.hist.diag().sum()
        total = self.hist.sum()
        oa = (correct / total).item() if total > 0 else 0.0
        return round(oa * 100, 2)

    def compute_kappa(self) -> float:
        """计算 Kappa 系数"""
        total = self.hist.sum()
        p0 = self.hist.diag().sum() / total  # 实际准确率
        pe = (self.hist.sum(0) * self.hist.sum(1)).sum() / (total ** 2)  # 随机准确率
        kappa = (p0 - pe) / (1 - pe) if total > 0 else torch.tensor(0.0)
        # 将 kappa 转换为 Python 标量
        if isinstance(kappa, torch.Tensor):
            kappa = kappa.item()
        return round(kappa, 4)
if __name__ == "__main__":
    # 定义测试参数
    num_classes = 3
    ignore_label = 255
    device = torch.device("cpu")

    # 初始化 Metrics 类
    metrics = Metrics(num_classes, ignore_label, device)

    # 定义测试输入
    pred = torch.tensor([
        [[0.1, 0.7, 0.2], [0.6, 0.3, 0.1], [0.2, 0.1, 0.7]],
        [[0.8, 0.1, 0.1], [0.3, 0.4, 0.3], [0.2, 0.5, 0.3]],
        [[0.2, 0.6, 0.2], [0.1, 0.7, 0.2], [0.7, 0.2, 0.1]],
    ])  # (3, 3, 3) 的预测概率张量
    target = torch.tensor([
        [1, 0, 2],
        [1, 2, 1],
        [0, 1, 0]
    ])  # (3, 3) 的目标张量

    # 更新指标
    metrics.update(pred, target)

    # 计算 IoU
    ious, miou = metrics.compute_iou()
    print(f"IoU per class: {ious}, mIoU: {miou}")

    # 计算 F1-Score
    f1_scores, mf1 = metrics.compute_f1()
    print(f"F1-Score per class: {f1_scores}, mF1: {mf1}")

    # 计算 Pixel Accuracy
    pixel_accs, macc = metrics.compute_pixel_acc()
    print(f"Pixel Accuracy per class: {pixel_accs}, Mean Pixel Accuracy: {macc}")

    # 计算 Overall Accuracy
    oa = metrics.compute_oa()
    print(f"Overall Accuracy: {oa}%")

    # 计算 Kappa 系数
    kappa = metrics.compute_kappa()
    print(f"Kappa Coefficient: {kappa}")