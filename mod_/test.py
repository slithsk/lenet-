from torchvision.datasets import MNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
from model import lenet
import torch
import torch.nn as nn

def test_data_process():
    test_data = MNIST(
        root='./data',
        train=False,
        transform=transforms.Compose([transforms.Resize(size=28), transforms.ToTensor()]),
        download=True
    )
    test_dataloader = Data.DataLoader(
        dataset=test_data,
        batch_size=1,
        shuffle=True,
        num_workers=0
    )
    return test_dataloader
def test_model_process(model, test_dataloader):
    # 设定设备（优先GPU，无GPU则用CPU）
    device = "cpu"
    model = model.to(device)  # 将模型加载到设备
    
    # 初始化评估指标
    test_corrects = 0.0  # 预测正确样本数
    test_num = 0         # 总测试样本数
    # 只进行前向传播，不计算梯度，节省内存
    with torch.no_grad():
        for test_data_x, test_data_y in test_dataloader:
            # 数据加载到对应设备
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)
            
            

            # 设置模型为验证模型
            model.eval()
            output = model(test_data_x)
            pre_lab = torch.argmax(output, dim=1)
            result = pre_lab.item()
            label = test_data_y.item()
            print("预测值: ", result, "-------", "真实值: ", label)
                
        # 计算并打印测试准确率
        test_acc = test_corrects.double().item() / test_num
        print("测试的准确率为：", test_acc)


if __name__ == "__main__":
    # 加载模型
    model = lenet()
    model.load_state_dict(torch.load('D:/python/mod/best_model.pth'))
    # 加载测试数据
    test_dataloader = test_data_process()
    # 加载模型测试的函数
    test_model_process(model, test_dataloader)