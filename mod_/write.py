import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

# ===================== 1. 定义 LeNet 模型（匹配model.py的参数） =====================
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        # 卷积层：1输入通道（灰度图），6输出通道，5卷积核，padding=2
        self.c1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        # 激活函数和池化（匹配model.py：Sigmoid + AvgPool2d）
        self.sig = nn.Sigmoid()
        self.s2 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 第二层卷积
        self.c3 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.s4 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 全连接层（匹配model.py的维度：16*5*5=400）
        self.flatten = nn.Flatten()
        self.f5 = nn.Linear(400, 120)
        self.f6 = nn.Linear(120, 84)
        self.f7 = nn.Linear(84, 10)  # 10分类（0-9）

    def forward(self, x):
        # 前向传播（完全匹配model.py）
        x = self.s2(self.sig(self.c1(x)))
        x = self.s4(self.sig(self.c3(x)))
        x = self.flatten(x)
        x = self.sig(self.f5(x))
        x = self.sig(self.f6(x))
        x = self.f7(x)
        return x

# ===================== 2. 初始化参数 =====================
# 设备配置（自动适配CPU/GPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 加载训练好的模型（替换为你的模型权重路径）
model = LeNet().to(device)
model.load_state_dict(torch.load("D:/python/mod/best_model.pth", map_location=device))
model.eval()  # 切换到评估模式

# 画布初始化：400x400白底灰度图
canvas = np.ones((400, 400), dtype=np.uint8) * 255
# 画笔参数
drawing = False  # 是否正在绘制
last_x, last_y = -1, -1
brush_size = 15  # 画笔粗细（适配手写数字大小）

# ===================== 3. 鼠标回调函数（手写绘制） =====================
def draw(event, x, y, flags, param):
    global canvas, drawing, last_x, last_y
    # 按下鼠标左键开始绘制
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        last_x, last_y = x, y
    # 鼠标移动时绘制
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.line(canvas, (last_x, last_y), (x, y), 0, brush_size)
        last_x, last_y = x, y
    # 松开鼠标左键停止绘制
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

# ===================== 4. 主交互逻辑 =====================
cv2.namedWindow("Handwritten Digit Recognition")
cv2.setMouseCallback("Handwritten Digit Recognition", draw)

while True:
    # 复制画布用于显示（避免修改原画布）
    display_canvas = canvas.copy()
    
    # ========== 预处理流程（完全对齐MNIST + 适配模型输入） ==========
    # 1. 二值化+颜色反转：白底黑字 → 黑底白字（匹配训练集）
    _, img_binary = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY_INV)
    # 2. 轮廓检测：提取手写数字区域（排除空白）
    contours, _ = cv2.findContours(img_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 初始化预测结果
    pred = -1
    prob = 0.0
    
    if contours:
        # 取最大轮廓（手写数字主体）
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        # 裁剪出仅包含数字的区域
        img_crop = img_binary[y:y+h, x:x+w]
        
        # 3. 等比例缩放为20x20（MNIST标准：数字占20x20，四周留4像素空白）
        scale = min(20/h, 20/w)  # 等比例缩放，避免变形
        img_resize = cv2.resize(img_crop, (0, 0), fx=scale, fy=scale)
        
        # 4. 居中填充为28x28（匹配训练集尺寸+位置）
        pad_h = (28 - img_resize.shape[0]) // 2
        pad_w = (28 - img_resize.shape[1]) // 2
        img_processed = cv2.copyMakeBorder(
            img_resize, pad_h, 28-img_resize.shape[0]-pad_h,
            pad_w, 28-img_resize.shape[1]-pad_w,
            cv2.BORDER_CONSTANT, value=0
        )
        
        # 5. 标准化（匹配MNIST训练集的均值/方差）
        img_normalized = img_processed / 255.0
        mnist_mean = 0.1307
        mnist_std = 0.3081
        img_normalized = (img_normalized - mnist_mean) / mnist_std
        
        # 6. 转换为模型输入张量（[batch, channel, h, w]）
        img_tensor = torch.tensor(img_normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        img_tensor = img_tensor.to(device)
        
        # 模型推理（禁用梯度计算加速）
        with torch.no_grad():
            output = model(img_tensor)
            pred = torch.argmax(output, dim=1).item()
            prob = torch.softmax(output, dim=1)[0][pred].item() * 100
    
    # ========== 画布显示 ==========
    # 绘制预测结果
    cv2.putText(display_canvas, f"Pred: {pred} | Prob: {prob:.1f}%", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    # 绘制操作提示
    cv2.putText(display_canvas, "Press 'c' to clear | 'q' to quit", (10, 380),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    cv2.imshow("Handwritten Digit Recognition", display_canvas)
    
    # 按键逻辑
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        # 清空画布
        canvas = np.ones((400, 400), dtype=np.uint8) * 255

# 释放资源
cv2.destroyAllWindows()