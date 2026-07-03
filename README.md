深度学习目标检测YOLOV8模型训练猫狗检测数据集通过训练的权重推理识别检测 狗猫动物检测
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d1368308910e4544b6891e85f087b780.png)
“猫狗检测数据集”

| 项目 | 内容 |
|------|------|
| **数据集名称** | 猫狗检测数据集 |
| **图像数量** | 3,686 张 |
| **类别数量** | 2 类 |
| **类别标签** | `"cat"`（猫）、`"dog"`（狗） |
| **标注格式** | VOC 格式（`.xml`）、YOLO 格式（`.txt`） |
| **标注工具** | LabelImg |
| **适用任务** | 目标检测 |
| **适用模型** | YOLO系列、Faster R-CNN、SSD 等主流目标检测模型 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4792ccd7627648179682c0fef8af49aa.png)

### 类别标签表

| 类别编号 | 英文标签 | 中文名称 | 备注 |
|----------|-----------|----------|------|
| 0        | cat       | 猫       |      |
| 1        | dog       | 狗       |      |

---

### 数据集特点

- ✅ 双格式支持： VOC 和 YOLO 标注文件，兼容性强  
- ✅ 标准化标注：使用 LabelImg 工具进行统一标注，  
- ✅ 适用于训练：可直接用于目标检测模型的训练与验证  
- ![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/05f3961a02a44df5a72736549e8a279a.png)


--- 
为了使用 **YOLOv8** 来训练你的 **猫狗检测数据集**（3686 张图像，VOC 和 YOLO 格式标注，类别为 "cat" 和 "dog"），我们将从环境搭建开始，直到模型的训练、推理和评估。以下是详细的步骤指南。

### 一、环境准备

#### 1. 安装 CUDA 驱动
确保你有一个兼容的 NVIDIA GPU，并安装了相应的 CUDA 驱动程序。你可以通过以下命令检查 CUDA 是否正确安装：
```bash
nvidia-smi
```

#### 2. 安装 Anaconda 并创建虚拟环境
首先，你需要安装 [Anaconda](https://www.anaconda.com/products/distribution)，然后创建一个新的 Python 虚拟环境：
```bash
conda create -n pet_detection python=3.9
conda activate pet_detection
```

#### 3. 安装依赖项
在激活的环境中，安装 PyTorch 和 YOLOv8 所需的库：
```bash
# 安装 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics YOLOv8 及其他必要的库
pip install ultralytics opencv-python numpy matplotlib tqdm scikit-learn pandas pillow tensorboard
```

### 二、数据集组织与预处理

假设tx 同学你的数据集已经按照 VOC 或者 YOLO 格式进行了标注，如果没有转换成 YOLO 格式，需要进行转换。这里我们直接考虑已经是 YOLO 格式的情况。

推荐的数据集目录结构如下：
```
pet_detection_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

如果数据尚未划分，请编写脚本将数据划分为训练集、验证集和测试集（如前面所述）。

### 三、配置 `data.yaml`

创建一个名为 `data.yaml` 的文件，用于描述数据集路径和类别信息：
```yaml
train: ./pet_detection_dataset/images/train
val: ./pet_detection_dataset/images/val
test: ./pet_detection_dataset/images/test

nc: 2  # 类别数量
names: ['cat', 'dog']  # 类别名称
```

### 四、调用 YOLOv8 官方预训练模型进行训练

加载官方预训练模型并开始训练：

```python
from ultralytics import YOLO

# 加载官方预训练模型
model = YOLO('yolov8m.pt')  # 推荐 medium 模型

# 开始训练
results = model.train(
    data='data.yaml',
    epochs=200,                 # 建议根据实际情况调整
    batch=16,                   # 根据显存大小调整
    imgsz=640,                  # 输入图像尺寸
    optimizer='AdamW',
    lr0=0.001,
    weight_decay=0.0005,
    augment=True,               # 数据增强
    project='runs/detect',      # 输出目录
    name='pet_detection',       # 实验名称
)
```

### 五、推理与评估代码

#### 1. 单图推理

```python
model = YOLO('runs/detect/pet_detection/weights/best.pt')
results = model('test_image.jpg', conf=0.25)  # 设置置信度阈值
results[0].show()  # 显示带有预测结果的图像
```

#### 2. 模型评估

```python
metrics = model.val(data='data.yaml', split='val')
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
```

### 六、模型导出（ONNX / TensorRT）

```python
# 导出为 ONNX（支持 Web / 移动端部署）
model.export(format='onnx', dynamic=True, opset=13, imgsz=640)

# 导出为 TensorRT（高性能边缘设备部署）
model.export(format='engine', half=True, dynamic=True, imgsz=640)
```



