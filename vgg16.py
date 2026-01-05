import torch 
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
from torch.utils.data import DataLoader 
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.optim import lr_scheduler
import torch.cuda

NUM_EPOCHS=25
BATCH_SIZE = 32 # 批次大小，您可以在超参数调优时尝试调整它
LEARNING_RATE = 0.001

# ImageNet 的标准均值和标准差 (这是最常见的，用于迁移学习)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224 # 模型通常要求 224x224

# 针对训练集：包含数据增强
train_transforms = transforms.Compose([
    transforms.RandomRotation(15),       # 随机旋转 - 数据增强
    transforms.RandomResizedCrop(IMAGE_SIZE), # 随机裁剪并调整大小 - 数据增强
    transforms.RandomHorizontalFlip(),    # 随机水平翻转 - 数据增强
    transforms.ToTensor(),                # 转换为张量
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD) # 归一化
])

# 针对验证集和测试集：只需调整尺寸和归一化，不需要数据增强
eval_transforms = transforms.Compose([
    transforms.Resize(256),              # 先调整到略大的尺寸
    transforms.CenterCrop(IMAGE_SIZE),   # 然后中心裁剪到 224x224
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD) # 归一化
])


DATA_DIR = './dataset' # 替换为您的数据集路径

# 创建训练集 Dataset
train_dataset = datasets.ImageFolder(
    root=f'{DATA_DIR}/train',      # 训练集文件夹
    transform=train_transforms
)

# 创建验证集 Dataset
valid_dataset = datasets.ImageFolder(
    root=f'{DATA_DIR}/valid',      # 验证集文件夹
    transform=eval_transforms
)

# 创建测试集 Dataset
test_dataset = datasets.ImageFolder(
    root=f'{DATA_DIR}/test',       # 测试集文件夹
    transform=eval_transforms
)

# 确认类别数（用于后续修改模型输出层）
num_classes = len(train_dataset.classes)
print(f"Number of classification: {num_classes}")


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,      # 训练集需要打乱
    num_workers=0      # 使用 4 个子进程加载数据（根据您的 CPU 核数调整）
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,     # 验证集和测试集不需要打乱
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# 检查是否有可用的 CUDA (NVIDIA GPU)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Equipment used: {device}")

# 1. 加载预训练的 ResNet18 模型
# weights='IMAGENET1K_V1' 表示使用 ImageNet 上的预训练权重
# --- 模型定义部分 (VGG16) ---
# 加载模型 (VGG16)
model = models.vgg16(weights='IMAGENET1K_V1') 

# VGG模型的分类器是 .classifier 属性
# 1. 获取模型分类器序列的最后一层（即原始输出层）
# VGG16的分类器是一个 Sequential 结构，最后一层通常是 model.classifier[6] 
# 我们需要替换这个最后的 nn.Linear 层

# 2. 获取倒数第二层的输出特征数 (通常是 4096)
num_ftrs = model.classifier[6].in_features

# 3. 替换分类器中的最后一层 (索引 6)
# nn.Linear(in_features, out_features)
model.classifier[6] = nn.Linear(num_ftrs, num_classes)

model = model.to(device)


print(f"The output layer of the model has been modified to {num_classes} 个类别。")

criterion = nn.CrossEntropyLoss()
# 定义学习率（这是一个初始值，您必须在调优时更改它！）

# 定义优化器
# 告诉优化器要调整模型的哪些参数 (model.parameters())
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
# 或者使用带动量的 SGD：
# optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)


# 每 7 个 epoch，将学习率乘以 gamma (例如 0.1)
# 这是一个高级选项，您可以先跳过，在模型稳定后再考虑加入
scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# 假设您已经定义了 model, criterion, optimizer, train_loader, valid_loader, device

def train_model(model, criterion, optimizer, scheduler, num_epochs=25, patience=5):
    best_acc = 0.0
    patience_counter = 0  # 早停计数器
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        # 每个 epoch 都有训练和验证两个阶段
        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()  # 开启训练模式
                data_loader = train_loader
            else:
                model.eval()   # 开启评估模式
                data_loader = valid_loader

            running_loss = 0.0
            running_corrects = 0

            # 遍历数据
            for inputs, labels in data_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # 梯度清零
                optimizer.zero_grad()

                # 前向传播
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1) # 获取预测的类别
                    loss = criterion(outputs, labels)

                    # 仅在训练阶段进行反向传播和优化
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # 统计
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            # 更新学习率调度器（仅在训练阶段）
            if phase == 'train' and scheduler is not None:
                scheduler.step()

            epoch_loss = running_loss / len(data_loader.dataset)
            epoch_acc = running_corrects.double() / len(data_loader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # 深度学习中，我们通常根据验证集性能来保存最好的模型
            if phase == 'valid':
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    patience_counter = 0  # 重置计数器
                    # 保存最佳模型权重，以便后续测试
                    torch.save(model.state_dict(), f'best_model_vgg16.pth')
                    print(f'保存新的最佳模型，验证准确率: {best_acc:.4f}')
                else:
                    patience_counter += 1  # 增加计数器
                    print(f'验证准确率未提升，patience计数: {patience_counter}/{patience}')
                
                # 早停检查
                if patience_counter >= patience:
                    print(f'\n早停触发！验证准确率连续{patience}个epoch未提升。')
                    print(f'最佳验证准确率: {best_acc:.4f}')
                    return model
                
    return model

# 注意：您需要确保 train_loader 和 valid_loader 在全局或当前范围内可用
# 运行训练：
if __name__ == '__main__':
    print("-" * 30)
    print("Start training VGG16 model...")
    print("-" * 30)
    
    trained_model = train_model(
        model, 
        criterion, 
        optimizer, 
        scheduler, 
        num_epochs=NUM_EPOCHS
    )
    
    print("\nTraining is complete and the best model weights have been saved.")