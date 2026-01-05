import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim import lr_scheduler
import datetime
import os

# 设置环境变量以尝试使用 GPU 兼容模式
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

# 尝试启用 JIT 融合优化
torch._C._jit_set_profiling_executor(False)
torch._C._jit_set_profiling_mode(False)

# 配置
NUM_EPOCHS = 25
BATCH_SIZE = 32
PATIENCE = 5

# ImageNet 的标准均值和标准差
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224

# 数据转换
train_transforms = transforms.Compose([
    transforms.RandomRotation(15),
    transforms.RandomResizedCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

eval_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

DATA_DIR = './dataset'

# 加载数据集
train_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/train', transform=train_transforms)
valid_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/valid', transform=eval_transforms)
test_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/test', transform=eval_transforms)

num_classes = len(train_dataset.classes)
print(f"Number of classes: {num_classes}")

# 使用多个 worker 进程加速数据加载（GPU训练时可提高效率）
# Windows系统建议使用0或较小值避免多进程问题
num_workers = 0 if os.name == 'nt' else 4  # Windows用0，Linux/Mac用4
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=True)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True)

# 设备选择: 自动检测并使用GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"\n{'='*60}")
print(f"设备: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"总显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"使用GPU加速训练")
else:
    print(f"警告: GPU不可用，使用CPU训练")
print(f"{'='*60}\n")


def train_model(model, criterion, optimizer, scheduler, model_name, lr, opt_name, num_epochs=25, patience=5):
    """训练模型并返回最佳准确率"""
    best_acc = 0.0
    patience_counter = 0
    
    # 显示模型所在设备，确认在GPU上
    model_device = next(model.parameters()).device
    print(f'模型设备: {model_device}')
    if torch.cuda.is_available():
        print(f'显存使用: {torch.cuda.memory_allocated(0) / 1024**2:.0f} MB / {torch.cuda.get_device_properties(0).total_memory / 1024**2:.0f} MB')
    print()
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()
                data_loader = train_loader
            else:
                model.eval()
                data_loader = valid_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in data_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train' and scheduler is not None:
                scheduler.step()

            epoch_loss = running_loss / len(data_loader.dataset)
            epoch_acc = running_corrects.double() / len(data_loader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'valid':
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    patience_counter = 0
                    # 使用参数命名保存模型
                    model_filename = f'best_model_{model_name}_lr{lr}_{opt_name}.pth'
                    torch.save(model.state_dict(), model_filename)
                    print(f'保存新的最佳模型: {model_filename}, 验证准确率: {best_acc:.4f}')
                else:
                    patience_counter += 1
                    print(f'验证准确率未提升, patience计数: {patience_counter}/{patience}')
                
                if patience_counter >= patience:
                    print(f'\n早停触发！验证准确率连续{patience}个epoch未提升。')
                    print(f'最佳验证准确率: {best_acc:.4f}')
                    return best_acc.item()
    
    return best_acc.item()


def create_model(model_name, num_classes):
    """根据模型名称创建模型"""
    if model_name == 'resnet18':
        model = models.resnet18(weights='IMAGENET1K_V1')
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'resnet50':
        model = models.resnet50(weights='IMAGENET1K_V1')
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'resnet101':
        model = models.resnet101(weights='IMAGENET1K_V1')
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'vgg16':
        model = models.vgg16(weights='IMAGENET1K_V1')
        num_ftrs = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'vgg19':
        model = models.vgg19(weights='IMAGENET1K_V1')
        num_ftrs = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'alexnet':
        model = models.alexnet(weights='IMAGENET1K_V1')
        num_ftrs = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'googlenet':
        model = models.googlenet(weights='IMAGENET1K_V1')
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'densenet169':
        model = models.densenet169(weights='IMAGENET1K_V1')
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'mobilenetv2':
        model = models.mobilenet_v2(weights='IMAGENET1K_V1')
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'mobilenetv3_large':
        model = models.mobilenet_v3_large(weights='IMAGENET1K_V1')
        num_ftrs = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'mobilenetv3_small':
        model = models.mobilenet_v3_small(weights='IMAGENET1K_V1')
        num_ftrs = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(num_ftrs, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model.to(device)


def run_experiment(model_name, lr, optimizer_name):
    """运行单个实验"""
    # 检查模型文件是否已存在
    model_filename = f'best_model_{model_name}_lr{lr}_{optimizer_name}.pth'
    if os.path.exists(model_filename):
        print(f"\n⊙ 跳过已完成的实验: {model_name} | LR: {lr} | Optimizer: {optimizer_name}")
        print(f"  模型文件已存在: {model_filename}")
        return None  # 返回None表示跳过
    
    print("\n" + "="*80)
    print(f"开始实验: {model_name} | LR: {lr} | Optimizer: {optimizer_name}")
    print("="*80)
    
    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    model = None
    try:
        # 创建模型
        model = create_model(model_name, num_classes)
        
        # 定义损失函数
        criterion = nn.CrossEntropyLoss()
        
        # 定义优化器
        if optimizer_name == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=lr)
        elif optimizer_name == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        # 学习率调度器
        scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
        
        # 训练模型
        best_acc = train_model(model, criterion, optimizer, scheduler, 
                              model_name, lr, optimizer_name, 
                              num_epochs=NUM_EPOCHS, patience=PATIENCE)
        
        return best_acc
    
    finally:
        # 确保清理资源
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # 强制垃圾回收
        import gc
        gc.collect()


def main():
    """主函数：运行所有实验"""
    # 定义所有模型 - 从 vgg19 开始
    models_list = [
        'resnet18', 'resnet50', 'resnet101',
        'vgg16'
    ]
    
    # 定义6种参数组合
    experiments = [
        {'lr': 0.001, 'optimizer': 'adam'},
        {'lr': 0.0001, 'optimizer': 'adam'},
        {'lr': 0.01, 'optimizer': 'adam'},
        {'lr': 0.001, 'optimizer': 'sgd'},
        {'lr': 0.0001, 'optimizer': 'sgd'},
        {'lr': 0.01, 'optimizer': 'sgd'},
    ]
    
    # 创建带时间戳的结果文件，避免覆盖之前的记录
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f'experiment_results_{timestamp}.txt'
    readable_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write(f"实验结果记录\n")
        f.write(f"开始时间: {readable_timestamp}\n")
        f.write(f"训练设置: Epochs={NUM_EPOCHS}, Batch Size={BATCH_SIZE}, Patience={PATIENCE}\n")
        f.write("="*80 + "\n\n")
    
    print(f"\n结果将保存到: {results_file}\n")
    
    # 运行所有实验
    all_results = []
    
    for model_name in models_list:
        print(f"\n{'#'*80}")
        print(f"# 开始训练模型: {model_name.upper()}")
        print(f"{'#'*80}\n")
        
        model_results = []
        
        for exp in experiments:
            lr = exp['lr']
            opt = exp['optimizer']
            
            try:
                best_acc = run_experiment(model_name, lr, opt)
                
                # 如果返回None，说明实验被跳过
                if best_acc is None:
                    with open(results_file, 'a', encoding='utf-8') as f:
                        f.write(f"Model: {model_name} | LR: {lr} | Optimizer: {opt} | SKIPPED (已存在)\n")
                    continue
                
                result = {
                    'model': model_name,
                    'lr': lr,
                    'optimizer': opt,
                    'best_acc': best_acc
                }
                model_results.append(result)
                all_results.append(result)
                
                # 实时写入结果
                with open(results_file, 'a', encoding='utf-8') as f:
                    f.write(f"Model: {model_name} | LR: {lr} | Optimizer: {opt} | Best Accuracy: {best_acc:.4f}\n")
                
                print(f"\n✓ 完成: {model_name} | LR: {lr} | Optimizer: {opt} | Best Acc: {best_acc:.4f}")
                
                # 显示当前GPU状态
                if torch.cuda.is_available():
                    print(f"GPU显存使用: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB / {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
                
            except Exception as e:
                print(f"\n✗ 错误: {model_name} | LR: {lr} | Optimizer: {opt}")
                print(f"错误信息: {str(e)}")
                import traceback
                print(f"详细错误:\n{traceback.format_exc()}")
                with open(results_file, 'a', encoding='utf-8') as f:
                    f.write(f"Model: {model_name} | LR: {lr} | Optimizer: {opt} | ERROR: {str(e)}\n")
                
                # 错误后清理GPU
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # 写入该模型的最佳结果
        if model_results:
            best_result = max(model_results, key=lambda x: x['best_acc'])
            with open(results_file, 'a', encoding='utf-8') as f:
                f.write(f"\n{model_name} 最佳配置: LR={best_result['lr']}, Optimizer={best_result['optimizer']}, Accuracy={best_result['best_acc']:.4f}\n")
                f.write("-"*80 + "\n\n")
    
    # 写入总结
    with open(results_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "="*80 + "\n")
        f.write("实验总结\n")
        f.write("="*80 + "\n\n")
        
        # 按模型分组显示
        for model_name in models_list:
            f.write(f"\n{model_name.upper()}:\n")
            model_exps = [r for r in all_results if r['model'] == model_name]
            if model_exps:
                for r in model_exps:
                    f.write(f"  LR={r['lr']:6} | Optimizer={r['optimizer']:4} | Accuracy={r['best_acc']:.4f}\n")
                best = max(model_exps, key=lambda x: x['best_acc'])
                f.write(f"  ★ 最佳: LR={best['lr']}, Optimizer={best['optimizer']}, Accuracy={best['best_acc']:.4f}\n")
        
        # 全局最佳
        if all_results:
            overall_best = max(all_results, key=lambda x: x['best_acc'])
            f.write(f"\n{'='*80}\n")
            f.write(f"全局最佳配置:\n")
            f.write(f"  Model: {overall_best['model']}\n")
            f.write(f"  Learning Rate: {overall_best['lr']}\n")
            f.write(f"  Optimizer: {overall_best['optimizer']}\n")
            f.write(f"  Best Accuracy: {overall_best['best_acc']:.4f}\n")
        
        end_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"\n结束时间: {end_timestamp}\n")
    
    print("\n" + "="*80)
    print(f"所有实验完成！结果已保存到: {results_file}")
    print("="*80)


if __name__ == '__main__':
    main()
