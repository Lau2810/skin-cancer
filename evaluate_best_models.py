import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
from datetime import datetime

# 配置
BATCH_SIZE = 32
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DATA_DIR = './dataset'

# 数据转换
eval_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

# 加载测试集
test_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/test', transform=eval_transforms)
num_classes = len(test_dataset.classes)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"测试集大小: {len(test_dataset)} | 类别数: {num_classes}")

# 检测设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}\n")

def get_model(model_name, num_classes):
    """创建模型"""
    if model_name == 'vgg16':
        model = models.vgg16(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif model_name == 'vgg19':
        model = models.vgg19(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif model_name == 'resnet18':
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'resnet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'resnet101':
        model = models.resnet101(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'alexnet':
        model = models.alexnet(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif model_name == 'googlenet':
        model = models.googlenet(weights=None, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'densenet169':
        model = models.densenet169(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_name == 'mobilenetv2':
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == 'mobilenetv3_large':
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif model_name == 'mobilenetv3_small':
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model

def evaluate_model(model, test_loader, device):
    """评估模型 - 返回accuracy和loss"""
    criterion = nn.CrossEntropyLoss()
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            num_batches += 1
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = correct / total
    avg_loss = total_loss / num_batches
    return accuracy, avg_loss

# 各模型的最佳配置（从实验结果中获得）
best_configs = {
    'vgg19': {'lr': 0.001, 'opt': 'sgd'},
    'vgg16': {'lr': 0.0001, 'opt': 'adam'},
    'alexnet': {'lr': 0.0001, 'opt': 'adam'},
    'googlenet': {'lr': 0.0001, 'opt': 'adam'},
    'densenet169': {'lr': 0.0001, 'opt': 'adam'},
    'mobilenetv2': {'lr': 0.0001, 'opt': 'adam'},
    'mobilenetv3_large': {'lr': 0.0001, 'opt': 'adam'},
    'mobilenetv3_small': {'lr': 0.001, 'opt': 'adam'},
    'resnet18': {'lr': 0.0001, 'opt': 'adam'},
    'resnet50': {'lr': 0.0001, 'opt': 'adam'},
    'resnet101': {'lr': 0.0001, 'opt': 'adam'},
}

results = []

print("="*80)
print("开始评估各模型最佳配置")
print("="*80 + "\n")

for model_name, config in best_configs.items():
    lr = config['lr']
    opt = config['opt']
    model_file = f'best_model_{model_name}_lr{lr}_{opt}.pth'
    
    if not os.path.exists(model_file):
        print(f"❌ {model_name.upper()}: 文件不存在 - {model_file}")
        continue
    
    print(f"📊 {model_name.upper()} (LR={lr}, Optimizer={opt})")
    
    try:
        model = get_model(model_name, num_classes)
        model.load_state_dict(torch.load(model_file, map_location=device))
        model = model.to(device)
        
        accuracy, avg_loss = evaluate_model(model, test_loader, device)
        
        print(f"   ✓ Test Accuracy: {accuracy*100:.2f}% | Test Loss: {avg_loss:.4f}\n")
        
        results.append({
            'model': model_name,
            'lr': lr,
            'optimizer': opt,
            'accuracy': accuracy,
            'loss': avg_loss
        })
        
        del model
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"   ✗ 错误: {str(e)}\n")

# 保存结果到txt文件
output_file = f'best_models_loss_accuracy_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'

with open(output_file, 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("各模型最佳配置的Loss和Accuracy评估结果\n")
    f.write(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"测试集大小: {len(test_dataset)} 张图片\n")
    f.write("="*80 + "\n\n")
    
    # 按accuracy排序
    results_sorted = sorted(results, key=lambda x: x['accuracy'], reverse=True)
    
    for i, result in enumerate(results_sorted, 1):
        f.write(f"{i}. {result['model'].upper()}\n")
        f.write(f"   Learning Rate: {result['lr']}\n")
        f.write(f"   Optimizer: {result['optimizer']}\n")
        f.write(f"   ★ Test Accuracy: {result['accuracy']*100:.2f}%\n")
        f.write(f"   ★ Test Loss: {result['loss']:.4f}\n")
        f.write("-" * 80 + "\n\n")
    
    f.write("\n" + "="*80 + "\n")
    f.write("总结\n")
    f.write("="*80 + "\n\n")
    
    # 找最佳模型
    best = results_sorted[0]
    f.write(f"🏆 最佳模型: {best['model'].upper()}\n")
    f.write(f"   配置: LR={best['lr']}, Optimizer={best['optimizer']}\n")
    f.write(f"   准确率: {best['accuracy']*100:.2f}%\n")
    f.write(f"   损失值: {best['loss']:.4f}\n\n")
    
    # Loss最小的模型
    best_loss = min(results_sorted, key=lambda x: x['loss'])
    f.write(f"📉 最小Loss模型: {best_loss['model'].upper()}\n")
    f.write(f"   配置: LR={best_loss['lr']}, Optimizer={best_loss['optimizer']}\n")
    f.write(f"   准确率: {best_loss['accuracy']*100:.2f}%\n")
    f.write(f"   损失值: {best_loss['loss']:.4f}\n\n")
    
    f.write("\n注意: 这些loss和accuracy是在测试集上重新评估得到的结果。\n")
    f.write("由于原始训练时只保存了模型权重，无法获取训练过程中的历史loss数据。\n")

print("="*80)
print(f"✅ 结果已保存到: {output_file}")
print("="*80)
