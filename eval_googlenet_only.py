import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 配置
BATCH_SIZE = 32
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DATA_DIR = './dataset'

eval_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

test_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/test', transform=eval_transforms)
num_classes = len(test_dataset.classes)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# 创建googlenet模型 (训练时没有使用aux_logits)
model = models.googlenet(weights=None, aux_logits=False)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# 加载权重
model_file = 'best_model_googlenet_lr0.0001_adam.pth'
print(f"加载模型: {model_file}")
model.load_state_dict(torch.load(model_file, map_location=device))
model = model.to(device)

# 评估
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
        # GoogLeNet在eval模式下只返回主输出
        if isinstance(outputs, tuple):
            outputs = outputs[0]
            
        loss = criterion(outputs, labels)
        total_loss += loss.item()
        num_batches += 1
        
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = correct / total
avg_loss = total_loss / num_batches

print(f"\nGOOGLENET (LR=0.0001, Optimizer=adam)")
print(f"✓ Test Accuracy: {accuracy*100:.2f}%")
print(f"✓ Test Loss: {avg_loss:.4f}")
