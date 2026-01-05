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
BATCH_SIZE = 32 
LEARNING_RATE = 0.001


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224 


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

train_dataset = datasets.ImageFolder(
    root=f'{DATA_DIR}/train',    
    transform=train_transforms
)

valid_dataset = datasets.ImageFolder(
    root=f'{DATA_DIR}/valid',   
    transform=eval_transforms
)


test_dataset = datasets.ImageFolder(
    root=f'{DATA_DIR}/test',      
    transform=eval_transforms
)


num_classes = len(train_dataset.classes)
print(f"Number of classification: {num_classes}")


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,    
    num_workers=0     
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,    
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Equipment used: {device}")

model = models.mobilenet_v3_small(weights='IMAGENET1K_V1') 

num_ftrs = model.classifier[3].in_features

model.classifier[3] = nn.Linear(num_ftrs, num_classes)

model = model.to(device)

print(f"模型的输出层已修改为 {num_classes} 个类别。")

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)


def train_model(model, criterion, optimizer, scheduler, num_epochs=25, patience=5):
    best_acc = 0.0
    patience_counter = 0  # 早停计数器
    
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
                    patience_counter = 0  # 重置计数器
                    torch.save(model.state_dict(), f'best_model_mobilenetv3_small.pth')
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

if __name__ == '__main__':
    print("-" * 30)
    print("Start training MobileNetV3 Small model...")
    print("-" * 30)
    
    trained_model = train_model(
        model, 
        criterion, 
        optimizer, 
        scheduler, 
        num_epochs=NUM_EPOCHS
    )
    
    print("\nTraining is complete and the best model weights have been saved.")