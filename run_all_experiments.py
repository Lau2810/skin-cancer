import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim import lr_scheduler
import datetime
import os

# Set environment variables for GPU compatibility mode
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

# Try to enable JIT fusion optimization
torch._C._jit_set_profiling_executor(False)
torch._C._jit_set_profiling_mode(False)

# Configuration
NUM_EPOCHS = 25
BATCH_SIZE = 32
PATIENCE = 5

# ImageNet standard mean and standard deviation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224

# Data transforms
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

# Load datasets
train_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/train', transform=train_transforms)
valid_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/valid', transform=eval_transforms)
test_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/test', transform=eval_transforms)

num_classes = len(train_dataset.classes)
print(f"Number of classes: {num_classes}")

# Use multiple worker processes to speed up data loading (improves efficiency during GPU training)
# Windows systems recommend using 0 or smaller values to avoid multiprocessing issues
num_workers = 0 if os.name == 'nt' else 4  # Windows use 0, Linux/Mac use 4
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=True)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True)

# Device selection: Automatically detect and use GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"\n{'='*60}")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"Using GPU for accelerated training")
else:
    print(f"Warning: GPU not available, using CPU for training")
print(f"{'='*60}\n")


def train_model(model, criterion, optimizer, scheduler, model_name, lr, opt_name, num_epochs=25, patience=5):
    """Train model and return best accuracy and lowest loss"""
    best_acc = 0.0
    best_loss = float('inf')
    patience_counter = 0
    
    # Display model device, confirm on GPU
    model_device = next(model.parameters()).device
    print(f'Model Device: {model_device}')
    if torch.cuda.is_available():
        print(f'Memory Usage: {torch.cuda.memory_allocated(0) / 1024**2:.0f} MB / {torch.cuda.get_device_properties(0).total_memory / 1024**2:.0f} MB')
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
                # Save best accuracy model
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    patience_counter = 0
                    # Save model with parameter naming
                    model_filename = f'best_model_{model_name}_lr{lr}_{opt_name}.pth'
                    torch.save(model.state_dict(), model_filename)
                    print(f'Saved new best model (accuracy): {model_filename}, Validation Accuracy: {best_acc:.4f}')
                else:
                    patience_counter += 1
                    print(f'Validation accuracy not improved, patience count: {patience_counter}/{patience}')
                
                # Save best loss model
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    loss_model_filename = f'best_loss_model_{model_name}_lr{lr}_{opt_name}.pth'
                    torch.save(model.state_dict(), loss_model_filename)
                    print(f'Saved new best model (loss): {loss_model_filename}, Validation Loss: {best_loss:.4f}')
                
                if patience_counter >= patience:
                    print(f'\nEarly stopping triggered! Validation accuracy did not improve for {patience} consecutive epochs.')
                    print(f'Best Validation Accuracy: {best_acc:.4f}, Lowest Validation Loss: {best_loss:.4f}')
                    return best_acc.item(), best_loss
    
    return best_acc.item(), best_loss


def create_model(model_name, num_classes):
    """Create model based on model name"""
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
    """Run single experiment"""
    # Check if model file already exists
    model_filename = f'best_model_{model_name}_lr{lr}_{optimizer_name}.pth'
    if os.path.exists(model_filename):
        print(f"\n⊙ Skipping completed experiment: {model_name} | LR: {lr} | Optimizer: {optimizer_name}")
        print(f"  Model file already exists: {model_filename}")
        return None  # Return None to indicate skip
    
    print("\n" + "="*80)
    print(f"Starting experiment: {model_name} | LR: {lr} | Optimizer: {optimizer_name}")
    print("="*80)
    
    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    model = None
    try:
        # Create model
        model = create_model(model_name, num_classes)
        
        # Define loss function
        criterion = nn.CrossEntropyLoss()
        
        # Define optimizer
        if optimizer_name == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=lr)
        elif optimizer_name == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        # Learning rate scheduler
        scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
        
        # Train model
        best_acc, best_loss = train_model(model, criterion, optimizer, scheduler, 
                                          model_name, lr, optimizer_name, 
                                          num_epochs=NUM_EPOCHS, patience=PATIENCE)
        
        return best_acc, best_loss
    
    finally:
        # Ensure resource cleanup
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Force garbage collection
        import gc
        gc.collect()


def main():
    """Main function: Run all experiments"""
    # Define all models
    models_list = [
        'resnet18', 'resnet50', 'resnet101',
        'vgg16', 'vgg19',
        'alexnet',
        'googlenet',
        'densenet169',
        'mobilenetv2',
        'mobilenetv3_large',
        'mobilenetv3_small'
    ]
    
    # Define 6 parameter combinations
    experiments = [
        {'lr': 0.001, 'optimizer': 'adam'},
        {'lr': 0.0001, 'optimizer': 'adam'},
        {'lr': 0.01, 'optimizer': 'adam'},
        {'lr': 0.001, 'optimizer': 'sgd'},
        {'lr': 0.0001, 'optimizer': 'sgd'},
        {'lr': 0.01, 'optimizer': 'sgd'},
    ]
    
    # Create timestamped results file to avoid overwriting previous records
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f'experiment_results_{timestamp}.txt'
    readable_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write(f"Experiment Results Record\n")
        f.write(f"Start Time: {readable_timestamp}\n")
        f.write(f"Training Settings: Epochs={NUM_EPOCHS}, Batch Size={BATCH_SIZE}, Patience={PATIENCE}\n")
        f.write("="*80 + "\n\n")
    
    print(f"\nResults will be saved to: {results_file}\n")
    
    # Run all experiments
    all_results = []
    
    for model_name in models_list:
        print(f"\n{'#'*80}")
        print(f"# Starting training for model: {model_name.upper()}")
        print(f"{'#'*80}\n")
        
        model_results = []
        
        for exp in experiments:
            lr = exp['lr']
            opt = exp['optimizer']
            
            try:
                result_tuple = run_experiment(model_name, lr, opt)
                
                # If returns None, experiment was skipped
                if result_tuple is None:
                    with open(results_file, 'a', encoding='utf-8') as f:
                        f.write(f"Model: {model_name} | LR: {lr} | Optimizer: {opt} | SKIPPED (already exists)\n")
                    continue
                
                best_acc, best_loss = result_tuple
                
                result = {
                    'model': model_name,
                    'lr': lr,
                    'optimizer': opt,
                    'best_acc': best_acc,
                    'best_loss': best_loss
                }
                model_results.append(result)
                all_results.append(result)
                
                # Write results in real-time
                with open(results_file, 'a', encoding='utf-8') as f:
                    f.write(f"Model: {model_name} | LR: {lr} | Optimizer: {opt} | Best Accuracy: {best_acc:.4f} | Best Loss: {best_loss:.4f}\n")
                
                print(f"\n✓ Completed: {model_name} | LR: {lr} | Optimizer: {opt} | Best Acc: {best_acc:.4f} | Best Loss: {best_loss:.4f}")
                
                # Display current GPU status
                if torch.cuda.is_available():
                    print(f"GPU显存使用: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB / {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
                
            except Exception as e:
                print(f"\n✗ Error: {model_name} | LR: {lr} | Optimizer: {opt}")
                print(f"Error message: {str(e)}")
                import traceback
                print(f"Detailed error:\n{traceback.format_exc()}")
                with open(results_file, 'a', encoding='utf-8') as f:
                    f.write(f"Model: {model_name} | LR: {lr} | Optimizer: {opt} | ERROR: {str(e)}\n")
                
                # Clean up GPU after error
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # Write best results for this model
        if model_results:
            best_acc_result = max(model_results, key=lambda x: x['best_acc'])
            best_loss_result = min(model_results, key=lambda x: x['best_loss'])
            with open(results_file, 'a', encoding='utf-8') as f:
                f.write(f"\n{model_name} Best Accuracy Config: LR={best_acc_result['lr']}, Optimizer={best_acc_result['optimizer']}, Accuracy={best_acc_result['best_acc']:.4f}, Loss={best_acc_result['best_loss']:.4f}\n")
                f.write(f"{model_name} Lowest Loss Config: LR={best_loss_result['lr']}, Optimizer={best_loss_result['optimizer']}, Accuracy={best_loss_result['best_acc']:.4f}, Loss={best_loss_result['best_loss']:.4f}\n")
                f.write("-"*80 + "\n\n")
    
    # Write summary
    with open(results_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "="*80 + "\n")
        f.write("Experiment Summary\n")
        f.write("="*80 + "\n\n")
        
        # Display grouped by model
        for model_name in models_list:
            f.write(f"\n{model_name.upper()}:\n")
            model_exps = [r for r in all_results if r['model'] == model_name]
            if model_exps:
                for r in model_exps:
                    f.write(f"  LR={r['lr']:6} | Optimizer={r['optimizer']:4} | Accuracy={r['best_acc']:.4f} | Loss={r['best_loss']:.4f}\n")
                best_acc = max(model_exps, key=lambda x: x['best_acc'])
                best_loss = min(model_exps, key=lambda x: x['best_loss'])
                f.write(f"  ★ Best Accuracy: LR={best_acc['lr']}, Optimizer={best_acc['optimizer']}, Accuracy={best_acc['best_acc']:.4f}\n")
                f.write(f"  ★ Lowest Loss: LR={best_loss['lr']}, Optimizer={best_loss['optimizer']}, Loss={best_loss['best_loss']:.4f}\n")
        
        # Global best
        if all_results:
            overall_best_acc = max(all_results, key=lambda x: x['best_acc'])
            overall_best_loss = min(all_results, key=lambda x: x['best_loss'])
            f.write(f"\n{'='*80}\n")
            f.write(f"Global Best Accuracy Configuration:\n")
            f.write(f"  Model: {overall_best_acc['model']}\n")
            f.write(f"  Learning Rate: {overall_best_acc['lr']}\n")
            f.write(f"  Optimizer: {overall_best_acc['optimizer']}\n")
            f.write(f"  Best Accuracy: {overall_best_acc['best_acc']:.4f}\n")
            f.write(f"  Loss: {overall_best_acc['best_loss']:.4f}\n")
            f.write(f"\nGlobal Lowest Loss Configuration:\n")
            f.write(f"  Model: {overall_best_loss['model']}\n")
            f.write(f"  Learning Rate: {overall_best_loss['lr']}\n")
            f.write(f"  Optimizer: {overall_best_loss['optimizer']}\n")
            f.write(f"  Best Loss: {overall_best_loss['best_loss']:.4f}\n")
            f.write(f"  Accuracy: {overall_best_loss['best_acc']:.4f}\n")
        
        end_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"\nEnd Time: {end_timestamp}\n")
    
    print("\n" + "="*80)
    print(f"All experiments completed! Results saved to: {results_file}")
    print("="*80)


if __name__ == '__main__':
    main()
