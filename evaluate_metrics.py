"""
Complete Evaluation Metrics for All Best Models
Including: Accuracy, Recall, True Negative Rate, Precision, ROC Curve
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import os

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Data preprocessing
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load test dataset
test_dataset = datasets.ImageFolder('dataset/test', transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"Test dataset size: {len(test_dataset)} images")
print(f"Classes: {test_dataset.classes}")

# Define all best model configurations
best_models = {
    'resnet18': {'lr': 0.0001, 'optimizer': 'adam', 'file': 'best_model_resnet18_lr0.0001_adam.pth'},
    'resnet50': {'lr': 0.0001, 'optimizer': 'adam', 'file': 'best_model_resnet50_lr0.0001_adam.pth'},
    'resnet101': {'lr': 0.0001, 'optimizer': 'adam', 'file': 'best_model_resnet101_lr0.0001_adam.pth'},
    'vgg16': {'lr': 0.0001, 'optimizer': 'adam', 'file': 'best_model_vgg16_lr0.0001_adam.pth'},
    'vgg19': {'lr': 0.001, 'optimizer': 'sgd', 'file': 'best_model_vgg19_lr0.001_sgd.pth'},
    'densenet169': {'lr': 0.0001, 'optimizer': 'adam', 'file': 'best_model_densenet169_lr0.0001_adam.pth'},
    'alexnet': {'lr': 0.0001, 'optimizer': 'adam', 'file': 'best_model_alexnet_lr0.0001_adam.pth'},
    'googlenet': {'lr': 0.0001, 'optimizer': 'adam', 'file': 'best_model_googlenet_lr0.0001_adam.pth'},
    'mobilenetv2': {'lr': 0.0001, 'optimizer': 'adam', 'file': 'best_model_mobilenetv2_lr0.0001_adam.pth'},
    'mobilenetv3_large': {'lr': 0.0001, 'optimizer': 'adam', 'file': 'best_model_mobilenetv3_large_lr0.0001_adam.pth'},
    'mobilenetv3_small': {'lr': 0.001, 'optimizer': 'adam', 'file': 'best_model_mobilenetv3_small_lr0.001_adam.pth'},
}

def create_model(model_name):
    """Create model"""
    num_classes = 2
    
    if model_name == 'resnet18':
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'resnet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'resnet101':
        model = models.resnet101(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'vgg16':
        model = models.vgg16(weights=None)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'vgg19':
        model = models.vgg19(weights=None)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'densenet169':
        model = models.densenet169(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_name == 'alexnet':
        model = models.alexnet(weights=None)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'googlenet':
        model = models.googlenet(weights=None, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'mobilenetv2':
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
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
    """Evaluate model and return all metrics"""
    model.eval()
    
    all_labels = []
    all_predictions = []
    all_probabilities = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = torch.max(outputs, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities[:, 1].cpu().numpy())  # Probability of positive class
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    recall = recall_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions)
    
    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(all_labels, all_predictions).ravel()
    true_negative_rate = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(all_labels, all_probabilities)
    roc_auc = auc(fpr, tpr)
    
    return {
        'accuracy': accuracy,
        'recall': recall,
        'precision': precision,
        'true_negative_rate': true_negative_rate,
        'fpr': fpr,
        'tpr': tpr,
        'roc_auc': roc_auc,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'tp': tp
    }

# Evaluate all models
print("\n" + "="*80)
print("Starting evaluation of all best models...")
print("="*80)

results = {}

for model_name, config in best_models.items():
    model_file = config['file']
    
    if not os.path.exists(model_file):
        print(f"\nSkipping {model_name}: File not found {model_file}")
        continue
    
    print(f"\nEvaluating: {model_name.upper()}")
    print(f"Model file: {model_file}")
    print(f"Configuration: LR={config['lr']}, Optimizer={config['optimizer']}")
    
    try:
        # Create and load model
        model = create_model(model_name)
        model.load_state_dict(torch.load(model_file, map_location=device))
        model = model.to(device)
        
        # Evaluate model
        metrics = evaluate_model(model, test_loader, device)
        
        # Save results
        results[model_name] = {
            'config': config,
            'metrics': metrics
        }
        
        # Print results
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Recall (Sensitivity): {metrics['recall']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  True Negative Rate (Specificity): {metrics['true_negative_rate']:.4f}")
        print(f"  ROC AUC: {metrics['roc_auc']:.4f}")
        print(f"  Confusion Matrix: TP={metrics['tp']}, TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}")
        
    except Exception as e:
        print(f"  Error: {str(e)}")
        continue

# Plot ROC curves for all models
print("\n" + "="*80)
print("Plotting ROC curves...")
print("="*80)

plt.figure(figsize=(12, 10))

colors = plt.cm.tab20(np.linspace(0, 1, len(results)))

for idx, (model_name, result) in enumerate(results.items()):
    metrics = result['metrics']
    plt.plot(metrics['fpr'], metrics['tpr'], 
             color=colors[idx],
             lw=2, 
             label=f"{model_name.upper()} (AUC = {metrics['roc_auc']:.4f})")

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - All Best Models', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=10)
plt.grid(True, alpha=0.3)

# Save figure
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
roc_filename = f"roc_curves_all_models_{timestamp}.png"
plt.savefig(roc_filename, dpi=300, bbox_inches='tight')
print(f"\nROC curves saved: {roc_filename}")
plt.close()

# Generate detailed report
print("\n" + "="*80)
print("Generating detailed report...")
print("="*80)

report_filename = f"evaluation_metrics_report_{timestamp}.txt"

with open(report_filename, 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("Complete Evaluation Metrics for All Best Models\n")
    f.write(f"Evaluation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Test Dataset Size: {len(test_dataset)} images\n")
    f.write(f"Classes: {test_dataset.classes}\n")
    f.write("="*80 + "\n\n")
    
    # Sort by accuracy
    sorted_by_accuracy = sorted(results.items(), key=lambda x: x[1]['metrics']['accuracy'], reverse=True)
    
    for rank, (model_name, result) in enumerate(sorted_by_accuracy, 1):
        config = result['config']
        metrics = result['metrics']
        
        f.write(f"\n{rank}. {model_name.upper()}\n")
        f.write("-" * 80 + "\n")
        f.write(f"Model File: {config['file']}\n")
        f.write(f"Configuration: Learning Rate={config['lr']}, Optimizer={config['optimizer']}\n")
        f.write(f"\nPerformance Metrics:\n")
        f.write(f"  • Accuracy:              {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
        f.write(f"  • Recall/Sensitivity:    {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)\n")
        f.write(f"  • Precision:             {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)\n")
        f.write(f"  • True Negative Rate:    {metrics['true_negative_rate']:.4f} ({metrics['true_negative_rate']*100:.2f}%)\n")
        f.write(f"  • ROC AUC:               {metrics['roc_auc']:.4f}\n")
        f.write(f"\nConfusion Matrix:\n")
        f.write(f"  • True Positives (TP):   {metrics['tp']}\n")
        f.write(f"  • True Negatives (TN):   {metrics['tn']}\n")
        f.write(f"  • False Positives (FP):  {metrics['fp']}\n")
        f.write(f"  • False Negatives (FN):  {metrics['fn']}\n")
        f.write("\n")
    
    # Global summary
    f.write("\n" + "="*80 + "\n")
    f.write("Global Summary\n")
    f.write("="*80 + "\n\n")
    
    # Best accuracy
    best_acc_model = sorted_by_accuracy[0]
    f.write(f"Highest Accuracy: {best_acc_model[0].upper()} - {best_acc_model[1]['metrics']['accuracy']:.4f}\n")
    
    # Best recall
    best_recall = max(results.items(), key=lambda x: x[1]['metrics']['recall'])
    f.write(f"Highest Recall: {best_recall[0].upper()} - {best_recall[1]['metrics']['recall']:.4f}\n")
    
    # Best precision
    best_precision = max(results.items(), key=lambda x: x[1]['metrics']['precision'])
    f.write(f"Highest Precision: {best_precision[0].upper()} - {best_precision[1]['metrics']['precision']:.4f}\n")
    
    # Best true negative rate
    best_tnr = max(results.items(), key=lambda x: x[1]['metrics']['true_negative_rate'])
    f.write(f"Highest True Negative Rate: {best_tnr[0].upper()} - {best_tnr[1]['metrics']['true_negative_rate']:.4f}\n")
    
    # Best ROC AUC
    best_auc = max(results.items(), key=lambda x: x[1]['metrics']['roc_auc'])
    f.write(f"Highest ROC AUC: {best_auc[0].upper()} - {best_auc[1]['metrics']['roc_auc']:.4f}\n")

print(f"\nDetailed report saved: {report_filename}")

# Create CSV format results
csv_filename = f"evaluation_metrics_{timestamp}.csv"

with open(csv_filename, 'w', encoding='utf-8') as f:
    f.write("Model,Learning_Rate,Optimizer,Accuracy,Recall,Precision,True_Negative_Rate,ROC_AUC,TP,TN,FP,FN\n")
    
    for model_name, result in sorted_by_accuracy:
        config = result['config']
        metrics = result['metrics']
        
        f.write(f"{model_name},{config['lr']},{config['optimizer']},")
        f.write(f"{metrics['accuracy']:.4f},{metrics['recall']:.4f},{metrics['precision']:.4f},")
        f.write(f"{metrics['true_negative_rate']:.4f},{metrics['roc_auc']:.4f},")
        f.write(f"{metrics['tp']},{metrics['tn']},{metrics['fp']},{metrics['fn']}\n")

print(f"CSV results saved: {csv_filename}")

print("\n" + "="*80)
print("Evaluation completed!")
print("="*80)
print(f"\nGenerated files:")
print(f"  1. {report_filename} - Detailed text report")
print(f"  2. {csv_filename} - CSV format results")
print(f"  3. {roc_filename} - ROC curves chart")
