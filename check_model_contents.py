import torch

# 检查一个保存的模型文件内容
model_path = 'best_model_densenet169_lr0.0001_adam.pth'

# 加载模型文件
checkpoint = torch.load(model_path, map_location='cpu')

print(f"模型文件: {model_path}")
print(f"类型: {type(checkpoint)}")
print("-" * 50)

if isinstance(checkpoint, dict):
    print("字典的键:")
    for key in checkpoint.keys():
        print(f"  - {key}")
        if key not in ['model_state_dict', 'optimizer_state_dict', 'state_dict']:
            print(f"    值: {checkpoint[key]}")
    
    # 检查是否有训练历史相关的键
    history_keys = ['loss', 'accuracy', 'train_loss', 'val_loss', 'history', 'epoch']
    print("\n检查训练历史相关的键:")
    found_history = False
    for hkey in history_keys:
        if hkey in checkpoint:
            print(f"  找到: {hkey} = {checkpoint[hkey]}")
            found_history = True
    if not found_history:
        print("  ❌ 未找到任何训练历史数据（loss、accuracy曲线等）")
else:
    print("❌ 这是一个 state_dict (只包含模型权重，没有训练历史)")
    print(f"包含 {len(checkpoint)} 个参数层")
    print("\n结论: 文件中只有模型权重，没有保存loss或accuracy的历史记录")
