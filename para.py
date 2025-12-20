import torch
import argparse
import importlib.util
import sys
import inspect


def load_model_from_file(file_path):
    spec = importlib.util.spec_from_file_location("model_module", file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["model_module"] = module
    spec.loader.exec_module(module)
    return module


def get_model_class(module):
    exclude_keywords = ['Block', 'Layer', 'Conv', 'Up', 'Down', 'Attention', 'Residual', 'SE', 'Bottleneck', 'Sampling']
    
    all_classes = []
    for name, obj in inspect.getmembers(module):
        if inspect.isclass(obj) and issubclass(obj, torch.nn.Module) and obj != torch.nn.Module:
            if not name.startswith('_'):
                all_classes.append((name, obj))
    
    if not all_classes:
        return None
    
    priority_classes = []
    for name, obj in all_classes:
        if name.endswith('Net') or name.endswith('Model'):
            priority_classes.append((name, obj))
    
    if priority_classes:
        priority_classes.sort(key=lambda x: len(x[0]), reverse=True)
        return priority_classes[0][1]
    
    filtered_classes = []
    for name, obj in all_classes:
        is_excluded = any(keyword in name for keyword in exclude_keywords)
        if not is_excluded:
            filtered_classes.append((name, obj))
    
    if filtered_classes:
        filtered_classes.sort(key=lambda x: len(x[0]), reverse=True)
        return filtered_classes[0][1]
    
    all_classes.sort(key=lambda x: len(x[0]), reverse=True)
    return all_classes[0][1]


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    args = parser.parse_args()
    
    module = load_model_from_file(args.model)
    ModelClass = get_model_class(module)
    
    if ModelClass is None:
        print("No model class found!")
        sys.exit(1)
    
    print(f"Found model: {ModelClass.__name__}")
    
    init_params = [
        {'img_ch': 3, 'output_ch': 1},
        {'in_channels': 3, 'out_channels': 1},
        {'in_ch': 3, 'out_ch': 1},
        {'num_classes': 1},
        {}
    ]
    
    model = None
    for params in init_params:
        try:
            model = ModelClass(**params)
            break
        except:
            continue
    
    if model is None:
        print("Failed to initialize model with common parameters")
        sys.exit(1)
    
    total, trainable = count_parameters(model)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    
    dummy_input = torch.randn(1, 3, 256, 256)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")