# Segmentation Models

Collection of segmentation models implemented in PyTorch.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Count Parameters

```bash
python para.py --model <model_file.py>
```

**Examples:**

```bash
python para.py --model unet.py
python para.py --model unext.py
python para.py --model att_unet.py
```

**Output:**
```
Found model: UNetModel
Total parameters: 21,864,897
Trainable parameters: 21,864,897
Input shape: torch.Size([1, 3, 256, 256])
Output shape: torch.Size([1, 1, 256, 256])
```

## Model Naming Convention

All main model classes must end with `Model`:
- `UNetModel` ✅
- `UNextModel` ✅
- `AttentionUNetModel` ✅

Helper classes (blocks, layers) will be automatically ignored.

## Available Models

- **UNetModel**: Standard U-Net architecture
- **UNextModel**: U-Net with shifted MLP blocks
- **AttentionUNetModel**: U-Net with attention mechanisms