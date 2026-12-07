from pathlib import Path

import numpy as np
from PIL import Image
import torch
import segmentation_models_pytorch as smp


def create_model():
    return smp.Segformer(encoder_name='mit_b0', encoder_weights=None, in_channels=3, classes=2)


def load_model(checkpoint, device):
    checkpoint = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
    if not isinstance(state, dict) or not state:
        raise ValueError('Invalid checkpoint state dictionary')
    if not all(isinstance(value, torch.Tensor) and torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Invalid or nonfinite checkpoint tensors')
    model = create_model()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def read_split(path):
    names = Path(path).read_text(encoding='utf-8-sig').splitlines()
    names = [name.strip() for name in names if name.strip()]
    if not names or any(Path(name).name != name or '/' in name or '\\' in name for name in names):
        raise ValueError('Split must contain one image filename per line')
    if len({Path(name).stem.casefold() for name in names}) != len(names):
        raise ValueError('Duplicate image names in split')
    return names


def preprocess(image):
    rgb = np.asarray(image.convert('RGB').resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    mean = np.array([.485, .456, .406], np.float32)
    std = np.array([.229, .224, .225], np.float32)
    return torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1).copy())


@torch.inference_mode()
def predict(model, image, device, amp=True):
    x = preprocess(image)[None].to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == 'cuda'):
        logits = model(x)
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite model output')
        mask = logits.argmax(1)[0].cpu().numpy().astype(np.uint8) * 255
    return Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST)
