import os
import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size, augment=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment = augment

        self.img_names = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ])

        self.color_map = {
            (0, 0, 0): 0,
            (34, 139, 34): 1,
            (255, 215, 0): 1,
            (255, 255, 255): 1,
            (128, 128, 128): 1,
        }

    def __len__(self):
        return len(self.img_names)

    def find_mask(self, img_name):
        base = os.path.splitext(img_name)[0]
        for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
            p = os.path.join(self.mask_dir, base + ext)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"Mask not found for image: {img_name}")

    def encode_mask(self, mask_rgb):
        mask = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)
        for rgb, cls_id in self.color_map.items():
            mask[(mask_rgb == rgb).all(axis=-1)] = cls_id
        return mask

    def apply_augmentation(self, img, mask):
        if random.random() < 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)

        if random.random() < 0.5:
            img = TF.vflip(img)
            mask = TF.vflip(mask)

        if random.random() < 0.5:
            angle = random.choice([90, 180, 270])
            img = TF.rotate(img, angle, interpolation=InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)

        if random.random() < 0.3:
            img = TF.adjust_brightness(img, random.uniform(0.9, 1.1))
        if random.random() < 0.3:
            img = TF.adjust_contrast(img, random.uniform(0.9, 1.1))
        if random.random() < 0.3:
            img = TF.adjust_saturation(img, random.uniform(0.9, 1.1))

        return img, mask

    def __getitem__(self, idx):
        name = self.img_names[idx]

        img = Image.open(os.path.join(self.img_dir, name)).convert("RGB")
        mask_path = self.find_mask(name)
        mask_rgb = np.array(Image.open(mask_path).convert("RGB"))
        mask = Image.fromarray(self.encode_mask(mask_rgb))

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        if self.augment:
            img, mask = self.apply_augmentation(img, mask)

        img = TF.to_tensor(img)
        img = TF.normalize(img, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        return img, mask

class DiceCELoss(nn.Module):
    def __init__(self, num_classes, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        ce = self.ce(logits, target)

        probs = F.softmax(logits, dim=1)
        target_1hot = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = (probs * target_1hot).sum(dims)
        union = probs.sum(dims) + target_1hot.sum(dims)
        dice = 1.0 - ((2.0 * intersection + 1e-6) / (union + 1e-6)).mean()

        return self.ce_weight * ce + self.dice_weight * dice
