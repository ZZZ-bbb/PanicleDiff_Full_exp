import os
import random
import time
import warnings
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


import segmentation_models_pytorch as smp

warnings.filterwarnings("ignore")


CONFIG = {
    "train_img_dir": r"F:\Rice_seg\UAV\data_12m\images",

    "train_mask_dir": r"F:\Rice_seg\UAV\data_12m\masks",
    "val_img_dir": r"F:\Rice_seg\UAV\data_12m_test\images",
    "val_mask_dir": r"F:\Rice_seg\UAV\data_12m_test\masks",
    "img_size": 256,


    "num_classes": 2,

    "batch_size": 4,
    "lr": 1e-4,
    "epochs": 40,
    "early_stop_patience": 20,
    "mix_precision": True,

    "use_augmentation": True,

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers": 0,
    "save_dir": "./segformer_mitb0_UAV_FULLSV",
    "seed": 42,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(CONFIG["seed"])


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


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    hist = torch.zeros((num_classes, num_classes), dtype=torch.float64, device=device)
    loss_sum = 0.0
    count = 0

    criterion = DiceCELoss(num_classes)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        pred = torch.argmax(logits, dim=1)
        mask = (y >= 0) & (y < num_classes)
        label = num_classes * y[mask].to(torch.int64) + pred[mask].to(torch.int64)
        hist += torch.bincount(label, minlength=num_classes ** 2).reshape(num_classes, num_classes)

        loss_sum += loss.item() * x.size(0)
        count += x.size(0)

    iou = hist.diag() / (hist.sum(0) + hist.sum(1) - hist.diag() + 1e-6)
    miou = iou.mean().item()
    fg_iou = iou[1].item() if num_classes > 1 else iou[0].item()
    val_loss = loss_sum / max(count, 1)

    return val_loss, miou, fg_iou, iou.detach().cpu().numpy()


def fit_model(model, model_name, train_loader, val_loader):
    device = CONFIG["device"]
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
    criterion = DiceCELoss(CONFIG["num_classes"])

    use_amp = CONFIG["mix_precision"] and device.startswith("cuda")
    scaler = GradScaler(enabled=use_amp)

    best_fg = -1.0
    best_miou = -1.0
    best_epoch = -1
    es = 0
    t0 = time.time()

    for epoch in range(CONFIG["epochs"]):
        model.train()
        train_loss_sum = 0.0
        sample_count = 0

        pbar = tqdm(train_loader, desc=f"{model_name} | Epoch {epoch + 1}/{CONFIG['epochs']}")
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.item() * x.size(0)
            sample_count += x.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = train_loss_sum / max(sample_count, 1)

        val_loss, miou, fg_iou, class_iou = evaluate(
            model, val_loader, device, CONFIG["num_classes"]
        )

        print(
            f"[{model_name}] "
            f"Epoch {epoch + 1:03d} | "
            f"TrainLoss={train_loss:.4f} | "
            f"ValLoss={val_loss:.4f} | "
            f"mIoU={miou:.4f} | "
            f"FG_IoU={fg_iou:.4f} | "
            f"ClassIoU={np.round(class_iou, 4)}"
        )

        if fg_iou > best_fg:
            best_fg = fg_iou
            best_miou = miou
            best_epoch = epoch + 1
            es = 0
            ckpt_path = os.path.join(CONFIG["save_dir"], f"{model_name}_best.pth")
            torch.save(model.state_dict(), ckpt_path)
        else:
            es += 1
            if es >= CONFIG["early_stop_patience"]:
                print(f"Early stopping: {model_name}")
                break

    total_time = time.time() - t0
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    return {
        "model": model_name,
        "fg_iou": best_fg,
        "miou": best_miou,
        "best_epoch": best_epoch,
        "time_sec": total_time,
        "params_M": params_m,
    }


def main():
    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    train_ds = SegDataset(
        CONFIG["train_img_dir"],
        CONFIG["train_mask_dir"],
        CONFIG["img_size"],
        augment=CONFIG["use_augmentation"]
    )
    val_ds = SegDataset(
        CONFIG["val_img_dir"],
        CONFIG["val_mask_dir"],
        CONFIG["img_size"],
        augment=False
    )

    pin_memory = CONFIG["device"].startswith("cuda")

    train_loader = DataLoader(
        train_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=pin_memory,
        drop_last=False,
    )

    print("=" * 60)
    print("Segformer (MiT-B0) 训练")
    print(f"数据增强: {'开启' if CONFIG['use_augmentation'] else '关闭'}")
    print("=" * 60)


    model = smp.Segformer(
        encoder_name="mit_b0",
        encoder_weights="imagenet",
        in_channels=3,
        classes=CONFIG["num_classes"],
    )

    print("\n模型结构:")
    print(model)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    encoder_params = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    decoder_params = sum(p.numel() for p in model.decoder.parameters()) / 1e6
    print(f"\n总参数量:    {total_params:.2f}M")
    print(f"Encoder 参数: {encoder_params:.2f}M")
    print(f"Decoder 参数: {decoder_params:.2f}M")

    result = fit_model(model, "Segformer_MitB0", train_loader, val_loader)

    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"最优 FG IoU: {result['fg_iou']:.4f}")
    print(f"最优 mIoU:   {result['miou']:.4f}")
    print(f"最优 Epoch:  {result['best_epoch']}")
    print(f"训练时间:    {result['time_sec']:.1f}s")
    print(f"模型参数量:  {result['params_M']:.2f}M")
    print("=" * 60)


if __name__ == "__main__":
    main()
