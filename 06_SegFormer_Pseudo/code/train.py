import os
import csv
import time
import random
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


    "train_pseudo_mask_dir": r"F:\SAM2_CLIP\pythonProject1\Final\data\UAV\train\GMM_TTA_Fused_white_filter_bw",


    "test_img_dir": r"F:\Rice_seg\UAV\data_12m_test\images",


    "test_mask_dir": r"F:\Rice_seg\UAV\data_12m_test\masks",

    "img_size": 256,
    "num_classes": 2,

    "batch_size": 4,
    "lr": 1e-4,
    "epochs": 50,
    "num_workers": 0,

    "use_augmentation": True,
    "mix_precision": True,

    "device": "cuda" if torch.cuda.is_available() else "cpu",

    "save_dir": "./pseudo_label_smp_results_UAV",
    "seed": 42,
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(CONFIG["seed"])


class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size=512, augment=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment = augment

        self.img_names = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
        ])


        self.color_map = {
            (0, 0, 0): 0,
            (255, 255, 255): 1,
            (34, 139, 34): 1,
            (255, 215, 0): 1,
            (128, 128, 128): 1,
        }

    def __len__(self):
        return len(self.img_names)

    def find_mask(self, img_name):
        base = os.path.splitext(img_name)[0]
        for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            path = os.path.join(self.mask_dir, base + ext)
            if os.path.exists(path):
                return path

        raise FileNotFoundError(f"找不到图像 {img_name} 对应的 mask")

    def encode_mask(self, mask):
        pass


        mask_np = np.array(mask)

        if mask_np.ndim == 2:
            mask_np = (mask_np > 0).astype(np.uint8)
            return mask_np

        if mask_np.ndim == 3:
            encoded = np.zeros(mask_np.shape[:2], dtype=np.uint8)

            for rgb, cls_id in self.color_map.items():
                encoded[(mask_np == rgb).all(axis=-1)] = cls_id


            unknown = encoded == 0
            non_black = np.any(mask_np > 0, axis=-1)
            encoded[unknown & non_black] = 1

            return encoded

        raise ValueError("不支持的 mask 格式")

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
        img_name = self.img_names[idx]

        img_path = os.path.join(self.img_dir, img_name)
        mask_path = self.find_mask(img_name)

        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        mask = Image.fromarray(self.encode_mask(mask))

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        if self.augment:
            img, mask = self.apply_augmentation(img, mask)

        img = TF.to_tensor(img)
        img = TF.normalize(
            img,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        mask = torch.as_tensor(np.array(mask), dtype=torch.long)

        return img, mask


class DiceCELoss(nn.Module):
    def __init__(self, num_classes=2, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        ce_loss = self.ce(logits, target)

        probs = F.softmax(logits, dim=1)
        target_onehot = F.one_hot(
            target,
            num_classes=self.num_classes
        ).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * target_onehot, dims)
        cardinality = torch.sum(probs + target_onehot, dims)

        dice_loss = 1.0 - torch.mean(
            (2.0 * intersection + 1e-6) / (cardinality + 1e-6)
        )

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    tp = 0
    fp = 0
    fn = 0
    tn = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        preds = torch.argmax(logits, dim=1)

        preds_fg = preds == 1
        masks_fg = masks == 1

        tp += torch.sum(preds_fg & masks_fg).item()
        fp += torch.sum(preds_fg & ~masks_fg).item()
        fn += torch.sum(~preds_fg & masks_fg).item()
        tn += torch.sum(~preds_fg & ~masks_fg).item()

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

    eps = 1e-7

    iou = tp / (tp + fp + fn + eps)
    recall = tp / (tp + fn + eps)
    precision = tp / (tp + fp + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)

    avg_loss = total_loss / max(total_samples, 1)

    return {
        "loss": avg_loss,
        "iou": iou,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def build_model(model_name):
    num_classes = CONFIG["num_classes"]

    if model_name == "DeepLabV3Plus":
        model = smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )

    elif model_name == "Unet":
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )

    elif model_name == "UnetPlusPlus":
        model = smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )

    elif model_name == "Segformer":
        model = smp.Segformer(
            encoder_name="mit_b0",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )

    else:
        raise ValueError(f"不支持的模型：{model_name}")

    return model


def train_one_model(model_name, train_loader, test_loader):
    print("\n" + "=" * 80)
    print(f"开始训练模型：{model_name}")
    print("=" * 80)

    device = CONFIG["device"]
    model = build_model(model_name).to(device)

    criterion = DiceCELoss(num_classes=CONFIG["num_classes"])
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CONFIG["lr"],
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=CONFIG["epochs"]
    )

    use_amp = CONFIG["mix_precision"] and device.startswith("cuda")
    scaler = GradScaler(enabled=use_amp)

    model_save_dir = os.path.join(CONFIG["save_dir"], model_name)
    os.makedirs(model_save_dir, exist_ok=True)

    best_iou = -1.0

    best_info = {
        "model": model_name,
        "best_epoch": 0,
        "best_iou": 0,
        "best_recall": 0,
        "best_precision": 0,
        "best_f1": 0,
        "best_loss": 0,
        "weight_path": "",
    }

    start_time = time.time()

    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()

        train_loss_sum = 0.0
        train_samples = 0

        pbar = tqdm(
            train_loader,
            desc=f"{model_name} Epoch [{epoch}/{CONFIG['epochs']}]"
        )

        for images, masks in pbar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.item() * images.size(0)
            train_samples += images.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        train_loss = train_loss_sum / max(train_samples, 1)

        metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device
        )

        print(
            f"[{model_name}] "
            f"Epoch {epoch:03d} | "
            f"TrainLoss: {train_loss:.4f} | "
            f"TestLoss: {metrics['loss']:.4f} | "
            f"IoU: {metrics['iou']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"F1: {metrics['f1']:.4f}"
        )


        if metrics["iou"] > best_iou:
            best_iou = metrics["iou"]

            weight_path = os.path.join(
                model_save_dir,
                f"{model_name}_best_iou.pth"
            )

            torch.save(
                {
                    "model_name": model_name,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "iou": metrics["iou"],
                    "recall": metrics["recall"],
                    "precision": metrics["precision"],
                    "f1": metrics["f1"],
                    "config": CONFIG,
                },
                weight_path
            )

            best_info = {
                "model": model_name,
                "best_epoch": epoch,
                "best_iou": metrics["iou"],
                "best_recall": metrics["recall"],
                "best_precision": metrics["precision"],
                "best_f1": metrics["f1"],
                "best_loss": metrics["loss"],
                "weight_path": weight_path,
            }

            print(f"保存最优权重：{weight_path}")

    total_time = time.time() - start_time
    best_info["time_sec"] = total_time

    print("\n训练完成：", model_name)
    print(f"Best Epoch: {best_info['best_epoch']}")
    print(f"Best IoU: {best_info['best_iou']:.4f}")
    print(f"Best Recall: {best_info['best_recall']:.4f}")
    print(f"Best Precision: {best_info['best_precision']:.4f}")
    print(f"Best F1: {best_info['best_f1']:.4f}")
    print(f"Weight: {best_info['weight_path']}")

    return best_info


def save_results_csv(results):
    csv_path = os.path.join(CONFIG["save_dir"], "results.csv")

    fieldnames = [
        "model",
        "best_epoch",
        "best_iou",
        "best_recall",
        "best_precision",
        "best_f1",
        "best_loss",
        "time_sec",
        "weight_path",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for item in results:
            writer.writerow(item)

    print(f"\n所有模型结果已保存到：{csv_path}")


def main():
    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    print("当前设备：", CONFIG["device"])

    train_dataset = SegDataset(
        img_dir=CONFIG["train_img_dir"],
        mask_dir=CONFIG["train_pseudo_mask_dir"],
        img_size=CONFIG["img_size"],
        augment=CONFIG["use_augmentation"]
    )

    test_dataset = SegDataset(
        img_dir=CONFIG["test_img_dir"],
        mask_dir=CONFIG["test_mask_dir"],
        img_size=CONFIG["img_size"],
        augment=False
    )

    pin_memory = CONFIG["device"].startswith("cuda")

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        pin_memory=pin_memory,
        drop_last=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=pin_memory,
        drop_last=False,
    )

    model_list = ["Segformer"]

    all_results = []

    for model_name in model_list:
        result = train_one_model(
            model_name=model_name,
            train_loader=train_loader,
            test_loader=test_loader
        )
        all_results.append(result)

    save_results_csv(all_results)

    print("\n" + "=" * 80)
    print("全部模型训练完成")
    print("=" * 80)

    for r in all_results:
        print(
            f"{r['model']} | "
            f"Epoch: {r['best_epoch']} | "
            f"IoU: {r['best_iou']:.4f} | "
            f"Recall: {r['best_recall']:.4f} | "
            f"Precision: {r['best_precision']:.4f} | "
            f"F1: {r['best_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
