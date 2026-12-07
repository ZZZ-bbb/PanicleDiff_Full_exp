import os
import csv
import time
import warnings
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms.functional as TF

import segmentation_models_pytorch as smp


try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax
except ImportError:
    dcrf = None
    unary_from_softmax = None

warnings.filterwarnings("ignore")


CONFIG = {


    "test_img_dir": r"F:\Rice_seg\public\test\images",


    "test_mask_dir": r"F:\Rice_seg\public\test\masks",


    "weight_root": r"./pseudo_label_smp_results",


    "save_dir": r"./pseudo_label_smp_results_Rice_test_crf_tta",

    "img_size": 512,


    "num_classes": 2,
    "batch_size": 1,
    "num_workers": 0,

    "device": "cuda" if torch.cuda.is_available() else "cpu",


    "use_tta": True,


    "use_dense_crf": True,


    "save_pred_mask": True,


    "crf_iter": 5,

    "crf_sxy_gaussian": 2,
    "crf_compat_gaussian": 2,

    "crf_sxy_bilateral": 50,
    "crf_srgb_bilateral": 5,
    "crf_compat_bilateral": 5,


    "foreground_value": 255,
}


MODEL_CONFIGS = {"Segformer": {"weight_path": os.path.join(CONFIG["weight_root"], "Segformer", "Segformer_best_iou.pth"), "encoder_name": "mit_b0"}}


class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size

        self.img_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

        self.img_names = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith(self.img_exts)
        ])

        self.samples = []
        self.skipped = []

        for img_name in self.img_names:
            img_path = os.path.join(self.img_dir, img_name)
            mask_path = self.find_mask(img_name)

            if os.path.exists(img_path) and mask_path is not None:
                self.samples.append((img_name, img_path, mask_path))
            else:
                self.skipped.append(img_name)

        print("\n========== 测试集检查 ==========")
        print("测试图像目录:", self.img_dir)
        print("测试mask目录:", self.mask_dir)
        print("有效测试样本数:", len(self.samples))
        print("跳过缺失样本数:", len(self.skipped))

        if len(self.skipped) > 0:
            print("前10个跳过样本:")
            for x in self.skipped[:10]:
                print("跳过:", x)

        if len(self.samples) == 0:
            raise RuntimeError("测试集有效样本数为 0，请检查图像和 mask 是否同名。")

        self.color_map = {
            (0, 0, 0): 0,
            (255, 255, 255): 1,
            (34, 139, 34): 1,
            (255, 215, 0): 1,
            (128, 128, 128): 1,
        }

    def __len__(self):
        return len(self.samples)

    def find_mask(self, img_name):
        base = os.path.splitext(img_name)[0]


        for ext in self.img_exts:
            p = os.path.join(self.mask_dir, base + ext)
            if os.path.exists(p):
                return p


        suffixes = [
            "_mask",
            "_masks",
            "_label",
            "_labels",
            "_gt",
            "_GT",
            "_binary",
            "_bw",
            "_seg",
        ]

        for suffix in suffixes:
            for ext in self.img_exts:
                p = os.path.join(self.mask_dir, base + suffix + ext)
                if os.path.exists(p):
                    return p

        return None

    def encode_mask(self, mask):
        pass


        mask_np = np.array(mask)

        if mask_np.ndim == 2:
            return (mask_np > 0).astype(np.uint8)

        if mask_np.ndim == 3:
            encoded = np.zeros(mask_np.shape[:2], dtype=np.uint8)

            for rgb, cls_id in self.color_map.items():
                encoded[(mask_np == rgb).all(axis=-1)] = cls_id

            non_black = np.any(mask_np > 0, axis=-1)
            encoded[non_black] = 1

            return encoded

        raise ValueError("不支持的 mask 格式")

    def __getitem__(self, idx):
        img_name, img_path, mask_path = self.samples[idx]

        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        img = img.resize(
            (self.img_size, self.img_size),
            Image.BILINEAR
        )

        mask = Image.fromarray(self.encode_mask(mask))
        mask = mask.resize(
            (self.img_size, self.img_size),
            Image.NEAREST
        )


        img_rgb_np = np.array(img).astype(np.uint8)

        img_tensor = TF.to_tensor(img)
        img_tensor = TF.normalize(
            img_tensor,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        mask_tensor = torch.as_tensor(
            np.array(mask),
            dtype=torch.long
        )

        return img_tensor, mask_tensor, img_rgb_np, img_name


def build_model(model_name):
    num_classes = CONFIG["num_classes"]

    if model_name == "DeepLabV3Plus":
        model = smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
        )

    elif model_name == "Unet":
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
        )

    elif model_name == "UnetPlusPlus":
        model = smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
        )

    elif model_name == "Segformer":
        model = smp.Segformer(
            encoder_name="mit_b0",
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
        )

    else:
        raise ValueError(f"不支持的模型: {model_name}")

    return model


def load_model(model_name, weight_path, device):
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"权重不存在: {weight_path}")

    model = build_model(model_name)

    checkpoint = torch.load(weight_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    print(f"\n模型加载成功: {model_name}")
    print(f"权重路径: {weight_path}")

    return model


@torch.no_grad()
def tta_predict_proba(model, x, num_classes, device):
    pass


    if not CONFIG["use_tta"]:
        logits = model(x)
        return F.softmax(logits, dim=1)

    def infer(t):
        return F.softmax(model(t), dim=1)

    def rot90(t, k):
        return torch.rot90(t, k, dims=[2, 3])

    b, c, h, w = x.shape

    prob_sum = torch.zeros(
        b,
        num_classes,
        h,
        w,
        device=device
    )

    augments = [
        (False, False, 0),
        (True, False, 0),
        (False, True, 0),
        (True, True, 0),
        (False, False, 1),
        (True, False, 1),
        (False, True, 1),
        (True, True, 1),
    ]

    for hflip, vflip, rot_k in augments:
        t = x.clone()

        if hflip:
            t = torch.flip(t, dims=[3])

        if vflip:
            t = torch.flip(t, dims=[2])

        if rot_k:
            t = rot90(t, rot_k)

        prob = infer(t)

        if rot_k:
            prob = rot90(prob, 4 - rot_k)

        if vflip:
            prob = torch.flip(prob, dims=[2])

        if hflip:
            prob = torch.flip(prob, dims=[3])

        prob_sum += prob

    prob_mean = prob_sum / len(augments)

    return prob_mean


def dense_crf_postprocess(image_rgb, prob, config):
    pass


    if dcrf is None or unary_from_softmax is None:
        raise ImportError(
            "未安装 pydensecrf，请先执行：pip install pydensecrf"
        )

    image_rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    prob = np.ascontiguousarray(prob, dtype=np.float32)

    num_classes, h, w = prob.shape

    crf = dcrf.DenseCRF2D(w, h, num_classes)

    unary = unary_from_softmax(prob)
    unary = np.ascontiguousarray(unary, dtype=np.float32)

    crf.setUnaryEnergy(unary)

    crf.addPairwiseGaussian(
        sxy=config["crf_sxy_gaussian"],
        compat=config["crf_compat_gaussian"]
    )

    crf.addPairwiseBilateral(
        sxy=config["crf_sxy_bilateral"],
        srgb=config["crf_srgb_bilateral"],
        rgbim=image_rgb,
        compat=config["crf_compat_bilateral"]
    )

    q = crf.inference(config["crf_iter"])
    q = np.array(q).reshape((num_classes, h, w))

    pred = np.argmax(q, axis=0).astype(np.uint8)

    return pred


class MetricAccumulator:
    def __init__(self, num_classes):
        self.num_classes = num_classes

        self.tp = np.zeros(num_classes, dtype=np.float64)
        self.fp = np.zeros(num_classes, dtype=np.float64)
        self.fn = np.zeros(num_classes, dtype=np.float64)

        self.total_correct = 0.0
        self.total_pixels = 0.0

    def update(self, pred, gt):
        self.total_correct += (pred == gt).sum()
        self.total_pixels += gt.size

        for c in range(self.num_classes):
            pred_c = pred == c
            gt_c = gt == c

            self.tp[c] += np.logical_and(pred_c, gt_c).sum()
            self.fp[c] += np.logical_and(pred_c, np.logical_not(gt_c)).sum()
            self.fn[c] += np.logical_and(np.logical_not(pred_c), gt_c).sum()

    def compute(self):
        eps = 1e-7

        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)

        oa = self.total_correct / (self.total_pixels + eps)

        results = {}

        for c in range(self.num_classes):
            if c == 0:
                tag = "BG"
            else:
                tag = f"FG_cls{c}"

            results[tag] = {
                "IoU": float(iou[c]),
                "Precision": float(precision[c]),
                "Recall": float(recall[c]),
                "F1": float(f1[c]),
            }

        results["mMean"] = {
            "IoU": float(iou.mean()),
            "Precision": float(precision.mean()),
            "Recall": float(recall.mean()),
            "F1": float(f1.mean()),
        }

        results["OA"] = float(oa)

        return results


def save_pred_mask(pred, save_path):
    pred_img = (pred.astype(np.uint8) * CONFIG["foreground_value"])
    pred_img = Image.fromarray(pred_img)
    pred_img.save(save_path)


@torch.no_grad()
def test_one_model(model_name, weight_path, loader):
    device = CONFIG["device"]
    num_classes = CONFIG["num_classes"]

    model = load_model(model_name, weight_path, device)

    model_save_dir = os.path.join(CONFIG["save_dir"], model_name)
    pred_save_dir = os.path.join(model_save_dir, "pred_masks")

    os.makedirs(model_save_dir, exist_ok=True)

    if CONFIG["save_pred_mask"]:
        os.makedirs(pred_save_dir, exist_ok=True)

    metric = MetricAccumulator(num_classes)


    if device.startswith("cuda"):
        dummy = torch.zeros(
            1,
            3,
            CONFIG["img_size"],
            CONFIG["img_size"],
            device=device
        )

        for _ in range(3):
            _ = model(dummy)

        torch.cuda.synchronize()

    total_time = 0.0
    total_images = 0

    per_image_rows = []

    for x, y, img_rgb, img_names in tqdm(
        loader,
        desc=f"Testing {model_name}"
    ):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if device.startswith("cuda"):
            torch.cuda.synchronize()

        t_start = time.perf_counter()

        prob = tta_predict_proba(
            model=model,
            x=x,
            num_classes=num_classes,
            device=device
        )

        if CONFIG["use_dense_crf"]:
            prob_np = prob.detach().cpu().numpy()
            img_rgb_np = img_rgb.numpy()

            pred_list = []

            for b in range(prob_np.shape[0]):
                pred_b = dense_crf_postprocess(
                    image_rgb=img_rgb_np[b],
                    prob=prob_np[b],
                    config=CONFIG
                )
                pred_list.append(pred_b)

            pred_np = np.stack(pred_list, axis=0).astype(np.uint8)
            pred = torch.from_numpy(pred_np).to(device)

        else:
            pred = torch.argmax(prob, dim=1)
            pred_np = pred.detach().cpu().numpy().astype(np.uint8)

        if device.startswith("cuda"):
            torch.cuda.synchronize()

        t_end = time.perf_counter()

        total_time += t_end - t_start
        total_images += x.size(0)

        gt_np = y.detach().cpu().numpy().astype(np.uint8)

        for b in range(pred_np.shape[0]):
            metric.update(pred_np[b], gt_np[b])

            single_metric = MetricAccumulator(num_classes)
            single_metric.update(pred_np[b], gt_np[b])
            single_result = single_metric.compute()

            fg_result = single_result["FG_cls1"]

            img_name = img_names[b]

            pred_path = ""
            if CONFIG["save_pred_mask"]:
                save_name = os.path.splitext(img_name)[0] + "_pred.png"
                pred_path = os.path.join(pred_save_dir, save_name)
                save_pred_mask(pred_np[b], pred_path)

            per_image_rows.append({
                "image": img_name,
                "FG_IoU": fg_result["IoU"],
                "FG_Precision": fg_result["Precision"],
                "FG_Recall": fg_result["Recall"],
                "FG_F1": fg_result["F1"],
                "pred_path": pred_path,
            })

    fps = total_images / (total_time + 1e-9)
    results = metric.compute()

    oa = results["OA"]
    bg = results["BG"]
    fg = results["FG_cls1"]
    mean = results["mMean"]


    per_image_csv = os.path.join(model_save_dir, "per_image_metrics.csv")
    with open(per_image_csv, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "image",
            "FG_IoU",
            "FG_Precision",
            "FG_Recall",
            "FG_F1",
            "pred_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_image_rows)


    model_csv = os.path.join(model_save_dir, "test_metrics.csv")
    with open(model_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        writer.writerow(["Model", model_name])
        writer.writerow(["Weight", weight_path])
        writer.writerow(["TTA", CONFIG["use_tta"]])
        writer.writerow(["DenseCRF", CONFIG["use_dense_crf"]])
        writer.writerow(["FPS", fps])
        writer.writerow(["OA", oa])
        writer.writerow([])

        writer.writerow(["Class", "IoU", "Precision", "Recall", "F1"])

        writer.writerow([
            "BG",
            bg["IoU"],
            bg["Precision"],
            bg["Recall"],
            bg["F1"],
        ])

        writer.writerow([
            "FG_cls1",
            fg["IoU"],
            fg["Precision"],
            fg["Recall"],
            fg["F1"],
        ])

        writer.writerow([
            "mMean",
            mean["IoU"],
            mean["Precision"],
            mean["Recall"],
            mean["F1"],
        ])

    print("\n" + "=" * 80)
    print(f"模型测试完成: {model_name}")
    print("=" * 80)
    print(f"BG  IoU: {bg['IoU']:.4f} | Precision: {bg['Precision']:.4f} | Recall: {bg['Recall']:.4f} | F1: {bg['F1']:.4f}")
    print(f"FG  IoU: {fg['IoU']:.4f} | Precision: {fg['Precision']:.4f} | Recall: {fg['Recall']:.4f} | F1: {fg['F1']:.4f}")
    print(f"mIoU:     {mean['IoU']:.4f}")
    print(f"mF1:      {mean['F1']:.4f}")
    print(f"OA:       {oa:.4f}")
    print(f"FPS:      {fps:.2f}")
    print(f"结果保存: {model_csv}")

    summary = {
        "model": model_name,
        "weight_path": weight_path,
        "use_tta": CONFIG["use_tta"],
        "use_dense_crf": CONFIG["use_dense_crf"],

        "BG_IoU": bg["IoU"],
        "BG_Precision": bg["Precision"],
        "BG_Recall": bg["Recall"],
        "BG_F1": bg["F1"],

        "FG_IoU": fg["IoU"],
        "FG_Precision": fg["Precision"],
        "FG_Recall": fg["Recall"],
        "FG_F1": fg["F1"],

        "mIoU": mean["IoU"],
        "mPrecision": mean["Precision"],
        "mRecall": mean["Recall"],
        "mF1": mean["F1"],

        "OA": oa,
        "FPS": fps,
        "total_images": total_images,
        "total_time": total_time,
    }

    del model

    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return summary


def main():
    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    print("当前设备:", CONFIG["device"])
    print("TTA:", CONFIG["use_tta"])
    print("DenseCRF:", CONFIG["use_dense_crf"])

    if CONFIG["use_dense_crf"] and (dcrf is None or unary_from_softmax is None):
        raise ImportError(
            "CONFIG['use_dense_crf']=True，但未安装 pydensecrf。\n"
            "请先执行：pip install pydensecrf\n"
            "如果安装失败，可先把 CONFIG['use_dense_crf'] 改为 False。"
        )

    dataset = SegDataset(
        img_dir=CONFIG["test_img_dir"],
        mask_dir=CONFIG["test_mask_dir"],
        img_size=CONFIG["img_size"]
    )

    loader = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=CONFIG["device"].startswith("cuda"),
        drop_last=False,
    )

    all_summaries = []

    for model_name, info in MODEL_CONFIGS.items():
        weight_path = info["weight_path"]

        if not os.path.exists(weight_path):
            print("\n" + "=" * 80)
            print(f"跳过模型: {model_name}")
            print(f"原因: 权重不存在 -> {weight_path}")
            print("=" * 80)
            continue

        summary = test_one_model(
            model_name=model_name,
            weight_path=weight_path,
            loader=loader
        )

        all_summaries.append(summary)


    summary_csv = os.path.join(CONFIG["save_dir"], "all_models_summary.csv")

    fieldnames = [
        "model",
        "weight_path",
        "use_tta",
        "use_dense_crf",

        "BG_IoU",
        "BG_Precision",
        "BG_Recall",
        "BG_F1",

        "FG_IoU",
        "FG_Precision",
        "FG_Recall",
        "FG_F1",

        "mIoU",
        "mPrecision",
        "mRecall",
        "mF1",

        "OA",
        "FPS",
        "total_images",
        "total_time",
    ]

    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for item in all_summaries:
            writer.writerow(item)

    print("\n" + "=" * 100)
    print("SegFormer 测试汇总")
    print("=" * 100)

    print(
        f"{'Model':<18}"
        f"{'FG_IoU':>10}"
        f"{'FG_P':>10}"
        f"{'FG_R':>10}"
        f"{'FG_F1':>10}"
        f"{'mIoU':>10}"
        f"{'mF1':>10}"
        f"{'OA':>10}"
        f"{'FPS':>10}"
    )

    print("-" * 100)

    for r in all_summaries:
        print(
            f"{r['model']:<18}"
            f"{r['FG_IoU']:>10.4f}"
            f"{r['FG_Precision']:>10.4f}"
            f"{r['FG_Recall']:>10.4f}"
            f"{r['FG_F1']:>10.4f}"
            f"{r['mIoU']:>10.4f}"
            f"{r['mF1']:>10.4f}"
            f"{r['OA']:>10.4f}"
            f"{r['FPS']:>10.2f}"
        )

    print("=" * 100)
    print(f"SegFormer 汇总结果已保存到: {summary_csv}")


if __name__ == "__main__":
    main()
