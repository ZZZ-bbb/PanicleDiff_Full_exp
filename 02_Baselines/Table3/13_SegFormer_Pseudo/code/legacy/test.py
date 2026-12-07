import os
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


    "val_img_dir":  r"F:\Rice_seg\UAV\data_12m_test\images",
    "val_mask_dir": r"F:\Rice_seg\UAV\data_12m_test\masks",

    "img_size":     256,
    "num_classes":  2,
    "batch_size":   1,
    "device":       "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers":  0,
    "save_dir":     "./segformer_mitb0_UAV_FULLSV",
    "ckpt_name":    "Segformer_MitB0_best.pth",


    "use_tta":      True,


    "use_dense_crf": False,


    "crf_iter": 5,


    "crf_sxy_gaussian": 2,
    "crf_compat_gaussian": 2,


    "crf_sxy_bilateral": 50,
    "crf_srgb_bilateral": 5,
    "crf_compat_bilateral": 5,
}


class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size

        self.img_names = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ])

        self.color_map = {
            (0,   0,   0):   0,
            (34,  139, 34):  1,
            (255, 215, 0):   1,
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

        raise FileNotFoundError(f"Mask not found for: {img_name}")

    def encode_mask(self, mask_rgb):
        mask = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)

        for rgb, cls_id in self.color_map.items():
            mask[(mask_rgb == rgb).all(axis=-1)] = cls_id

        return mask

    def __getitem__(self, idx):
        name = self.img_names[idx]

        img = Image.open(os.path.join(self.img_dir, name)).convert("RGB")

        mask_rgb = np.array(
            Image.open(self.find_mask(name)).convert("RGB")
        )

        mask = self.encode_mask(mask_rgb)

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)

        mask = Image.fromarray(mask).resize(
            (self.img_size, self.img_size),
            Image.NEAREST
        )


        img_rgb_np = np.array(img).astype(np.uint8)

        img_tensor = TF.normalize(
            TF.to_tensor(img),
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )

        mask_tensor = torch.as_tensor(
            np.array(mask),
            dtype=torch.long
        )

        return img_tensor, mask_tensor, img_rgb_np


def tta_predict_proba(model, x, num_classes, device):
    pass


    def _infer(t):
        with torch.no_grad():
            return F.softmax(model(t), dim=1)

    def _rot90(t, k):
        return torch.rot90(t, k, dims=[2, 3])

    B, C, H, W = x.shape
    prob_sum = torch.zeros(
        B,
        num_classes,
        H,
        W,
        device=device
    )

    augments = [
        (False, False, 0),
        (True,  False, 0),
        (False, True,  0),
        (True,  True,  0),
        (False, False, 1),
        (True,  False, 1),
        (False, True,  1),
        (True,  True,  1),
    ]

    for hflip, vflip, rot_k in augments:
        t = x.clone()


        if hflip:
            t = torch.flip(t, dims=[3])
        if vflip:
            t = torch.flip(t, dims=[2])
        if rot_k:
            t = _rot90(t, rot_k)

        prob = _infer(t)


        if rot_k:
            prob = _rot90(prob, 4 - rot_k)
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
    pass


    def __init__(self, num_classes):
        self.num_classes = num_classes

        self.tp = np.zeros(num_classes, dtype=np.float64)
        self.fp = np.zeros(num_classes, dtype=np.float64)
        self.fn = np.zeros(num_classes, dtype=np.float64)


        self.total_correct = 0.0
        self.total_pixels = 0.0

    def update(self, pred: np.ndarray, gt: np.ndarray):
        pass


        self.total_correct += (pred == gt).sum()
        self.total_pixels += gt.size

        for c in range(self.num_classes):
            pred_c = (pred == c)
            gt_c = (gt == c)

            self.tp[c] += (pred_c & gt_c).sum()
            self.fp[c] += (pred_c & ~gt_c).sum()
            self.fn[c] += (~pred_c & gt_c).sum()

    def compute(self):
        eps = 1e-6

        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)


        oa = self.total_correct / (self.total_pixels + eps)

        results = {}

        for c in range(self.num_classes):
            tag = "BG" if c == 0 else f"FG(cls{c})"

            results[tag] = {
                "IoU": iou[c],
                "Precision": precision[c],
                "Recall": recall[c],
                "F1": f1[c],
            }

        results["mMean"] = {
            "IoU": iou.mean(),
            "Precision": precision.mean(),
            "Recall": recall.mean(),
            "F1": f1.mean(),
        }

        results["OA"] = oa

        return results


@torch.no_grad()
def test():
    device = CONFIG["device"]
    num_classes = CONFIG["num_classes"]
    use_tta = CONFIG["use_tta"]
    use_dense_crf = CONFIG["use_dense_crf"]


    if use_dense_crf and (dcrf is None or unary_from_softmax is None):
        raise ImportError(
            "CONFIG['use_dense_crf']=True，但未安装 pydensecrf。\n"
            "请先执行：pip install pydensecrf"
        )


    model = smp.Segformer(
        encoder_name="mit_b0",
        encoder_weights=None,
        in_channels=3,
        classes=num_classes,
    )

    ckpt_path = os.path.join(
        CONFIG["save_dir"],
        CONFIG["ckpt_name"]
    )

    model.load_state_dict(
        torch.load(ckpt_path, map_location=device)
    )

    model = model.to(device)
    model.eval()

    print(f"✅ 模型权重加载成功: {ckpt_path}")
    print(f"   TTA: {'开启' if use_tta else '关闭'}")
    print(f"   DenseCRF: {'开启' if use_dense_crf else '关闭'}")

    if use_dense_crf:
        print(
            f"   CRF参数: iter={CONFIG['crf_iter']}, "
            f"sxy_gaussian={CONFIG['crf_sxy_gaussian']}, "
            f"compat_gaussian={CONFIG['crf_compat_gaussian']}, "
            f"sxy_bilateral={CONFIG['crf_sxy_bilateral']}, "
            f"srgb_bilateral={CONFIG['crf_srgb_bilateral']}, "
            f"compat_bilateral={CONFIG['crf_compat_bilateral']}"
        )

    print()


    dataset = SegDataset(
        CONFIG["val_img_dir"],
        CONFIG["val_mask_dir"],
        CONFIG["img_size"],
    )

    loader = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=device.startswith("cuda"),
        drop_last=False,
    )

    metric = MetricAccumulator(num_classes)


    dummy = torch.zeros(
        1,
        3,
        CONFIG["img_size"],
        CONFIG["img_size"],
        device=device
    )

    for _ in range(3):
        _ = model(dummy)

    if device.startswith("cuda"):
        torch.cuda.synchronize()


    total_time = 0.0
    total_images = 0

    for x, y, img_rgb in tqdm(loader, desc="Testing"):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if device.startswith("cuda"):
            torch.cuda.synchronize()

        t_start = time.perf_counter()


        if use_tta:
            prob = tta_predict_proba(
                model,
                x,
                num_classes,
                device
            )
        else:
            logits = model(x)
            prob = F.softmax(logits, dim=1)


        if use_dense_crf:
            prob_np = prob.detach().cpu().numpy()
            img_rgb_np = img_rgb.numpy()

            pred_list = []

            for b in range(prob_np.shape[0]):
                crf_pred = dense_crf_postprocess(
                    image_rgb=img_rgb_np[b],
                    prob=prob_np[b],
                    config=CONFIG
                )
                pred_list.append(crf_pred)

            pred_np = np.stack(pred_list, axis=0).astype(np.uint8)
            pred = torch.from_numpy(pred_np).to(device)

        else:
            pred = torch.argmax(prob, dim=1)

        if device.startswith("cuda"):
            torch.cuda.synchronize()

        t_end = time.perf_counter()

        total_time += (t_end - t_start)
        total_images += x.size(0)


        pred_np = pred.detach().cpu().numpy().astype(np.uint8)
        gt_np = y.detach().cpu().numpy().astype(np.uint8)

        for b in range(pred_np.shape[0]):
            metric.update(pred_np[b], gt_np[b])


    fps = total_images / (total_time + 1e-9)
    results = metric.compute()

    oa = results.pop("OA")

    print("\n" + "=" * 65)
    print(f"{'测试结果':^65}")
    print("=" * 65)
    print(
        f"{'类别':<12}"
        f"{'IoU':>10}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
    )
    print("-" * 65)

    for tag, v in results.items():
        print(
            f"{tag:<12}"
            f"{v['IoU']:>10.4f}"
            f"{v['Precision']:>12.4f}"
            f"{v['Recall']:>10.4f}"
            f"{v['F1']:>10.4f}"
        )

    print("-" * 65)
    print(f"{'OA':<12}{oa:>10.4f}")
    print(f"\n{'FPS':<12}{fps:>10.2f}  （共 {total_images} 张，耗时 {total_time:.2f}s）")
    print("=" * 65)


    csv_path = os.path.join(CONFIG["save_dir"], "test_metrics.csv")

    with open(csv_path, "w") as f:
        f.write("Class,IoU,Precision,Recall,F1\n")

        for tag, v in results.items():
            f.write(
                f"{tag},"
                f"{v['IoU']:.6f},"
                f"{v['Precision']:.6f},"
                f"{v['Recall']:.6f},"
                f"{v['F1']:.6f}\n"
            )


        f.write(f"OA,{oa:.6f},,,\n")


        f.write(f"FPS,{fps:.4f},,,\n")
        f.write(f"TTA,{int(use_tta)},,,\n")
        f.write(f"DenseCRF,{int(use_dense_crf)},,,\n")

        if use_dense_crf:
            f.write(f"crf_iter,{CONFIG['crf_iter']},,,\n")
            f.write(f"crf_sxy_gaussian,{CONFIG['crf_sxy_gaussian']},,,\n")
            f.write(f"crf_compat_gaussian,{CONFIG['crf_compat_gaussian']},,,\n")
            f.write(f"crf_sxy_bilateral,{CONFIG['crf_sxy_bilateral']},,,\n")
            f.write(f"crf_srgb_bilateral,{CONFIG['crf_srgb_bilateral']},,,\n")
            f.write(f"crf_compat_bilateral,{CONFIG['crf_compat_bilateral']},,,\n")

    print(f"\n📄 指标已保存至: {csv_path}")


if __name__ == "__main__":
    test()
