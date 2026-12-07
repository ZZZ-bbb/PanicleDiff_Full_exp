import os
import random
import warnings
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import time
import gc
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

import segmentation_models_pytorch as smp

try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax
    CRF_AVAILABLE = True
except ImportError:
    CRF_AVAILABLE = False
    print("⚠️ 未检测到 pydensecrf 库，CRF 功能将无法使用。")

warnings.filterwarnings("ignore")


CONFIG = {
    "val_img_dir": r"F:\Rice_seg\UAV\data_12m_test\images",
    "val_mask_dir": r"F:\Rice_seg\UAV\data_12m_test\masks",


    "img_size":     448,
    "num_classes":  2,

    "dino_backbone": "dinov2_vits14",
    "device":        "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers":   0,
    "batch_size":    4,

    "dino_ckpts": {
        "SegFormer": r"F:\SAM2_CLIP\pythonProject1\Final\伪标签训练_不同分割头\dinov2_decoder_compare_no_aug_UAV\SegFormer_best.pth",
    },

    "mit_ckpt": r"F:\SAM2_CLIP\pythonProject1\Final\MitB0_Segformer\segformer_mitb0_Rice\Segformer_MitB0_best.pth",

    "alphas": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],

    "save_dir": "./fusion_dinov2_segformer_vs_mitb0_segformer",

    "seed": 42,


    "use_tta": True,
    "use_crf": False,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(CONFIG["seed"])


_DINO_CACHE = {}

def get_dino_from_cache(model_name):
    if model_name not in _DINO_CACHE:
        print(f"[torch.hub] loading {model_name} ...")
        _DINO_CACHE[model_name] = torch.hub.load(
            "facebookresearch/dinov2",
            model_name,
            trust_repo=True
        ).cpu().eval()
    return copy.deepcopy(_DINO_CACHE[model_name])


class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size):
        self.img_dir   = img_dir
        self.mask_dir  = mask_dir
        self.img_size  = img_size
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
        raise FileNotFoundError(f"Mask not found for image: {img_name}")

    def encode_mask(self, mask_rgb):
        mask = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)
        for rgb, cls_id in self.color_map.items():
            mask[(mask_rgb == rgb).all(axis=-1)] = cls_id
        return mask

    def __getitem__(self, idx):
        name     = self.img_names[idx]
        img      = Image.open(os.path.join(self.img_dir, name)).convert("RGB")
        mask_rgb = np.array(Image.open(self.find_mask(name)).convert("RGB"))
        mask     = Image.fromarray(self.encode_mask(mask_rgb))

        img_pil  = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask     = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        img_rgb_np  = np.array(img_pil)
        img_tensor  = TF.normalize(
            TF.to_tensor(img_pil),
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
        mask_tensor = torch.as_tensor(np.array(mask), dtype=torch.long)
        return img_tensor, mask_tensor, img_rgb_np, name


def forward_with_tta(model, x, use_tta=True):
    pass


    if not use_tta:
        return model(x)


    logits = model(x)

    logits = logits + torch.flip(model(torch.flip(x, dims=[3])), dims=[3])

    logits = logits + torch.flip(model(torch.flip(x, dims=[2])), dims=[2])

    logits = logits + torch.flip(model(torch.flip(x, dims=[2, 3])), dims=[2, 3])
    return logits / 4.0


def apply_crf(orig_img_np, prob_map_np):
    if not CRF_AVAILABLE:
        return np.argmax(prob_map_np, axis=0)

    C, H, W = prob_map_np.shape
    prob_map_np = np.clip(prob_map_np, 1e-5, 1.0)
    d = dcrf.DenseCRF2D(W, H, C)
    U = unary_from_softmax(prob_map_np)
    d.setUnaryEnergy(U)
    d.addPairwiseGaussian(sxy=(3, 3), compat=1,
                          kernel=dcrf.DIAG_KERNEL,
                          normalization=dcrf.NORMALIZE_SYMMETRIC)
    d.addPairwiseBilateral(sxy=(30, 30), srgb=(15, 15, 15),
                           rgbim=orig_img_np, compat=3,
                           kernel=dcrf.DIAG_KERNEL,
                           normalization=dcrf.NORMALIZE_SYMMETRIC)
    Q   = d.inference(3)
    res = np.argmax(Q, axis=0).reshape((H, W))
    return res


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, d=1):
        super().__init__()
        if p is None:
            p = ((k - 1) // 2) * d
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.block(x)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.block = nn.Sequential(
            ConvBNAct(in_ch, mid_ch, k=3),
            ConvBNAct(mid_ch, out_ch, k=3),
        )
    def forward(self, x): return self.block(x)


def up_to(x, ref):
    return F.interpolate(x, size=ref.shape[2:], mode="bilinear", align_corners=False)


class DINOv2PyramidBackbone(nn.Module):
    def __init__(self, model_name="dinov2_vits14", freeze=True,
                 out_channels=(128, 256, 384, 512)):
        super().__init__()
        self.dino      = get_dino_from_cache(model_name)
        self.freeze    = freeze
        if freeze:
            for p in self.dino.parameters():
                p.requires_grad = False

        embed_dims = {
            "dinov2_vits14": 384, "dinov2_vitb14": 768,
            "dinov2_vitl14": 1024, "dinov2_vitg14": 1536,
        }
        self.embed_dim  = embed_dims[model_name]
        self.patch_size = 14
        self.out_channels = list(out_channels)

        self.layer_ids = (
            [2, 5, 8, 11]  if model_name in ["dinov2_vits14", "dinov2_vitb14"] else
            [5, 11, 17, 23] if model_name == "dinov2_vitl14" else
            [9, 19, 29, 39]
        )

        c1, c2, c3, c4 = out_channels
        self.proj1  = ConvBNAct(self.embed_dim, c1, k=1, p=0)
        self.proj2  = ConvBNAct(self.embed_dim, c2, k=1, p=0)
        self.proj3  = ConvBNAct(self.embed_dim, c3, k=1, p=0)
        self.proj4  = ConvBNAct(self.embed_dim, c4, k=1, p=0)
        self.down2  = ConvBNAct(c2, c2, k=3, s=2)
        self.down3  = nn.Sequential(ConvBNAct(c3, c3, k=3, s=2), ConvBNAct(c3, c3, k=3, s=2))
        self.down4  = nn.Sequential(
            ConvBNAct(c4, c4, k=3, s=2),
            ConvBNAct(c4, c4, k=3, s=2),
            ConvBNAct(c4, c4, k=3, s=2),
        )

    def _to_feature_map(self, x, B, H, W):
        if x.dim() == 4: return x
        Hp, Wp = H // self.patch_size, W // self.patch_size
        return x.permute(0, 2, 1).reshape(B, self.embed_dim, Hp, Wp)

    def forward(self, x):
        B, _, H, W = x.shape
        outs  = self.dino.get_intermediate_layers(x, n=self.layer_ids, return_class_token=False)
        outs  = [o[0] if isinstance(o, tuple) else o for o in outs]
        feats = [self._to_feature_map(o, B, H, W) for o in outs]
        x1, x2, x3, x4 = feats
        return [
            self.proj1(x1),
            self.down2(self.proj2(x2)),
            self.down3(self.proj3(x3)),
            self.down4(self.proj4(x4)),
        ]


class SegFormerDecoder(nn.Module):
    def __init__(self, channels, embed_dim=256):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.proj1 = ConvBNAct(c1, embed_dim, k=1, p=0)
        self.proj2 = ConvBNAct(c2, embed_dim, k=1, p=0)
        self.proj3 = ConvBNAct(c3, embed_dim, k=1, p=0)
        self.proj4 = ConvBNAct(c4, embed_dim, k=1, p=0)
        self.fuse  = DoubleConv(embed_dim * 4, 128)
        self.out_channels = 128

    def forward(self, feats):
        f1, f2, f3, f4 = feats
        p1 = self.proj1(f1)
        p2 = up_to(self.proj2(f2), f1)
        p3 = up_to(self.proj3(f3), f1)
        p4 = up_to(self.proj4(f4), f1)
        return self.fuse(torch.cat([p1, p2, p3, p4], dim=1))


class DINOCompareModel(nn.Module):
    def __init__(self, decoder_name, num_classes,
                 dino_name="dinov2_vits14", freeze_dino=True):
        super().__init__()
        self.freeze_dino = freeze_dino
        self.backbone    = DINOv2PyramidBackbone(dino_name, freeze=freeze_dino,
                                                  out_channels=(128, 256, 384, 512))
        channels = self.backbone.out_channels

        if decoder_name.lower() == "segformer":
            self.decoder = SegFormerDecoder(channels)
        else:
            raise ValueError(f"Unsupported decoder: {decoder_name}")

        self.seg_head = nn.Conv2d(self.decoder.out_channels, num_classes, kernel_size=1)

    def forward(self, x):
        feats   = self.backbone(x)
        x_dec   = self.decoder(feats)
        logits  = self.seg_head(x_dec)
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_dino:
            self.backbone.dino.eval()
        return self


def load_ckpt(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    new_ckpt = {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt.items()}
    msg = model.load_state_dict(new_ckpt, strict=True)
    print(f"✅ Loaded: {ckpt_path}\n   {msg}")


def calculate_metrics_from_hist(hist, num_classes, eps=1e-6):
    TP = hist.diag()
    FP = hist.sum(dim=0) - TP
    FN = hist.sum(dim=1) - TP

    iou       = TP / (TP + FP + FN + eps)
    precision = TP / (TP + FP + eps)
    recall    = TP / (TP + FN + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)

    fg = 1 if num_classes > 1 else 0
    return {
        "miou":         iou.mean().item(),
        "fg_iou":       iou[fg].item(),
        "bg_iou":       iou[0].item() if num_classes > 1 else float("nan"),
        "fg_precision": precision[fg].item(),
        "fg_recall":    recall[fg].item(),
        "fg_f1":        f1[fg].item(),
        "class_iou":    iou.detach().cpu().numpy(),
    }


@torch.no_grad()
def evaluate_single(model, loader, device, num_classes, name="model"):
    model.eval()
    hist  = torch.zeros((num_classes, num_classes), dtype=torch.float64, device=device)
    t_inf = 0.0
    n_img = 0

    for x, y, img_rgb, _ in tqdm(loader, desc=f"Eval {name}"):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if device.startswith("cuda"): torch.cuda.synchronize()
        t0 = time.perf_counter()


        logits = forward_with_tta(model, x, CONFIG["use_tta"])
        probs  = F.softmax(logits, dim=1)

        if CONFIG["use_crf"] and CRF_AVAILABLE:
            probs_np   = probs.cpu().numpy()
            img_rgb_np = img_rgb.numpy()
            pred = torch.stack([
                torch.tensor(apply_crf(img_rgb_np[b], probs_np[b]), device=device)
                for b in range(x.size(0))
            ])
        else:
            pred = torch.argmax(probs, dim=1)

        if device.startswith("cuda"): torch.cuda.synchronize()
        t_inf += time.perf_counter() - t0
        n_img += x.size(0)

        mask  = (y >= 0) & (y < num_classes)
        label = num_classes * y[mask].long() + pred[mask].long()
        hist += torch.bincount(label, minlength=num_classes ** 2).reshape(num_classes, num_classes)

    m = calculate_metrics_from_hist(hist, num_classes)
    m["name"] = name
    m["fps"]  = n_img / (t_inf + 1e-9)
    return m


@torch.no_grad()
def evaluate_fusion(dino_model, mit_model, loader, device, num_classes, alpha=0.5):
    dino_model.eval()
    mit_model.eval()

    hist  = torch.zeros((num_classes, num_classes), dtype=torch.float64, device=device)
    t_inf = 0.0
    n_img = 0

    for x, y, img_rgb, _ in tqdm(loader, desc=f"Fusion α={alpha:.2f}", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if device.startswith("cuda"): torch.cuda.synchronize()
        t0 = time.perf_counter()


        prob_dino = F.softmax(forward_with_tta(dino_model, x, CONFIG["use_tta"]), dim=1)
        prob_mit  = F.softmax(forward_with_tta(mit_model,  x, CONFIG["use_tta"]), dim=1)
        prob_fuse = alpha * prob_dino + (1.0 - alpha) * prob_mit

        if CONFIG["use_crf"] and CRF_AVAILABLE:
            probs_np   = prob_fuse.cpu().numpy()
            img_rgb_np = img_rgb.numpy()
            pred = torch.stack([
                torch.tensor(apply_crf(img_rgb_np[b], probs_np[b]), device=device)
                for b in range(x.size(0))
            ])
        else:
            pred = torch.argmax(prob_fuse, dim=1)

        if device.startswith("cuda"): torch.cuda.synchronize()
        t_inf += time.perf_counter() - t0
        n_img += x.size(0)

        mask  = (y >= 0) & (y < num_classes)
        label = num_classes * y[mask].long() + pred[mask].long()
        hist += torch.bincount(label, minlength=num_classes ** 2).reshape(num_classes, num_classes)

    m = calculate_metrics_from_hist(hist, num_classes)
    m["alpha"] = alpha
    m["fps"]   = n_img / (t_inf + 1e-9)
    return m


def main():
    os.makedirs(CONFIG["save_dir"], exist_ok=True)
    device = CONFIG["device"]
    assert CONFIG["img_size"] % 14 == 0, "img_size 必须能被14整除"

    print("=" * 60)
    print("🚀 DINOv2+SegFormer  vs  MiT-B0+SegFormer  融合测试（全程 TTA）")
    print(f"   TTA : {'开启 (4路翻转增强)' if CONFIG['use_tta'] else '关闭'}")
    print(f"   CRF : {'开启' if CONFIG['use_crf'] else '关闭'}")
    print("=" * 60)

    val_ds = SegDataset(CONFIG["val_img_dir"], CONFIG["val_mask_dir"], CONFIG["img_size"])
    val_loader = DataLoader(
        val_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=device.startswith("cuda"),
        drop_last=False,
    )


    print("\n[1] 构建 MiT-B0 + SegFormer (SMP)")
    mit_model = smp.Segformer(
        encoder_name="mit_b0",
        encoder_weights=None,
        in_channels=3,
        classes=CONFIG["num_classes"],
    ).to(device)
    load_ckpt(mit_model, CONFIG["mit_ckpt"], device)

    mit_params_M = sum(p.numel() for p in mit_model.parameters()) / 1e6
    print(f"   参数量: {mit_params_M:.2f}M")

    print("\n[2] 评估 MiT-B0 + SegFormer 单模型（TTA）")
    res_mit = evaluate_single(mit_model, val_loader, device,
                               CONFIG["num_classes"], "MiT-B0+SegFormer(SMP)+TTA")
    print(
        f"   mIoU={res_mit['miou']:.4f} | FG_IoU={res_mit['fg_iou']:.4f} | "
        f"Precision={res_mit['fg_precision']:.4f} | Recall={res_mit['fg_recall']:.4f} | "
        f"F1={res_mit['fg_f1']:.4f} | FPS={res_mit['fps']:.2f}"
    )

    decoder_map = {"SegFormer": "segformer"}
    summary = []

    for show_name, decoder_key in decoder_map.items():
        print("\n" + "=" * 60)
        print(f"  DINOv2+{show_name}(TTA)  ×  MiT-B0+SegFormer(SMP)(TTA)  融合扫描")
        print("=" * 60)

        ckpt_path = CONFIG["dino_ckpts"][show_name]

        print(f"\n[3] 构建 DINOv2 + {show_name}")
        dino_model = DINOCompareModel(
            decoder_name=decoder_key,
            num_classes=CONFIG["num_classes"],
            dino_name=CONFIG["dino_backbone"],
            freeze_dino=True,
        ).to(device)
        load_ckpt(dino_model, ckpt_path, device)
        dino_params_M = sum(p.numel() for p in dino_model.parameters()) / 1e6
        print(f"   参数量: {dino_params_M:.2f}M")

        print(f"\n[4] 评估 DINOv2 + {show_name} 单模型（TTA）")
        res_dino = evaluate_single(dino_model, val_loader, device,
                                    CONFIG["num_classes"], f"DINOv2+{show_name}+TTA")
        print(
            f"   mIoU={res_dino['miou']:.4f} | FG_IoU={res_dino['fg_iou']:.4f} | "
            f"Precision={res_dino['fg_precision']:.4f} | Recall={res_dino['fg_recall']:.4f} | "
            f"F1={res_dino['fg_f1']:.4f} | FPS={res_dino['fps']:.2f}"
        )

        print(f"\n[5] Alpha 扫描：DINOv2+{show_name}(TTA) ↔ MiT-B0+SegFormer(SMP)(TTA)")
        best_fusion = None
        fusion_rows = []

        for alpha in CONFIG["alphas"]:
            res = evaluate_fusion(dino_model, mit_model, val_loader,
                                   device, CONFIG["num_classes"], alpha=alpha)
            print(
                f"   α={alpha:.1f} | mIoU={res['miou']:.4f} | FG_IoU={res['fg_iou']:.4f} | "
                f"Precision={res['fg_precision']:.4f} | Recall={res['fg_recall']:.4f} | "
                f"F1={res['fg_f1']:.4f} | FPS={res['fps']:.2f}"
            )
            fusion_rows.append({
                "dino_model":    show_name,
                "alpha":         alpha,
                "miou":          res["miou"],
                "fg_iou":        res["fg_iou"],
                "bg_iou":        res["bg_iou"],
                "fg_precision":  res["fg_precision"],
                "fg_recall":     res["fg_recall"],
                "fg_f1":         res["fg_f1"],
                "fps":           res["fps"],
                "dino_params_M": dino_params_M,
                "mit_params_M":  mit_params_M,
            })
            if best_fusion is None or res["fg_iou"] > best_fusion["fg_iou"]:
                best_fusion = res

        print(f"\n[6] 最优融合结果（TTA）")
        print(
            f"   best α={best_fusion['alpha']:.1f} | mIoU={best_fusion['miou']:.4f} | "
            f"FG_IoU={best_fusion['fg_iou']:.4f} | Precision={best_fusion['fg_precision']:.4f} | "
            f"Recall={best_fusion['fg_recall']:.4f} | F1={best_fusion['fg_f1']:.4f} | "
            f"FPS={best_fusion['fps']:.2f}"
        )

        detail_path = os.path.join(CONFIG["save_dir"],
                                   f"{show_name}_vs_MitB0SegFormer_TTA_scan.csv")
        pd.DataFrame(fusion_rows).to_csv(detail_path, index=False, float_format="%.4f")
        print(f"   详细结果已保存: {os.path.abspath(detail_path)}")

        summary.append({
            "dino_model":          show_name,
            "dino_miou":           res_dino["miou"],
            "dino_fg_iou":         res_dino["fg_iou"],
            "dino_fg_precision":   res_dino["fg_precision"],
            "dino_fg_recall":      res_dino["fg_recall"],
            "dino_fg_f1":          res_dino["fg_f1"],
            "dino_fps":            res_dino["fps"],
            "dino_params_M":       dino_params_M,
            "mit_miou":            res_mit["miou"],
            "mit_fg_iou":          res_mit["fg_iou"],
            "mit_fg_precision":    res_mit["fg_precision"],
            "mit_fg_recall":       res_mit["fg_recall"],
            "mit_fg_f1":           res_mit["fg_f1"],
            "mit_fps":             res_mit["fps"],
            "mit_params_M":        mit_params_M,
            "best_alpha":          best_fusion["alpha"],
            "fusion_miou":         best_fusion["miou"],
            "fusion_fg_iou":       best_fusion["fg_iou"],
            "fusion_bg_iou":       best_fusion["bg_iou"],
            "fusion_fg_precision": best_fusion["fg_precision"],
            "fusion_fg_recall":    best_fusion["fg_recall"],
            "fusion_fg_f1":        best_fusion["fg_f1"],
            "fusion_fps":          best_fusion["fps"],
        })

        del dino_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


    df = pd.DataFrame(summary).sort_values("fusion_fg_iou", ascending=False)
    summary_path = os.path.join(CONFIG["save_dir"], "fusion_summary_TTA.csv")
    df.to_csv(summary_path, index=False, float_format="%.4f")

    print("\n" + "=" * 60)
    print("📊 最终汇总（TTA，按融合后 FG_IoU 排序）")
    print("=" * 60)
    print(df.round(4).to_string(index=False))

    best = df.iloc[0]
    print(
        f"\n🏆 最优组合（TTA）: DINOv2+{best['dino_model']} + MiT-B0+SegFormer(SMP)\n"
        f"   best α={best['best_alpha']:.1f} | "
        f"FG_IoU={best['fusion_fg_iou']:.4f} | mIoU={best['fusion_miou']:.4f} | "
        f"Precision={best['fusion_fg_precision']:.4f} | Recall={best['fusion_fg_recall']:.4f} | "
        f"F1={best['fusion_fg_f1']:.4f} | FPS={best['fusion_fps']:.2f}"
    )
    print(f"\n📄 汇总文件: {os.path.abspath(summary_path)}")


if __name__ == "__main__":
    main()
