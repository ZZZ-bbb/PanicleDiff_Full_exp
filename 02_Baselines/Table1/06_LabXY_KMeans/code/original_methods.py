import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.cluster import MiniBatchKMeans


CONFIG = {
    "eval_img_dir": r"F:\Rice_seg\public\test\images",
    "eval_mask_dir": r"F:\Rice_seg\public\test\masks",

    "output_root": r"./EXP1_MATURE_RICE_FG_ONLY_Rice",


    "eval_size": 512,

    "num_clusters": 3,
    "seed": 42,


    "max_feature_samples": 120000,
    "sample_per_image": 2500,


    "resnet_input_size": 512,
    "dinov2_input_size": 896,
    "dinov2_model_name": "dinov2_vits14",


    "selection_metric": "global_IoU",


    "predict_chunk_rows": 32,


    "hsv_h_range": [8, 38],
    "hsv_s_range": [20, 255],
    "hsv_v_range": [60, 255],


    "otsu_blur_ksize": 5,


    "yellow_r_weight": 1.0,
    "yellow_g_weight": 1.0,
    "yellow_b_weight": 1.6,
    "yellow_blur_ksize": 5,


    "grabcut_iter": 8,


    "post_use_morphology": True,
    "post_open_kernel": 3,
    "post_close_kernel": 5,
    "post_min_area": 200,
    "post_fill_holes": True,


    "overlay_alpha": 0.40,
    "overlay_pred_color_rgb": [255, 0, 0],
    "overlay_gt_edge": True,
    "overlay_gt_edge_color_rgb": [0, 255, 0],


    "save_raw_label_mask": True,
    "save_color_mask": True,
    "save_best_binary_mask": True,
    "save_overlay": True,
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def list_image_files(folder):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
    files = []
    for ext in exts:
        files.extend(Path(folder).glob(ext))
    return sorted(files)


def build_pairs(img_dir, mask_dir):
    img_files = list_image_files(img_dir)
    mask_files = list_image_files(mask_dir)

    img_map = {p.stem: str(p) for p in img_files}
    mask_map = {p.stem: str(p) for p in mask_files}

    common_keys = sorted(set(img_map.keys()) & set(mask_map.keys()))
    pairs = [(img_map[k], mask_map[k], k) for k in common_keys]

    print(f"[INFO] matched image-mask pairs: {len(pairs)}")
    return pairs


def read_image_rgb(path, size=512):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    return img


def read_mask_binary(path, size=512):
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    if mask.max() <= 1:
        mask = (mask > 0.5).astype(np.uint8)
    else:
        mask = (mask > 127).astype(np.uint8)
    return mask


def save_binary_mask(mask, path):
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))


def save_label_png(label_map, path):
    cv2.imwrite(str(path), label_map.astype(np.uint8))


def label_to_color(label_map):
    color_map = np.array([
        [0, 0, 0],
        [34, 139, 34],
        [255, 215, 0],
        [0, 0, 255],
        [255, 0, 0],
    ], dtype=np.uint8)
    color_img = color_map[label_map]
    return cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)


def mask_to_edge(mask):
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge = np.zeros_like(mask_u8)
    cv2.drawContours(edge, contours, -1, 255, thickness=2)
    return edge > 0


def make_overlay(img_rgb, gt_mask, pred_mask):
    alpha = CONFIG["overlay_alpha"]
    pred_color = np.array(CONFIG["overlay_pred_color_rgb"], dtype=np.float32)
    gt_edge_color = np.array(CONFIG["overlay_gt_edge_color_rgb"], dtype=np.uint8)

    base = img_rgb.astype(np.float32).copy()
    pred_bool = pred_mask.astype(bool)

    if pred_bool.any():
        base[pred_bool] = (1.0 - alpha) * base[pred_bool] + alpha * pred_color

    vis = np.clip(base, 0, 255).astype(np.uint8)

    if CONFIG["overlay_gt_edge"] and gt_mask is not None:
        gt_edge = mask_to_edge(gt_mask)
        vis[gt_edge] = gt_edge_color

    return cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)


def safe_div(a, b, eps=1e-8):
    return a / (b + eps)


def compute_confusion(gt, pred):
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    tp = np.logical_and(gt == 1, pred == 1).sum()
    tn = np.logical_and(gt == 0, pred == 0).sum()
    fp = np.logical_and(gt == 0, pred == 1).sum()
    fn = np.logical_and(gt == 1, pred == 0).sum()
    return tp, tn, fp, fn


def compute_fg_metrics_from_confusion(tp, tn, fp, fn):
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)
    iou = safe_div(tp, tp + fp + fn)
    ac = safe_div(tp + tn, tp + tn + fp + fn)

    return {
        "IoU": iou,
        "F1": f1,
        "Recall": recall,
        "Precision": precision,
        "AC": ac
    }


def compute_fg_metrics(gt, pred):
    tp, tn, fp, fn = compute_confusion(gt, pred)
    d = compute_fg_metrics_from_confusion(tp, tn, fp, fn)
    d.update({
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn)
    })
    return d


def l2_normalize_np(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return x / norm


class RGBExtractor:
    name = "RGB_KMeans"

    def extract_feature_map(self, img_rgb):
        return img_rgb.astype(np.float32) / 255.0


class LabXYExtractor:
    name = "LabXY_KMeans"

    def extract_feature_map(self, img_rgb):
        h, w, _ = img_rgb.shape
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
        yy, xx = np.meshgrid(
            np.linspace(0, 1, h, dtype=np.float32),
            np.linspace(0, 1, w, dtype=np.float32),
            indexing="ij"
        )
        feat = np.concatenate([lab, xx[..., None], yy[..., None]], axis=2)
        return feat


class ResNet50Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.conv1 = m.conv1
        self.bn1 = m.bn1
        self.relu = m.relu
        self.maxpool = m.maxpool
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


class ResNet50Extractor:
    name = "ResNet50_KMeans"

    def __init__(self, device, input_size=512):
        self.device = device
        self.input_size = input_size
        self.model = ResNet50Backbone().to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_feature_map(self, img_rgb):
        x = torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0).to(self.device) / 255.0
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        feat = self.model(x)[0]
        feat = feat.permute(1, 2, 0).cpu().numpy().astype(np.float32)
        return feat


class DINOv2Extractor:
    name = "DINOv2_KMeans"

    def __init__(self, device, model_name="dinov2_vits14", input_size=896):
        self.device = device
        self.input_size = input_size
        print(f"[INFO] loading {model_name} ...")
        self.model = torch.hub.load("facebookresearch/dinov2", model_name).to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_feature_map(self, img_rgb):
        x = torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0).to(self.device) / 255.0
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std

        feats = self.model.forward_features(x)
        tokens = feats["x_norm_patchtokens"][0]
        n, c = tokens.shape
        side = int(math.sqrt(n))
        feat = tokens.reshape(side, side, c).cpu().numpy().astype(np.float32)
        return feat


def sample_features_from_map(feature_map, sample_num):
    feats = feature_map.reshape(-1, feature_map.shape[-1])
    if feats.shape[0] <= sample_num:
        return feats
    idx = np.random.choice(feats.shape[0], sample_num, replace=False)
    return feats[idx]


def fit_global_kmeans(extractor, fit_img_paths, num_clusters, max_samples, sample_per_image):
    collected = []
    total = 0

    print(f"[INFO] collecting features for {extractor.name} ...")
    for img_path in tqdm(fit_img_paths, desc=f"FitFeat-{extractor.name}"):
        if total >= max_samples:
            break

        img = read_image_rgb(img_path, CONFIG["eval_size"])
        feat_map = extractor.extract_feature_map(img)
        feats = sample_features_from_map(feat_map, min(sample_per_image, max_samples - total))
        feats = l2_normalize_np(feats.astype(np.float32))

        collected.append(feats)
        total += feats.shape[0]

    train_data = np.concatenate(collected, axis=0)
    print(f"[INFO] {extractor.name} train feature shape: {train_data.shape}")

    clf = MiniBatchKMeans(
        n_clusters=num_clusters,
        batch_size=4096,
        n_init=10,
        random_state=CONFIG["seed"]
    )
    clf.fit(train_data)
    return clf


def _predict_labels_chunked(feats_2d, clusterer, chunk_size=65536):
    n = feats_2d.shape[0]
    labels = np.empty(n, dtype=np.uint8)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        chunk = l2_normalize_np(feats_2d[s:e].astype(np.float32))
        labels[s:e] = clusterer.predict(chunk).astype(np.uint8)
    return labels


def _predict_with_feature_upsample_chunked(feature_map, clusterer, out_size, chunk_rows=32):
    h, w, c = feature_map.shape

    if h == out_size and w == out_size:
        feats = feature_map.reshape(-1, c).astype(np.float32)
        labels = _predict_labels_chunked(feats, clusterer)
        return labels.reshape(out_size, out_size)

    feat_t = torch.from_numpy(feature_map).permute(2, 0, 1).unsqueeze(0).float()
    label_map = np.zeros((out_size, out_size), dtype=np.uint8)

    xs = (2.0 * (torch.arange(out_size, dtype=torch.float32) + 0.5) / out_size) - 1.0

    for r0 in range(0, out_size, chunk_rows):
        r1 = min(r0 + chunk_rows, out_size)

        ys = (2.0 * (torch.arange(r0, r1, dtype=torch.float32) + 0.5) / out_size) - 1.0
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

        with torch.no_grad():
            up_chunk = F.grid_sample(
                feat_t,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False
            )

        up_chunk = up_chunk.squeeze(0).permute(1, 2, 0).contiguous().numpy()
        feats_chunk = up_chunk.reshape(-1, c).astype(np.float32)
        labels_chunk = _predict_labels_chunked(feats_chunk, clusterer)
        label_map[r0:r1] = labels_chunk.reshape(r1 - r0, out_size)

    return label_map


def predict_cluster_map(extractor, clusterer, img_rgb, out_size):
    feat_map = extractor.extract_feature_map(img_rgb)
    labels = _predict_with_feature_upsample_chunked(
        feature_map=feat_map,
        clusterer=clusterer,
        out_size=out_size,
        chunk_rows=CONFIG["predict_chunk_rows"]
    )
    return labels


def fill_holes(mask):
    mask = (mask > 0).astype(np.uint8)
    h, w = mask.shape
    flood = (mask * 255).copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    filled = ((mask * 255) | flood_inv) > 0
    return filled.astype(np.uint8)


def postprocess_binary_mask(mask, min_area=200):
    mask = (mask > 0).astype(np.uint8)

    if CONFIG["post_use_morphology"]:
        k1 = np.ones((CONFIG["post_open_kernel"], CONFIG["post_open_kernel"]), np.uint8)
        k2 = np.ones((CONFIG["post_close_kernel"], CONFIG["post_close_kernel"]), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned[labels == i] = 1

    if CONFIG["post_fill_holes"]:
        cleaned = fill_holes(cleaned)

    return cleaned


def segment_otsu(img_rgb):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    b = lab[:, :, 2]
    k = CONFIG["otsu_blur_ksize"]
    if k >= 3 and k % 2 == 1:
        b = cv2.GaussianBlur(b, (k, k), 0)
    _, mask = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (mask > 0).astype(np.uint8)


def segment_hsv(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lower = np.array([
        CONFIG["hsv_h_range"][0],
        CONFIG["hsv_s_range"][0],
        CONFIG["hsv_v_range"][0]
    ], dtype=np.uint8)
    upper = np.array([
        CONFIG["hsv_h_range"][1],
        CONFIG["hsv_s_range"][1],
        CONFIG["hsv_v_range"][1]
    ], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    return (mask > 0).astype(np.uint8)


def segment_yellow_index(img_rgb):
    img = img_rgb.astype(np.float32)
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]

    yi = (
        CONFIG["yellow_r_weight"] * r
        + CONFIG["yellow_g_weight"] * g
        - CONFIG["yellow_b_weight"] * b
    )

    yi = cv2.normalize(yi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    k = CONFIG["yellow_blur_ksize"]
    if k >= 3 and k % 2 == 1:
        yi = cv2.GaussianBlur(yi, (k, k), 0)

    _, mask = cv2.threshold(yi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (mask > 0).astype(np.uint8)


def build_grabcut_init_mask(img_rgb):
    m_hsv = segment_hsv(img_rgb)
    m_otsu = segment_otsu(img_rgb)
    m_yi = segment_yellow_index(img_rgb)

    strong_fg = ((m_hsv + m_otsu + m_yi) >= 2).astype(np.uint8)
    weak_fg = ((m_hsv + m_otsu + m_yi) >= 1).astype(np.uint8)

    h, w = strong_fg.shape
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[weak_fg == 0] = cv2.GC_BGD
    gc_mask[weak_fg == 1] = cv2.GC_PR_FGD
    gc_mask[strong_fg == 1] = cv2.GC_FGD
    return gc_mask


def segment_grabcut(img_rgb, iter_count=8):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    mask = build_grabcut_init_mask(img_rgb)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(img_bgr, mask, None, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_MASK)
        out = np.where(
            (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0
        ).astype(np.uint8)
        return out
    except Exception:
        return build_grabcut_init_mask(img_rgb) >= cv2.GC_PR_FGD


def evaluate_one_cluster_method(method_name, extractor, fit_img_paths, eval_pairs, output_root):
    print(f"\n========== Evaluating {method_name} ==========")

    method_dir = Path(output_root) / method_name
    raw_dir = method_dir / "raw_cluster_labels"
    color_dir = method_dir / "raw_cluster_color"
    best_mask_dir = method_dir / "best_binary_masks"
    overlay_dir = method_dir / "best_overlays"

    ensure_dir(method_dir)
    if CONFIG["save_raw_label_mask"]:
        ensure_dir(raw_dir)
    if CONFIG["save_color_mask"]:
        ensure_dir(color_dir)
    if CONFIG["save_best_binary_mask"]:
        ensure_dir(best_mask_dir)
    if CONFIG["save_overlay"]:
        ensure_dir(overlay_dir)

    clusterer = fit_global_kmeans(
        extractor=extractor,
        fit_img_paths=fit_img_paths,
        num_clusters=CONFIG["num_clusters"],
        max_samples=CONFIG["max_feature_samples"],
        sample_per_image=CONFIG["sample_per_image"]
    )

    per_image_rows = []
    cluster_totals = {
        cid: {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
        for cid in range(CONFIG["num_clusters"])
    }

    for img_path, mask_path, stem in tqdm(eval_pairs, desc=f"Infer-{method_name}"):
        img = read_image_rgb(img_path, CONFIG["eval_size"])
        gt = read_mask_binary(mask_path, CONFIG["eval_size"])

        cluster_map = predict_cluster_map(extractor, clusterer, img, CONFIG["eval_size"])

        if CONFIG["save_raw_label_mask"]:
            save_label_png(cluster_map, raw_dir / f"{stem}.png")
        if CONFIG["save_color_mask"]:
            color = label_to_color(cluster_map)
            cv2.imwrite(str(color_dir / f"{stem}.png"), color)

        for cid in range(CONFIG["num_clusters"]):
            pred_fg = (cluster_map == cid).astype(np.uint8)
            metrics = compute_fg_metrics(gt, pred_fg)

            per_image_rows.append({
                "image_name": stem,
                "cluster_id": cid,
                "img_path": img_path,
                "mask_path": mask_path,
                "IoU": metrics["IoU"],
                "F1": metrics["F1"],
                "Recall": metrics["Recall"],
                "Precision": metrics["Precision"],
                "AC": metrics["AC"],
            })

            cluster_totals[cid]["TP"] += metrics["TP"]
            cluster_totals[cid]["TN"] += metrics["TN"]
            cluster_totals[cid]["FP"] += metrics["FP"]
            cluster_totals[cid]["FN"] += metrics["FN"]

    per_image_df = pd.DataFrame(per_image_rows)
    per_image_df.to_csv(method_dir / "per_image_cluster_metrics.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    for cid in range(CONFIG["num_clusters"]):
        df_c = per_image_df[per_image_df["cluster_id"] == cid]

        tp = cluster_totals[cid]["TP"]
        tn = cluster_totals[cid]["TN"]
        fp = cluster_totals[cid]["FP"]
        fn = cluster_totals[cid]["FN"]
        global_metrics = compute_fg_metrics_from_confusion(tp, tn, fp, fn)

        summary_rows.append({
            "method": method_name,
            "method_type": "cluster",
            "cluster_id": cid,
            "num_images": len(df_c),

            "mean_IoU": df_c["IoU"].mean(),
            "mean_F1": df_c["F1"].mean(),
            "mean_Recall": df_c["Recall"].mean(),
            "mean_Precision": df_c["Precision"].mean(),
            "mean_AC": df_c["AC"].mean(),

            "global_IoU": global_metrics["IoU"],
            "global_F1": global_metrics["F1"],
            "global_Recall": global_metrics["Recall"],
            "global_Precision": global_metrics["Precision"],
            "global_AC": global_metrics["AC"],
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(method_dir / "cluster_summary_metrics.csv", index=False, encoding="utf-8-sig")

    select_key = CONFIG["selection_metric"]
    best_idx = summary_df[select_key].idxmax()
    best_cluster = int(summary_df.loc[best_idx, "cluster_id"])
    best_summary = summary_df.loc[best_idx].to_dict()

    with open(method_dir / "best_cluster.json", "w", encoding="utf-8") as f:
        json.dump({
            "method": method_name,
            "selection_metric": select_key,
            "best_cluster_id": best_cluster,
            "best_cluster_summary": best_summary
        }, f, indent=4, ensure_ascii=False)

    best_df = per_image_df[per_image_df["cluster_id"] == best_cluster].copy()
    best_df.to_csv(method_dir / "best_cluster_per_image_metrics.csv", index=False, encoding="utf-8-sig")

    for img_path, mask_path, stem in tqdm(eval_pairs, desc=f"SaveBest-{method_name}"):
        cluster_map = cv2.imread(str(raw_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        pred_fg = (cluster_map == best_cluster).astype(np.uint8)

        if CONFIG["save_best_binary_mask"]:
            save_binary_mask(pred_fg, best_mask_dir / f"{stem}.png")

        if CONFIG["save_overlay"]:
            img = read_image_rgb(img_path, CONFIG["eval_size"])
            gt = read_mask_binary(mask_path, CONFIG["eval_size"])
            overlay = make_overlay(img, gt, pred_fg)
            cv2.imwrite(str(overlay_dir / f"{stem}.png"), overlay)

    print(f"[INFO] {method_name} best cluster = {best_cluster}, {select_key} = {summary_df.loc[best_idx, select_key]:.6f}")

    return {
        "method": method_name,
        "method_type": "cluster",
        "best_cluster_id": best_cluster,
        "mean_IoU": best_summary["mean_IoU"],
        "mean_F1": best_summary["mean_F1"],
        "mean_Recall": best_summary["mean_Recall"],
        "mean_Precision": best_summary["mean_Precision"],
        "mean_AC": best_summary["mean_AC"],
        "global_IoU": best_summary["global_IoU"],
        "global_F1": best_summary["global_F1"],
        "global_Recall": best_summary["global_Recall"],
        "global_Precision": best_summary["global_Precision"],
        "global_AC": best_summary["global_AC"],
    }


def evaluate_direct_binary_method(method_name, segment_func, eval_pairs, output_root):
    print(f"\n========== Evaluating {method_name} ==========")

    method_dir = Path(output_root) / method_name
    pred_dir = method_dir / "best_binary_masks"
    overlay_dir = method_dir / "best_overlays"

    ensure_dir(method_dir)
    ensure_dir(pred_dir)
    ensure_dir(overlay_dir)

    rows = []
    total = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}

    for img_path, mask_path, stem in tqdm(eval_pairs, desc=f"Infer-{method_name}"):
        img = read_image_rgb(img_path, CONFIG["eval_size"])
        gt = read_mask_binary(mask_path, CONFIG["eval_size"])

        pred = segment_func(img)
        pred = postprocess_binary_mask(pred, min_area=CONFIG["post_min_area"]).astype(np.uint8)

        metrics = compute_fg_metrics(gt, pred)
        rows.append({
            "image_name": stem,
            "img_path": img_path,
            "mask_path": mask_path,
            "IoU": metrics["IoU"],
            "F1": metrics["F1"],
            "Recall": metrics["Recall"],
            "Precision": metrics["Precision"],
            "AC": metrics["AC"],
        })

        total["TP"] += metrics["TP"]
        total["TN"] += metrics["TN"]
        total["FP"] += metrics["FP"]
        total["FN"] += metrics["FN"]

        if CONFIG["save_best_binary_mask"]:
            save_binary_mask(pred, pred_dir / f"{stem}.png")
        if CONFIG["save_overlay"]:
            overlay = make_overlay(img, gt, pred)
            cv2.imwrite(str(overlay_dir / f"{stem}.png"), overlay)

    df = pd.DataFrame(rows)
    df.to_csv(method_dir / "per_image_metrics.csv", index=False, encoding="utf-8-sig")

    global_metrics = compute_fg_metrics_from_confusion(
        total["TP"], total["TN"], total["FP"], total["FN"]
    )

    summary = {
        "method": method_name,
        "method_type": "traditional",
        "best_cluster_id": -1,

        "mean_IoU": df["IoU"].mean(),
        "mean_F1": df["F1"].mean(),
        "mean_Recall": df["Recall"].mean(),
        "mean_Precision": df["Precision"].mean(),
        "mean_AC": df["AC"].mean(),

        "global_IoU": global_metrics["IoU"],
        "global_F1": global_metrics["F1"],
        "global_Recall": global_metrics["Recall"],
        "global_Precision": global_metrics["Precision"],
        "global_AC": global_metrics["AC"],
    }

    pd.DataFrame([summary]).to_csv(
        method_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig"
    )

    return summary


def main():
    set_seed(CONFIG["seed"])
    ensure_dir(CONFIG["output_root"])

    with open(Path(CONFIG["output_root"]) / "config.json", "w", encoding="utf-8") as f:
        json.dump(CONFIG, f, indent=4, ensure_ascii=False)

    eval_pairs = build_pairs(CONFIG["eval_img_dir"], CONFIG["eval_mask_dir"])
    fit_img_paths = [img_path for img_path, _, _ in eval_pairs]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device = {device}")
    print(f"[INFO] fit/eval images = {len(fit_img_paths)}")

    all_results = []

    traditional_methods = [
        ("Otsu_LabB", segment_otsu),
        ("HSV_MatureRice", segment_hsv),
        ("YellowIndex", segment_yellow_index),
        ("GrabCut_MatureRice", lambda img: segment_grabcut(img, iter_count=CONFIG["grabcut_iter"])),
    ]

    for method_name, func in traditional_methods:
        row = evaluate_direct_binary_method(
            method_name=method_name,
            segment_func=func,
            eval_pairs=eval_pairs,
            output_root=CONFIG["output_root"]
        )
        all_results.append(row)

    cluster_methods = [
        ("RGB_KMeans", RGBExtractor()),
        ("LabXY_KMeans", LabXYExtractor()),
        ("ResNet50_KMeans", ResNet50Extractor(device=device, input_size=CONFIG["resnet_input_size"])),
        ("DINOv2_KMeans", DINOv2Extractor(
            device=device,
            model_name=CONFIG["dinov2_model_name"],
            input_size=CONFIG["dinov2_input_size"]
        )),
    ]

    for method_name, extractor in cluster_methods:
        row = evaluate_one_cluster_method(
            method_name=method_name,
            extractor=extractor,
            fit_img_paths=fit_img_paths,
            eval_pairs=eval_pairs,
            output_root=CONFIG["output_root"]
        )
        all_results.append(row)

    all_df = pd.DataFrame(all_results)
    all_df.to_csv(
        Path(CONFIG["output_root"]) / "all_methods_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== Final Comparison ==========")
    print(all_df[[
        "method", "method_type", "best_cluster_id",
        "mean_IoU", "mean_F1", "mean_Recall", "mean_Precision", "mean_AC",
        "global_IoU", "global_F1", "global_Recall", "global_Precision", "global_AC"
    ]].sort_values(by="global_IoU", ascending=False))


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
