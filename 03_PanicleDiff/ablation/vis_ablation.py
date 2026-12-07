# -*- coding: utf-8 -*-


import os
import json
import csv
import copy
import random
import warnings
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")


import Co_Segmentation as base


from SDAA import CrossAttentionAligner, DEFAULT_SD_TIMESTEP


ABLATION_OUTPUT_DIR = "ABLATION_RESULTS"

DATASETS = OrderedDict({
    "CVRP": {
        "image_dir": r"F:\Rice_seg\CVRP\FieldImages\field_scenes\Images",
        "mask_dir": r"F:\Rice_seg\CVRP\FieldImages\field_scenes\masks",
        "img_size": 1120,
    },
})

RANDOM_SEED = 42
NUM_CLUSTERS = base.NUM_CLUSTERS

REBUILD_GMM = True
ENABLE_CRF = False
ENABLE_TTA = False

DEFAULT_SCORE_THRESHOLD = 0.45
DEFAULT_IOU_THRESHOLD = 0.70
DEFAULT_NEG_DIST_RATIO = 0.30
DEFAULT_MIN_AREA = 200
DEFAULT_MAX_COMPONENTS = 20
DEFAULT_EDGE_AREA_THRESHOLD = 2000

DEFAULT_TTA_METHODS = ["identity", "hflip", "vflip"]
DEFAULT_TTA_FUSION = "mean"

SD_CLASS_NAMES = ["Rice panicle"]
SD_TIMESTEP = DEFAULT_SD_TIMESTEP
SD_USE_ATTENTION_PROB = False


PRED_OVERLAY_ALPHA = 0.35
GREEN_BORDER_THICKNESS = 2


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path):
    if path and not os.path.exists(path):
        os.makedirs(path)

def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)

def write_csv(path, rows, header):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)

def save_mask(mask, path):
    ensure_dir(os.path.dirname(path))
    Image.fromarray(mask.astype(np.uint8)).save(path)

def get_gt_loader(gt_dir):
    def gt_loader_fn(image_path):
        gt_path = base.find_gt_path(gt_dir, image_path)
        if gt_path:
            return base.load_gt_mask(gt_path)
        return None
    return gt_loader_fn

def compute_miou_and_details(mask_dict, gt_loader_fn):
    pass


    iou_map = {}
    details = []
    ious = []

    for path, pred in mask_dict.items():
        gt = gt_loader_fn(path)
        if gt is None:
            continue
        iou = float(base.compute_foreground_iou(pred, gt))
        fn = os.path.basename(path)
        iou_map[fn] = iou
        details.append({"filename": fn, "iou": iou})
        ious.append(iou)

    miou = float(np.mean(ious)) if len(ious) > 0 else 0.0
    return miou, iou_map, details


def mask_to_binary(m):
    if m is None:
        return None
    m = np.asarray(m)
    if m.dtype != np.uint8:
        m = m.astype(np.float32)

    if m.max() > 1:
        return (m > 127).astype(np.uint8)
    return (m > 0).astype(np.uint8)

def compute_border_from_binary(gt_bin, thickness=2):
    pass


    if gt_bin is None:
        return None
    k = max(1, int(thickness))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))
    dil = cv2.dilate(gt_bin.astype(np.uint8), kernel, iterations=1)
    ero = cv2.erode(gt_bin.astype(np.uint8), kernel, iterations=1)
    border = (dil - ero)
    border = (border > 0).astype(np.uint8)
    return border

def visualize_overlay(image_rgb, pred_mask, gt_mask, save_path,
                       pred_alpha=0.35):
    pass


    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim == 2:
        image_rgb = np.stack([image_rgb]*3, axis=-1)
    if image_rgb.shape[2] == 4:
        image_rgb = image_rgb[:, :, :3]

    pred_bin = mask_to_binary(pred_mask)
    gt_bin = mask_to_binary(gt_mask) if gt_mask is not None else None

    border = compute_border_from_binary(gt_bin, thickness=GREEN_BORDER_THICKNESS) if gt_bin is not None else None

    overlay = image_rgb.astype(np.float32).copy()


    red = np.array([255, 80, 80], dtype=np.float32)
    if pred_bin is not None:
        m = pred_bin.astype(bool)
        overlay[m] = (1.0 - pred_alpha) * overlay[m] + pred_alpha * red


    if border is not None:
        b = border.astype(bool)
        overlay[b] = np.array([0, 255, 0], dtype=np.float32)

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    ensure_dir(os.path.dirname(save_path))
    Image.fromarray(overlay).save(save_path)


class AblationConfig:
    def __init__(
        self,
        name,
        use_sam2=True,
        use_centroid_point=True,
        use_edge_point=False,
        use_negative_point=False,
        negative_source="leaf_bg",
        use_score_filter=False,
        use_iou_fallback=False,
        use_crf=False,
        use_tta=False,
        score_threshold=DEFAULT_SCORE_THRESHOLD,
        iou_threshold=DEFAULT_IOU_THRESHOLD,
        neg_dist_ratio=DEFAULT_NEG_DIST_RATIO,
        min_area=DEFAULT_MIN_AREA,
        max_components=DEFAULT_MAX_COMPONENTS,
        edge_area_threshold=DEFAULT_EDGE_AREA_THRESHOLD,
        tta_methods=None,
        tta_fusion=DEFAULT_TTA_FUSION,
    ):
        self.name = name
        self.use_sam2 = use_sam2
        self.use_centroid_point = use_centroid_point
        self.use_edge_point = use_edge_point
        self.use_negative_point = use_negative_point
        self.negative_source = negative_source
        self.use_score_filter = use_score_filter
        self.use_iou_fallback = use_iou_fallback
        self.use_crf = use_crf
        self.use_tta = use_tta

        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.neg_dist_ratio = neg_dist_ratio
        self.min_area = min_area
        self.max_components = max_components
        self.edge_area_threshold = edge_area_threshold

        self.tta_methods = tta_methods or DEFAULT_TTA_METHODS
        self.tta_fusion = tta_fusion

    def to_dict(self):
        return copy.deepcopy(self.__dict__)


class AblationSAM2Refiner(base.SAM2MultiClassRefiner):
    def __init__(self, config_file, checkpoint_file, device="cuda", ablation_cfg=None):
        super().__init__(config_file, checkpoint_file, device)
        self.ablation_cfg = ablation_cfg or AblationConfig("default")

    def _collect_negative_points(
        self,
        leaf_components_orig,
        bg_components_orig,
        gmm_labels_orig,
        panicle_class,
        orig_H,
        orig_W,
    ):
        cfg = self.ablation_cfg
        neg_points_orig = []

        if not cfg.use_negative_point or cfg.negative_source == "none":
            return neg_points_orig

        if cfg.negative_source in ["leaf", "leaf_bg"]:
            for comp in leaf_components_orig[:5]:
                neg_points_orig.append(
                    (comp["centroid"][1], comp["centroid"][0], "leaf")
                )

        if cfg.negative_source in ["bg", "leaf_bg"]:
            for comp in bg_components_orig[:3]:
                neg_points_orig.append(
                    (comp["centroid"][1], comp["centroid"][0], "bg")
                )

        if cfg.negative_source == "random":
            non_panicle = gmm_labels_orig != panicle_class
            ys, xs = np.where(non_panicle)
            if len(xs) > 0:
                n = min(8, len(xs))
                idxs = np.random.choice(len(xs), size=n, replace=False)
                for idx in idxs:
                    neg_points_orig.append((xs[idx], ys[idx], "random"))

        if cfg.negative_source == "all_non_panicle":
            non_panicle = gmm_labels_orig != panicle_class
            ys, xs = np.where(non_panicle)
            if len(xs) > 0:
                cx = float(xs.mean())
                cy = float(ys.mean())
                neg_points_orig.append((cx, cy, "all_non_panicle"))

        return neg_points_orig

    def _get_component_prompts_ablation(
        self,
        comp_orig,
        neg_points_orig,
        orig_H,
        orig_W,
    ):
        cfg = self.ablation_cfg

        comp_mask_orig = comp_orig["mask"]
        cy_orig, cx_orig = comp_orig["centroid"]
        area_orig = comp_orig["area"]

        point_coords = []
        point_labels = []


        if cfg.use_centroid_point:
            cx_sam2 = cx_orig * base.SAM2_INPUT_SIZE / orig_W
            cy_sam2 = cy_orig * base.SAM2_INPUT_SIZE / orig_H
            point_coords.append([cx_sam2, cy_sam2])
            point_labels.append(1)


        if cfg.use_edge_point and area_orig > cfg.edge_area_threshold:
            ys, xs = np.where(comp_mask_orig > 0)
            if len(xs) > 0:
                edge_indices = [
                    np.argmin(xs),
                    np.argmax(xs),
                    np.argmin(ys),
                    np.argmax(ys),
                ]

                for idx in edge_indices:
                    px_sam2 = xs[idx] * base.SAM2_INPUT_SIZE / orig_W
                    py_sam2 = ys[idx] * base.SAM2_INPUT_SIZE / orig_H
                    point_coords.append([px_sam2, py_sam2])
                    point_labels.append(1)


        if cfg.use_negative_point:
            nearby_neg_points = []

            for nx_orig, ny_orig, cls_name in neg_points_orig:
                dist_orig = np.sqrt(
                    (cx_orig - nx_orig) ** 2 + (cy_orig - ny_orig) ** 2
                )
                max_dist = max(orig_H, orig_W) * cfg.neg_dist_ratio

                if 5 < dist_orig < max_dist:
                    nearby_neg_points.append(
                        (dist_orig, nx_orig, ny_orig, cls_name)
                    )

            nearby_neg_points.sort(key=lambda x: x[0])

            for _, nx_orig, ny_orig, cls_name in nearby_neg_points[:3]:
                nx_sam2 = nx_orig * base.SAM2_INPUT_SIZE / orig_W
                ny_sam2 = ny_orig * base.SAM2_INPUT_SIZE / orig_H
                point_coords.append([nx_sam2, ny_sam2])
                point_labels.append(0)


        if len(point_coords) == 0:
            cx_sam2 = cx_orig * base.SAM2_INPUT_SIZE / orig_W
            cy_sam2 = cy_orig * base.SAM2_INPUT_SIZE / orig_H
            point_coords.append([cx_sam2, cy_sam2])
            point_labels.append(1)

        return (
            np.array(point_coords, dtype=np.float32),
            np.array(point_labels, dtype=np.int32),
        )

    def _sam2_predict_with_fallback_ablation(
        self,
        point_coords,
        point_labels,
        comp_mask_sam2_for_iou,
        comp_mask_orig,
        orig_H,
        orig_W,
    ):
        cfg = self.ablation_cfg

        try:
            masks, scores, logits = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True,
            )


            best_idx = 0
            best_score = -1.0

            if cfg.use_iou_fallback:

                for idx in range(len(masks)):
                    sam2_iou_vs_gmm = base.compute_iou(
                        masks[idx],
                        comp_mask_sam2_for_iou,
                    )
                    if sam2_iou_vs_gmm >= cfg.iou_threshold:
                        if scores[idx] > best_score:
                            best_score = float(scores[idx])
                            best_idx = idx
            else:
                best_idx = int(np.argmax(scores))
                best_score = float(scores[best_idx])

            refined_comp_sam2 = masks[best_idx].astype(np.uint8)
            final_score = float(scores[best_idx])
            final_iou_vs_gmm = float(
                base.compute_iou(refined_comp_sam2, comp_mask_sam2_for_iou)
            )

            should_fallback = False
            fallback_reason = ""

            if cfg.use_score_filter and final_score < cfg.score_threshold:
                should_fallback = True
                fallback_reason = f"score={final_score:.3f} < {cfg.score_threshold}"

            if cfg.use_iou_fallback and final_iou_vs_gmm < cfg.iou_threshold:
                should_fallback = True
                fallback_reason = f"IoU={final_iou_vs_gmm:.3f} < {cfg.iou_threshold}"

            if should_fallback:
                refined_comp_sam2 = comp_mask_sam2_for_iou.astype(np.uint8)
                is_fallback = True
            else:
                is_fallback = False

            refined_comp_orig = base.map_mask_to_original_space(
                refined_comp_sam2,
                orig_H,
                orig_W,
            )

            return (
                refined_comp_orig,
                is_fallback,
                final_score,
                final_iou_vs_gmm,
                fallback_reason,
            )

        except Exception as e:
            print(f"[WARN] SAM2 ablation predict failed: {e}")
            return comp_mask_orig, True, 0.0, 0.0, f"exception: {e}"

    def refine_image(
        self,
        image_rgb_orig,
        gmm_labels_orig,
        panicle_class,
        confidence_map_orig=None,
        return_stats=False,
    ):
        cfg = self.ablation_cfg
        orig_H, orig_W = gmm_labels_orig.shape

        other_classes = [c for c in range(NUM_CLUSTERS) if c != panicle_class]
        leaf_class = other_classes[0]
        bg_class = other_classes[1]

        panicle_components_orig = base.extract_connected_components(
            gmm_labels_orig == panicle_class
        )
        leaf_components_orig = base.extract_connected_components(
            gmm_labels_orig == leaf_class
        )
        bg_components_orig = base.extract_connected_components(
            gmm_labels_orig == bg_class
        )

        if len(panicle_components_orig) == 0:
            empty = np.zeros((orig_H, orig_W), dtype=np.uint8)
            if return_stats:
                return empty, {"total": 0}
            return empty

        image_rgb_sam2 = cv2.resize(
            image_rgb_orig,
            (base.SAM2_INPUT_SIZE, base.SAM2_INPUT_SIZE),
            interpolation=cv2.INTER_LINEAR,
        )

        try:
            self.predictor.set_image(image_rgb_sam2)
        except Exception as e:
            print(f"[WARN] SAM2 set_image failed: {e}")
            fallback = base.mask_to_binary_panicle(gmm_labels_orig, panicle_class)
            if return_stats:
                return fallback, {"set_image_failed": True}
            return fallback

        neg_points_orig = self._collect_negative_points(
            leaf_components_orig,
            bg_components_orig,
            gmm_labels_orig,
            panicle_class,
            orig_H,
            orig_W,
        )

        eligible_components = [
            comp for comp in panicle_components_orig
            if comp["area"] >= cfg.min_area
        ]
        eligible_components = eligible_components[:cfg.max_components]

        refined_comp_masks = {}

        stats = {
            "total": len(panicle_components_orig),
            "eligible": len(eligible_components),
            "skipped_small_or_overlimit": len(panicle_components_orig) - len(eligible_components),
            "sam2_success": 0,
            "fallback_to_gmm": 0,
            "sam2_failed": 0,
            "scores": [],
            "iou_before_fallback": [],
            "negative_source": cfg.negative_source,
        }

        for comp_orig in eligible_components:
            comp_mask_orig = comp_orig["mask"]

            point_coords, point_labels = self._get_component_prompts_ablation(
                comp_orig=comp_orig,
                neg_points_orig=neg_points_orig,
                orig_H=orig_H,
                orig_W=orig_W,
            )

            comp_mask_sam2_for_iou = cv2.resize(
                comp_mask_orig.astype(np.float32),
                (base.SAM2_INPUT_SIZE, base.SAM2_INPUT_SIZE),
                interpolation=cv2.INTER_NEAREST,
            ) > 0

            refined_comp_orig, is_fallback, final_score, final_iou, reason = \
                self._sam2_predict_with_fallback_ablation(
                    point_coords,
                    point_labels,
                    comp_mask_sam2_for_iou,
                    comp_mask_orig,
                    orig_H,
                    orig_W,
                )

            if final_score > 0:
                stats["scores"].append(final_score)
                stats["iou_before_fallback"].append(final_iou)
                if is_fallback:
                    stats["fallback_to_gmm"] += 1
                else:
                    stats["sam2_success"] += 1
            else:
                stats["sam2_failed"] += 1

            refined_comp_masks[id(comp_orig)] = refined_comp_orig * 255

        final_mask = np.zeros((orig_H, orig_W), dtype=np.uint8)


        for comp_orig in panicle_components_orig:
            if id(comp_orig) not in refined_comp_masks:
                final_mask = np.maximum(final_mask, comp_orig["mask"] * 255)


        for comp_orig in eligible_components:
            if id(comp_orig) in refined_comp_masks:
                final_mask = np.maximum(
                    final_mask,
                    refined_comp_masks[id(comp_orig)],
                )

        if return_stats:
            return final_mask, stats
        return final_mask


def build_coarse_segmentation(dataset_name, dataset_cfg, device):
    pass


    image_dir = dataset_cfg["image_dir"]
    gt_dir = dataset_cfg["mask_dir"]
    img_size = dataset_cfg["img_size"]

    print(f"\n{'=' * 80}")
    print(f"[Dataset] {dataset_name}")
    print(f"Image dir: {image_dir}")
    print(f"Mask dir : {gt_dir}")
    print(f"IMG_SIZE : {img_size}")
    print(f"{'=' * 80}")

    base.IMG_SIZE = img_size

    cache_dir = os.path.join(ABLATION_OUTPUT_DIR, dataset_name, "_cache")
    ensure_dir(cache_dir)

    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = base.SingleFolderDataset(
        image_dir,
        transform=transform,
        limit=base.TRAIN_SAMPLE_LIMIT,
    )

    print("\n[Load] DINOv2...")
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    dinov2.to(device).eval()

    print("\n[Load] SD Cross-Attention Aligner...")
    sd_aligner = CrossAttentionAligner(
        n_clusters=NUM_CLUSTERS,
        timestep=SD_TIMESTEP,
        use_attention_prob=SD_USE_ATTENTION_PROB,
    )


    print("\n[Stage 1a] Collect DINOv2 features for GMM...")
    fit_loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)
    collected_features = []
    max_samples = 100000000
    total_samples = 0

    with torch.no_grad():
        for img_tensor, _, _ in tqdm(fit_loader, desc="Collect Features"):
            if total_samples >= max_samples:
                break

            img_tensor = img_tensor.to(device)
            features_dict = dinov2.forward_features(img_tensor)
            patch_tokens = features_dict["x_norm_patchtokens"]

            feats = patch_tokens.reshape(-1, patch_tokens.shape[-1])
            feats = F.normalize(feats, dim=1, p=2)
            feats_np = feats.cpu().numpy()

            sample_num = min(feats_np.shape[0], 2000)
            indices = np.random.choice(
                feats_np.shape[0],
                size=sample_num,
                replace=False,
            )

            collected_features.append(feats_np[indices])
            total_samples += sample_num

    train_data = np.concatenate(collected_features, axis=0)
    print(f"[OK] GMM train data: {train_data.shape}")

    gmm_clf = GaussianMixture(
        n_components=NUM_CLUSTERS,
        covariance_type="diag",
        random_state=RANDOM_SEED,
    )
    gmm_clf.fit(train_data)
    print("[OK] GMM fitted.")


    print("\n[Stage 1b] GMM inference + SD Cross-Attention alignment...")
    inference_loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    image_records = []
    image_raw_dict = {}
    gmm_results = {}

    global_sd_score_sum = np.zeros((NUM_CLUSTERS,), dtype=np.float64)
    global_sd_count = np.zeros((NUM_CLUSTERS,), dtype=np.float64)

    raw_npy_dir = os.path.join(cache_dir, "raw_gmm_mask_npy")
    ensure_dir(raw_npy_dir)

    for img_tensor, path, img_raw_np in tqdm(inference_loader, desc="GMM + SD Alignment"):
        img_tensor = img_tensor.to(device)
        image_path = path[0]
        filename = os.path.basename(image_path)
        save_name = os.path.splitext(filename)[0] + ".png"
        npy_name = os.path.splitext(filename)[0] + ".npy"

        if isinstance(img_raw_np, torch.Tensor):
            img_raw_np = img_raw_np[0].cpu().numpy().astype(np.uint8)

        if img_raw_np.shape[:2] != (img_size, img_size):
            img_raw_np = np.array(
                Image.fromarray(img_raw_np).resize(
                    (img_size, img_size),
                    Image.BILINEAR,
                )
            )

        image_raw_dict[image_path] = img_raw_np

        with torch.no_grad():
            features_dict = dinov2.forward_features(img_tensor)
            patch_tokens = features_dict["x_norm_patchtokens"]

            B, N, C = patch_tokens.shape
            H_patch = int(N ** 0.5)

            feature_map = patch_tokens.permute(0, 2, 1).reshape(
                B, C, H_patch, H_patch
            )

            upsampled = F.interpolate(
                feature_map,
                size=(img_size, img_size),
                mode="bilinear",
                align_corners=False,
            )

            features_high_res = upsampled.permute(0, 2, 3, 1).reshape(-1, C)
            features_high_res = F.normalize(
                features_high_res,
                dim=1,
                p=2,
            ).cpu().numpy()

        labels = gmm_clf.predict(features_high_res)
        mask_array = labels.reshape(img_size, img_size).astype(np.uint8)

        probs = gmm_clf.predict_proba(features_high_res)
        confidence_map = probs.max(axis=1).reshape(img_size, img_size)

        npy_path = os.path.join(raw_npy_dir, npy_name)
        np.save(npy_path, mask_array)


        image_pil = Image.fromarray(img_raw_np)

        try:
            aligned_mask, sim_matrix, assignment, attn_maps = sd_aligner.align(
                image=image_pil,
                cluster_mask=mask_array,
                class_names=SD_CLASS_NAMES,
            )
            panicle_scores = sim_matrix[:, 1]

            for c in range(NUM_CLUSTERS):
                if np.sum(mask_array == c) >= 10:
                    global_sd_score_sum[c] += float(panicle_scores[c])
                    global_sd_count[c] += 1

        except Exception as e:
            print(f"[WARN] SD alignment failed on {filename}: {e}")
            print("[WARN] This image will not contribute to global SD alignment score.")

        gmm_results[image_path] = {
            "labels": mask_array,
            "confidence": confidence_map,
        }

        image_records.append({
            "image_path": image_path,
            "save_name": save_name,
            "raw_mask_path": npy_path,
        })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    global_sd_mean = np.zeros_like(global_sd_score_sum)
    for c in range(NUM_CLUSTERS):
        if global_sd_count[c] > 0:
            global_sd_mean[c] = global_sd_score_sum[c] / global_sd_count[c]
        else:
            global_sd_mean[c] = -999.0

    panicle_class = int(np.argmax(global_sd_mean))
    print("\n[SD Alignment Result]")
    for c in range(NUM_CLUSTERS):
        print(
            f"Class {c}: "
            f"panicle_sd_score={global_sd_mean[c]:.6f}, "
            f"count={int(global_sd_count[c])}"
        )
    print(f"[OK] Selected panicle class by SD: {panicle_class}")


    gmm_masks_dict = {}
    for record in image_records:
        path = record["image_path"]
        mask_array = np.load(record["raw_mask_path"])
        binary = base.mask_to_binary_panicle(mask_array, panicle_class)
        gmm_masks_dict[path] = binary

    metadata = {
        "dataset": dataset_name,
        "alignment_method": "SD_UNet_CrossAttention",
        "sd_timestep": SD_TIMESTEP,
        "sd_use_attention_prob": SD_USE_ATTENTION_PROB,
        "sd_class_names": SD_CLASS_NAMES,
        "panicle_class": panicle_class,
        "global_sd_mean": global_sd_mean.tolist(),
        "global_sd_count": global_sd_count.tolist(),
    }
    save_json(metadata, os.path.join(cache_dir, "alignment_metadata.json"))

    return {
        "dataset": dataset_name,
        "image_records": image_records,
        "image_raw_dict": image_raw_dict,
        "gmm_results": gmm_results,
        "gmm_masks_dict": gmm_masks_dict,
        "panicle_class": panicle_class,
        "gt_loader_fn": get_gt_loader(gt_dir),
    }


def run_single_ablation(
    dataset_name,
    data_bundle,
    sam2_refiner,
    cfg,
    output_root,
    enable_visual=True,
):
    print(f"\n{'=' * 80}")
    print(f"[Ablation] {dataset_name} | {cfg.name}")
    print(json.dumps(cfg.to_dict(), indent=4, ensure_ascii=False))
    print(f"{'=' * 80}")

    image_records = data_bundle["image_records"]
    image_raw_dict = data_bundle["image_raw_dict"]
    gmm_results = data_bundle["gmm_results"]
    gmm_masks_dict = data_bundle["gmm_masks_dict"]
    panicle_class = data_bundle["panicle_class"]
    gt_loader_fn = data_bundle["gt_loader_fn"]

    cfg_out_dir = os.path.join(output_root, cfg.name)
    mask_out_dir = os.path.join(cfg_out_dir, "masks")
    ensure_dir(mask_out_dir)

    vis_dir = None
    if enable_visual:
        vis_dir = os.path.join(cfg_out_dir, "vis")
        ensure_dir(vis_dir)


    if not cfg.use_sam2:
        final_masks = gmm_masks_dict
    else:
        if sam2_refiner is None:
            raise RuntimeError("SAM2 refiner is None, but cfg.use_sam2=True")

        sam2_refiner.ablation_cfg = cfg
        final_masks = {}

        for record in tqdm(image_records, desc=f"Run {cfg.name}"):
            path = record["image_path"]
            save_name = record["save_name"]
            raw_rgb = image_raw_dict[path]
            gmm_data = gmm_results[path]

            try:
                pred_mask = sam2_refiner.refine_image(
                    image_rgb_orig=raw_rgb,
                    gmm_labels_orig=gmm_data["labels"],
                    panicle_class=panicle_class,
                    confidence_map_orig=gmm_data.get("confidence"),
                    return_stats=False,
                )


                if cfg.use_crf and False:
                    pred_mask = None

                final_masks[path] = pred_mask
                save_mask(pred_mask, os.path.join(mask_out_dir, save_name))

            except Exception as e:
                print(f"[WARN] Failed on {path}: {e}")
                pred_mask = gmm_masks_dict[path]
                final_masks[path] = pred_mask
                save_mask(pred_mask, os.path.join(mask_out_dir, save_name))


    miou, iou_map, details = compute_miou_and_details(final_masks, gt_loader_fn)

    result = {
        "dataset": dataset_name,
        "config_name": cfg.name,
        "miou": miou,
        "num_samples": len(details),
        "config": cfg.to_dict(),
        "details": details,
    }
    save_json(result, os.path.join(cfg_out_dir, "result.json"))
    print(f"[RESULT] {dataset_name} | {cfg.name} | mIoU = {miou:.6f}")


    if enable_visual and vis_dir is not None:
        for record in tqdm(image_records, desc=f"Vis {cfg.name}"):
            path = record["image_path"]
            save_name = record["save_name"]
            image_rgb = image_raw_dict[path]
            pred_mask = final_masks[path]
            gt_mask = gt_loader_fn(path)

            base_stem = os.path.splitext(save_name)[0]
            vis_path = os.path.join(vis_dir, f"{base_stem}.png")
            visualize_overlay(
                image_rgb=image_rgb,
                pred_mask=pred_mask,
                gt_mask=gt_mask,
                save_path=vis_path,
                pred_alpha=PRED_OVERLAY_ALPHA,
            )

    return result


def get_only_4_configs():
    return [
        AblationConfig(
            name="DINOv2+GMM",
            use_sam2=False,
        ),
        AblationConfig(
            name="SAM2 only (centroid prompt, without fallback)",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=False,
            use_negative_point=False,
            use_score_filter=False,
            use_iou_fallback=False,
            use_crf=False,
            use_tta=False,
        ),
        AblationConfig(
            name="SAM2 + Fallback (+Score Filter + IoU Fallback)",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=False,
            use_negative_point=False,
            use_score_filter=True,
            use_iou_fallback=True,
            use_crf=False,
            use_tta=False,
        ),
        AblationConfig(
            name="SAM2 + Fallback + P/N (Full SAM2 core)",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=True,
            use_negative_point=True,
            negative_source="leaf_bg",
            use_score_filter=True,
            use_iou_fallback=True,
            use_crf=False,
            use_tta=False,
        ),
    ]


def record_top5_gain(dataset_name, out_dir, results_by_cfg):
    pass


    baseline_cfg = "DINOv2+GMM"
    other_cfgs = [
        "SAM2 only (centroid prompt, without fallback)",
        "SAM2 + Fallback (+Score Filter + IoU Fallback)",
        "SAM2 + Fallback + P/N (Full SAM2 core)",
    ]


    def to_iou_map(result):

        m = {}
        for d in result.get("details", []):
            m[d["filename"]] = float(d["iou"])
        return m

    if baseline_cfg not in results_by_cfg:
        print("[WARN] No baseline result found, skip top5 gain record.")
        return

    baseline_iou = to_iou_map(results_by_cfg[baseline_cfg])

    other_maps = []
    for cfg_name in other_cfgs:
        if cfg_name in results_by_cfg:
            other_maps.append((cfg_name, to_iou_map(results_by_cfg[cfg_name])))

    all_filenames = sorted(set(baseline_iou.keys()))
    rows = []
    for fn in all_filenames:
        b = baseline_iou.get(fn, None)
        if b is None:
            continue

        best_other_iou = None
        best_other_cfg = None
        for cfg_name, m in other_maps:
            if fn not in m:
                continue
            if best_other_iou is None or m[fn] > best_other_iou:
                best_other_iou = m[fn]
                best_other_cfg = cfg_name


        if best_other_iou is None:
            continue

        gain = best_other_iou - b
        rows.append({
            "filename": fn,
            "baseline_iou(DINOv2+GMM)": float(b),
            "best_other_iou": float(best_other_iou),
            "best_other_config": best_other_cfg,
            "gain_best_minus_baseline": float(gain),
        })

    rows.sort(key=lambda x: x["gain_best_minus_baseline"], reverse=True)
    top5 = rows[:5]


    top5_path_json = os.path.join(out_dir, "top5_gain_images.json")
    top5_path_csv = os.path.join(out_dir, "top5_gain_images.csv")
    top5_path_txt = os.path.join(out_dir, "top5_gain_images.txt")

    save_json(top5, top5_path_json)

    if len(top5) > 0:
        header = list(top5[0].keys())
        write_csv(top5_path_csv, [[r[h] for h in header] for r in top5], header)

        with open(top5_path_txt, "w", encoding="utf-8") as f:
            f.write("Top-5 Gain Images (gain = best_other_iou - baseline_iou)\n")
            for r in top5:
                f.write(
                    f"{r['filename']} | gain={r['gain_best_minus_baseline']:.6f} | "
                    f"baseline={r['baseline_iou(DINOv2+GMM)']:.6f} | "
                    f"best_other={r['best_other_iou']:.6f} ({r['best_other_config']})\n"
                )

    print(f"[OK] Top5 gain images saved to: {top5_path_txt}")


def main():
    seed_everything(RANDOM_SEED)
    ensure_dir(ABLATION_OUTPUT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    all_results = []
    configs = get_only_4_configs()

    for dataset_name, dataset_cfg in DATASETS.items():
        dataset_output_root = os.path.join(ABLATION_OUTPUT_DIR, dataset_name)
        ensure_dir(dataset_output_root)

        data_bundle = build_coarse_segmentation(
            dataset_name=dataset_name,
            dataset_cfg=dataset_cfg,
            device=device,
        )


        sam2_refiner = None
        if any(c.use_sam2 for c in configs):
            if base.SAM2_AVAILABLE:
                print("\n[Load] Ablation SAM2 Refiner...")
                sam2_refiner = AblationSAM2Refiner(
                    base.SAM2_LOCAL_CONFIG,
                    base.SAM2_LOCAL_CHECKPOINT,
                    device=base.SAM2_DEVICE,
                    ablation_cfg=AblationConfig("init"),
                )
            else:
                print("[WARN] SAM2 unavailable. Only DINOv2+GMM config can run.")


        results_by_cfg = {}
        for cfg in configs:
            if cfg.use_sam2 and sam2_refiner is None:
                print(f"[SKIP] {cfg.name} because SAM2 is unavailable.")
                continue

            cfg_root = os.path.join(dataset_output_root, "Only4Configs")
            ensure_dir(cfg_root)

            r = run_single_ablation(
                dataset_name=dataset_name,
                data_bundle=data_bundle,
                sam2_refiner=sam2_refiner,
                cfg=cfg,
                output_root=cfg_root,
                enable_visual=True,
            )
            results_by_cfg[cfg.name] = r
            all_results.append(r)


        top_out_dir = os.path.join(dataset_output_root, "Only4Configs", "gain_summary")
        ensure_dir(top_out_dir)
        record_top5_gain(dataset_name, top_out_dir, results_by_cfg)


        save_json(
            results_by_cfg,
            os.path.join(dataset_output_root, "Only4Configs", "only4_results_by_config.json")
        )


    save_json(all_results, os.path.join(ABLATION_OUTPUT_DIR, "only4_all_results.json"))
    print("\n" + "=" * 80)
    print("[DONE] Only-4 ablation + visualization completed.")
    print(f"Output directory: {ABLATION_OUTPUT_DIR}")
    print("=" * 80)

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
