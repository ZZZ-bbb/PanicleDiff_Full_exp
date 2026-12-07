# -*- coding: utf-8 -*-


import os
import csv
import json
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
    "UAV_Panicles": {
        "image_dir": r"F:\Rice_seg\UAV\data_12m_test\images",
        "mask_dir": r"F:\Rice_seg\UAV\data_12m_test\masks",
        "img_size": 448,
    },
})

RANDOM_SEED = 42
NUM_CLUSTERS = base.NUM_CLUSTERS

REBUILD_GMM = True
ENABLE_CRF = True
ENABLE_TTA = True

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


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def save_mask(mask, path):
    ensure_dir(os.path.dirname(path))
    Image.fromarray(mask.astype(np.uint8)).save(path)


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


def get_gt_loader(gt_dir):
    def gt_loader_fn(image_path):
        gt_path = base.find_gt_path(gt_dir, image_path)
        if gt_path:
            return base.load_gt_mask(gt_path)
        return None

    return gt_loader_fn


def compute_miou(mask_dict, gt_loader_fn):
    ious = []
    details = []

    for path, pred in mask_dict.items():
        gt = gt_loader_fn(path)
        if gt is None:
            continue

        iou = base.compute_foreground_iou(pred, gt)
        ious.append(iou)
        details.append({
            "filename": os.path.basename(path),
            "iou": float(iou),
        })

    miou = float(np.mean(ious)) if len(ious) > 0 else 0.0
    return miou, ious, details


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

    fit_loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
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

    for img_tensor, path, img_raw_np in tqdm(
        inference_loader,
        desc="GMM + SD Alignment",
    ):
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
        "dataset": dataset,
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
    crf_processor,
    cfg,
    output_root,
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

    if not cfg.use_sam2:
        final_masks = gmm_masks_dict

    else:
        sam2_refiner.ablation_cfg = cfg
        final_masks = {}

        if cfg.use_tta:
            print("[Run] SAM2 + TTA...")
        else:
            print("[Run] SAM2...")

        for record in tqdm(image_records, desc=f"Run {cfg.name}"):
            path = record["image_path"]
            save_name = record["save_name"]
            raw_rgb = image_raw_dict[path]
            gmm_data = gmm_results[path]

            try:
                if cfg.use_tta:
                    tta_masks = []

                    for method in cfg.tta_methods:
                        aug_img, _ = base.TTAugmentor.apply(raw_rgb, method)
                        aug_gmm, _ = base.TTAugmentor.apply(
                            gmm_data["labels"],
                            method,
                        )

                        refined = sam2_refiner.refine_image(
                            image_rgb_orig=aug_img,
                            gmm_labels_orig=aug_gmm,
                            panicle_class=panicle_class,
                            confidence_map_orig=None,
                            return_stats=False,
                        )

                        reverted = base.TTAugmentor.revert(
                            refined,
                            method,
                            orig_shape=gmm_data["labels"].shape,
                        )

                        tta_masks.append(reverted)

                    if cfg.tta_fusion == "mean":
                        stack = np.stack(
                            [m.astype(np.float32) / 255.0 for m in tta_masks],
                            axis=0,
                        )
                        fused = (stack.mean(axis=0) > 0.5).astype(np.uint8) * 255
                    elif cfg.tta_fusion == "vote":
                        stack = np.stack([m > 127 for m in tta_masks], axis=0)
                        fused = (
                            stack.sum(axis=0) >= (len(tta_masks) / 2)
                        ).astype(np.uint8) * 255
                    else:
                        raise ValueError(f"Unknown TTA fusion: {cfg.tta_fusion}")

                    pred_mask = fused

                else:
                    pred_mask = sam2_refiner.refine_image(
                        image_rgb_orig=raw_rgb,
                        gmm_labels_orig=gmm_data["labels"],
                        panicle_class=panicle_class,
                        confidence_map_orig=gmm_data.get("confidence"),
                        return_stats=False,
                    )

                if cfg.use_crf and crf_processor is not None:
                    pred_mask = crf_processor.process(pred_mask, raw_rgb)

                final_masks[path] = pred_mask
                save_mask(pred_mask, os.path.join(mask_out_dir, save_name))

            except Exception as e:
                print(f"[WARN] Failed on {path}: {e}")
                pred_mask = gmm_masks_dict[path]
                final_masks[path] = pred_mask
                save_mask(pred_mask, os.path.join(mask_out_dir, save_name))

    miou, ious, details = compute_miou(final_masks, gt_loader_fn)

    result = {
        "dataset": dataset_name,
        "config_name": cfg.name,
        "miou": miou,
        "num_samples": len(ious),
        "config": cfg.to_dict(),
        "details": details,
    }

    save_json(result, os.path.join(cfg_out_dir, "result.json"))

    print(f"[RESULT] {dataset_name} | {cfg.name} | mIoU = {miou:.6f}")

    return result


def get_table1_configs():
    return [
        AblationConfig(
            name="T1_a_SD_GMM_coarse_only",
            use_sam2=False,
        ),
        AblationConfig(
            name="T1_b_SAM2_centroid_only",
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
            name="T1_c_SAM2_negative_points",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=False,
            use_negative_point=True,
            negative_source="leaf_bg",
            use_score_filter=False,
            use_iou_fallback=False,
            use_crf=False,
            use_tta=False,
        ),
        AblationConfig(
            name="T1_d_Score_IoU_fallback",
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
        AblationConfig(
            name="T1_e_Full_CRF",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=True,
            use_negative_point=True,
            negative_source="leaf_bg",
            use_score_filter=True,
            use_iou_fallback=True,
            use_crf=True,
            use_tta=False,
        ),
        AblationConfig(
            name="T1_f_Full_CRF_TTA",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=True,
            use_negative_point=True,
            negative_source="leaf_bg",
            use_score_filter=True,
            use_iou_fallback=True,
            use_crf=True,
            use_tta=True,
            tta_methods=DEFAULT_TTA_METHODS,
            tta_fusion=DEFAULT_TTA_FUSION,
        ),
    ]


def get_table2_configs():
    return [
        AblationConfig(
            name="T2_0_GMM_only_no_SAM2",
            use_sam2=False,
        ),
        AblationConfig(
            name="T2_1_Centroid_only",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=False,
            use_negative_point=False,
            use_score_filter=False,
            use_iou_fallback=False,
        ),
        AblationConfig(
            name="T2_2_Centroid_Neg_no_filter",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=False,
            use_negative_point=True,
            negative_source="leaf_bg",
            use_score_filter=False,
            use_iou_fallback=False,
        ),
        AblationConfig(
            name="T2_3_Centroid_Neg_Score",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=False,
            use_negative_point=True,
            negative_source="leaf_bg",
            use_score_filter=True,
            use_iou_fallback=False,
        ),
        AblationConfig(
            name="T2_4_Centroid_Neg_Score_IoU",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=False,
            use_negative_point=True,
            negative_source="leaf_bg",
            use_score_filter=True,
            use_iou_fallback=True,
        ),
        AblationConfig(
            name="T2_5_Full_Edge_Neg_Score_IoU",
            use_sam2=True,
            use_centroid_point=True,
            use_edge_point=True,
            use_negative_point=True,
            negative_source="leaf_bg",
            use_score_filter=True,
            use_iou_fallback=True,
        ),
    ]


def get_table3_configs():
    base_kwargs = dict(
        use_sam2=True,
        use_centroid_point=True,
        use_edge_point=True,
        use_score_filter=True,
        use_iou_fallback=True,
        use_crf=False,
        use_tta=False,
    )

    return [
        AblationConfig(
            name="T3_0_No_negative_points",
            use_negative_point=False,
            negative_source="none",
            **base_kwargs,
        ),
        AblationConfig(
            name="T3_1_Leaf_only",
            use_negative_point=True,
            negative_source="leaf",
            **base_kwargs,
        ),
        AblationConfig(
            name="T3_2_Background_only",
            use_negative_point=True,
            negative_source="bg",
            **base_kwargs,
        ),
        AblationConfig(
            name="T3_3_Leaf_Background_Ours",
            use_negative_point=True,
            negative_source="leaf_bg",
            **base_kwargs,
        ),
        AblationConfig(
            name="T3_4_Random_points_same_count",
            use_negative_point=True,
            negative_source="random",
            **base_kwargs,
        ),
        AblationConfig(
            name="T3_5_All_non_panicle_centroid",
            use_negative_point=True,
            negative_source="all_non_panicle",
            **base_kwargs,
        ),
    ]


def get_hyperparameter_configs():
    configs = []

    score_values = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    iou_values = [0.50, 0.60, 0.70, 0.80]

    for score in score_values:
        for iou in iou_values:
            configs.append(
                AblationConfig(
                    name=f"H_score_{score:.2f}_iou_{iou:.2f}",
                    use_sam2=True,
                    use_centroid_point=True,
                    use_edge_point=True,
                    use_negative_point=True,
                    negative_source="leaf_bg",
                    use_score_filter=True,
                    use_iou_fallback=True,
                    score_threshold=score,
                    iou_threshold=iou,
                )
            )

    for rho in [0.1, 0.2, 0.3, 0.4, 0.5]:
        configs.append(
            AblationConfig(
                name=f"H_neg_dist_ratio_{rho:.1f}",
                use_sam2=True,
                use_centroid_point=True,
                use_edge_point=True,
                use_negative_point=True,
                negative_source="leaf_bg",
                use_score_filter=True,
                use_iou_fallback=True,
                neg_dist_ratio=rho,
            )
        )

    for min_area in [50, 100, 200, 300, 500]:
        configs.append(
            AblationConfig(
                name=f"H_min_area_{min_area}",
                use_sam2=True,
                use_centroid_point=True,
                use_edge_point=True,
                use_negative_point=True,
                negative_source="leaf_bg",
                use_score_filter=True,
                use_iou_fallback=True,
                min_area=min_area,
            )
        )

    for max_comp in [5, 10, 15, 20, 30]:
        configs.append(
            AblationConfig(
                name=f"H_max_components_{max_comp}",
                use_sam2=True,
                use_centroid_point=True,
                use_edge_point=True,
                use_negative_point=True,
                negative_source="leaf_bg",
                use_score_filter=True,
                use_iou_fallback=True,
                max_components=max_comp,
            )
        )

    for area_thr in [1000, 1500, 2000, 2500, 3000]:
        configs.append(
            AblationConfig(
                name=f"H_edge_area_{area_thr}",
                use_sam2=True,
                use_centroid_point=True,
                use_edge_point=True,
                use_negative_point=True,
                negative_source="leaf_bg",
                use_score_filter=True,
                use_iou_fallback=True,
                edge_area_threshold=area_thr,
            )
        )

    return configs


def summarize_results(results, output_path):
    rows = []

    for r in results:
        cfg = r["config"]
        rows.append([
            r["dataset"],
            r["config_name"],
            f"{r['miou']:.6f}",
            r["num_samples"],
            cfg.get("use_sam2"),
            cfg.get("use_centroid_point"),
            cfg.get("use_edge_point"),
            cfg.get("use_negative_point"),
            cfg.get("negative_source"),
            cfg.get("use_score_filter"),
            cfg.get("use_iou_fallback"),
            cfg.get("use_crf"),
            cfg.get("use_tta"),
            cfg.get("score_threshold"),
            cfg.get("iou_threshold"),
            cfg.get("neg_dist_ratio"),
            cfg.get("min_area"),
            cfg.get("max_components"),
            cfg.get("edge_area_threshold"),
        ])

    header = [
        "dataset",
        "config_name",
        "miou",
        "num_samples",
        "use_sam2",
        "centroid",
        "edge",
        "negative",
        "negative_source",
        "score_filter",
        "iou_fallback",
        "crf",
        "tta",
        "score_threshold",
        "iou_threshold",
        "neg_dist_ratio",
        "min_area",
        "max_components",
        "edge_area_threshold",
    ]

    write_csv(output_path, rows, header)
    print(f"[OK] Summary CSV saved to: {output_path}")


def generate_heatmap_csv(results, output_path):
    heatmap_rows = []

    for r in results:
        name = r["config_name"]
        if not name.startswith("H_score_"):
            continue

        cfg = r["config"]
        heatmap_rows.append([
            cfg["score_threshold"],
            cfg["iou_threshold"],
            r["miou"],
        ])

    if len(heatmap_rows) == 0:
        return

    write_csv(
        output_path,
        heatmap_rows,
        ["score_threshold", "iou_threshold", "miou"],
    )

    print(f"[OK] Heatmap CSV saved to: {output_path}")


def main():
    seed_everything(RANDOM_SEED)

    ensure_dir(ABLATION_OUTPUT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    crf_processor = None
    if ENABLE_CRF:
        crf_processor = base.CRFPostProcessor()

    all_results = []

    for dataset_name, dataset_cfg in DATASETS.items():
        dataset_output_root = os.path.join(ABLATION_OUTPUT_DIR, dataset_name)
        ensure_dir(dataset_output_root)

        data_bundle = build_coarse_segmentation(
            dataset_name=dataset_name,
            dataset_cfg=dataset_cfg,
            device=device,
        )

        sam2_refiner = None

        if base.SAM2_AVAILABLE:
            print("\n[Load] Ablation SAM2 Refiner...")
            sam2_refiner = AblationSAM2Refiner(
                base.SAM2_LOCAL_CONFIG,
                base.SAM2_LOCAL_CHECKPOINT,
                device=base.SAM2_DEVICE,
                ablation_cfg=AblationConfig("init"),
            )
        else:
            print("[WARN] SAM2 unavailable. Only GMM-only configs can run.")

        table1_results = []
        table1_dir = os.path.join(dataset_output_root, "Table1_Overall_Pipeline")

        for cfg in get_table1_configs():
            if cfg.use_sam2 and sam2_refiner is None:
                continue

            r = run_single_ablation(
                dataset_name,
                data_bundle,
                sam2_refiner,
                crf_processor,
                cfg,
                table1_dir,
            )
            table1_results.append(r)
            all_results.append(r)

        summarize_results(
            table1_results,
            os.path.join(table1_dir, "table1_summary.csv"),
        )

        table2_results = []
        table2_dir = os.path.join(dataset_output_root, "Table2_SAM2_Module")

        for cfg in get_table2_configs():
            if cfg.use_sam2 and sam2_refiner is None:
                continue

            r = run_single_ablation(
                dataset_name,
                data_bundle,
                sam2_refiner,
                crf_processor,
                cfg,
                table2_dir,
            )
            table2_results.append(r)
            all_results.append(r)

        summarize_results(
            table2_results,
            os.path.join(table2_dir, "table2_summary.csv"),
        )

        table3_results = []
        table3_dir = os.path.join(dataset_output_root, "Table3_Negative_Point")

        for cfg in get_table3_configs():
            if cfg.use_sam2 and sam2_refiner is None:
                continue

            r = run_single_ablation(
                dataset_name,
                data_bundle,
                sam2_refiner,
                crf_processor,
                cfg,
                table3_dir,
            )
            table3_results.append(r)
            all_results.append(r)

        summarize_results(
            table3_results,
            os.path.join(table3_dir, "table3_summary.csv"),
        )

        hyper_results = []
        hyper_dir = os.path.join(dataset_output_root, "Hyperparameter_Sensitivity")

        for cfg in get_hyperparameter_configs():
            if cfg.use_sam2 and sam2_refiner is None:
                continue

            r = run_single_ablation(
                dataset_name,
                data_bundle,
                sam2_refiner,
                crf_processor,
                cfg,
                hyper_dir,
            )
            hyper_results.append(r)
            all_results.append(r)

        summarize_results(
            hyper_results,
            os.path.join(hyper_dir, "hyperparameter_summary.csv"),
        )

        generate_heatmap_csv(
            hyper_results,
            os.path.join(hyper_dir, "score_iou_heatmap.csv"),
        )

    summarize_results(
        all_results,
        os.path.join(ABLATION_OUTPUT_DIR, "all_ablation_summary.csv"),
    )

    print("\n" + "=" * 80)
    print("[DONE] All ablation experiments completed.")
    print(f"Output directory: {ABLATION_OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
