


import os
import cv2
import math
import torch
import random
import argparse
import warnings
import numpy as np

from tqdm import tqdm
from pathlib import Path
from PIL import Image
from sklearn.mixture import GaussianMixture
from scipy.optimize import linear_sum_assignment
import torch.nn.functional as F

try:
    from diffusers import StableDiffusionPipeline
except ImportError:
    print("[Install] 需要安装 diffusers 和 transformers:")
    print("  pip install diffusers transformers accelerate")
    raise

import torchvision.transforms as T

warnings.filterwarnings("ignore")


TEST_DIR      = r"F:\Rice_seg\UAV\data_12m_test\images"
GT_DIR        = r"F:\Rice_seg\UAV\data_12m_test\masks"
OUTPUT_DIR    = r"GMM_SD_UNET_Test_v1_FIXED_UAV"

DEFAULT_NUM_CLUSTERS = 3
DEFAULT_IMG_SIZE     = 1120
TRAIN_LIMIT          = None

DINO_PATCH    = 14
DINO_NAME     = "dinov2_vitb14"

SD_MODEL      = "runwayml/stable-diffusion-v1-5"
DEFAULT_SD_TIMESTEP = 100
SD_SIZE       = 512

CLASS_NAMES   = ["Rice panicle"]

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


set_seed()


class ModelManager:
    pass

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self):
        self.dino = None
        self.sd_pipe = None
        self.sd_unet = None
        self.sd_vae = None
        self.sd_text = None
        self.sd_tok = None
        self.sd_sched = None
        self._dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    def get_dino(self):
        if self.dino is not None:
            return self.dino

        print(f"[Model] Loading DINOv2 ({DINO_NAME})...")
        self.dino = torch.hub.load("facebookresearch/dinov2", DINO_NAME)
        self.dino.to(DEVICE).eval()
        print("[Model] DINOv2 ready")
        return self.dino

    def get_sd(self):
        if self.sd_pipe is not None:
            return (
                self.sd_pipe,
                self.sd_unet,
                self.sd_vae,
                self.sd_text,
                self.sd_tok,
                self.sd_sched,
            )

        print(f"[Model] Loading Stable Diffusion ({SD_MODEL})...")

        pipe = StableDiffusionPipeline.from_pretrained(
            SD_MODEL,
            torch_dtype=self._dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe = pipe.to(DEVICE)

        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()

        self.sd_pipe = pipe
        self.sd_unet  = pipe.unet
        self.sd_vae   = pipe.vae
        self.sd_text  = pipe.text_encoder
        self.sd_tok   = pipe.tokenizer
        self.sd_sched = pipe.scheduler

        self.sd_sched.set_timesteps(1000)

        print("[Model] Stable Diffusion ready")

        return (
            self.sd_pipe,
            self.sd_unet,
            self.sd_vae,
            self.sd_text,
            self.sd_tok,
            self.sd_sched,
        )

    def clear_cache(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self, name=None):
        if name == "dino" or name is None:
            self.dino = None

        if name in ("sd", None):
            self.sd_pipe = None
            self.sd_unet = None
            self.sd_vae = None
            self.sd_text = None
            self.sd_tok = None
            self.sd_sched = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if name is None:
            print("[Model] All models unloaded")


MODELS = ModelManager()


class DINOv2GMMCluster:
    pass

    def __init__(self, img_size=DEFAULT_IMG_SIZE, n_clusters=DEFAULT_NUM_CLUSTERS):
        assert img_size % DINO_PATCH == 0, (
            f"img_size={img_size} 必须能被 DINO_PATCH={DINO_PATCH} 整除"
        )

        self.img_size = img_size
        self.n_clusters = n_clusters
        self.dino = MODELS.get_dino()

        self.transform = T.Compose([
            T.Resize((self.img_size, self.img_size)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    @torch.no_grad()
    def extract(self, image):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        t = self.transform(image).unsqueeze(0).to(DEVICE)

        out = self.dino.forward_features(t)
        feat = out["x_norm_patchtokens"]
        feat = F.normalize(feat, dim=-1)

        patch_h = self.img_size // DINO_PATCH
        patch_w = self.img_size // DINO_PATCH

        return feat[0].cpu().numpy(), patch_h, patch_w

    def fit_gmm(self, features):
        gmm = GaussianMixture(
            n_components=self.n_clusters,
            covariance_type="full",
            random_state=SEED,
            max_iter=200,
            init_params="kmeans",
            reg_covar=1e-4,
        )

        gmm.fit(features)
        labels = gmm.predict(features)
        probs  = gmm.predict_proba(features)

        return labels, probs, gmm

    @staticmethod
    def patches_to_pixels(labels, patch_h, patch_w, out_h, out_w):
        patch_mask = labels.reshape(patch_h, patch_w).astype(np.uint8)
        mask = cv2.resize(
            patch_mask,
            (out_w, out_h),
            interpolation=cv2.INTER_NEAREST,
        )
        return mask


class SDCrossAttentionExtractor:
    def __init__(
        self,
        timestep=DEFAULT_SD_TIMESTEP,
        use_attention_prob=False,
    ):
        _, self.unet, self.vae, self.text_enc, self.tokenizer, self.scheduler = MODELS.get_sd()

        self.dtype = MODELS._dtype
        self.timestep = int(timestep)
        self.use_attention_prob = use_attention_prob

    def encode_prompt(self, prompts):
        if isinstance(prompts, str):
            prompts = [prompts]

        text_input = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        input_ids = text_input.input_ids.to(DEVICE)

        with torch.no_grad():
            text_emb = self.text_enc(input_ids)[0]

        tokens_list = []
        for ids in input_ids:
            toks = self.tokenizer.convert_ids_to_tokens(ids)
            tokens_list.append(toks)

        return text_emb, tokens_list

    @staticmethod
    def _clean_token(tok):
        return (
            tok.replace("</w>", "")
               .replace("<|", "")
               .replace("|>", "")
               .lower()
        )

    def _find_target_token_indices(self, tokens, class_name):
        words = class_name.lower().split()
        indices = []

        for i, tok in enumerate(tokens):
            clean = self._clean_token(tok)

            if clean in ("startoftext", "endoftext", "pad", "s", "/s", ""):
                continue

            for w in words:
                if w in clean or clean in w:
                    indices.append(i)

        if not indices:
            start = 2
            end = min(len(tokens) - 2, 8)
            indices = list(range(start, end))

        return sorted(list(set(indices)))

    def _prepare_timestep(self):
        max_t = getattr(self.scheduler.config, "num_train_timesteps", 1000) - 1
        t_val = max(0, min(int(self.timestep), int(max_t)))
        return torch.tensor([t_val], device=DEVICE, dtype=torch.long)

    @torch.no_grad()
    def extract(
        self,
        image,
        prompt,
        class_name=None,
        target_token_idx=None,
    ):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        sd_transform = T.Compose([
            T.Resize((SD_SIZE, SD_SIZE)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

        img_tensor = sd_transform(image).unsqueeze(0).to(DEVICE).to(self.dtype)

        latents = self.vae.encode(img_tensor).latent_dist.sample()
        latents = latents * self.vae.config.scaling_factor

        noise = torch.randn_like(latents)
        t = self._prepare_timestep()
        noisy_latents = self.scheduler.add_noise(latents, noise, t)

        text_emb, tokens_list = self.encode_prompt(prompt)

        if target_token_idx is None:
            if class_name is None:
                class_name = prompt
            target_token_idx = self._find_target_token_indices(tokens_list[0], class_name)

        if isinstance(target_token_idx, int):
            target_token_idx = [target_token_idx]

        target_token_idx = [
            int(i) for i in target_token_idx
            if 0 <= int(i) < self.tokenizer.model_max_length
        ]

        if len(target_token_idx) == 0:
            target_token_idx = [2, 3, 4]

        attn_records = {}
        hooks = []

        def make_hook(layer_name):
            def hook_fn(module, inp, out):
                hidden = inp[0] if isinstance(inp, tuple) else inp

                if hidden.dim() != 3:
                    return

                B, N, _ = hidden.shape

                h_float = math.sqrt(N)
                if int(h_float) ** 2 != N:
                    return

                proj_dtype = module.to_q.weight.dtype

                hidden_proj = hidden.to(dtype=proj_dtype)
                enc_proj = text_emb.to(device=hidden.device, dtype=proj_dtype)

                query = module.to_q(hidden_proj)
                key = module.to_k(enc_proj)

                query = query.float()
                key = key.float()

                n_heads = module.heads
                d_head = query.shape[-1] // n_heads

                q = query.view(B, N, n_heads, d_head).transpose(1, 2)
                k = key.view(B, -1, n_heads, d_head).transpose(1, 2)

                scores = torch.matmul(q, k.transpose(-2, -1)) * (d_head ** -0.5)
                scores = torch.nan_to_num(
                    scores,
                    nan=0.0,
                    posinf=10.0,
                    neginf=-10.0,
                )

                if self.use_attention_prob:
                    attn_all = torch.softmax(scores, dim=-1)
                    target_map = attn_all[..., target_token_idx].mean(dim=-1)
                else:
                    target_map = scores[..., target_token_idx].mean(dim=-1)

                attn = target_map.mean(dim=1)

                h = w = int(math.sqrt(N))
                attn_map = attn.view(B, h, w)[0]
                attn_map = torch.nan_to_num(attn_map, nan=0.0)

                attn_records[layer_name] = {
                    "map": attn_map.detach().cpu(),
                    "size": (h, w),
                }

            return hook_fn

        try:
            layer_idx = 0

            for block in self.unet.down_blocks:
                if hasattr(block, "attentions"):
                    for attn in block.attentions:
                        for trans in attn.transformer_blocks:
                            h = trans.attn2.register_forward_hook(
                                make_hook(f"down_{layer_idx}")
                            )
                            hooks.append(h)
                            layer_idx += 1

            if hasattr(self.unet.mid_block, "attentions"):
                for attn in self.unet.mid_block.attentions:
                    for trans in attn.transformer_blocks:
                        h = trans.attn2.register_forward_hook(
                            make_hook(f"mid_{layer_idx}")
                        )
                        hooks.append(h)
                        layer_idx += 1

            for block in self.unet.up_blocks:
                if hasattr(block, "attentions"):
                    for attn in block.attentions:
                        for trans in attn.transformer_blocks:
                            h = trans.attn2.register_forward_hook(
                                make_hook(f"up_{layer_idx}")
                            )
                            hooks.append(h)
                            layer_idx += 1

            _ = self.unet(
                noisy_latents.to(self.dtype),
                t,
                encoder_hidden_states=text_emb.to(self.dtype),
            ).sample

        finally:
            for h in hooks:
                h.remove()

        if not attn_records:
            print("  [Warning] No cross-attention captured, returning uniform")
            return torch.ones((SD_SIZE // 8, SD_SIZE // 8)) / ((SD_SIZE // 8) ** 2), {}

        target_size = (SD_SIZE // 8, SD_SIZE // 8)
        aggregated = None

        for _, info in attn_records.items():
            attn = info["map"].unsqueeze(0).unsqueeze(0)
            attn_up = F.interpolate(
                attn,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )[0, 0]

            attn_min = attn_up.min()
            attn_max = attn_up.max()

            if attn_max > attn_min:
                attn_norm = (attn_up - attn_min) / (attn_max - attn_min)
            else:
                attn_norm = torch.zeros_like(attn_up)

            aggregated = attn_norm if aggregated is None else aggregated + attn_norm

        aggregated = aggregated / max(len(attn_records), 1)
        aggregated = torch.nan_to_num(aggregated, nan=0.0)

        return aggregated, attn_records


class CrossAttentionAligner:
    def __init__(
        self,
        n_clusters=DEFAULT_NUM_CLUSTERS,
        timestep=DEFAULT_SD_TIMESTEP,
        use_attention_prob=False,
    ):
        self.n_clusters = n_clusters
        self.sd_attn = SDCrossAttentionExtractor(
            timestep=timestep,
            use_attention_prob=use_attention_prob,
        )

    @staticmethod
    def _background_prompts():
        return [
            "a photo of soil",
            "a photo of leaves",
            "a photo of rice field background",
            "a photo of field background",
        ]

    @staticmethod
    def _class_prompts(cls_name):
        if cls_name.lower() in ("rice panicle", "panicle"):
            return [
                "a photo of rice panicle",
                "a close-up photo of rice panicle",
                "rice panicle in a paddy field",
                "grain head of rice plant",
                "rice inflorescence",
            ]

        return [
            f"a photo of {cls_name}",
            f"a close-up photo of {cls_name}",
        ]

    def _extract_average_attention(self, image, cls_name):
        if cls_name == "background":
            prompts = self._background_prompts()
        else:
            prompts = self._class_prompts(cls_name)

        maps = []

        for p in prompts:
            attn_map, _ = self.sd_attn.extract(
                image=image,
                prompt=p,
                class_name=cls_name,
            )
            maps.append(attn_map)

        return torch.stack(maps, dim=0).mean(dim=0)

    def align(self, image, cluster_mask, class_names=None):
        if class_names is None:
            class_names = CLASS_NAMES

        all_names = ["background"] + list(class_names)
        K = self.n_clusters
        C = len(all_names)
        H, W = cluster_mask.shape

        class_attns = []

        print(f"    Extracting cross-attention for {len(class_names)} classes + background...")

        for cls_name in all_names:
            print(f"      - {cls_name}")
            attn_map = self._extract_average_attention(image, cls_name)
            class_attns.append(attn_map)

        class_attns = torch.stack(class_attns, dim=0)

        class_attns_up = F.interpolate(
            class_attns.unsqueeze(1),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )[:, 0]

        sim_matrix = np.zeros((K, C), dtype=np.float32)

        for k in range(K):
            k_mask = cluster_mask == k

            if k_mask.sum() == 0:
                continue

            for c in range(C):
                vals = class_attns_up[c][k_mask].detach().cpu().numpy()
                vals = vals[np.isfinite(vals)]

                if len(vals) == 0:
                    sim_matrix[k, c] = 0.0
                    continue

                mean_val = float(vals.mean())
                p90_val = float(np.percentile(vals, 90)) if len(vals) > 10 else mean_val

                sim_matrix[k, c] = 0.7 * mean_val + 0.3 * p90_val

        if C == 2:
            fg_margin = sim_matrix[:, 1] - sim_matrix[:, 0]

            cluster_areas = np.array([
                (cluster_mask == k).sum()
                for k in range(K)
            ])

            assignment = {
                int(k): 0
                for k in range(K)
            }

            margin_threshold = 0.02
            fg_candidates = np.where(fg_margin > margin_threshold)[0]

            if len(fg_candidates) > 0:
                for k in fg_candidates:
                    assignment[int(k)] = 1
            else:
                best_fg = int(np.argmax(fg_margin))
                assignment[best_fg] = 1

            largest_cluster = int(np.argmax(cluster_areas))

            if fg_margin[largest_cluster] < 0.06:
                assignment[largest_cluster] = 0

        else:
            col_ind = sim_matrix.argmax(axis=1)
            row_ind = np.arange(K)

            assignment = {
                int(r): int(c)
                for r, c in zip(row_ind, col_ind)
            }

        aligned = np.zeros_like(cluster_mask, dtype=np.uint8)

        for k in range(K):
            c = assignment.get(k, 0)
            aligned[cluster_mask == k] = c

        return aligned, sim_matrix, assignment, class_attns_up


def evaluate(pred_mask, gt_mask, num_classes):
    if pred_mask.shape != gt_mask.shape:
        gt_mask = cv2.resize(
            gt_mask,
            (pred_mask.shape[1], pred_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    pred_mask = pred_mask.astype(np.uint8)
    gt_mask = gt_mask.astype(np.uint8)

    ious = []
    class_accs = []

    for c in range(num_classes):
        pred_c = pred_mask == c
        gt_c = gt_mask == c

        inter = np.logical_and(pred_c, gt_c).sum()
        union = np.logical_or(pred_c, gt_c).sum()

        iou = inter / union if union > 0 else 0.0
        ious.append(float(iou))

        if gt_c.sum() > 0:
            correct = np.logical_and(pred_c, gt_c).sum()
            class_acc = correct / gt_c.sum()
        else:
            class_acc = 0.0

        class_accs.append(float(class_acc))

    acc = float((pred_mask == gt_mask).mean())

    return {
        "miou": float(np.mean(ious)),
        "acc": acc,
        "ious": ious,
        "class_accs": class_accs,
    }


def evaluate_cluster_foreground_success(cluster_mask, aligned_mask, gt_mask):
    if gt_mask.shape != cluster_mask.shape:
        gt_mask = cv2.resize(
            gt_mask,
            (cluster_mask.shape[1], cluster_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    if aligned_mask.shape != cluster_mask.shape:
        aligned_mask = cv2.resize(
            aligned_mask,
            (cluster_mask.shape[1], cluster_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    gt_mask = gt_mask.astype(np.uint8)
    aligned_mask = aligned_mask.astype(np.uint8)

    gt_fg = gt_mask > 0
    pred_fg = aligned_mask > 0

    inter = np.logical_and(pred_fg, gt_fg).sum()
    union = np.logical_or(pred_fg, gt_fg).sum()

    foreground_iou = float(inter / union) if union > 0 else 0.0

    cluster_ids = np.unique(cluster_mask)
    cluster_fg_ious = {}

    for k in cluster_ids:
        k_mask = cluster_mask == k

        inter_k = np.logical_and(k_mask, gt_fg).sum()
        union_k = np.logical_or(k_mask, gt_fg).sum()

        iou_k = float(inter_k / union_k) if union_k > 0 else 0.0
        cluster_fg_ious[int(k)] = iou_k

    best_cluster = max(cluster_fg_ious, key=cluster_fg_ious.get)

    pred_fg_clusters = []

    for k in cluster_ids:
        k_mask = cluster_mask == k

        if k_mask.sum() == 0:
            continue

        if np.logical_and(k_mask, pred_fg).sum() > 0:
            pred_fg_clusters.append(int(k))

    success = int(best_cluster) in pred_fg_clusters

    return {
        "success": bool(success),
        "best_cluster": int(best_cluster),
        "pred_fg_clusters": pred_fg_clusters,
        "cluster_fg_ious": cluster_fg_ious,
        "foreground_iou": foreground_iou,
    }


def normalize_gt_mask(gt_mask, num_classes):
    if gt_mask is None:
        return None

    if num_classes == 2:
        if gt_mask.max() > 1:
            gt_mask = (gt_mask > 0).astype(np.uint8)
        else:
            gt_mask = gt_mask.astype(np.uint8)

    return gt_mask


def visualize(
    image_rgb,
    cluster_mask,
    aligned_mask,
    gt_mask,
    attn_maps,
    class_names,
    save_path,
    sim_matrix=None,
    n_clusters=DEFAULT_NUM_CLUSTERS,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = len(class_names)
    ncols = 4 + C
    nrows = 2 if sim_matrix is not None else 1

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.5 * ncols, 3.5 * nrows),
    )

    if nrows == 1:
        axes = axes.reshape(1, -1)

    def show(ax, img, title, cmap=None, vmin=None, vmax=None):
        if cmap:
            ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    idx = 0

    show(axes[0, idx], image_rgb, "Original")
    idx += 1

    show(
        axes[0, idx],
        cluster_mask,
        f"GMM Cluster K={n_clusters}",
        "tab10",
        0,
        max(n_clusters - 1, 1),
    )
    idx += 1

    show(
        axes[0, idx],
        aligned_mask,
        "Binary Result",
        "gray",
        0,
        1,
    )
    idx += 1

    show(
        axes[0, idx],
        gt_mask,
        "Ground Truth",
        "gray",
        0,
        1,
    )
    idx += 1

    if attn_maps is not None:
        for c in range(C):
            attn = attn_maps[c].cpu().numpy() if torch.is_tensor(attn_maps[c]) else attn_maps[c]
            show(axes[0, idx], attn, f"Attn: {class_names[c]}", "hot")
            idx += 1

    if sim_matrix is not None:
        im = axes[1, 0].imshow(sim_matrix, cmap="Blues", aspect="auto")
        axes[1, 0].set_xlabel("Classes")
        axes[1, 0].set_ylabel("Clusters")
        axes[1, 0].set_title("Cluster-Class Similarity")
        axes[1, 0].set_xticks(range(C))
        axes[1, 0].set_xticklabels(class_names, rotation=30, ha="right")
        axes[1, 0].set_yticks(range(n_clusters))
        plt.colorbar(im, ax=axes[1, 0])

        for j in range(1, ncols):
            axes[1, j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"    Vis saved: {save_path}")


def save_colored_cluster_mask(mask, path, num_classes):
    pass


    colors = np.array([
        [0, 0, 0],
        [0, 0, 255],
        [0, 255, 0],
        [255, 0, 0],
        [0, 255, 255],
        [255, 0, 255],
        [255, 255, 0],
        [128, 128, 128],
    ], dtype=np.uint8)

    h, w = mask.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)

    for c in range(min(num_classes, len(colors))):
        colored[mask == c] = colors[c]

    cv2.imwrite(path, colored)


def save_binary_foreground_mask(mask, path):
    pass


    binary = np.zeros_like(mask, dtype=np.uint8)
    binary[mask > 0] = 255
    cv2.imwrite(path, binary)


def get_gt_path_for_image(img_file, gt_dir):
    if not gt_dir or not os.path.exists(gt_dir):
        return None

    base = img_file.rsplit(".", 1)[0]

    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        cand = os.path.join(gt_dir, base + ext)
        if os.path.exists(cand):
            return cand

    return None


def compute_similarity_for_one(
    image_pil,
    cluster_mask,
    class_names,
    n_clusters,
    timestep,
    use_attention_prob=False,
):
    pass


    aligner = CrossAttentionAligner(
        n_clusters=n_clusters,
        timestep=timestep,
        use_attention_prob=use_attention_prob,
    )

    all_names = ["background"] + list(class_names)
    K = n_clusters
    C = len(all_names)
    H, W = cluster_mask.shape

    class_attns = []

    print(f"    Extracting cross-attention for global class judgment...")

    for cls_name in all_names:
        print(f"      - {cls_name}")
        attn_map = aligner._extract_average_attention(image_pil, cls_name)
        class_attns.append(attn_map)

    class_attns = torch.stack(class_attns, dim=0)

    class_attns_up = F.interpolate(
        class_attns.unsqueeze(1),
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )[:, 0]

    sim_matrix = np.zeros((K, C), dtype=np.float32)

    for k in range(K):
        k_mask = cluster_mask == k

        if k_mask.sum() == 0:
            continue

        for c in range(C):
            vals = class_attns_up[c][k_mask].detach().cpu().numpy()
            vals = vals[np.isfinite(vals)]

            if len(vals) == 0:
                sim_matrix[k, c] = 0.0
                continue

            mean_val = float(vals.mean())
            p90_val = float(np.percentile(vals, 90)) if len(vals) > 10 else mean_val

            sim_matrix[k, c] = 0.7 * mean_val + 0.3 * p90_val

    return sim_matrix, class_attns_up


def decide_global_assignment(
    global_sim_matrix,
    global_cluster_area,
    class_names,
    margin_threshold=0.02,
    largest_bg_margin=0.06,
):
    pass


    all_names = ["background"] + list(class_names)
    K, C = global_sim_matrix.shape

    print("\n[Global Classification]")
    print("Global similarity matrix:")
    print(np.round(global_sim_matrix, 4))

    if C == 2:
        fg_margin = global_sim_matrix[:, 1] - global_sim_matrix[:, 0]

        assignment = {
            int(k): 0
            for k in range(K)
        }

        fg_candidates = np.where(fg_margin > margin_threshold)[0]

        if len(fg_candidates) > 0:
            for k in fg_candidates:
                assignment[int(k)] = 1
        else:
            best_fg = int(np.argmax(fg_margin))
            assignment[best_fg] = 1

        largest_cluster = int(np.argmax(global_cluster_area))

        if fg_margin[largest_cluster] < largest_bg_margin:
            assignment[largest_cluster] = 0

        print("Foreground margin:")
        print(np.round(fg_margin, 4))
        print(f"Largest global cluster: {largest_cluster}")
        print(f"Global assignment: {assignment}")

    else:
        assignment = {}

        for k in range(K):
            assignment[int(k)] = int(np.argmax(global_sim_matrix[k]))

        print(f"Global assignment: {assignment}")

    return assignment


def apply_global_assignment(cluster_mask, assignment):
    pass


    aligned = np.zeros_like(cluster_mask, dtype=np.uint8)

    for k, c in assignment.items():
        aligned[cluster_mask == int(k)] = int(c)

    return aligned


def run(
    test_dir=TEST_DIR,
    gt_dir=GT_DIR,
    out_dir=OUTPUT_DIR,
    n_clusters=DEFAULT_NUM_CLUSTERS,
    limit=TRAIN_LIMIT,
    class_names=None,
    img_size=DEFAULT_IMG_SIZE,
    timestep=DEFAULT_SD_TIMESTEP,
    use_attention_prob=False,
):
    if class_names is None:
        class_names = CLASS_NAMES

    assert img_size % DINO_PATCH == 0, (
        f"img_size={img_size} 必须能被 DINO_PATCH={DINO_PATCH} 整除"
    )

    print(f"\n{'#' * 60}")
    print("# Global GMM Clustering + Unified SD UNet Class Judgment")
    print(f"# Dataset:  {test_dir}")
    print(f"# Output:   {out_dir}")
    print(f"# Classes:  {class_names}")
    print(f"# Clusters: {n_clusters}")
    print(f"# DINO img_size: {img_size}")
    print(f"# SD timestep: {timestep}")
    print(f"# Attention prob: {use_attention_prob}")
    print(f"{'#' * 60}\n")

    os.makedirs(out_dir, exist_ok=True)

    cluster_dir = os.path.join(out_dir, "cluster_results")
    classification_dir = os.path.join(out_dir, "classification_results")
    visualization_dir = os.path.join(out_dir, "visualization_results")

    os.makedirs(cluster_dir, exist_ok=True)
    os.makedirs(classification_dir, exist_ok=True)
    os.makedirs(visualization_dir, exist_ok=True)

    imgs = sorted([
        f for f in os.listdir(test_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
    ])

    if limit:
        imgs = imgs[:limit]

    print(f"[Info] {len(imgs)} images to process")
    print(f"[Info] Cluster dir:        {cluster_dir}")
    print(f"[Info] Classification dir: {classification_dir}")
    print(f"[Info] Visualization dir:  {visualization_dir}")

    print("\n[Info] Pre-loading models...")
    MODELS.get_dino()
    MODELS.get_sd()
    print("[Info] Models ready\n")


    print("\n" + "=" * 60)
    print("[Stage 1] Extract DINOv2 features for all images")
    print("=" * 60)

    clusterer = DINOv2GMMCluster(
        img_size=img_size,
        n_clusters=n_clusters,
    )

    image_records = []
    all_features = []

    for img_file in tqdm(imgs, desc="Extracting DINO features"):
        img_path = os.path.join(test_dir, img_file)
        name = Path(img_file).stem

        img_bgr = cv2.imread(str(img_path))

        if img_bgr is None:
            print(f"[Warning] Cannot read image: {img_path}")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        features, ph, pw = clusterer.extract(img_pil)

        start_idx = len(all_features)
        all_features.append(features)

        gt_path = get_gt_path_for_image(img_file, gt_dir)

        image_records.append({
            "name": name,
            "img_file": img_file,
            "img_path": img_path,
            "gt_path": gt_path,
            "img_rgb": img_rgb,
            "img_pil": img_pil,
            "features": features,
            "patch_h": ph,
            "patch_w": pw,
            "height": img_rgb.shape[0],
            "width": img_rgb.shape[1],
        })

    if len(image_records) == 0:
        print("[Error] No valid images found.")
        return []

    all_features_np = np.concatenate(all_features, axis=0)

    print(f"[Info] Total patch features: {all_features_np.shape}")


    print("\n" + "=" * 60)
    print("[Stage 2] Fit one GLOBAL GMM using all image features")
    print("=" * 60)

    global_gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type="full",
        random_state=SEED,
        max_iter=200,
        init_params="kmeans",
        reg_covar=1e-4,
    )

    global_gmm.fit(all_features_np)

    print("[Info] Global GMM fitted.")


    print("\n" + "=" * 60)
    print("[Stage 3] Generate cluster masks for all images")
    print("=" * 60)

    global_cluster_area = np.zeros(n_clusters, dtype=np.float64)

    for rec in tqdm(image_records, desc="Generating cluster masks"):
        labels = global_gmm.predict(rec["features"])

        cluster_mask = clusterer.patches_to_pixels(
            labels,
            rec["patch_h"],
            rec["patch_w"],
            rec["height"],
            rec["width"],
        )

        rec["cluster_mask"] = cluster_mask

        for k in range(n_clusters):
            global_cluster_area[k] += float((cluster_mask == k).sum())

        cluster_save_path = os.path.join(
            cluster_dir,
            f"{rec['name']}_cluster.png"
        )

        save_colored_cluster_mask(
            cluster_mask,
            cluster_save_path,
            n_clusters,
        )

    print("[Info] Global cluster areas:")
    print(global_cluster_area)


    print("\n" + "=" * 60)
    print("[Stage 4] Compute cluster-class similarity for all images")
    print("=" * 60)

    C = len(class_names) + 1

    global_sim_sum = np.zeros((n_clusters, C), dtype=np.float64)
    global_sim_weight = np.zeros((n_clusters, C), dtype=np.float64)

    for rec in tqdm(image_records, desc="Computing SD similarity"):
        print(f"\n[Similarity] {rec['name']}")

        sim_matrix, attn_maps = compute_similarity_for_one(
            image_pil=rec["img_pil"],
            cluster_mask=rec["cluster_mask"],
            class_names=class_names,
            n_clusters=n_clusters,
            timestep=timestep,
            use_attention_prob=use_attention_prob,
        )

        rec["sim_matrix"] = sim_matrix
        rec["attn_maps"] = attn_maps

        cluster_mask = rec["cluster_mask"]

        for k in range(n_clusters):
            area = float((cluster_mask == k).sum())

            if area <= 0:
                continue

            for c in range(C):
                global_sim_sum[k, c] += sim_matrix[k, c] * area
                global_sim_weight[k, c] += area

        MODELS.clear_cache()

    global_sim_matrix = np.zeros_like(global_sim_sum, dtype=np.float32)

    valid = global_sim_weight > 0
    global_sim_matrix[valid] = (
        global_sim_sum[valid] / global_sim_weight[valid]
    ).astype(np.float32)


    print("\n" + "=" * 60)
    print("[Stage 5] Decide one GLOBAL cluster-to-class assignment")
    print("=" * 60)

    global_assignment = decide_global_assignment(
        global_sim_matrix=global_sim_matrix,
        global_cluster_area=global_cluster_area,
        class_names=class_names,
    )


    print("\n" + "=" * 60)
    print("[Stage 6] Apply global assignment to all images")
    print("=" * 60)

    all_metrics = []
    vis_names = ["background"] + list(class_names)

    for rec in tqdm(image_records, desc="Saving final results"):
        name = rec["name"]
        cluster_mask = rec["cluster_mask"]

        aligned = apply_global_assignment(
            cluster_mask,
            global_assignment,
        )

        rec["aligned_mask"] = aligned

        classification_save_path = os.path.join(
            classification_dir,
            f"{name}_binary.png"
        )

        save_binary_foreground_mask(
            aligned,
            classification_save_path,
        )

        gt_mask = None

        if rec["gt_path"] and os.path.exists(rec["gt_path"]):
            gt_mask = cv2.imread(str(rec["gt_path"]), cv2.IMREAD_GRAYSCALE)
            gt_mask = normalize_gt_mask(gt_mask, len(class_names) + 1)

        gt_for_vis = gt_mask if gt_mask is not None else np.zeros_like(cluster_mask)

        visualization_save_path = os.path.join(
            visualization_dir,
            f"{name}_vis.png"
        )

        visualize(
            rec["img_rgb"],
            cluster_mask,
            aligned,
            gt_for_vis,
            rec.get("attn_maps", None),
            vis_names,
            visualization_save_path,
            sim_matrix=rec.get("sim_matrix", None),
            n_clusters=n_clusters,
        )

        if gt_mask is not None:
            metrics = evaluate(
                aligned,
                gt_mask,
                len(class_names) + 1,
            )

            fg_eval = evaluate_cluster_foreground_success(
                cluster_mask=cluster_mask,
                aligned_mask=aligned,
                gt_mask=gt_mask,
            )

            metrics["name"] = name
            metrics["foreground_iou"] = fg_eval["foreground_iou"]
            metrics["cluster_class_success"] = fg_eval["success"]
            metrics["best_fg_cluster"] = fg_eval["best_cluster"]
            metrics["pred_fg_clusters"] = fg_eval["pred_fg_clusters"]
            metrics["cluster_fg_ious"] = fg_eval["cluster_fg_ious"]

            all_metrics.append(metrics)


    result_path = os.path.join(out_dir, "results.txt")

    with open(result_path, "w", encoding="utf-8") as f:
        f.write("Global GMM + Unified SD UNet Class Judgment\n")
        f.write("=" * 50 + "\n")
        f.write(f"Images: {len(image_records)}\n")
        f.write(f"Classes: {vis_names}\n")
        f.write(f"Clusters: {n_clusters}\n")
        f.write(f"Img size: {img_size}\n")
        f.write(f"SD timestep: {timestep}\n")
        f.write(f"Use attention prob: {use_attention_prob}\n\n")

        f.write("Global cluster areas:\n")
        f.write(str(global_cluster_area.tolist()) + "\n\n")

        f.write("Global similarity matrix:\n")
        f.write(str(np.round(global_sim_matrix, 6).tolist()) + "\n\n")

        f.write("Global assignment:\n")
        f.write(str(global_assignment) + "\n\n")

        if all_metrics:
            avg_miou = np.mean([m["miou"] for m in all_metrics])
            avg_acc = np.mean([m["acc"] for m in all_metrics])
            avg_fg_iou = np.mean([m["foreground_iou"] for m in all_metrics])

            f.write("Evaluation:\n")
            f.write(f"mIoU: {avg_miou:.4f}\n")
            f.write(f"Acc: {avg_acc:.4f}\n")
            f.write(f"Foreground IoU: {avg_fg_iou:.4f}\n\n")

            for c in range(len(vis_names)):
                c_ious = [
                    m["ious"][c]
                    for m in all_metrics
                    if c < len(m["ious"])
                ]

                c_accs = [
                    m["class_accs"][c]
                    for m in all_metrics
                    if c < len(m["class_accs"])
                ]

                if c_ious:
                    f.write(
                        f"Class {c} ({vis_names[c]}) "
                        f"IoU: {np.mean(c_ious):.4f}, "
                        f"Acc: {np.mean(c_accs):.4f}\n"
                    )

            f.write("\nPer-image results:\n")
            f.write("-" * 50 + "\n")

            for m in all_metrics:
                f.write(
                    f"{m.get('name', 'unknown')}: "
                    f"mIoU={m.get('miou', 0.0):.4f}, "
                    f"Acc={m.get('acc', 0.0):.4f}, "
                    f"ForegroundIoU={m.get('foreground_iou', 0.0):.4f}, "
                    f"PredFGClusters={m.get('pred_fg_clusters', [])}, "
                    f"ClusterFGIoUs={m.get('cluster_fg_ious', {})}\n"
                )

    print("\n" + "=" * 60)
    print("[Done]")
    print(f"All outputs saved in: {out_dir}")
    print(f"Cluster results:        {cluster_dir}")
    print(f"Classification results: {classification_dir}")
    print(f"Visualization results:  {visualization_dir}")
    print(f"Result txt:             {result_path}")
    print(f"Global assignment:      {global_assignment}")
    print("=" * 60)

    MODELS.unload()

    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SD UNet Cross-Attention Cluster Alignment"
    )

    parser.add_argument("--test_dir", type=str, default=TEST_DIR)
    parser.add_argument("--gt_dir", type=str, default=GT_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)

    parser.add_argument("--clusters", type=int, default=DEFAULT_NUM_CLUSTERS)
    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument(
        "--timestep",
        type=int,
        default=DEFAULT_SD_TIMESTEP,
        help="真实 diffusion timestep，例如 100 表示 t=100。",
    )

    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help='类别名，例如 --classes "Rice panicle"',
    )

    parser.add_argument(
        "--img_size",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help="DINOv2 输入尺寸，必须能被 14 整除。",
    )

    parser.add_argument(
        "--use_attention_prob",
        action="store_true",
        help="使用 softmax 后的 attention probability；默认使用 logits，空间对比更强。",
    )

    args = parser.parse_args()

    final_classes = args.classes if args.classes else CLASS_NAMES

    run(
        test_dir=args.test_dir,
        gt_dir=args.gt_dir,
        out_dir=args.output_dir,
        n_clusters=args.clusters,
        limit=args.limit,
        class_names=final_classes,
        img_size=args.img_size,
        timestep=args.timestep,
        use_attention_prob=args.use_attention_prob,
    )
