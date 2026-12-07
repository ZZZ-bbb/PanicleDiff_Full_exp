


import os
import cv2
import math
import random
import warnings
from collections import OrderedDict

import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy import ndimage
from sklearn.mixture import GaussianMixture

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

try:
    from diffusers import StableDiffusionPipeline
except ImportError:
    StableDiffusionPipeline = None
    print("[WARN] diffusers 未安装。请执行：pip install diffusers transformers accelerate")


print("=" * 60)
print("[DEBUG] CRF 后端导入检测")
print("=" * 60)

CRF_BACKEND = None

try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax
    CRF_BACKEND = "pydensecrf"
    print("[OK] pydensecrf 可用")
except ImportError:
    try:
        _test_img = np.zeros((10, 10, 3), dtype=np.uint8)
        _test_guide = np.zeros((10, 10, 3), dtype=np.uint8)
        _ = cv2.ximgproc.guidedFilter(_test_guide, _test_img, 8, 0.01)
        CRF_BACKEND = "guidedfilter"
        print("[OK] cv2.ximgproc.guidedFilter 可用")
    except Exception:
        CRF_BACKEND = "bilateral"
        print("[OK] 使用 bilateral 作为 CRF 备选")

print("=" * 60)


print("[DEBUG] SAM2 导入检测")
print("=" * 60)

try:
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.build_sam import build_sam2
    SAM2_AVAILABLE = True
    print("[OK] SAM2 导入成功")
except ImportError as e:
    SAM2_AVAILABLE = False
    print(f"[WARN] SAM2 导入失败: {e}")

print("=" * 60)


TEST_DIR = r"F:\Rice_seg\CVRP\FieldImages\field_scenes\Images"
GT_DIR = r"F:\Rice_seg\CVRP\FieldImages\field_scenes\masks"

BASE_OUTPUT_DIR = r"GMM_SD_SAM2_CRF_TTA_UAV_PANICLE_FIXED"

NUM_CLUSTERS = 3
IMG_SIZE = 1120
TRAIN_SAMPLE_LIMIT = None

DINO_PATCH_SIZE = 14
DINO_MODEL_NAME = "dinov2_vits14"


SD_MODEL_NAME = "runwayml/stable-diffusion-v1-5"
SD_SIZE = 512
SD_TIMESTEP = 100
SD_USE_ATTENTION_PROB = False


SD_CLASS_NAME = "Rice panicle"

SAM2_LOCAL_CONFIG = r"F:\SAM2_CLIP\pythonProject1\segment-anything-2\sam2\configs\sam2.1\sam2.1_hiera_t.yaml"
SAM2_LOCAL_CHECKPOINT = r"F:\SAM2_CLIP\pythonProject1\DINO\DINO_V2_5_4\sam_pth\sam2.1_hiera_tiny.pt"
SAM2_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAM2_INPUT_SIZE = 1024

SAM2_REFINE_MIN_AREA = 200
SAM2_REFINE_MAX_COMPONENTS = 20
SAM2_NEG_POINT_DIST_RATIO = 0.3
SAM2_SCORE_THRESHOLD = 0.45
SAM2_IOU_FALLBACK_THRESHOLD = 0.70

CRF_ENABLED = True
CRF_DENSECRF_GAUSSIAN_SXY = 3
CRF_DENSECRF_GAUSSIAN_COMPAT = 3
CRF_DENSECRF_BILATERAL_SXY = 80
CRF_DENSECRF_BILATERAL_SRGB = 13
CRF_DENSECRF_BILATERAL_COMPAT = 10
CRF_DENSECRF_ITERATIONS = 5

CRF_GUIDEDFILTER_RADIUS = 8
CRF_GUIDEDFILTER_EPS = 0.01

CRF_BILATERAL_FILTER_D = 9
CRF_BILATERAL_FILTER_SIGMA_COLOR = 75
CRF_BILATERAL_FILTER_SIGMA_SPACE = 75

TTA_ENABLED = True
TTA_AUGMENTATIONS = ["identity", "hflip", "vflip"]
TTA_FUSION_MODE = "mean"

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()


class Letterbox:
    def __init__(self, target_size=1120, pad_value=(0, 0, 0)):
        self.target_size = target_size
        self.pad_value = pad_value

    def transform(self, image):
        H, W = image.shape[:2]
        if H <= 0 or W <= 0:
            raise ValueError(f"图像尺寸无效: H={H}, W={W}")

        scale = min(self.target_size / H, self.target_size / W)
        newH = max(1, int(round(H * scale)))
        newW = max(1, int(round(W * scale)))

        resized = cv2.resize(image, (newW, newH), interpolation=cv2.INTER_LINEAR)

        pad_top = (self.target_size - newH) // 2
        pad_bottom = self.target_size - newH - pad_top
        pad_left = (self.target_size - newW) // 2
        pad_right = self.target_size - newW - pad_left

        boxed = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=self.pad_value,
        )

        pad_info = {
            "left": int(pad_left),
            "top": int(pad_top),
            "right": int(pad_right),
            "bottom": int(pad_bottom),
            "scale": float(scale),
            "orig_size": (int(H), int(W)),
        }

        return boxed, pad_info

    @staticmethod
    def normalize_pad_info(pad_info):
        pass


        if isinstance(pad_info, list):
            pad_info = pad_info[0]

        fixed = {}

        for k, v in pad_info.items():
            if torch.is_tensor(v):
                v = v.cpu().numpy()

            if isinstance(v, np.ndarray):
                if v.size == 1:
                    v = v.item()
                else:
                    v = tuple(v.tolist())

            if isinstance(v, list):
                if len(v) == 1:
                    v = v[0]
                elif k == "orig_size":
                    v = tuple(int(x) for x in v)

            if k == "orig_size":
                if torch.is_tensor(v):
                    v = v.cpu().numpy().tolist()
                if isinstance(v, np.ndarray):
                    v = v.tolist()
                if isinstance(v, list):
                    if len(v) == 2 and not isinstance(v[0], (list, tuple)):
                        fixed[k] = (int(v[0]), int(v[1]))
                    elif len(v) == 2 and isinstance(v[0], (list, tuple)):
                        fixed[k] = (int(v[0][0]), int(v[1][0]))
                    else:
                        fixed[k] = tuple(v)
                elif isinstance(v, tuple):
                    fixed[k] = (int(v[0]), int(v[1]))
                else:
                    fixed[k] = v
            elif k in ["left", "top", "right", "bottom"]:
                fixed[k] = int(v)
            elif k == "scale":
                fixed[k] = float(v)
            else:
                fixed[k] = v

        return fixed

    @staticmethod
    def unletterbox_mask(mask, pad_info, target_size=None):
        pad_info = Letterbox.normalize_pad_info(pad_info)

        H_letter, W_letter = mask.shape[:2]

        left = int(pad_info["left"])
        top = int(pad_info["top"])
        right = int(pad_info["right"])
        bottom = int(pad_info["bottom"])

        if top + bottom == 0 and left + right == 0:
            cropped = mask
        else:
            cropped = mask[top:H_letter - bottom, left:W_letter - right]

        if target_size is None:
            H_orig, W_orig = pad_info["orig_size"]
        else:
            H_orig, W_orig = target_size

        H_orig = int(H_orig)
        W_orig = int(W_orig)

        if cropped.shape[:2] != (H_orig, W_orig):
            out = cv2.resize(
                cropped.astype(np.float32),
                (W_orig, H_orig),
                interpolation=cv2.INTER_NEAREST,
            )
            out = (out > 127).astype(np.uint8) * 255
        else:
            out = cropped.astype(np.uint8)

        return out


class LetterboxDataset(Dataset):
    def __init__(self, folder, target_size=1120, transform=None, limit=None):
        self.files = []

        if not os.path.exists(folder):
            print(f"[WARN] 文件夹不存在: {folder}")
        else:
            for root, _, filenames in os.walk(folder):
                for f in filenames:
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                        self.files.append(os.path.join(root, f))

        self.files = sorted(self.files)

        if limit:
            self.files = self.files[:limit]

        self.transform = transform
        self.letterbox = Letterbox(target_size=target_size)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]

        try:
            img_pil = Image.open(path).convert("RGB")
            img_raw_np = np.array(img_pil)

            img_letterbox, pad_info = self.letterbox.transform(img_raw_np)

            if self.transform:
                img_tensor = self.transform(Image.fromarray(img_letterbox))
            else:
                img_tensor = torch.from_numpy(img_letterbox).permute(2, 0, 1).float() / 255.0

            return img_tensor, path, img_raw_np, img_letterbox, pad_info

        except Exception as e:
            print(f"[ERROR] loading {path}: {e}")

            dummy_tensor = torch.zeros((3, IMG_SIZE, IMG_SIZE))
            dummy_raw = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            dummy_letter = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            pad_info = {
                "left": 0,
                "top": 0,
                "right": 0,
                "bottom": 0,
                "scale": 1.0,
                "orig_size": (IMG_SIZE, IMG_SIZE),
            }

            return dummy_tensor, path, dummy_raw, dummy_letter, pad_info


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def get_palette():
    palette = [0, 0, 0, 34, 139, 34, 255, 215, 0]
    palette += [0, 0, 0] * (256 - len(palette) // 3)
    return palette


def find_gt_path(gt_dir, image_path):
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        candidate = os.path.join(gt_dir, base_name + ext)
        if os.path.exists(candidate):
            return candidate

    return None


def load_gt_mask(gt_path, target_size=None):
    gt = Image.open(gt_path).convert("L")

    if target_size is not None:
        gt = gt.resize(target_size, Image.NEAREST)

    gt_np = np.array(gt)
    return np.where(gt_np > 127, 255, 0).astype(np.uint8)


def compute_foreground_iou(pred_binary, gt_binary):
    pred_fg = pred_binary > 127
    gt_fg = gt_binary > 127

    intersection = np.logical_and(pred_fg, gt_fg).sum()
    union = np.logical_or(pred_fg, gt_fg).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return intersection / union


def mask_to_binary_panicle(mask_array, panicle_class):
    binary = np.zeros_like(mask_array, dtype=np.uint8)
    binary[mask_array == panicle_class] = 255
    return binary


def compute_iou(mask_a, mask_b):
    a = mask_a > 0
    b = mask_b > 0

    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()

    return inter / (union + 1e-8) if union > 0 else 0.0


def extract_connected_components(binary_mask):
    labeled, num_features = ndimage.label(binary_mask > 0)

    components = []

    for i in range(1, num_features + 1):
        comp_mask = (labeled == i).astype(np.uint8)
        area = int(comp_mask.sum())

        if area < 10:
            continue

        cy, cx = ndimage.center_of_mass(comp_mask)
        ys, xs = np.where(comp_mask > 0)

        bbox = (
            int(ys.min()),
            int(xs.min()),
            int(ys.max()) + 1,
            int(xs.max()) + 1,
        )

        components.append({
            "mask": comp_mask,
            "centroid": (float(cy), float(cx)),
            "area": area,
            "bbox": bbox,
        })

    components.sort(key=lambda x: x["area"], reverse=True)

    return components


def map_mask_to_original_space(mask, orig_H, orig_W):
    resized = cv2.resize(
        mask.astype(np.float32),
        (orig_W, orig_H),
        interpolation=cv2.INTER_NEAREST,
    )
    return (resized > 0.5).astype(np.uint8)


def to_numpy_image(x):
    pass


    if isinstance(x, (list, tuple)):
        x = x[0]

    if torch.is_tensor(x):
        arr = x.cpu().numpy()
    else:
        arr = np.asarray(x)

    arr = np.squeeze(arr)

    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = arr.transpose(1, 2, 0)

    if arr.max() <= 1.0:
        arr = (arr * 255).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)

    return arr


class TTAugmentor:
    AUG_METHODS = ["identity", "hflip", "vflip", "rotate90", "rotate180", "rotate270"]

    @staticmethod
    def apply(image, method):
        if method == "identity":
            return image, None
        elif method == "hflip":
            return np.fliplr(image).copy(), "hflip"
        elif method == "vflip":
            return np.flipud(image).copy(), "vflip"
        elif method == "rotate90":
            return np.rot90(image, k=1, axes=(0, 1)).copy(), "rotate90"
        elif method == "rotate180":
            return np.rot90(image, k=2, axes=(0, 1)).copy(), "rotate180"
        elif method == "rotate270":
            return np.rot90(image, k=3, axes=(0, 1)).copy(), "rotate270"
        else:
            raise ValueError(f"未知 TTA 方法: {method}")

    @staticmethod
    def revert(mask, method, orig_shape=None):
        if method is None or method == "identity":
            return mask
        elif method == "hflip":
            return np.fliplr(mask).copy()
        elif method == "vflip":
            return np.flipud(mask).copy()
        elif method == "rotate90":
            return np.rot90(mask, k=3, axes=(0, 1)).copy()
        elif method == "rotate180":
            return np.rot90(mask, k=2, axes=(0, 1)).copy()
        elif method == "rotate270":
            return np.rot90(mask, k=1, axes=(0, 1)).copy()
        else:
            raise ValueError(f"未知 TTA 方法: {method}")


class CRFPostProcessor:
    def __init__(self, backend=None, override_params=None):
        self.backend = backend or CRF_BACKEND
        self._override = override_params or {}

        if self.backend is None:
            print("[WARN] 没有可用 CRF 后端")
        else:
            print(f"[OK] CRFPostProcessor backend='{self.backend}'")

        self._dcrf_kernel = self._detect_dcrf_constant(
            "kernel",
            ["DIAG_KERNEL"],
            default=1,
        )
        self._dcrf_norm = self._detect_dcrf_constant(
            "normalization",
            ["NORMALIZE_SYMMETRIC", "NORMALIZE_DIAG", "NORMALIZE_BEFORE"],
            default=3,
        )

    @staticmethod
    def _detect_dcrf_constant(kind, candidate_names, default):
        if CRF_BACKEND != "pydensecrf":
            return default

        for name in candidate_names:
            if hasattr(dcrf, name):
                return getattr(dcrf, name)

        return default

    def _get_probabilities(self, mask_binary, image_rgb):
        mask_float = mask_binary.astype(np.float32) / 255.0
        prob_fg = cv2.GaussianBlur(mask_float, (5, 5), 2.0)
        prob_bg = 1.0 - prob_fg

        probs = np.stack([prob_bg, prob_fg], axis=0)
        probs = np.clip(probs, 1e-6, 1.0 - 1e-6)

        return probs

    def _crf_pydensecrf(self, mask_binary, image_rgb):
        H, W = mask_binary.shape

        probs = self._get_probabilities(mask_binary, image_rgb)
        unary = unary_from_softmax(probs)

        d = dcrf.DenseCRF2D(W, H, 2)
        d.setUnaryEnergy(unary)

        d.addPairwiseGaussian(
            sxy=CRF_DENSECRF_GAUSSIAN_SXY,
            compat=CRF_DENSECRF_GAUSSIAN_COMPAT,
            kernel=self._dcrf_kernel,
            normalization=self._dcrf_norm,
        )

        img_rgb_for_crf = np.ascontiguousarray(image_rgb)

        d.addPairwiseBilateral(
            sxy=CRF_DENSECRF_BILATERAL_SXY,
            srgb=CRF_DENSECRF_BILATERAL_SRGB,
            rgbim=img_rgb_for_crf,
            compat=CRF_DENSECRF_BILATERAL_COMPAT,
            kernel=self._dcrf_kernel,
            normalization=self._dcrf_norm,
        )

        Q = d.inference(int(CRF_DENSECRF_ITERATIONS))
        Q = np.array(Q).reshape((2, H, W))

        return (Q[1] > Q[0]).astype(np.uint8) * 255

    def _crf_guidedfilter(self, mask_binary, image_rgb):
        mask_float = mask_binary.astype(np.float32) / 255.0
        guide = image_rgb.astype(np.float32) / 255.0

        refined = cv2.ximgproc.guidedFilter(
            guide,
            mask_float,
            CRF_GUIDEDFILTER_RADIUS,
            CRF_GUIDEDFILTER_EPS,
        )

        return (refined > 0.5).astype(np.uint8) * 255

    def _crf_bilateral(self, mask_binary, image_rgb):
        mask_float = mask_binary.astype(np.float32) / 255.0
        mask_smooth = cv2.GaussianBlur(mask_float, (5, 5), 2.0)

        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

        edge_weight = 1.0 / (1.0 + np.exp(-(grad_mag - 20) / 10.0))
        refined = edge_weight * mask_float + (1.0 - edge_weight) * mask_smooth

        refined_u8 = (refined * 255).astype(np.uint8)
        refined_u8 = cv2.bilateralFilter(refined_u8, 5, 50, 50)

        refined = refined_u8.astype(np.float32) / 255.0

        return (refined > 0.5).astype(np.uint8) * 255

    def process(self, mask_binary, image_rgb):
        if self.backend is None:
            return mask_binary.copy()

        if mask_binary.ndim != 2:
            return mask_binary.copy()

        if image_rgb.shape[:2] != mask_binary.shape:
            image_rgb = cv2.resize(
                image_rgb,
                (mask_binary.shape[1], mask_binary.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        try:
            if self.backend == "pydensecrf":
                return self._crf_pydensecrf(mask_binary, image_rgb)
            elif self.backend == "guidedfilter":
                return self._crf_guidedfilter(mask_binary, image_rgb)
            elif self.backend == "bilateral":
                return self._crf_bilateral(mask_binary, image_rgb)
            else:
                return mask_binary.copy()
        except Exception as e:
            print(f"[WARN] CRF {self.backend} 失败: {e}，回退 bilateral")
            try:
                return self._crf_bilateral(mask_binary, image_rgb)
            except Exception:
                return mask_binary.copy()


class SDModelManager:
    def __init__(self):
        self.pipe = None
        self.unet = None
        self.vae = None
        self.text_encoder = None
        self.tokenizer = None
        self.scheduler = None
        self.dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    def get_sd(self, device):
        if self.pipe is not None:
            return self.pipe, self.unet, self.vae, self.text_encoder, self.tokenizer, self.scheduler

        if StableDiffusionPipeline is None:
            raise ImportError("diffusers 未安装，无法使用 SD 对齐")

        print(f"[Model] Loading Stable Diffusion: {SD_MODEL_NAME}")

        pipe = StableDiffusionPipeline.from_pretrained(
            SD_MODEL_NAME,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )

        pipe = pipe.to(device)

        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()

        self.pipe = pipe
        self.unet = pipe.unet
        self.vae = pipe.vae
        self.text_encoder = pipe.text_encoder
        self.tokenizer = pipe.tokenizer
        self.scheduler = pipe.scheduler

        self.scheduler.set_timesteps(1000)

        print("[Model] Stable Diffusion ready")

        return self.pipe, self.unet, self.vae, self.text_encoder, self.tokenizer, self.scheduler

    def clear_cache(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


SD_MODELS = SDModelManager()


class SDCrossAttentionExtractor:
    def __init__(self, device, timestep=SD_TIMESTEP, use_attention_prob=SD_USE_ATTENTION_PROB):
        self.device = device
        _, self.unet, self.vae, self.text_enc, self.tokenizer, self.scheduler = SD_MODELS.get_sd(device)
        self.dtype = SD_MODELS.dtype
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

        input_ids = text_input.input_ids.to(self.device)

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
            indices = list(range(2, min(len(tokens) - 2, 8)))

        return sorted(list(set(indices)))

    def _prepare_timestep(self):
        max_t = getattr(self.scheduler.config, "num_train_timesteps", 1000) - 1
        t_val = max(0, min(int(self.timestep), int(max_t)))
        return torch.tensor([t_val], device=self.device, dtype=torch.long)

    @torch.no_grad()
    def extract(self, image, prompt, class_name=None, target_token_idx=None):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        sd_transform = T.Compose([
            T.Resize((SD_SIZE, SD_SIZE)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

        img_tensor = sd_transform(image).unsqueeze(0).to(self.device).to(self.dtype)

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
            int(i)
            for i in target_token_idx
            if 0 <= int(i) < self.tokenizer.model_max_length
        ]

        if len(target_token_idx) == 0:
            target_token_idx = [2, 3, 4]

        attn_records = {}
        hooks = []

        def make_hook(layer_name):
            def hook_fn(module, inp, out):
                hidden = inp[0] if isinstance(inp, tuple) else inp

                if hidden is None or hidden.dim() != 3:
                    return

                B, N, _ = hidden.shape
                h_float = math.sqrt(N)

                if int(h_float) ** 2 != N:
                    return

                if not hasattr(module, "to_q") or not hasattr(module, "to_k"):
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
                scores = torch.nan_to_num(scores, nan=0.0, posinf=10.0, neginf=-10.0)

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
                            hooks.append(trans.attn2.register_forward_hook(make_hook(f"down_{layer_idx}")))
                            layer_idx += 1

            if hasattr(self.unet.mid_block, "attentions"):
                for attn in self.unet.mid_block.attentions:
                    for trans in attn.transformer_blocks:
                        hooks.append(trans.attn2.register_forward_hook(make_hook(f"mid_{layer_idx}")))
                        layer_idx += 1

            for block in self.unet.up_blocks:
                if hasattr(block, "attentions"):
                    for attn in block.attentions:
                        for trans in attn.transformer_blocks:
                            hooks.append(trans.attn2.register_forward_hook(make_hook(f"up_{layer_idx}")))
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
            print("[WARN] 未捕获 cross-attention，返回均匀图")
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


class SDClusterAligner:
    pass


    def __init__(self, device, n_clusters=NUM_CLUSTERS, class_name=SD_CLASS_NAME):
        self.device = device
        self.n_clusters = n_clusters
        self.class_name = class_name
        self.sd_attn = SDCrossAttentionExtractor(device=device)

    @staticmethod
    def _background_prompts():
        return [
            "a photo of soil",
            "a photo of leaves",
            "a photo of rice field background",
            "a photo of field background",
        ]

    @staticmethod
    def _foreground_prompts(class_name):
        if class_name.lower() in ("rice panicle", "panicle"):
            return [
                "a photo of rice panicle",
                "a close-up photo of rice panicle",
                "rice panicle in a paddy field",
                "grain head of rice plant",
                "rice inflorescence",
            ]

        return [
            f"a photo of {class_name}",
            f"a close-up photo of {class_name}",
        ]

    def _extract_average_attention(self, image, prompts, class_name):
        maps = []

        for p in prompts:
            attn_map, _ = self.sd_attn.extract(
                image=image,
                prompt=p,
                class_name=class_name,
            )
            maps.append(attn_map)

        return torch.stack(maps, dim=0).mean(dim=0)

    @torch.no_grad()
    def compute_cluster_scores(self, image_rgb_letter, cluster_mask):
        pass


        H, W = cluster_mask.shape

        bg_attn = self._extract_average_attention(
            image_rgb_letter,
            self._background_prompts(),
            "background",
        )

        fg_attn = self._extract_average_attention(
            image_rgb_letter,
            self._foreground_prompts(self.class_name),
            self.class_name,
        )

        attns = torch.stack([bg_attn, fg_attn], dim=0)

        attns_up = F.interpolate(
            attns.unsqueeze(1),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )[:, 0]

        sim_matrix = np.zeros((self.n_clusters, 2), dtype=np.float32)

        for k in range(self.n_clusters):
            k_mask = cluster_mask == k

            if k_mask.sum() == 0:
                continue

            for c in range(2):
                vals = attns_up[c][k_mask].detach().cpu().numpy()
                vals = vals[np.isfinite(vals)]

                if len(vals) == 0:
                    sim_matrix[k, c] = 0.0
                    continue

                mean_val = float(vals.mean())
                p90_val = float(np.percentile(vals, 90)) if len(vals) > 10 else mean_val
                sim_matrix[k, c] = 0.7 * mean_val + 0.3 * p90_val

        return sim_matrix, attns_up

    def choose_panicle_class(self, image_rgb_letter, cluster_mask):
        sim_matrix, attns_up = self.compute_cluster_scores(
            image_rgb_letter=image_rgb_letter,
            cluster_mask=cluster_mask,
        )

        fg_margin = sim_matrix[:, 1] - sim_matrix[:, 0]

        cluster_areas = np.array([
            int((cluster_mask == k).sum())
            for k in range(self.n_clusters)
        ])


        panicle_class = int(np.argmax(fg_margin))


        largest_cluster = int(np.argmax(cluster_areas))

        if panicle_class == largest_cluster and self.n_clusters > 1:
            sorted_idx = np.argsort(-fg_margin)
            for idx in sorted_idx:
                if int(idx) != largest_cluster:
                    if fg_margin[int(idx)] >= fg_margin[panicle_class] - 0.03:
                        panicle_class = int(idx)
                    break

        return panicle_class, sim_matrix, fg_margin, attns_up


class SAM2MultiClassRefiner:
    def __init__(self, config_file, checkpoint_file, device="cuda"):
        if not SAM2_AVAILABLE:
            raise ImportError("SAM2 未安装")

        if not os.path.exists(config_file):
            raise FileNotFoundError(f"SAM2 config 不存在: {config_file}")

        if not os.path.exists(checkpoint_file):
            raise FileNotFoundError(f"SAM2 checkpoint 不存在: {checkpoint_file}")

        print("[Model] Loading SAM2...")

        sam2_model = build_sam2(config_file, checkpoint_file, device=device)
        self.predictor = SAM2ImagePredictor(sam2_model)
        self.device = device

        print("[Model] SAM2 ready")

    def _get_component_prompts(self, comp, neg_points, H, W):
        comp_mask = comp["mask"]
        cy, cx = comp["centroid"]
        area = comp["area"]

        cx_sam2 = cx * SAM2_INPUT_SIZE / W
        cy_sam2 = cy * SAM2_INPUT_SIZE / H

        point_coords = [[cx_sam2, cy_sam2]]
        point_labels = [1]

        if area > 2000:
            ys, xs = np.where(comp_mask > 0)

            if len(xs) > 0:
                selected = [
                    np.argmin(xs),
                    np.argmax(xs),
                    np.argmin(ys),
                    np.argmax(ys),
                ]

                for idx in selected:
                    px_sam2 = xs[idx] * SAM2_INPUT_SIZE / W
                    py_sam2 = ys[idx] * SAM2_INPUT_SIZE / H
                    point_coords.append([px_sam2, py_sam2])
                    point_labels.append(1)

        nearby = []

        for nx, ny, cls_name in neg_points:
            dist = np.sqrt((cx - nx) ** 2 + (cy - ny) ** 2)
            max_dist = max(H, W) * SAM2_NEG_POINT_DIST_RATIO

            if 5 < dist < max_dist:
                nearby.append((dist, nx, ny, cls_name))

        nearby.sort(key=lambda x: x[0])

        for _, nx, ny, cls_name in nearby[:3]:
            nx_sam2 = nx * SAM2_INPUT_SIZE / W
            ny_sam2 = ny * SAM2_INPUT_SIZE / H
            point_coords.append([nx_sam2, ny_sam2])
            point_labels.append(0)

        return np.array(point_coords, dtype=np.float32), np.array(point_labels, dtype=np.int32)

    def _sam2_predict_single(self, point_coords, point_labels, comp_mask_sam2_for_iou):
        masks, scores, logits = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )

        best_idx = 0
        best_score = -1

        for idx in range(len(masks)):
            sam2_iou_vs_gmm = compute_iou(masks[idx], comp_mask_sam2_for_iou)

            if sam2_iou_vs_gmm >= SAM2_IOU_FALLBACK_THRESHOLD:
                if scores[idx] > best_score:
                    best_score = scores[idx]
                    best_idx = idx

        refined_comp_sam2 = masks[best_idx].astype(np.uint8)
        final_score = scores[best_idx]
        final_iou_vs_gmm = compute_iou(refined_comp_sam2, comp_mask_sam2_for_iou)

        return refined_comp_sam2, final_score, final_iou_vs_gmm

    def refine_image(self, image_rgb_letter, gmm_labels_letter, panicle_class, return_stats=False):
        H, W = gmm_labels_letter.shape

        other_classes = [c for c in range(NUM_CLUSTERS) if c != panicle_class]

        if len(other_classes) >= 2:
            leaf_class = other_classes[0]
            bg_class = other_classes[1]
        elif len(other_classes) == 1:
            leaf_class = other_classes[0]
            bg_class = other_classes[0]
        else:
            leaf_class = panicle_class
            bg_class = panicle_class

        panicle_components = extract_connected_components(gmm_labels_letter == panicle_class)
        leaf_components = extract_connected_components(gmm_labels_letter == leaf_class)
        bg_components = extract_connected_components(gmm_labels_letter == bg_class)

        if len(panicle_components) == 0:
            empty = np.zeros((H, W), dtype=np.uint8)
            if return_stats:
                return empty, {"total": 0}
            return empty

        image_rgb_sam2 = cv2.resize(
            image_rgb_letter,
            (SAM2_INPUT_SIZE, SAM2_INPUT_SIZE),
            interpolation=cv2.INTER_LINEAR,
        )

        try:
            self.predictor.set_image(image_rgb_sam2)
        except Exception as e:
            print(f"[WARN] SAM2 set_image 失败: {e}")
            fallback = mask_to_binary_panicle(gmm_labels_letter, panicle_class)
            if return_stats:
                return fallback, {"set_image_failed": True}
            return fallback

        neg_points = []

        for comp in leaf_components[:5]:
            neg_points.append((comp["centroid"][1], comp["centroid"][0], "leaf"))

        for comp in bg_components[:3]:
            neg_points.append((comp["centroid"][1], comp["centroid"][0], "bg"))

        eligible = [c for c in panicle_components if c["area"] >= SAM2_REFINE_MIN_AREA]
        eligible = eligible[:SAM2_REFINE_MAX_COMPONENTS]

        refined_masks = {}

        stats = {
            "total": len(panicle_components),
            "skipped_small": len(panicle_components) - len(eligible),
            "sam2_success": 0,
            "fallback_to_gmm": 0,
            "sam2_failed": 0,
            "iou_before_fallback": [],
            "scores": [],
        }

        for comp in eligible:
            comp_mask_letter = comp["mask"]

            point_coords, point_labels = self._get_component_prompts(
                comp,
                neg_points,
                H,
                W,
            )

            comp_mask_sam2_for_iou = cv2.resize(
                comp_mask_letter.astype(np.float32),
                (SAM2_INPUT_SIZE, SAM2_INPUT_SIZE),
                interpolation=cv2.INTER_NEAREST,
            ) > 0

            try:
                refined_comp_sam2, final_score, final_iou = self._sam2_predict_single(
                    point_coords,
                    point_labels,
                    comp_mask_sam2_for_iou,
                )

                should_fallback = (
                    final_score < SAM2_SCORE_THRESHOLD or
                    final_iou < SAM2_IOU_FALLBACK_THRESHOLD
                )

                if should_fallback:
                    refined_comp = comp_mask_letter
                    stats["fallback_to_gmm"] += 1
                else:
                    refined_comp = map_mask_to_original_space(refined_comp_sam2, H, W)
                    stats["sam2_success"] += 1

                stats["scores"].append(float(final_score))
                stats["iou_before_fallback"].append(float(final_iou))

            except Exception as e:
                print(f"[WARN] SAM2 预测失败: {e}")
                refined_comp = comp_mask_letter
                stats["sam2_failed"] += 1

            refined_masks[id(comp)] = refined_comp.astype(np.uint8) * 255

        final_mask = np.zeros((H, W), dtype=np.uint8)

        for comp in panicle_components:
            if id(comp) not in refined_masks:
                final_mask = np.maximum(final_mask, comp["mask"] * 255)

        for comp in eligible:
            if id(comp) in refined_masks:
                final_mask = np.maximum(final_mask, refined_masks[id(comp)])

        if return_stats:
            return final_mask, stats

        return final_mask

    def refine_image_tta(self, image_rgb_letter, gmm_labels_letter, panicle_class, tta_methods=None, fusion_mode="mean", return_stats=False):
        if tta_methods is None:
            tta_methods = TTA_AUGMENTATIONS

        tta_masks = []
        tta_stats = []

        for method in tta_methods:
            aug_image, _ = TTAugmentor.apply(image_rgb_letter, method)
            aug_labels, _ = TTAugmentor.apply(gmm_labels_letter, method)

            aug_refined, stats = self.refine_image(
                aug_image,
                aug_labels,
                panicle_class,
                return_stats=True,
            )

            orig_refined = TTAugmentor.revert(aug_refined, method, orig_shape=(IMG_SIZE, IMG_SIZE))

            if orig_refined.shape != (IMG_SIZE, IMG_SIZE):
                orig_refined = cv2.resize(
                    orig_refined.astype(np.float32),
                    (IMG_SIZE, IMG_SIZE),
                    interpolation=cv2.INTER_NEAREST,
                )
                orig_refined = (orig_refined > 127).astype(np.uint8) * 255

            tta_masks.append(orig_refined)
            tta_stats.append({"method": method, **stats})

        if fusion_mode == "mean":
            stack = np.stack([m.astype(np.float32) / 255.0 for m in tta_masks], axis=0)
            fused = (stack.mean(axis=0) > 0.5).astype(np.uint8) * 255
        elif fusion_mode == "vote":
            stack = np.stack([m > 127 for m in tta_masks], axis=0)
            fused = (stack.sum(axis=0) >= (len(tta_masks) / 2)).astype(np.uint8) * 255
        else:
            raise ValueError(f"未知融合模式: {fusion_mode}")

        if return_stats:
            return fused, {
                "tta_methods": tta_methods,
                "fusion_mode": fusion_mode,
                "individual_stats": tta_stats,
            }

        return fused

    def refine_batch(self, image_records, gmm_results, panicle_class, use_tta=False, crf_processor=None, pad_info_dict=None):
        results = {"sam2": {}}

        if crf_processor is not None and CRF_ENABLED:
            results["sam2_crf"] = {}

        if use_tta and TTA_ENABLED:
            results["sam2_tta"] = {}

            if crf_processor is not None and CRF_ENABLED:
                results["sam2_tta_crf"] = {}

        for record in tqdm(image_records, desc="SAM2 processing"):
            path = record["image_path"]

            gmm_data = gmm_results.get(path)
            pad_info = pad_info_dict.get(path)

            if gmm_data is None or pad_info is None:
                continue

            try:
                sam2_mask_letter, stats = self.refine_image(
                    image_rgb_letter=gmm_data["image_letter"],
                    gmm_labels_letter=gmm_data["labels"],
                    panicle_class=panicle_class,
                    return_stats=True,
                )

                sam2_mask_orig = Letterbox.unletterbox_mask(sam2_mask_letter, pad_info)
                results["sam2"][path] = sam2_mask_orig

                if crf_processor is not None and CRF_ENABLED:
                    sam2_crf_letter = crf_processor.process(sam2_mask_letter, gmm_data["image_letter"])
                    sam2_crf_orig = Letterbox.unletterbox_mask(sam2_crf_letter, pad_info)
                    results["sam2_crf"][path] = sam2_crf_orig

                if use_tta and TTA_ENABLED:
                    sam2_tta_letter, _ = self.refine_image_tta(
                        image_rgb_letter=gmm_data["image_letter"],
                        gmm_labels_letter=gmm_data["labels"],
                        panicle_class=panicle_class,
                        return_stats=True,
                    )

                    sam2_tta_orig = Letterbox.unletterbox_mask(sam2_tta_letter, pad_info)
                    results["sam2_tta"][path] = sam2_tta_orig

                    if crf_processor is not None and CRF_ENABLED:
                        sam2_tta_crf_letter = crf_processor.process(
                            sam2_tta_letter,
                            gmm_data["image_letter"],
                        )
                        sam2_tta_crf_orig = Letterbox.unletterbox_mask(sam2_tta_crf_letter, pad_info)
                        results["sam2_tta_crf"][path] = sam2_tta_crf_orig

            except Exception as e:
                print(f"[FAIL] {path}: {e}")

        return results


class StageIOUReporter:
    STAGE_NAMES = OrderedDict([
        ("gmm", "GMM+SD"),
        ("gmm_crf", "GMM+SD+CRF"),
        ("sam2", "SAM2"),
        ("sam2_crf", "SAM2+CRF"),
        ("sam2_tta", "SAM2+TTA"),
        ("sam2_tta_crf", "SAM2+TTA+CRF"),
    ])

    def __init__(self):
        self.results = OrderedDict()
        self.details = OrderedDict()

    def add_stage_results(self, stage_name, masks_dict, gt_loader_fn):
        iou_list = []
        iou_details = []

        for path, mask in masks_dict.items():
            gt_mask = gt_loader_fn(path)

            if gt_mask is not None:
                iou = compute_foreground_iou(mask, gt_mask)
                iou_list.append(iou)

                filename = os.path.basename(path)
                save_name = os.path.splitext(filename)[0] + ".png"

                iou_details.append((
                    save_name,
                    iou,
                    self.STAGE_NAMES.get(stage_name, stage_name),
                ))

        self.results[stage_name] = iou_list
        self.details[stage_name] = iou_details

        return iou_list

    def print_report(self):
        print("\n" + "=" * 70)
        print("  多阶段稻穗分割 IoU 对比报告 - GMM+SD")
        print("=" * 70)

        valid = [
            (name, label)
            for name, label in self.STAGE_NAMES.items()
            if name in self.results and len(self.results[name]) > 0
        ]

        if not valid:
            print("[WARN] 没有有效 IoU 数据")
            return

        baseline = None

        print("\n阶段\t\tmIoU\t\t样本数\t提升")

        for name, label in valid:
            miou = float(np.mean(self.results[name]))
            n = len(self.results[name])

            if baseline is None:
                baseline = miou
                imp_str = "baseline"
            else:
                imp = (miou - baseline) / max(baseline, 1e-8) * 100
                imp_str = f"{imp:+.2f}%"

            print(f"{label:<18}\t{miou:.6f}\t{n}\t{imp_str}")

    def save_csv(self, output_path):
        filename_to_ious = OrderedDict()

        for stage_name in self.STAGE_NAMES.keys():
            if stage_name not in self.details:
                continue

            for filename, iou, _ in self.details[stage_name]:
                filename_to_ious.setdefault(filename, OrderedDict())[stage_name] = iou

        with open(output_path, "w", encoding="utf-8") as f:
            headers = ["filename"] + list(self.STAGE_NAMES.keys())
            f.write(",".join(headers) + "\n")

            for filename in sorted(filename_to_ious.keys()):
                row = [filename] + [
                    str(filename_to_ious[filename].get(stage, ""))
                    for stage in self.STAGE_NAMES.keys()
                ]
                f.write(",".join(row) + "\n")

            row = ["_MEAN_"] + [
                f"{np.mean(self.results[stage]):.6f}"
                if stage in self.results and len(self.results[stage]) > 0 else ""
                for stage in self.STAGE_NAMES.keys()
            ]
            f.write(",".join(row) + "\n")

        print(f"[OK] CSV 已保存: {output_path}")

    def save_text_report(self, output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("DINOv2+GMM+SD+SAM2+CRF+TTA 分割报告\n")
            f.write("=" * 70 + "\n\n")

            for name, label in self.STAGE_NAMES.items():
                if name not in self.results or len(self.results[name]) == 0:
                    continue

                arr = np.array(self.results[name])
                f.write(f"[{label}]\n")
                f.write(f"mIoU: {arr.mean():.6f}\n")
                f.write(f"Std: {arr.std():.6f}\n")
                f.write(f"Min: {arr.min():.6f}\n")
                f.write(f"Max: {arr.max():.6f}\n")
                f.write(f"Median: {np.median(arr):.6f}\n\n")

        print(f"[OK] 文本报告已保存: {output_path}")


def create_comparison_image(raw_rgb, gmm_mask, gmm_crf_mask=None, sam2_mask=None, sam2_crf_mask=None, sam2_tta_crf_mask=None, gt_path=None):
    try:
        from PIL import ImageDraw, ImageFont

        H, W = gmm_mask.shape

        raw_pil = Image.fromarray(raw_rgb).resize((W, H))
        panels = [raw_pil, Image.fromarray(gmm_mask).convert("RGB")]
        labels = ["Original", "GMM+SD"]

        if gmm_crf_mask is not None:
            panels.append(Image.fromarray(gmm_crf_mask).convert("RGB"))
            labels.append("GMM+SD+CRF")

        if sam2_mask is not None:
            panels.append(Image.fromarray(sam2_mask).convert("RGB"))
            labels.append("SAM2")

        if sam2_crf_mask is not None:
            panels.append(Image.fromarray(sam2_crf_mask).convert("RGB"))
            labels.append("SAM2+CRF")

        if sam2_tta_crf_mask is not None:
            panels.append(Image.fromarray(sam2_tta_crf_mask).convert("RGB"))
            labels.append("SAM2+TTA+CRF")

        if gt_path and os.path.exists(gt_path):
            gt = Image.open(gt_path).convert("L").resize((W, H))
            panels.append(gt.convert("RGB"))
            labels.append("Ground Truth")

        total_w = W * len(panels)
        label_h = 35

        canvas = Image.new("RGB", (total_w, H + label_h), (255, 255, 255))

        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except Exception:
            font = ImageFont.load_default()

        draw = ImageDraw.Draw(canvas)

        for i, (panel, label) in enumerate(zip(panels, labels)):
            canvas.paste(panel, (i * W, label_h))
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            draw.text((i * W + (W - tw) // 2, 5), label, fill=(0, 0, 0), font=font)

        return canvas

    except Exception as e:
        print(f"[WARN] 对比图生成失败: {e}")
        return None


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"使用设备: {device}")
    print(f"输入分辨率: {IMG_SIZE}x{IMG_SIZE}")
    print(f"SD 模型: {SD_MODEL_NAME}")
    print(f"SD timestep: {SD_TIMESTEP}")
    print(f"SAM2 device: {SAM2_DEVICE}")
    print(f"CRF backend: {CRF_BACKEND}")

    ensure_dir(BASE_OUTPUT_DIR)

    dirs = OrderedDict([
        ("gmm_color", os.path.join(BASE_OUTPUT_DIR, "1_GMM_color_cluster_mask")),
        ("gmm_binary", os.path.join(BASE_OUTPUT_DIR, "2_GMM_SD_panicle_binary_mask")),
        ("gmm_crf", os.path.join(BASE_OUTPUT_DIR, "2b_GMM_SD_CRF_panicle_binary_mask")),
        ("sam2_refined", os.path.join(BASE_OUTPUT_DIR, "3_SAM2_refined_mask")),
        ("sam2_crf", os.path.join(BASE_OUTPUT_DIR, "4_SAM2_CRF_refined_mask")),
        ("sam2_tta", os.path.join(BASE_OUTPUT_DIR, "5_SAM2_TTA_refined_mask")),
        ("sam2_tta_crf", os.path.join(BASE_OUTPUT_DIR, "6_SAM2_TTA_CRF_refined_mask")),
        ("raw_npy", os.path.join(BASE_OUTPUT_DIR, "raw_gmm_mask_npy")),
        ("comparison", os.path.join(BASE_OUTPUT_DIR, "comparison_all_stages")),
    ])

    for d in dirs.values():
        ensure_dir(d)

    print("\n[Model] Loading DINOv2...")
    dinov2 = torch.hub.load("facebookresearch/dinov2", DINO_MODEL_NAME)
    dinov2.to(device).eval()
    print("[Model] DINOv2 ready")

    crf_processor = CRFPostProcessor() if CRF_ENABLED else None

    sd_aligner = SDClusterAligner(
        device=device,
        n_clusters=NUM_CLUSTERS,
        class_name=SD_CLASS_NAME,
    )

    sam2_refiner = None

    if SAM2_AVAILABLE:
        try:
            sam2_refiner = SAM2MultiClassRefiner(
                SAM2_LOCAL_CONFIG,
                SAM2_LOCAL_CHECKPOINT,
                device=SAM2_DEVICE,
            )
        except Exception as e:
            print(f"[WARN] SAM2 加载失败，将跳过 SAM2 阶段: {e}")

    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = LetterboxDataset(
        TEST_DIR,
        target_size=IMG_SIZE,
        transform=transform,
        limit=TRAIN_SAMPLE_LIMIT,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    if len(dataset) == 0:
        print("[ERROR] 没有找到输入图像")
        return


    print("\n[Stage 1a] 采集 DINOv2 特征训练 GMM...")

    collected_features = []

    with torch.no_grad():
        for img_tensor, _, _, _, _ in tqdm(dataloader, desc="Collecting Features"):
            img_tensor = img_tensor.to(device)

            feats_dict = dinov2.forward_features(img_tensor)
            patch_tokens = feats_dict["x_norm_patchtokens"]

            feats = patch_tokens.reshape(-1, patch_tokens.shape[-1])
            feats = F.normalize(feats, dim=1, p=2).cpu().numpy()

            sample_num = min(feats.shape[0], 2000)
            indices = np.random.choice(feats.shape[0], size=sample_num, replace=False)
            collected_features.append(feats[indices])

    train_data = np.concatenate(collected_features, axis=0)

    print(f"[OK] GMM 训练数据: {train_data.shape}")

    gmm_clf = GaussianMixture(
        n_components=NUM_CLUSTERS,
        covariance_type="diag",
        random_state=SEED,
    )

    gmm_clf.fit(train_data)

    print("[OK] GMM 训练完成")


    print("\n[Stage 1b] GMM 推理 + SD UNet Cross-Attention 全局类别验证...")

    image_records = []
    image_raw_dict = {}
    image_letter_dict = {}
    pad_info_dict = {}
    gmm_results = {}

    global_sd_score_sum = np.zeros((NUM_CLUSTERS, 2), dtype=np.float64)
    global_sd_count = np.zeros((NUM_CLUSTERS,), dtype=np.float64)

    with torch.no_grad():
        for img_tensor, path, img_raw_np, img_letter_np, pad_info in tqdm(dataloader, desc="GMM + SD"):
            image_path = path[0] if isinstance(path, (list, tuple)) else path

            img_letter = to_numpy_image(img_letter_np)
            img_raw = to_numpy_image(img_raw_np)

            pad_info = Letterbox.normalize_pad_info(pad_info)
            pad_info_dict[image_path] = pad_info

            img_tensor = img_tensor.to(device)

            feats_dict = dinov2.forward_features(img_tensor)
            patch_tokens = feats_dict["x_norm_patchtokens"]

            B, N, C = patch_tokens.shape
            H_patch = int(math.sqrt(N))
            W_patch = H_patch

            feat_map = patch_tokens.permute(0, 2, 1).reshape(B, C, H_patch, W_patch)

            upsampled = F.interpolate(
                feat_map,
                size=(IMG_SIZE, IMG_SIZE),
                mode="bilinear",
                align_corners=False,
            )

            feat_hr = upsampled.permute(0, 2, 3, 1).reshape(-1, C)
            feat_hr = F.normalize(feat_hr, dim=1, p=2).cpu().numpy()

            labels = gmm_clf.predict(feat_hr).reshape(IMG_SIZE, IMG_SIZE).astype(np.uint8)

            probs = gmm_clf.predict_proba(feat_hr)
            confidence = probs.max(axis=1).reshape(IMG_SIZE, IMG_SIZE)

            save_name = os.path.splitext(os.path.basename(image_path))[0] + ".png"

            color_mask = Image.fromarray(labels, mode="P")
            color_mask.putpalette(get_palette())
            color_mask.save(os.path.join(dirs["gmm_color"], save_name))

            np.save(
                os.path.join(
                    dirs["raw_npy"],
                    os.path.splitext(os.path.basename(image_path))[0] + ".npy",
                ),
                labels,
            )


            try:
                sim_matrix, attns_up = sd_aligner.compute_cluster_scores(
                    image_rgb_letter=img_letter,
                    cluster_mask=labels,
                )

                for c in range(NUM_CLUSTERS):
                    if np.sum(labels == c) >= 10:
                        global_sd_score_sum[c] += sim_matrix[c]
                        global_sd_count[c] += 1

                print(f"\n[SD] {save_name}")
                print(np.round(sim_matrix, 4))

            except Exception as e:
                print(f"[WARN] SD 对齐失败 {image_path}: {e}")

            gmm_results[image_path] = {
                "labels": labels,
                "confidence": confidence,
                "image_letter": img_letter,
            }

            image_records.append({
                "image_path": image_path,
                "save_name": save_name,
            })

            image_raw_dict[image_path] = img_raw
            image_letter_dict[image_path] = img_letter

            SD_MODELS.clear_cache()


    global_sd_mean = np.zeros_like(global_sd_score_sum)

    for c in range(NUM_CLUSTERS):
        if global_sd_count[c] > 0:
            global_sd_mean[c] = global_sd_score_sum[c] / global_sd_count[c]
        else:
            global_sd_mean[c] = -999.0

    fg_margin = global_sd_mean[:, 1] - global_sd_mean[:, 0]
    global_panicle_class = int(np.argmax(fg_margin))

    print("\n[OK] SD 全局 cluster 语义分数 background/foreground:")
    print(np.round(global_sd_mean, 4))
    print(f"[OK] foreground margin: {np.round(fg_margin, 4)}")
    print(f"[OK] 全局稻穗类别: Class {global_panicle_class}")


    print("\n[Stage 1c] 生成 GMM+SD 二值 mask...")

    gmm_masks_orig = {}

    for rec in tqdm(image_records, desc="GMM+SD unletterbox"):
        path = rec["image_path"]

        labels_letter = gmm_results[path]["labels"]
        bin_letter = mask_to_binary_panicle(labels_letter, global_panicle_class)
        bin_orig = Letterbox.unletterbox_mask(bin_letter, pad_info_dict[path])

        gmm_masks_orig[path] = bin_orig
        Image.fromarray(bin_orig).save(os.path.join(dirs["gmm_binary"], rec["save_name"]))

    iou_reporter = StageIOUReporter()

    def gt_loader_fn(image_path):
        gt_path = find_gt_path(GT_DIR, image_path)

        if gt_path:
            return load_gt_mask(gt_path)

        return None

    iou_reporter.add_stage_results("gmm", gmm_masks_orig, gt_loader_fn)


    print("\n[Stage 1d] GMM+SD+CRF...")

    gmm_crf_masks_orig = {}

    if crf_processor is not None and CRF_ENABLED:
        for rec in tqdm(image_records, desc="GMM+SD+CRF"):
            path = rec["image_path"]

            bin_letter = mask_to_binary_panicle(
                gmm_results[path]["labels"],
                global_panicle_class,
            )

            img_letter = gmm_results[path]["image_letter"]
            crf_letter = crf_processor.process(bin_letter, img_letter)
            crf_orig = Letterbox.unletterbox_mask(crf_letter, pad_info_dict[path])

            gmm_crf_masks_orig[path] = crf_orig
            Image.fromarray(crf_orig).save(os.path.join(dirs["gmm_crf"], rec["save_name"]))

        iou_reporter.add_stage_results("gmm_crf", gmm_crf_masks_orig, gt_loader_fn)


    batch_results = {}

    if sam2_refiner is not None:
        print("\n[Stage 2-4] SAM2 + CRF + TTA 精化...")

        use_tta = TTA_ENABLED and SAM2_AVAILABLE

        batch_results = sam2_refiner.refine_batch(
            image_records=image_records,
            gmm_results=gmm_results,
            panicle_class=global_panicle_class,
            use_tta=use_tta,
            crf_processor=crf_processor,
            pad_info_dict=pad_info_dict,
        )

        for path, mask in batch_results.get("sam2", {}).items():
            rec = next((r for r in image_records if r["image_path"] == path), None)
            if rec:
                Image.fromarray(mask).save(os.path.join(dirs["sam2_refined"], rec["save_name"]))

        iou_reporter.add_stage_results("sam2", batch_results.get("sam2", {}), gt_loader_fn)

        if "sam2_crf" in batch_results:
            for path, mask in batch_results["sam2_crf"].items():
                rec = next((r for r in image_records if r["image_path"] == path), None)
                if rec:
                    Image.fromarray(mask).save(os.path.join(dirs["sam2_crf"], rec["save_name"]))

            iou_reporter.add_stage_results("sam2_crf", batch_results["sam2_crf"], gt_loader_fn)

        if "sam2_tta" in batch_results:
            for path, mask in batch_results["sam2_tta"].items():
                rec = next((r for r in image_records if r["image_path"] == path), None)
                if rec:
                    Image.fromarray(mask).save(os.path.join(dirs["sam2_tta"], rec["save_name"]))

            iou_reporter.add_stage_results("sam2_tta", batch_results["sam2_tta"], gt_loader_fn)

        if "sam2_tta_crf" in batch_results:
            for path, mask in batch_results["sam2_tta_crf"].items():
                rec = next((r for r in image_records if r["image_path"] == path), None)
                if rec:
                    Image.fromarray(mask).save(os.path.join(dirs["sam2_tta_crf"], rec["save_name"]))

            iou_reporter.add_stage_results("sam2_tta_crf", batch_results["sam2_tta_crf"], gt_loader_fn)


    print("\n[Visualization] 生成对比图...")

    for rec in tqdm(image_records, desc="Comparison"):
        path = rec["image_path"]

        raw_orig = image_raw_dict[path]
        gmm_mask = gmm_masks_orig.get(path)
        gmm_crf_mask = gmm_crf_masks_orig.get(path)

        sam2_mask = batch_results.get("sam2", {}).get(path)
        sam2_crf_mask = batch_results.get("sam2_crf", {}).get(path)
        sam2_tta_crf_mask = batch_results.get("sam2_tta_crf", {}).get(path)

        gt_path = find_gt_path(GT_DIR, path)

        if gmm_mask is None:
            continue

        comp = create_comparison_image(
            raw_orig,
            gmm_mask,
            gmm_crf_mask,
            sam2_mask,
            sam2_crf_mask,
            sam2_tta_crf_mask,
            gt_path,
        )

        if comp:
            comp.save(os.path.join(dirs["comparison"], rec["save_name"]))


    iou_reporter.print_report()

    csv_path = os.path.join(BASE_OUTPUT_DIR, "comparison_results_gmm_sd.csv")
    iou_reporter.save_csv(csv_path)

    report_path = os.path.join(BASE_OUTPUT_DIR, "final_report_gmm_sd.txt")
    iou_reporter.save_text_report(report_path)

    print(f"\n[OK] 全部完成！输出目录: {BASE_OUTPUT_DIR}")

    for name, path in dirs.items():
        has_files = len(os.listdir(path)) > 0 if os.path.exists(path) else False
        print(f"  {'✓' if has_files else '○'} {name}: {path}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
