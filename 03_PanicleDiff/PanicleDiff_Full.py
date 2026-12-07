import argparse
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
import types

_SOURCE_METADATA = {'ricep-archive': {'source_path': 'F:\\SAM2_CLIP\\pythonProject1\\DINOv2_FNIAL\\Rice\\Co_Segmentation.py', 'original_file_sha256': 'add45d16eef6f8af0a11cad61f0862256ebadf285205627b1e830a5d872e0515', 'embedded_utf8_sha256': '7e046f065b7bf6010eb23c8d68ca6e86497c2bcf12787d51c191545f9526cfe2'}, 'sdcaa': {'source_path': 'F:\\PanicleDiff\\pythonProject2\\Co_Segmentation_SD.py', 'original_file_sha256': 'ae439ede6bac55768250f1a3fc66d32ac3b7b7ef4527673c0f5cfc0f240fb4c0', 'embedded_utf8_sha256': 'fda7dbadd2ec464f6f81ebf49dbf05e4fbe76d0e36df05ac0b4bc6174b5927b4'}}


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run complete PanicleDiff;.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Weights are external. --describe exits before ML imports or model loading.",
    )
    parser.add_argument("--implementation", choices=("ricep-archive", "sdcaa"),
                        default="sdcaa", help="Source implementation; SD cross-attention is the default.")
    parser.add_argument("--describe", action="store_true",
                        help="Print source provenance and selected settings; do not run inference.")
    parser.add_argument("--image-dir", help="Input image directory, searched recursively.")
    parser.add_argument("--output-dir", help="Directory for all stage masks and diagnostic reports.")
    parser.add_argument("--gt-dir", help="Optional flat GT directory, matched by image stem.")
    parser.add_argument("--dino-model", default="dinov2_vits14",
                        help="DINOv2 hub model; ricep-archive preserves dinov2_vits14.")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32",
                        help="CLIP directory or model ID, used by ricep-archive.")
    parser.add_argument("--sd-model", default="runwayml/stable-diffusion-v1-5",
                        help="Diffusers directory or model ID, used by sdcaa.")
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_t.yaml",
                        help="Installed SAM2 config name or local YAML file.")
    parser.add_argument("--sam2-checkpoint", help="Local SAM2 checkpoint compatible with the config.")
    parser.add_argument("--sam2-device", choices=("cpu", "cuda"),
                        help="Override original SAM2 device (archive: cuda; sdcaa: automatic).")
    parser.add_argument("--img-size", type=int,
                        help="Letterbox/resize size, positive multiple of 14;")
    parser.add_argument("--seed", type=int,
                        help="Global RNG seed; archive originally unset, sdcaa 42. Archive GMM stays 42.")
    args = parser.parse_args(argv)
    args.img_size = args.img_size if args.img_size is not None else 896
    if args.implementation == "sdcaa" and args.seed is None:
        args.seed = 42
    if args.img_size <= 0 or args.img_size % 14:
        parser.error("--img-size must be a positive multiple of 14")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.implementation == "ricep-archive" and args.dino_model != "dinov2_vits14":
        parser.error("ricep-archive preserves the original fixed dinov2_vits14 model")
    if not args.describe:
        for key in ("image_dir", "output_dir", "sam2_checkpoint"):
            if not getattr(args, key):
                parser.error("--" + key.replace("_", "-") + " is required for inference")
        if not Path(args.image_dir).expanduser().is_dir():
            parser.error("--image-dir must be an existing directory")
        if args.gt_dir and not Path(args.gt_dir).expanduser().is_dir():
            parser.error("--gt-dir must be an existing directory when supplied")
        if not Path(args.sam2_checkpoint).expanduser().is_file():
            parser.error("--sam2-checkpoint must be an existing file")
        output_path = Path(args.output_dir).expanduser()
        if output_path.exists() and not output_path.is_dir():
            parser.error("--output-dir points to an existing file")
    return args


def _selected_source(implementation):
    return _RICEP_ARCHIVE_SOURCE if implementation == "ricep-archive" else _SDCAA_SOURCE


def _describe(args):
    source = _selected_source(args.implementation)
    metadata = dict(_SOURCE_METADATA[args.implementation])
    metadata["embedded_hash_verified"] = hashlib.sha256(source.encode("utf-8")).hexdigest() == metadata["embedded_utf8_sha256"]
    metadata.update({
        "implementation": args.implementation,
        "semantic_alignment": "CLIP" if args.implementation == "ricep-archive" else "Stable Diffusion UNet cross-attention",
        "image_preprocessing": "resize" if args.implementation == "ricep-archive" else "letterbox",
        "img_size": args.img_size,
        "dino_model": args.dino_model,
        "semantic_model": args.clip_model if args.implementation == "ricep-archive" else args.sd_model,
        "sam2_config": args.sam2_config,
        "sam2_checkpoint": args.sam2_checkpoint,
        "sam2_device": args.sam2_device or ("cuda" if args.implementation == "ricep-archive" else "automatic"),
        "seed": args.seed,
        "gmm_random_state": 42 if args.implementation == "ricep-archive" else args.seed,
        "image_dir": args.image_dir,
        "output_dir": args.output_dir,
        "gt_dir": args.gt_dir,
        "weights_bundled": False,
        "inference_run": False,
    })
    return metadata


def _install_sam2_config_adapter(namespace, config_argument):

    if not namespace.get("SAM2_AVAILABLE", False):
        raise ImportError("The full pipeline requires the official sam2 package.")
    sam2_module = importlib.import_module("sam2")
    package_dir = Path(sam2_module.__file__).resolve().parent
    config_path = Path(config_argument).expanduser()
    if not config_path.is_file():
        config_path = package_dir / str(config_argument).replace("\\", "/")
    if not config_path.is_file():
        raise FileNotFoundError("SAM2 config was not found: " + str(config_argument))
    config_path = config_path.resolve()
    namespace["SAM2_LOCAL_CONFIG"] = str(config_path)
    original_builder = namespace["build_sam2"]

    def portable_builder(config_file, checkpoint_file, *positional, **kwargs):
        local_config = Path(config_file).resolve()
        try:
            config_name = local_config.relative_to(package_dir).as_posix()
        except ValueError:
            config_name = local_config.name
            overrides = list(kwargs.pop("hydra_overrides_extra", []))
            overrides.append("hydra.searchpath=" + json.dumps([local_config.parent.as_uri()]))
            kwargs["hydra_overrides_extra"] = overrides
        return original_builder(config_name, checkpoint_file, *positional, **kwargs)

    namespace["build_sam2"] = portable_builder


def _model_reference(value):

    local_path = Path(value).expanduser()
    return str(local_path.resolve()) if local_path.is_dir() else value


def run_cli(argv=None):
    args = _parse_args(argv)


    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    description = _describe(args)
    if not description["embedded_hash_verified"]:
        raise RuntimeError("Embedded source does not match its recorded SHA-256.")
    if args.describe:
        print(json.dumps(description, indent=2, ensure_ascii=True))
        return 0


    module_name = "_paniclediff_" + args.implementation.replace("-", "_")
    module = types.ModuleType(module_name)
    module.__file__ = str(Path(__file__).resolve()) + "::" + args.implementation
    sys.modules[module_name] = module
    namespace = module.__dict__
    source = _selected_source(args.implementation)
    exec(compile(source, module.__file__, "exec"), namespace)

    namespace["TEST_DIR"] = str(Path(args.image_dir).expanduser().resolve())
    namespace["BASE_OUTPUT_DIR"] = str(Path(args.output_dir).expanduser().resolve())
    namespace["GT_DIR"] = str(Path(args.gt_dir).expanduser().resolve()) if args.gt_dir else None
    namespace["IMG_SIZE"] = args.img_size
    namespace["DINO_MODEL_NAME"] = args.dino_model
    namespace["CLIP_MODEL_NAME"] = _model_reference(args.clip_model)
    namespace["SD_MODEL_NAME"] = _model_reference(args.sd_model)
    namespace["SAM2_LOCAL_CHECKPOINT"] = str(Path(args.sam2_checkpoint).expanduser().resolve())
    if args.sam2_device:
        namespace["SAM2_DEVICE"] = args.sam2_device
    if not args.gt_dir:

        namespace["find_gt_path"] = lambda gt_dir, image_path: None
    _install_sam2_config_adapter(namespace, args.sam2_config)

    if args.seed is not None:
        random.seed(args.seed)
        namespace["np"].random.seed(args.seed)
        namespace["torch"].manual_seed(args.seed)
        if namespace["torch"].cuda.is_available():
            namespace["torch"].cuda.manual_seed_all(args.seed)
        if "SEED" in namespace:
            namespace["SEED"] = args.seed

    print("[Package] Implementation: " + args.implementation)
    print("[Package] Original source SHA-256: " + description["original_file_sha256"])
    print("[Package] Archived RiceP scores are evaluated by the separate package scorer.")
    namespace["main"]()
    return 0


_RICEP_ARCHIVE_SOURCE = """import os
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.mixture import GaussianMixture
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from scipy import ndimage
import cv2
import warnings
from collections import OrderedDict

warnings.filterwarnings("ignore")


print("=" * 60)
print("[DEBUG] CRF 后端导入检测 (v7)")
print("=" * 60)

CRF_BACKEND = None

try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax, unary_from_labels
    CRF_BACKEND = "pydensecrf"
    print(f"[OK] pydensecrf 导入成功 → CRF_BACKEND = '{CRF_BACKEND}'")
except ImportError:
    print(f"[INFO] pydensecrf 未安装，尝试备选...")
    try:

        _test_img = np.zeros((10, 10, 3), dtype=np.uint8)
        _test_guide = np.zeros((10, 10, 3), dtype=np.uint8)
        _ = cv2.ximgproc.guidedFilter(_test_guide, _test_img, 8, 0.01)
        CRF_BACKEND = "guidedfilter"
        print(f"[OK] cv2.ximgproc.guidedFilter 可用 → CRF_BACKEND = '{CRF_BACKEND}'")
    except Exception:
        CRF_BACKEND = "bilateral"
        print(f"[OK] 使用双边滤波作为 CRF 备选 → CRF_BACKEND = '{CRF_BACKEND}'")

print("=" * 60)


print("[DEBUG] SAM2 导入检测")
print("=" * 60)

try:
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.build_sam import build_sam2
    SAM2_AVAILABLE = True
    print(f"[OK] SAM2 导入成功: SAM2_AVAILABLE = {SAM2_AVAILABLE}")
except ImportError as e:
    print(f"[FAIL] SAM2 导入失败: {e}")
    SAM2_AVAILABLE = False

print("=" * 60)


TEST_DIR = r"F:\\Rice_seg\\public\\train\\images"
GT_DIR = r"F:\\Rice_seg\\public\\train\\masks"


BASE_OUTPUT_DIR = r"GMM_CLIP_SAM2_CRF_TTA_UAV_PANICLE_TRAIN_v7_1"

NUM_CLUSTERS = 3
IMG_SIZE = 896
TRAIN_SAMPLE_LIMIT = None


DINO_PATCH_SIZE = 14


CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_TEXTS = ["Rice", "Rice panicle", "Oryza sativa L"]


SAM2_LOCAL_CONFIG = r"F:\\SAM2_CLIP\\pythonProject1\\segment-anything-2\\sam2\\configs\\sam2.1\\sam2.1_hiera_t.yaml"
SAM2_LOCAL_CHECKPOINT = r"F:\\SAM2_CLIP\\pythonProject1\\DINO\\DINO_V2_5_4\\sam_pth\\sam2.1_hiera_tiny.pt"
SAM2_DEVICE = "cuda"
SAM2_INPUT_SIZE = 1024


USE_COLOR_PRIOR_INIT = True


SAM2_REFINE_MIN_AREA = 200
SAM2_REFINE_MAX_COMPONENTS = 20
SAM2_NEG_POINT_DIST_RATIO = 0.3
SAM2_SCORE_THRESHOLD = 0.45
SAM2_IOU_FALLBACK_THRESHOLD = 0.70
SAM2_USE_MASK_PROMPT = False
SAM2_INTERP_MASK = cv2.INTER_LINEAR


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
TTA_APPLY_TO_CRF = True


class SingleFolderDataset(Dataset):
    def __init__(self, folder, transform=None, limit=None):
        self.files = []
        if not os.path.exists(folder):
            print(f"警告: 文件夹不存在 {folder}")
        else:
            for root, _, filenames in os.walk(folder):
                for f in filenames:
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                        self.files.append(os.path.join(root, f))
        self.files = sorted(self.files)
        if limit:
            self.files = self.files[:limit]
        self.transform = transform
        print(f"数据集加载: {len(self.files)} 张图片来自 {folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        try:
            img_pil = Image.open(path).convert("RGB")
            img_raw_np = np.array(img_pil)
            if self.transform:
                img_tensor = self.transform(img_pil)
            return img_tensor, path, img_raw_np
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return (
                torch.zeros((3, IMG_SIZE, IMG_SIZE)),
                path,
                np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            )


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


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


def load_gt_mask(gt_path):
    gt = Image.open(gt_path).convert("L")
    gt = gt.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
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
        area = comp_mask.sum()
        if area < 10:
            continue
        cy, cx = ndimage.center_of_mass(comp_mask)
        ys, xs = np.where(comp_mask > 0)
        bbox = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)
        components.append({
            "mask": comp_mask,
            "centroid": (float(cy), float(cx)),
            "area": int(area),
            "bbox": bbox
        })
    components.sort(key=lambda x: x["area"], reverse=True)
    return components


def map_mask_to_original_space(mask, orig_H, orig_W):

    resized = cv2.resize(mask.astype(np.float32), (orig_W, orig_H), interpolation=cv2.INTER_NEAREST)
    return (resized > 0.5).astype(np.uint8)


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

        if method == "identity" or method is None:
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

    @classmethod
    def get_available_methods(cls, selected_methods):

        return [m for m in selected_methods if m in cls.AUG_METHODS]


class CRFPostProcessor:


    def __init__(self, backend=None, override_params=None):

        self.backend = backend or CRF_BACKEND
        if self.backend is None:
            print("[WARN] 没有可用的 CRF 后端，CRF 将只做直通")
        else:
            print(f"[OK] CRFPostProcessor 初始化: backend='{self.backend}'")


        self._dcrf_kernel = self._detect_dcrf_constant("kernel", ["DIAG_KERNEL"], default=1)
        self._dcrf_norm = self._detect_dcrf_constant("normalization",
            ["NORMALIZE_SYMMETRIC", "NORMALIZE_DIAG", "NORMALIZE_BEFORE"], default=3)


        self._override = override_params or {}

    @staticmethod
    def _detect_dcrf_constant(kind, candidate_names, default):

        if CRF_BACKEND != "pydensecrf":
            return default
        for name in candidate_names:
            if hasattr(dcrf, name):
                print(f"[OK] pydensecrf {kind} 常量: {name}")
                return getattr(dcrf, name)
        print(f"[WARN] pydensecrf {kind} 常量不可用，使用默认值 {default}")
        return default

    def _get_param(self, key, default_val):

        if key in self._override:
            return self._override[key]

        param_map = {
            "bilateral_sxy": "CRF_DENSECRF_BILATERAL_SXY",
            "bilateral_srgb": "CRF_DENSECRF_BILATERAL_SRGB",
            "bilateral_compat": "CRF_DENSECRF_BILATERAL_COMPAT",
            "gaussian_sxy": "CRF_DENSECRF_GAUSSIAN_SXY",
            "gaussian_compat": "CRF_DENSECRF_GAUSSIAN_COMPAT",
            "iterations": "CRF_DENSECRF_ITERATIONS",
            "guided_radius": "CRF_GUIDEDFILTER_RADIUS",
            "guided_eps": "CRF_GUIDEDFILTER_EPS",
        }
        global_key = param_map.get(key, key)
        return globals().get(global_key, default_val)

    def _get_probabilities(self, mask_binary, image_rgb):


        mask_float = mask_binary.astype(np.float32) / 255.0


        prob_fg = cv2.GaussianBlur(mask_float, (5, 5), 2.0)
        prob_bg = 1.0 - prob_fg


        probs = np.stack([prob_bg, prob_fg], axis=0)


        probs = np.clip(probs, 1e-6, 1.0 - 1e-6)

        return probs

    def _crf_pydensecrf(self, mask_binary, image_rgb):

        H, W = mask_binary.shape


        gauss_sxy = self._get_param("gaussian_sxy", CRF_DENSECRF_GAUSSIAN_SXY)
        gauss_compat = self._get_param("gaussian_compat", CRF_DENSECRF_GAUSSIAN_COMPAT)
        bi_sxy = self._get_param("bilateral_sxy", CRF_DENSECRF_BILATERAL_SXY)
        bi_srgb = self._get_param("bilateral_srgb", CRF_DENSECRF_BILATERAL_SRGB)
        bi_compat = self._get_param("bilateral_compat", CRF_DENSECRF_BILATERAL_COMPAT)
        iters = self._get_param("iterations", CRF_DENSECRF_ITERATIONS)


        probs = self._get_probabilities(mask_binary, image_rgb)


        unary = unary_from_softmax(probs)


        d = dcrf.DenseCRF2D(W, H, 2)
        d.setUnaryEnergy(unary)


        d.addPairwiseGaussian(
            sxy=gauss_sxy,
            compat=gauss_compat,
            kernel=self._dcrf_kernel,
            normalization=self._dcrf_norm
        )


        img_rgb_for_crf = image_rgb.copy()
        if img_rgb_for_crf.shape[2] == 3:
            img_rgb_for_crf = np.ascontiguousarray(img_rgb_for_crf)

        d.addPairwiseBilateral(
            sxy=bi_sxy,
            srgb=bi_srgb,
            rgbim=img_rgb_for_crf,
            compat=bi_compat,
            kernel=self._dcrf_kernel,
            normalization=self._dcrf_norm
        )


        Q = d.inference(int(iters))


        Q = np.array(Q).reshape((2, H, W))
        refined_mask = (Q[1] > Q[0]).astype(np.uint8) * 255

        return refined_mask

    def _crf_guidedfilter(self, mask_binary, image_rgb):

        mask_float = mask_binary.astype(np.float32) / 255.0


        guide = image_rgb.astype(np.float32) / 255.0
        src = mask_float


        refined = np.zeros_like(mask_float)
        for c in range(3):
            refined_c = cv2.ximgproc.guidedFilter(
                guide,
                src,
                CRF_GUIDEDFILTER_RADIUS,
                CRF_GUIDEDFILTER_EPS
            )
            refined += refined_c / 3.0


        refined_mask = (refined > 0.5).astype(np.uint8) * 255

        return refined_mask

    def _crf_bilateral(self, mask_binary, image_rgb):

        mask_float = mask_binary.astype(np.float32) / 255.0


        mask_smooth = cv2.GaussianBlur(mask_float, (5, 5), 2.0)


        img_filtered = cv2.bilateralFilter(
            image_rgb,
            CRF_BILATERAL_FILTER_D,
            CRF_BILATERAL_FILTER_SIGMA_COLOR,
            CRF_BILATERAL_FILTER_SIGMA_SPACE
        )


        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)


        edge_weight = 1.0 / (1.0 + np.exp(-(grad_mag - 20) / 10.0))


        refined = edge_weight * mask_float + (1.0 - edge_weight) * mask_smooth


        refined_u8 = (refined * 255).astype(np.uint8)
        refined_u8 = cv2.bilateralFilter(refined_u8, 5, 50, 50)
        refined = refined_u8.astype(np.float32) / 255.0


        refined_mask = (refined > 0.5).astype(np.uint8) * 255

        return refined_mask

    def process(self, mask_binary, image_rgb):

        if self.backend is None:
            return mask_binary.copy()


        if mask_binary.ndim != 2:
            raise ValueError(f"mask_binary 必须是 2D，当前 {mask_binary.ndim}D")
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"image_rgb 必须是 [H,W,3]，当前 {image_rgb.shape}")

        H, W = mask_binary.shape
        if image_rgb.shape[:2] != (H, W):
            image_rgb = cv2.resize(image_rgb, (W, H), interpolation=cv2.INTER_LINEAR)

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
            print(f"   [WARN] CRF ({self.backend}) 失败: {e}，回退到双边滤波")
            try:
                return self._crf_bilateral(mask_binary, image_rgb)
            except Exception as e2:
                print(f"   [WARN] 双边滤波也失败: {e2}，返回原 mask")
                return mask_binary.copy()

    def process_with_params(self, mask_binary, image_rgb, params):


        old_override = self._override
        self._override = params
        try:
            result = self.process(mask_binary, image_rgb)
        finally:
            self._override = old_override
        return result


def load_clip(device):
    print("加载 CLIP...")
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    clip_model.eval()
    return clip_model, clip_processor


@torch.no_grad()
def compute_clip_class_scores(original_img_np, mask_array, clip_model, clip_processor, device, num_classes=3):

    pil_images = []
    for c in range(num_classes):
        class_mask = mask_array == c
        masked_img = original_img_np.copy()
        masked_img[~class_mask] = 0
        pil_images.append(Image.fromarray(masked_img.astype(np.uint8)).convert("RGB"))

    inputs = clip_processor(text=CLIP_TEXTS, images=pil_images, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    outputs = clip_model(**inputs)
    image_embeds = F.normalize(outputs.image_embeds, dim=1)
    text_embeds = F.normalize(outputs.text_embeds, dim=1)
    sims = image_embeds @ text_embeds.T
    return sims.detach().cpu().numpy()


class SAM2MultiClassRefiner:


    def __init__(self, config_file, checkpoint_file, device="cuda"):
        print(f"\\n{'='*60}")
        print(f"[DEBUG] SAM2MultiClassRefiner.__init__ 开始")
        print(f"{'='*60}")

        if not SAM2_AVAILABLE:
            raise ImportError("SAM2 未安装！")

        if not os.path.exists(config_file):
            raise FileNotFoundError(f"SAM2 配置文件不存在: {config_file}")
        if not os.path.exists(checkpoint_file):
            raise FileNotFoundError(f"SAM2 权重文件不存在: {checkpoint_file}")

        print(f"[DEBUG] 配置文件和权重文件都存在")
        print(f"[DEBUG] 调用 build_sam2 本地加载...")

        try:
            sam2_model = build_sam2(config_file, checkpoint_file, device=device)
            self.predictor = SAM2ImagePredictor(sam2_model)
            print(f"[OK] build_sam2 + SAM2ImagePredictor 成功")
        except Exception as e:
            print(f"[FAIL] build_sam2 加载失败: {e}")
            import traceback
            traceback.print_exc()
            raise

        self.device = device
        print(f"[OK] SAM2MultiClassRefiner 初始化完成")
        print(f"{'='*60}")

    def _get_component_prompts(self, comp_orig, comp_idx, panicle_components_orig,
                                neg_points_orig, orig_H, orig_W):

        comp_mask_orig = comp_orig["mask"]
        cy_orig, cx_orig = comp_orig["centroid"]
        area_orig = comp_orig["area"]


        cx_sam2 = cx_orig * SAM2_INPUT_SIZE / orig_W
        cy_sam2 = cy_orig * SAM2_INPUT_SIZE / orig_H


        point_coords = [[cx_sam2, cy_sam2]]
        point_labels = [1]


        if area_orig > 2000:
            ys, xs = np.where(comp_mask_orig > 0)
            if len(xs) > 0:
                left_idx = np.argmin(xs)
                right_idx = np.argmax(xs)
                top_idx = np.argmin(ys)
                bottom_idx = np.argmax(ys)
                for idx in [left_idx, right_idx, top_idx, bottom_idx]:
                    py_sam2 = ys[idx] * SAM2_INPUT_SIZE / orig_H
                    px_sam2 = xs[idx] * SAM2_INPUT_SIZE / orig_W
                    point_coords.append([px_sam2, py_sam2])
                    point_labels.append(1)


        nearby_neg_points = []
        for nx_orig, ny_orig, cls_name in neg_points_orig:
            dist_orig = np.sqrt((cx_orig - nx_orig) ** 2 + (cy_orig - ny_orig) ** 2)
            max_dist = max(orig_H, orig_W) * SAM2_NEG_POINT_DIST_RATIO
            if dist_orig < max_dist and dist_orig > 5:
                nearby_neg_points.append((dist_orig, nx_orig, ny_orig, cls_name))

        nearby_neg_points.sort(key=lambda x: x[0])
        for _, nx_orig, ny_orig, cls_name in nearby_neg_points[:3]:
            nx_sam2 = nx_orig * SAM2_INPUT_SIZE / orig_W
            ny_sam2 = ny_orig * SAM2_INPUT_SIZE / orig_H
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

    def _sam2_predict_with_fallback(self, point_coords, point_labels,
                                     comp_mask_sam2_for_iou, comp_mask_orig, orig_H, orig_W):

        try:
            refined_comp_sam2, final_score, final_iou_vs_gmm = self._sam2_predict_single(
                point_coords, point_labels, comp_mask_sam2_for_iou
            )


            should_fallback = False
            fallback_reason = ""
            if final_score < SAM2_SCORE_THRESHOLD:
                should_fallback = True
                fallback_reason = f"score={final_score:.3f}<{SAM2_SCORE_THRESHOLD}"
            elif final_iou_vs_gmm < SAM2_IOU_FALLBACK_THRESHOLD:
                should_fallback = True
                fallback_reason = f"IoU={final_iou_vs_gmm:.3f}<{SAM2_IOU_FALLBACK_THRESHOLD}"

            if should_fallback:
                refined_comp_sam2 = comp_mask_sam2_for_iou.astype(np.uint8)
                is_fallback = True
            else:
                is_fallback = False


            refined_comp_orig = map_mask_to_original_space(refined_comp_sam2, orig_H, orig_W)

            return refined_comp_orig, is_fallback, final_score, final_iou_vs_gmm, fallback_reason

        except Exception as e:
            print(f"   [WARN] SAM2 预测失败: {e}")
            return comp_mask_orig, False, 0.0, 0.0, f"exception: {e}"

    def refine_image(self, image_rgb_orig, gmm_labels_orig, panicle_class,
                     confidence_map_orig=None, return_stats=False):

        orig_H, orig_W = gmm_labels_orig.shape


        other_classes = [c for c in range(NUM_CLUSTERS) if c != panicle_class]
        leaf_class = other_classes[0]
        bg_class = other_classes[1]


        panicle_components_orig = extract_connected_components(gmm_labels_orig == panicle_class)
        leaf_components_orig = extract_connected_components(gmm_labels_orig == leaf_class)
        bg_components_orig = extract_connected_components(gmm_labels_orig == bg_class)

        print(f"\\n   [DEBUG refine_image] 原始分辨率: {orig_H}x{orig_W}")
        print(f"   [DEBUG] panicle_class={panicle_class}, leaf_class={leaf_class}, bg_class={bg_class}")
        print(f"   [DEBUG] 稻穗连通域: {len(panicle_components_orig)} 个")
        print(f"   [DEBUG] 稻叶连通域: {len(leaf_components_orig)} 个, 背景连通域: {len(bg_components_orig)} 个")

        if len(panicle_components_orig) == 0:
            print(f"   [DEBUG] 没有稻穗连通域，返回全零 mask")
            if return_stats:
                return np.zeros((orig_H, orig_W), dtype=np.uint8), {"total": 0}
            return np.zeros((orig_H, orig_W), dtype=np.uint8)


        image_rgb_sam2 = cv2.resize(image_rgb_orig, (SAM2_INPUT_SIZE, SAM2_INPUT_SIZE),
                                     interpolation=cv2.INTER_LINEAR)


        print(f"   [DEBUG] 调用 SAM2 set_image (1024x1024)...")
        try:
            self.predictor.set_image(image_rgb_sam2)
            print(f"   [DEBUG] set_image 成功")
        except Exception as e:
            print(f"   [FAIL] set_image 失败: {e}")
            import traceback
            traceback.print_exc()
            if return_stats:
                return mask_to_binary_panicle(gmm_labels_orig, panicle_class), {"total": len(panicle_components_orig), "set_image_failed": True}
            return mask_to_binary_panicle(gmm_labels_orig, panicle_class)


        neg_points_orig = []
        for comp in leaf_components_orig[:5]:
            neg_points_orig.append((comp["centroid"][1], comp["centroid"][0], "leaf"))
        for comp in bg_components_orig[:3]:
            neg_points_orig.append((comp["centroid"][1], comp["centroid"][0], "bg"))


        eligible_components = [
            comp for comp in panicle_components_orig
            if comp["area"] >= SAM2_REFINE_MIN_AREA
        ]
        eligible_components = eligible_components[:SAM2_REFINE_MAX_COMPONENTS]

        refined_comp_masks = {}
        stats = {
            "total": len(panicle_components_orig),
            "skipped_small": len(panicle_components_orig) - len(eligible_components),
            "sam2_success": 0,
            "fallback_to_gmm": 0,
            "sam2_failed": 0,
            "iou_before_fallback": [],
            "scores": [],
        }

        for comp_idx, comp_orig in enumerate(eligible_components):
            comp_mask_orig = comp_orig["mask"]


            point_coords, point_labels = self._get_component_prompts(
                comp_orig, comp_idx, panicle_components_orig, neg_points_orig, orig_H, orig_W
            )


            comp_mask_sam2_for_iou = cv2.resize(
                comp_mask_orig.astype(np.float32),
                (SAM2_INPUT_SIZE, SAM2_INPUT_SIZE),
                interpolation=cv2.INTER_NEAREST
            ) > 0


            refined_comp_orig, is_fallback, final_score, final_iou, reason = self._sam2_predict_with_fallback(
                point_coords, point_labels, comp_mask_sam2_for_iou, comp_mask_orig, orig_H, orig_W
            )

            if final_score > 0:
                stats["iou_before_fallback"].append(final_iou)
                stats["scores"].append(final_score)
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
                final_mask = np.maximum(final_mask, refined_comp_masks[id(comp_orig)])


        print(f"   [DEBUG v7.1] Component 统计:")
        print(f"      总数: {stats['total']}, 跳过(小面积/超量): {stats['skipped_small']}")
        print(f"      SAM2 成功: {stats['sam2_success']}, Fallback: {stats['fallback_to_gmm']}, 失败: {stats['sam2_failed']}")
        if stats["iou_before_fallback"]:
            iou_arr = np.array(stats["iou_before_fallback"])
            score_arr = np.array(stats["scores"])
            print(f"      Fallback 前 IoU: 均值={iou_arr.mean():.3f}, 最小={iou_arr.min():.3f}, 最大={iou_arr.max():.3f}")
            print(f"      SAM2 Score: 均值={score_arr.mean():.3f}, 最小={score_arr.min():.3f}, 最大={score_arr.max():.3f}")

        if return_stats:
            return final_mask, stats
        return final_mask


    def refine_image_tta(self, image_rgb_orig, gmm_labels_orig, panicle_class,
                         confidence_map_orig=None, tta_methods=None,
                         fusion_mode="mean", return_stats=False):

        orig_H, orig_W = gmm_labels_orig.shape


        if tta_methods is None:
            tta_methods = TTA_AUGMENTATIONS

        print(f"\\n   [DEBUG refine_image_tta] TTA 模式: methods={tta_methods}, fusion={fusion_mode}")


        tta_masks = []
        tta_stats_list = []

        for method in tta_methods:
            print(f"\\n   [TTA] 处理 augmentation: '{method}'...")


            aug_image, _ = TTAugmentor.apply(image_rgb_orig, method)
            aug_gmm_labels, _ = TTAugmentor.apply(gmm_labels_orig, method)
            aug_confidence = None
            if confidence_map_orig is not None:
                aug_confidence, _ = TTAugmentor.apply(confidence_map_orig, method)


            aug_refined, aug_stats = self.refine_image(
                image_rgb_orig=aug_image,
                gmm_labels_orig=aug_gmm_labels,
                panicle_class=panicle_class,
                confidence_map_orig=aug_confidence,
                return_stats=True
            )


            original_refined = TTAugmentor.revert(aug_refined, method, orig_shape=(orig_H, orig_W))


            if original_refined.shape != (orig_H, orig_W):
                original_refined = cv2.resize(
                    original_refined.astype(np.float32),
                    (orig_W, orig_H),
                    interpolation=cv2.INTER_NEAREST
                )
                original_refined = (original_refined > 127).astype(np.uint8) * 255

            tta_masks.append(original_refined)
            tta_stats_list.append({"method": method, **aug_stats})
            print(f"   [TTA] '{method}' 完成")


        if fusion_mode == "mean":

            mask_stack = np.stack([m.astype(np.float32) / 255.0 for m in tta_masks], axis=0)
            mean_mask = mask_stack.mean(axis=0)
            fused_mask = (mean_mask > 0.5).astype(np.uint8) * 255
            print(f"   [TTA] 平均融合完成 (threshold=0.5)")

        elif fusion_mode == "vote":

            mask_stack = np.stack([m > 127 for m in tta_masks], axis=0)
            vote_count = mask_stack.sum(axis=0)
            fused_mask = (vote_count >= (len(tta_masks) / 2)).astype(np.uint8) * 255
            print(f"   [TTA] 投票融合完成 (多数阈值={len(tta_masks)/2})")

        else:
            raise ValueError(f"未知融合模式: {fusion_mode}")


        tta_summary = {
            "tta_methods": tta_methods,
            "fusion_mode": fusion_mode,
            "num_augmentations": len(tta_methods),
            "individual_stats": tta_stats_list,
        }

        print(f"   [TTA] 融合完成: {len(tta_methods)} 个 augmentation 已融合")

        if return_stats:
            return fused_mask, tta_summary
        return fused_mask

    def refine_batch(self, image_records, image_raw_dict, gmm_results, panicle_class,
                     use_tta=False, crf_processor=None):

        print(f"\\n{'='*60}")
        print(f"[DEBUG] refine_batch 开始 (v7)")
        print(f"  use_tta={use_tta}, crf={'启用' if crf_processor else '禁用'}")
        print(f"{'='*60}")
        print(f"   待处理图像数: {len(image_records)}")


        results = {
            "sam2": {},
        }
        if crf_processor is not None and CRF_ENABLED:
            results["sam2_crf"] = {}
        if use_tta and TTA_ENABLED:
            results["sam2_tta"] = {}
            if crf_processor is not None and CRF_ENABLED:
                results["sam2_tta_crf"] = {}

        processed_count = 0

        for record in tqdm(image_records, desc=f"SAM2 v7 ({'TTA+' if use_tta else ''}{'CRF' if crf_processor else 'Base'})"):
            path = record["image_path"]
            raw_rgb = image_raw_dict.get(path)
            if raw_rgb is None:
                print(f"   [DEBUG] 跳过: image_raw_dict 中无此图")
                continue

            gmm_data = gmm_results.get(path)
            if gmm_data is None:
                print(f"   [DEBUG] 跳过: gmm_results 中无此图")
                continue

            try:

                sam2_mask, stats = self.refine_image(
                    image_rgb_orig=raw_rgb,
                    gmm_labels_orig=gmm_data["labels"],
                    panicle_class=panicle_class,
                    confidence_map_orig=gmm_data.get("confidence"),
                    return_stats=True
                )
                results["sam2"][path] = sam2_mask


                if crf_processor is not None and CRF_ENABLED:
                    sam2_crf_mask = crf_processor.process(sam2_mask, raw_rgb)
                    results["sam2_crf"][path] = sam2_crf_mask


                if use_tta and TTA_ENABLED:
                    sam2_tta_mask, tta_stats = self.refine_image_tta(
                        image_rgb_orig=raw_rgb,
                        gmm_labels_orig=gmm_data["labels"],
                        panicle_class=panicle_class,
                        confidence_map_orig=gmm_data.get("confidence"),
                        tta_methods=TTA_AUGMENTATIONS,
                        fusion_mode=TTA_FUSION_MODE,
                        return_stats=True
                    )
                    results["sam2_tta"][path] = sam2_tta_mask


                    if crf_processor is not None and CRF_ENABLED:
                        sam2_tta_crf_mask = crf_processor.process(sam2_tta_mask, raw_rgb)
                        results["sam2_tta_crf"][path] = sam2_tta_crf_mask

                processed_count += 1

            except Exception as e:
                print(f"   [FAIL] refine_image/refine_image_tta 失败: {e}")
                import traceback
                traceback.print_exc()

        print(f"\\n[OK] refine_batch 完成 (v7): 成功处理 {processed_count}/{len(image_records)} 张")
        return results


class StageIOUReporter:


    STAGE_NAMES = OrderedDict([
        ("gmm", "GMM+CLIP"),
        ("gmm_crf", "GMM + CRF"),
        ("sam2", "SAM2 v7.1"),
        ("sam2_crf", "SAM2 + CRF"),
        ("sam2_tta", "SAM2 + TTA"),
        ("sam2_tta_crf", "SAM2 + TTA + CRF"),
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
                iou_details.append((save_name, iou, self.STAGE_NAMES.get(stage_name, stage_name)))

        self.results[stage_name] = iou_list
        self.details[stage_name] = iou_details

        return iou_list

    def print_report(self):

        print("\\n" + "=" * 70)
        print("  多阶段稻穗分割 IoU 对比报告 (v7)")
        print("=" * 70)


        valid_stages = [(name, label) for name, label in self.STAGE_NAMES.items()
                        if name in self.results and len(self.results[name]) > 0]

        if not valid_stages:
            print("  [WARN] 没有有效的 IoU 数据")
            return


        print("\\n  ┌──────────────────────┬────────────┬──────────┐")
        print("  │ 阶段                  │   mIoU     │   样本数  │")
        print("  ├──────────────────────┼────────────┼──────────┤")

        baseline_miou = None
        for stage_name, stage_label in valid_stages:
            iou_list = self.results[stage_name]
            miou = np.mean(iou_list)
            n = len(iou_list)


            if baseline_miou is None:
                baseline_miou = miou
                improvement_str = "  (baseline)"
            else:
                improvement = (miou - baseline_miou) / baseline_miou * 100
                improvement_str = f"  (+{improvement:.2f}%)" if improvement >= 0 else f"  ({improvement:.2f}%)"

            print(f"  │ {stage_label:<20} │ {miou:.6f}  │ {n:>6}   │{improvement_str}")

        print("  └──────────────────────┴────────────┴──────────┘")


        if "gmm" in self.results and len(self.results["gmm"]) > 0:
            gmm_dict = {name: iou for name, iou, _ in self.details["gmm"]}

            for stage_name, stage_label in valid_stages:
                if stage_name == "gmm":
                    continue

                stage_dict = {name: iou for name, iou, _ in self.details[stage_name]}
                improvements = []
                sam2_list = []

                for name in gmm_dict:
                    if name in stage_dict:
                        imp = (stage_dict[name] - gmm_dict[name]) / gmm_dict[name] * 100 if gmm_dict[name] > 0 else 0
                        improvements.append(imp)
                        sam2_list.append(stage_dict[name])

                if improvements:
                    imp_arr = np.array(improvements)
                    print(f"\\n  [{stage_label}] 相对 GMM 的每张图提升分布:")
                    print(f"    均值: {imp_arr.mean():+.2f}%, 中位数: {np.median(imp_arr):+.2f}%")
                    print(f"    提升>0: {(imp_arr > 0).sum()}/{len(imp_arr)} 张")
                    print(f"    提升>5%: {(imp_arr > 5).sum()}/{len(imp_arr)} 张")
                    print(f"    下降>5%: {(imp_arr < -5).sum()}/{len(imp_arr)} 张")

        print("\\n" + "=" * 70)

    def save_csv(self, output_path):


        filename_to_ious = OrderedDict()

        for stage_name in self.STAGE_NAMES.keys():
            if stage_name not in self.details:
                continue
            for filename, iou, _ in self.details[stage_name]:
                if filename not in filename_to_ious:
                    filename_to_ious[filename] = OrderedDict()
                filename_to_ious[filename][stage_name] = iou


        with open(output_path, "w") as f:

            headers = ["filename"] + list(self.STAGE_NAMES.keys())
            f.write(",".join(headers) + "\\n")


            for filename in sorted(filename_to_ious.keys()):
                row = [filename]
                for stage_name in self.STAGE_NAMES.keys():
                    iou = filename_to_ious[filename].get(stage_name, "")
                    row.append(f"{iou:.6f}" if isinstance(iou, float) else "")
                f.write(",".join(row) + "\\n")


            row = ["_MEAN_"]
            for stage_name in self.STAGE_NAMES.keys():
                if stage_name in self.results and len(self.results[stage_name]) > 0:
                    row.append(f"{np.mean(self.results[stage_name]):.6f}")
                else:
                    row.append("")
            f.write(",".join(row) + "\\n")

        print(f"[OK] 详细 CSV 已保存: {output_path}")

    def save_text_report(self, output_path):

        with open(output_path, "w") as f:
            f.write("=" * 70 + "\\n")
            f.write("  DINOv2 + GMM + CLIP + SAM2 + CRF + TTA 分割报告 (v7)\\n")
            f.write("=" * 70 + "\\n\\n")

            valid_stages = [(name, label) for name, label in self.STAGE_NAMES.items()
                            if name in self.results and len(self.results[name]) > 0]

            baseline_miou = None
            for stage_name, stage_label in valid_stages:
                iou_list = self.results[stage_name]
                miou = np.mean(iou_list)
                n = len(iou_list)

                f.write(f"[{stage_label}]\\n")
                f.write(f"  mIoU: {miou:.6f} (N={n})\\n")

                if baseline_miou is None:
                    baseline_miou = miou
                    f.write(f"  (baseline)\\n")
                else:
                    improvement = (miou - baseline_miou) / baseline_miou * 100
                    f.write(f"  相对 GMM 提升: {improvement:+.2f}%\\n")

                iou_arr = np.array(iou_list)
                f.write(f"  分布: 均值={iou_arr.mean():.6f}, Std={iou_arr.std():.6f}\\n")
                f.write(f"        最小={iou_arr.min():.6f}, 最大={iou_arr.max():.6f}, 中位数={np.median(iou_arr):.6f}\\n")
                f.write("\\n")

            f.write("=" * 70 + "\\n")

        print(f"[OK] 文本报告已保存: {output_path}")


def create_comparison_image_v7(raw_rgb, gmm_mask, gmm_crf_mask=None, sam2_mask=None,
                                sam2_crf_mask=None, sam2_tta_crf_mask=None, gt_path=None):

    try:
        from PIL import Image, ImageDraw, ImageFont

        H, W = gmm_mask.shape
        raw_rgb = Image.fromarray(raw_rgb).resize((W, H))

        panels = [raw_rgb,
                  Image.fromarray(gmm_mask).convert("RGB")]
        labels = ["Original", "GMM+CLIP"]


        if gmm_crf_mask is not None:
            panels.append(Image.fromarray(gmm_crf_mask).convert("RGB"))
            labels.append("GMM+CRF")


        if sam2_mask is not None:
            panels.append(Image.fromarray(sam2_mask).convert("RGB"))
            labels.append("SAM2 v7.1")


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
        label_height = 35
        canvas = Image.new("RGB", (total_w, H + label_height), (255, 255, 255))

        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
            except:
                font = ImageFont.load_default()

        for i, (panel, label) in enumerate(zip(panels, labels)):
            canvas.paste(panel, (i * W, label_height))
            draw = ImageDraw.Draw(canvas)
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            draw.text((i * W + (W - tw) // 2, 5), label, fill=(0, 0, 0), font=font)

        return canvas
    except Exception as e:
        print(f"对比图生成失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print(f"输入分辨率: {IMG_SIZE}x{IMG_SIZE}")
    print(f"SAM2 内部分辨率: {SAM2_INPUT_SIZE}x{SAM2_INPUT_SIZE}")

    print(f"\\nv7.1 基于调优实验的关键参数更新:")
    print(f"  [关键修正] SAM2_SCORE_THRESHOLD: 0.55 → {SAM2_SCORE_THRESHOLD}")
    print(f"  [关键修正] SAM2_IOU_FALLBACK_THRESHOLD: 0.08 → {SAM2_IOU_FALLBACK_THRESHOLD}")
    print(f"  实验验证: 289 组参数组合中最佳=({SAM2_SCORE_THRESHOLD}, {SAM2_IOU_FALLBACK_THRESHOLD})")
    print(f"  预期 miou≈0.7068 (+2.03% over GMM)")

    print(f"\\nv7 新增功能:")
    print(f"  - CRF 后处理: 启用={CRF_ENABLED}, 后端={CRF_BACKEND}")
    print(f"    * DenseCRF 参数: sxy={CRF_DENSECRF_BILATERAL_SXY}, srgb={CRF_DENSECRF_BILATERAL_SRGB}")
    print(f"    * 迭代次数: {CRF_DENSECRF_ITERATIONS}")
    print(f"  - TTA 测试时增强: 启用={TTA_ENABLED}")
    print(f"    * 增强方法: {TTA_AUGMENTATIONS}")
    print(f"    * 融合模式: {TTA_FUSION_MODE}")
    print(f"    * TTA后CRF: {TTA_APPLY_TO_CRF}")
    print(f"  - 全阶段 IoU 输出: GMM → SAM2 → SAM2+CRF → SAM2+TTA → SAM2+TTA+CRF")
    print(f"  - 对比可视化: 最多 6 列对比图")

    print(f"\\nSAM2 精化参数 (v7.1 调优后):")
    print(f"  - 面积阈值: >= {SAM2_REFINE_MIN_AREA} 像素")
    print(f"  - 数量限制: 最多 {SAM2_REFINE_MAX_COMPONENTS} 个/图")
    print(f"  - Score 阈值: {SAM2_SCORE_THRESHOLD} (实验最优 0.35-0.55)")
    print(f"  - IoU Fallback 阈值: {SAM2_IOU_FALLBACK_THRESHOLD} (实验最优 ~0.70)")
    print(f"  - 策略: Score-Based Selection + 严格 IoU 一致性检查")

    ensure_dir(BASE_OUTPUT_DIR)


    dirs = OrderedDict([
        ("gmm_color",       os.path.join(BASE_OUTPUT_DIR, "1_GMM_color_cluster_mask")),
        ("gmm_binary",      os.path.join(BASE_OUTPUT_DIR, "2_GMM_CLIP_panicle_binary_mask")),
        ("gmm_crf",         os.path.join(BASE_OUTPUT_DIR, "2b_GMM_CRF_panicle_binary_mask")),
        ("sam2_refined",    os.path.join(BASE_OUTPUT_DIR, "3_SAM2_v7_1_refined_mask")),
        ("sam2_crf",        os.path.join(BASE_OUTPUT_DIR, "4_SAM2_CRF_refined_mask")),
        ("sam2_tta",        os.path.join(BASE_OUTPUT_DIR, "5_SAM2_TTA_refined_mask")),
        ("sam2_tta_crf",    os.path.join(BASE_OUTPUT_DIR, "6_SAM2_TTA_CRF_refined_mask")),
        ("raw_npy",         os.path.join(BASE_OUTPUT_DIR, "raw_gmm_mask_npy")),
        ("comparison",      os.path.join(BASE_OUTPUT_DIR, "v7_1_comparison_all_stages")),
    ])
    for d in dirs.values():
        ensure_dir(d)


    print("\\n加载 DINOv2 ViT-S/14...")
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    dinov2.to(device).eval()

    clip_model, clip_processor = load_clip(device)


    crf_processor = None
    if CRF_ENABLED:
        crf_processor = CRFPostProcessor()


    sam2_refiner = None
    if SAM2_AVAILABLE:
        try:
            sam2_refiner = SAM2MultiClassRefiner(
                SAM2_LOCAL_CONFIG,
                SAM2_LOCAL_CHECKPOINT,
                device=SAM2_DEVICE
            )
        except Exception as e:
            print(f"[FAIL] SAM2 加载失败: {e}")
            import traceback
            traceback.print_exc()

    if sam2_refiner is None:
        print("[WARN] SAM2 未加载，将只执行 Stage 1 (GMM+CLIP)")


    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = SingleFolderDataset(TEST_DIR, transform=transform, limit=TRAIN_SAMPLE_LIMIT)


    print("\\n[Stage 1a] 采集 DINOv2 特征训练 GMM...")

    fit_loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    collected_features = []
    MAX_SAMPLES = 100000000

    with torch.no_grad():
        total_samples = 0
        for img_tensor, _, _ in tqdm(fit_loader, desc="Collecting Features"):
            if total_samples >= MAX_SAMPLES:
                break
            img_tensor = img_tensor.to(device)
            features_dict = dinov2.forward_features(img_tensor)
            patch_tokens = features_dict["x_norm_patchtokens"]
            feats = patch_tokens.reshape(-1, patch_tokens.shape[-1])
            feats = F.normalize(feats, dim=1, p=2)
            feats_np = feats.cpu().numpy()
            sample_num = min(feats_np.shape[0], 2000)
            indices = np.random.choice(feats_np.shape[0], size=sample_num, replace=False)
            collected_features.append(feats_np[indices])
            total_samples += sample_num

    train_data = np.concatenate(collected_features, axis=0)
    print(f"[OK] GMM 训练数据: {train_data.shape}")


    print("拟合 GMM...")
    gmm_kwargs = {
        "n_components": NUM_CLUSTERS,
        "covariance_type": "diag",
        "random_state": 42,
    }
    gmm_clf = GaussianMixture(**gmm_kwargs)
    gmm_clf.fit(train_data)
    print("[OK] GMM 训练完成")


    print("\\n[Stage 1b] GMM 推理 + CLIP 全局类别验证...")

    inference_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    palette = get_palette()

    image_records = []
    image_raw_dict = {}
    gmm_results = {}
    global_clip_score_sum = np.zeros((NUM_CLUSTERS, len(CLIP_TEXTS)), dtype=np.float64)
    global_clip_count = np.zeros((NUM_CLUSTERS,), dtype=np.float64)

    with torch.no_grad():
        for img_tensor, path, img_raw_np in tqdm(inference_loader, desc="GMM + CLIP"):
            img_tensor = img_tensor.to(device)
            image_path = path[0]
            original_filename = os.path.basename(image_path)
            save_name = os.path.splitext(original_filename)[0] + ".png"
            npy_name = os.path.splitext(original_filename)[0] + ".npy"

            if isinstance(img_raw_np, torch.Tensor):
                img_raw_np = img_raw_np[0].cpu().numpy().astype(np.uint8)

            if img_raw_np.shape[:2] != (IMG_SIZE, IMG_SIZE):
                img_raw_np = np.array(Image.fromarray(img_raw_np).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
            image_raw_dict[image_path] = img_raw_np


            features_dict = dinov2.forward_features(img_tensor)
            patch_tokens = features_dict["x_norm_patchtokens"]
            B, N, C = patch_tokens.shape
            H_patch = int(N ** 0.5)

            feature_map = patch_tokens.permute(0, 2, 1).reshape(B, C, H_patch, H_patch)
            upsampled = F.interpolate(feature_map, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            features_high_res = upsampled.permute(0, 2, 3, 1).reshape(-1, C)
            features_high_res = F.normalize(features_high_res, dim=1, p=2).cpu().numpy()


            labels = gmm_clf.predict(features_high_res)
            mask_array = labels.reshape(IMG_SIZE, IMG_SIZE).astype(np.uint8)


            probs = gmm_clf.predict_proba(features_high_res)
            confidence_map = probs[:, :].max(axis=1).reshape(IMG_SIZE, IMG_SIZE)


            color_mask_img = Image.fromarray(mask_array, mode="P")
            color_mask_img.putpalette(palette)
            color_mask_img.save(os.path.join(dirs["gmm_color"], save_name))


            np.save(os.path.join(dirs["raw_npy"], npy_name), mask_array)


            sims_np = compute_clip_class_scores(
                img_raw_np, mask_array, clip_model, clip_processor, device, NUM_CLUSTERS
            )
            for c in range(NUM_CLUSTERS):
                if np.sum(mask_array == c) >= 10:
                    global_clip_score_sum[c] += sims_np[c]
                    global_clip_count[c] += 1

            gmm_results[image_path] = {
                "labels": mask_array,
                "confidence": confidence_map,
            }

            image_records.append({
                "image_path": image_path,
                "save_name": save_name,
                "raw_mask_path": os.path.join(dirs["raw_npy"], npy_name),
            })


    global_clip_mean = np.zeros_like(global_clip_score_sum)
    for c in range(NUM_CLUSTERS):
        if global_clip_count[c] > 0:
            global_clip_mean[c] = global_clip_score_sum[c] / global_clip_count[c]
        else:
            global_clip_mean[c] = -999.0

    panicle_text_index = CLIP_TEXTS.index("Rice panicle")
    global_panicle_class = int(np.argmax(global_clip_mean[:, panicle_text_index]))
    other_classes = [c for c in range(NUM_CLUSTERS) if c != global_panicle_class]

    print(f"\\n================ 全局 CLIP 类别甄选结果 ================")
    class_names = {global_panicle_class: "稻穗(Panicle)"}
    for i, c in enumerate(other_classes):
        class_names[c] = ["稻叶(Leaf)", "背景(BG)"][i]

    for c in range(NUM_CLUSTERS):
        print(f"Class {c} ({class_names.get(c, '?')}): "
              f"Rice_panicle_sim={global_clip_mean[c, panicle_text_index]:.4f}, "
              f"count={int(global_clip_count[c])}")
    print(f"\\n[OK] 全局稻穗类别: Class {global_panicle_class}")


    with open(os.path.join(BASE_OUTPUT_DIR, "global_clip_class_selection_v7.txt"), "w") as f:
        f.write("Global CLIP Class Selection Result (v7)\\n")
        f.write("======================================\\n\\n")
        for c in range(NUM_CLUSTERS):
            f.write(f"Class {c} ({class_names.get(c, '?')}): "
                    f"Rice_panicle={global_clip_mean[c, panicle_text_index]:.6f}\\n")
        f.write(f"\\nSelected panicle class: {global_panicle_class}\\n")
        f.write(f"\\nv7 Config:\\n")
        f.write(f"  CRF: enabled={CRF_ENABLED}, backend={CRF_BACKEND}\\n")
        f.write(f"  TTA: enabled={TTA_ENABLED}, methods={TTA_AUGMENTATIONS}, fusion={TTA_FUSION_MODE}\\n")


    print("\\n[Stage 1c] 生成 GMM 二值 mask...")

    iou_reporter = StageIOUReporter()

    def gt_loader_fn(image_path):
        gt_path = find_gt_path(GT_DIR, image_path)
        if gt_path:
            return load_gt_mask(gt_path)
        return None

    gmm_masks_dict = {}
    for record in tqdm(image_records, desc="GMM Binary Masks"):
        mask_array = np.load(record["raw_mask_path"])
        binary_panicle = mask_to_binary_panicle(mask_array, global_panicle_class)
        Image.fromarray(binary_panicle).save(os.path.join(dirs["gmm_binary"], record["save_name"]))
        gmm_masks_dict[record["image_path"]] = binary_panicle


    iou_reporter.add_stage_results("gmm", gmm_masks_dict, gt_loader_fn)


    print("\\n[Stage 1d] GMM 二值 mask + CRF 边缘优化...")
    gmm_crf_masks_dict = {}
    if crf_processor is not None and CRF_ENABLED:
        for record in tqdm(image_records, desc="GMM + CRF"):
            path = record["image_path"]
            gmm_mask = gmm_masks_dict.get(path)
            raw_rgb = image_raw_dict.get(path)
            if gmm_mask is not None and raw_rgb is not None:
                crf_mask = crf_processor.process(gmm_mask, raw_rgb)
                Image.fromarray(crf_mask).save(os.path.join(dirs["gmm_crf"], record["save_name"]))
                gmm_crf_masks_dict[path] = crf_mask
        if gmm_crf_masks_dict:
            iou_reporter.add_stage_results("gmm_crf", gmm_crf_masks_dict, gt_loader_fn)
    else:
        print("[WARN] CRF 未启用，跳过 GMM + CRF 阶段")


    all_stage_results = {}

    if sam2_refiner is not None:
        print(f"\\n{'='*70}")
        print(f"[Stage 2-4] SAM2 + CRF + TTA 多阶段精化 (v7.1 调优版)")
        print(f"  SAM2 参数: score={SAM2_SCORE_THRESHOLD}, iou={SAM2_IOU_FALLBACK_THRESHOLD} (实验最优)")
        print(f"{'='*70}")


        use_tta = TTA_ENABLED and SAM2_AVAILABLE

        batch_results = sam2_refiner.refine_batch(
            image_records=image_records,
            image_raw_dict=image_raw_dict,
            gmm_results=gmm_results,
            panicle_class=global_panicle_class,
            use_tta=use_tta,
            crf_processor=crf_processor
        )


        print("\\n[Stage 2] 保存 SAM2 v7.1 基础结果...")
        sam2_masks = batch_results.get("sam2", {})
        for record in tqdm(image_records, desc="Save SAM2"):
            path = record["image_path"]
            if path in sam2_masks:
                Image.fromarray(sam2_masks[path]).save(os.path.join(dirs["sam2_refined"], record["save_name"]))
        iou_reporter.add_stage_results("sam2", sam2_masks, gt_loader_fn)


        if "sam2_crf" in batch_results:
            print("\\n[Stage 3] 保存 SAM2 + CRF 结果...")
            sam2_crf_masks = batch_results["sam2_crf"]
            for record in tqdm(image_records, desc="Save SAM2+CRF"):
                path = record["image_path"]
                if path in sam2_crf_masks:
                    Image.fromarray(sam2_crf_masks[path]).save(os.path.join(dirs["sam2_crf"], record["save_name"]))
            iou_reporter.add_stage_results("sam2_crf", sam2_crf_masks, gt_loader_fn)


        if "sam2_tta" in batch_results:
            print("\\n[Stage 4a] 保存 SAM2 + TTA 结果...")
            sam2_tta_masks = batch_results["sam2_tta"]
            for record in tqdm(image_records, desc="Save SAM2+TTA"):
                path = record["image_path"]
                if path in sam2_tta_masks:
                    Image.fromarray(sam2_tta_masks[path]).save(os.path.join(dirs["sam2_tta"], record["save_name"]))
            iou_reporter.add_stage_results("sam2_tta", sam2_tta_masks, gt_loader_fn)


        if "sam2_tta_crf" in batch_results:
            print("\\n[Stage 4b] 保存 SAM2 + TTA + CRF 结果...")
            sam2_tta_crf_masks = batch_results["sam2_tta_crf"]
            for record in tqdm(image_records, desc="Save SAM2+TTA+CRF"):
                path = record["image_path"]
                if path in sam2_tta_crf_masks:
                    Image.fromarray(sam2_tta_crf_masks[path]).save(os.path.join(dirs["sam2_tta_crf"], record["save_name"]))
            iou_reporter.add_stage_results("sam2_tta_crf", sam2_tta_crf_masks, gt_loader_fn)


        print("\\n[Visualization] 生成多阶段对比图...")

        sam2_crf_masks_all = batch_results.get("sam2_crf", {})
        sam2_tta_crf_masks_all = batch_results.get("sam2_tta_crf", {})

        for record in tqdm(image_records, desc="Comparison Images"):
            path = record["image_path"]


            gmm_mask = gmm_masks_dict.get(path)
            gmm_crf_mask = gmm_crf_masks_dict.get(path)
            sam2_mask = sam2_masks.get(path)
            sam2_crf_mask = sam2_crf_masks_all.get(path) if "sam2_crf" in batch_results else None
            sam2_tta_crf_mask = sam2_tta_crf_masks_all.get(path) if "sam2_tta_crf" in batch_results else None

            if gmm_mask is None or sam2_mask is None:
                continue

            gt_path = find_gt_path(GT_DIR, path)

            comparison = create_comparison_image_v7(
                raw_rgb=image_raw_dict[path],
                gmm_mask=gmm_mask,
                gmm_crf_mask=gmm_crf_mask,
                sam2_mask=sam2_mask,
                sam2_crf_mask=sam2_crf_mask,
                sam2_tta_crf_mask=sam2_tta_crf_mask,
                gt_path=gt_path
            )

            if comparison is not None:
                comparison.save(os.path.join(dirs["comparison"], record["save_name"]))


    print("\\n")
    iou_reporter.print_report()


    csv_path = os.path.join(BASE_OUTPUT_DIR, "comparison_results_v7_all_stages.csv")
    iou_reporter.save_csv(csv_path)

    report_path = os.path.join(BASE_OUTPUT_DIR, "final_report_v7.txt")
    iou_reporter.save_text_report(report_path)


    print(f"\\n[OK] v7 全部完成！输出目录: {BASE_OUTPUT_DIR}")
    print("\\n各阶段输出目录:")
    for name, path in dirs.items():
        has_files = len(os.listdir(path)) > 0 if os.path.exists(path) else False
        status = "✓" if has_files else "○"
        print(f"  [{status}] {name}: {path}")

    print(f"\\n报告文件:")
    print(f"  - CSV: {csv_path}")
    print(f"  - 文本报告: {report_path}")
    print(f"  - 类别选择: {os.path.join(BASE_OUTPUT_DIR, 'global_clip_class_selection_v7.txt')}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
"""


_SDCAA_SOURCE = """import os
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


TEST_DIR = r"F:\\Rice_seg\\UAV\\val"
GT_DIR = r"F:\\Rice_seg\\UAV\\data_12m\\masks"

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

SAM2_LOCAL_CONFIG = r"F:\\SAM2_CLIP\\pythonProject1\\segment-anything-2\\sam2\\configs\\sam2.1\\sam2.1_hiera_t.yaml"
SAM2_LOCAL_CHECKPOINT = r"F:\\SAM2_CLIP\\pythonProject1\\DINO\\DINO_V2_5_4\\sam_pth\\sam2.1_hiera_tiny.pt"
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
        print("\\n" + "=" * 70)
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

        print("\\n阶段\\t\\tmIoU\\t\\t样本数\\t提升")

        for name, label in valid:
            miou = float(np.mean(self.results[name]))
            n = len(self.results[name])

            if baseline is None:
                baseline = miou
                imp_str = "baseline"
            else:
                imp = (miou - baseline) / max(baseline, 1e-8) * 100
                imp_str = f"{imp:+.2f}%"

            print(f"{label:<18}\\t{miou:.6f}\\t{n}\\t{imp_str}")

    def save_csv(self, output_path):
        filename_to_ious = OrderedDict()

        for stage_name in self.STAGE_NAMES.keys():
            if stage_name not in self.details:
                continue

            for filename, iou, _ in self.details[stage_name]:
                filename_to_ious.setdefault(filename, OrderedDict())[stage_name] = iou

        with open(output_path, "w", encoding="utf-8") as f:
            headers = ["filename"] + list(self.STAGE_NAMES.keys())
            f.write(",".join(headers) + "\\n")

            for filename in sorted(filename_to_ious.keys()):
                row = [filename] + [
                    str(filename_to_ious[filename].get(stage, ""))
                    for stage in self.STAGE_NAMES.keys()
                ]
                f.write(",".join(row) + "\\n")

            row = ["_MEAN_"] + [
                f"{np.mean(self.results[stage]):.6f}"
                if stage in self.results and len(self.results[stage]) > 0 else ""
                for stage in self.STAGE_NAMES.keys()
            ]
            f.write(",".join(row) + "\\n")

        print(f"[OK] CSV 已保存: {output_path}")

    def save_text_report(self, output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\\n")
            f.write("DINOv2+GMM+SD+SAM2+CRF+TTA 分割报告\\n")
            f.write("=" * 70 + "\\n\\n")

            for name, label in self.STAGE_NAMES.items():
                if name not in self.results or len(self.results[name]) == 0:
                    continue

                arr = np.array(self.results[name])
                f.write(f"[{label}]\\n")
                f.write(f"mIoU: {arr.mean():.6f}\\n")
                f.write(f"Std: {arr.std():.6f}\\n")
                f.write(f"Min: {arr.min():.6f}\\n")
                f.write(f"Max: {arr.max():.6f}\\n")
                f.write(f"Median: {np.median(arr):.6f}\\n\\n")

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

    print("\\n[Model] Loading DINOv2...")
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


    print("\\n[Stage 1a] 采集 DINOv2 特征训练 GMM...")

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


    print("\\n[Stage 1b] GMM 推理 + SD UNet Cross-Attention 全局类别验证...")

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

                print(f"\\n[SD] {save_name}")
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

    print("\\n[OK] SD 全局 cluster 语义分数 background/foreground:")
    print(np.round(global_sd_mean, 4))
    print(f"[OK] foreground margin: {np.round(fg_margin, 4)}")
    print(f"[OK] 全局稻穗类别: Class {global_panicle_class}")


    print("\\n[Stage 1c] 生成 GMM+SD 二值 mask...")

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


    print("\\n[Stage 1d] GMM+SD+CRF...")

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
        print("\\n[Stage 2-4] SAM2 + CRF + TTA 精化...")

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


    print("\\n[Visualization] 生成对比图...")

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

    print(f"\\n[OK] 全部完成！输出目录: {BASE_OUTPUT_DIR}")

    for name, path in dirs.items():
        has_files = len(os.listdir(path)) > 0 if os.path.exists(path) else False
        print(f"  {'✓' if has_files else '○'} {name}: {path}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
"""

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(run_cli())
