


import os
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


TEST_DIR = r"F:\Rice_seg\CVRP\FieldImages\field_scenes\Images"
GT_DIR = r"F:\Rice_seg\CVRP\FieldImages\field_scenes\masks"

BASE_OUTPUT_DIR = r"GMM_CLIP_SAM2_CRF_TTA_UAV_PANICLE_TRAIN_v7_2_letterbox"

NUM_CLUSTERS = 3
IMG_SIZE = 1120
TRAIN_SAMPLE_LIMIT = None

DINO_PATCH_SIZE = 14

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_TEXTS = ["Rice", "Rice panicle", "Oryza sativa L"]

SAM2_LOCAL_CONFIG = r"F:\SAM2_CLIP\pythonProject1\segment-anything-2\sam2\configs\sam2.1\sam2.1_hiera_t.yaml"
SAM2_LOCAL_CHECKPOINT = r"F:\SAM2_CLIP\pythonProject1\DINO\DINO_V2_5_4\sam_pth\sam2.1_hiera_tiny.pt"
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


class Letterbox:
    def __init__(self, target_size=1120, pad_value=(0,0,0)):
        self.target_size = target_size
        self.pad_value = pad_value

    def transform(self, image):
        H, W = image.shape[:2]
        if H == 0 or W == 0:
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
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=self.pad_value
        )
        pad_info = {
            "left": int(pad_left),
            "top": int(pad_top),
            "right": int(pad_right),
            "bottom": int(pad_bottom),
            "scale": float(scale),
            "orig_size": (int(H), int(W))
        }
        return boxed, pad_info

    @staticmethod
    def unletterbox_mask(mask, pad_info, target_size=None):
        H_letter, W_letter = mask.shape
        left = int(pad_info["left"])
        top = int(pad_info["top"])
        right = int(pad_info["right"])
        bottom = int(pad_info["bottom"])

        if top + bottom == 0 and left + right == 0:
            cropped = mask
        else:
            cropped = mask[top:H_letter-bottom, left:W_letter-right]

        if target_size is None:
            H_orig = int(pad_info["orig_size"][0])
            W_orig = int(pad_info["orig_size"][1])
        else:
            H_orig, W_orig = target_size
            H_orig = int(H_orig)
            W_orig = int(W_orig)

        if H_orig <= 0 or W_orig <= 0:
            raise ValueError(f"目标尺寸无效: {H_orig}x{W_orig}，请检查 pad_info: {pad_info}")

        if cropped.shape[:2] != (H_orig, W_orig):
            orig_mask = cv2.resize(cropped.astype(np.float32), (W_orig, H_orig),
                                   interpolation=cv2.INTER_NEAREST)
            orig_mask = (orig_mask > 127).astype(np.uint8) * 255
        else:
            orig_mask = cropped
        return orig_mask

    @staticmethod
    def unletterbox_mask(mask, pad_info, target_size=None):
        H_letter, W_letter = mask.shape

        left = int(pad_info["left"])
        top = int(pad_info["top"])
        right = int(pad_info["right"])
        bottom = int(pad_info["bottom"])
        scale = float(pad_info["scale"])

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
            orig_mask = cv2.resize(cropped.astype(np.float32), (W_orig, H_orig),
                                   interpolation=cv2.INTER_NEAREST)
            orig_mask = (orig_mask > 127).astype(np.uint8) * 255
        else:
            orig_mask = cropped
        return orig_mask


class LetterboxDataset(Dataset):
    def __init__(self, folder, target_size=1120, transform=None, limit=None):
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
                img_letterbox_pil = Image.fromarray(img_letterbox)
                img_tensor = self.transform(img_letterbox_pil)
            else:
                img_tensor = torch.from_numpy(img_letterbox).permute(2,0,1).float() / 255.0

            return img_tensor, path, img_raw_np, img_letterbox, pad_info
        except Exception as e:
            print(f"Error loading {path}: {e}")
            dummy_tensor = torch.zeros((3, IMG_SIZE, IMG_SIZE))
            dummy_raw = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            dummy_letter = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            pad_info = {"left":0, "top":0, "right":0, "bottom":0, "scale":1.0, "orig_size":(IMG_SIZE, IMG_SIZE)}
            return dummy_tensor, path, dummy_raw, dummy_letter, pad_info


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def get_palette():
    palette = [0,0,0, 34,139,34, 255,215,0]
    palette += [0,0,0] * (256 - len(palette)//3)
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
    for i in range(1, num_features+1):
        comp_mask = (labeled == i).astype(np.uint8)
        area = comp_mask.sum()
        if area < 10:
            continue
        cy, cx = ndimage.center_of_mass(comp_mask)
        ys, xs = np.where(comp_mask > 0)
        bbox = (int(ys.min()), int(xs.min()), int(ys.max())+1, int(xs.max())+1)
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
            return np.rot90(image, k=1, axes=(0,1)).copy(), "rotate90"
        elif method == "rotate180":
            return np.rot90(image, k=2, axes=(0,1)).copy(), "rotate180"
        elif method == "rotate270":
            return np.rot90(image, k=3, axes=(0,1)).copy(), "rotate270"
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
            return np.rot90(mask, k=3, axes=(0,1)).copy()
        elif method == "rotate180":
            return np.rot90(mask, k=2, axes=(0,1)).copy()
        elif method == "rotate270":
            return np.rot90(mask, k=1, axes=(0,1)).copy()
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
        prob_fg = cv2.GaussianBlur(mask_float, (5,5), 2.0)
        prob_bg = 1.0 - prob_fg
        probs = np.stack([prob_bg, prob_fg], axis=0)
        probs = np.clip(probs, 1e-6, 1.0-1e-6)
        return probs

    def _crf_pydensecrf(self, mask_binary, image_rgb):
        H,W = mask_binary.shape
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
        d.addPairwiseGaussian(sxy=gauss_sxy, compat=gauss_compat,
                              kernel=self._dcrf_kernel, normalization=self._dcrf_norm)
        img_rgb_for_crf = np.ascontiguousarray(image_rgb)
        d.addPairwiseBilateral(sxy=bi_sxy, srgb=bi_srgb, rgbim=img_rgb_for_crf,
                               compat=bi_compat, kernel=self._dcrf_kernel,
                               normalization=self._dcrf_norm)
        Q = d.inference(int(iters))
        Q = np.array(Q).reshape((2,H,W))
        refined_mask = (Q[1] > Q[0]).astype(np.uint8) * 255
        return refined_mask

    def _crf_guidedfilter(self, mask_binary, image_rgb):
        mask_float = mask_binary.astype(np.float32)/255.0
        guide = image_rgb.astype(np.float32)/255.0
        src = mask_float
        refined = np.zeros_like(mask_float)
        for c in range(3):
            refined_c = cv2.ximgproc.guidedFilter(guide, src,
                                                  CRF_GUIDEDFILTER_RADIUS,
                                                  CRF_GUIDEDFILTER_EPS)
            refined += refined_c / 3.0
        refined_mask = (refined > 0.5).astype(np.uint8)*255
        return refined_mask

    def _crf_bilateral(self, mask_binary, image_rgb):
        mask_float = mask_binary.astype(np.float32)/255.0
        mask_smooth = cv2.GaussianBlur(mask_float, (5,5), 2.0)
        img_filtered = cv2.bilateralFilter(image_rgb, CRF_BILATERAL_FILTER_D,
                                            CRF_BILATERAL_FILTER_SIGMA_COLOR,
                                            CRF_BILATERAL_FILTER_SIGMA_SPACE)
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        edge_weight = 1.0 / (1.0 + np.exp(-(grad_mag - 20)/10.0))
        refined = edge_weight * mask_float + (1.0-edge_weight) * mask_smooth
        refined_u8 = (refined*255).astype(np.uint8)
        refined_u8 = cv2.bilateralFilter(refined_u8, 5, 50, 50)
        refined = refined_u8.astype(np.float32)/255.0
        refined_mask = (refined > 0.5).astype(np.uint8)*255
        return refined_mask

    def process(self, mask_binary, image_rgb):
        if self.backend is None:
            return mask_binary.copy()
        if mask_binary.ndim != 2 or image_rgb.ndim !=3 or image_rgb.shape[2]!=3:
            return mask_binary.copy()
        H,W = mask_binary.shape
        if image_rgb.shape[:2] != (H,W):
            image_rgb = cv2.resize(image_rgb, (W,H), interpolation=cv2.INTER_LINEAR)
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
            except:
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
def compute_clip_class_scores(original_img, mask_array, clip_model, clip_processor, device, num_classes=3):
    pass


    if torch.is_tensor(original_img):
        img_np = original_img.cpu().numpy()
        if img_np.ndim == 3 and img_np.shape[0] == 3:
            img_np = img_np.transpose(1,2,0)
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)
        else:
            img_np = img_np.astype(np.uint8)
    else:
        img_np = original_img
        if img_np.ndim == 3 and img_np.shape[0] == 3:
            img_np = img_np.transpose(1,2,0)
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)

    if torch.is_tensor(mask_array):
        mask_np = mask_array.cpu().numpy()
    else:
        mask_np = mask_array
    if mask_np.ndim == 3:
        mask_np = mask_np.squeeze()

    H, W = mask_np.shape
    img_flat = img_np.reshape(-1, 3)
    mask_flat = mask_np.reshape(-1)

    pil_images = []
    for c in range(num_classes):
        class_mask_flat = (mask_flat == c)

        masked_flat = img_flat.copy()
        masked_flat[~class_mask_flat] = 0
        masked_img = masked_flat.reshape(H, W, 3).astype(np.uint8)
        pil_images.append(Image.fromarray(masked_img).convert("RGB"))

    inputs = clip_processor(text=CLIP_TEXTS, images=pil_images, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    outputs = clip_model(**inputs)
    image_embeds = F.normalize(outputs.image_embeds, dim=1)
    text_embeds = F.normalize(outputs.text_embeds, dim=1)
    sims = image_embeds @ text_embeds.T
    return sims.detach().cpu().numpy()


class SAM2MultiClassRefiner:
    def __init__(self, config_file, checkpoint_file, device="cuda"):
        print(f"\n{'='*60}")
        print(f"[DEBUG] SAM2MultiClassRefiner.__init__ 开始")
        print(f"{'='*60}")
        if not SAM2_AVAILABLE:
            raise ImportError("SAM2 未安装！")
        if not os.path.exists(config_file) or not os.path.exists(checkpoint_file):
            raise FileNotFoundError("SAM2 文件不存在")
        try:
            sam2_model = build_sam2(config_file, checkpoint_file, device=device)
            self.predictor = SAM2ImagePredictor(sam2_model)
            print(f"[OK] build_sam2 + SAM2ImagePredictor 成功")
        except Exception as e:
            print(f"[FAIL] build_sam2 加载失败: {e}")
            import traceback; traceback.print_exc()
            raise
        self.device = device
        print(f"[OK] SAM2MultiClassRefiner 初始化完成")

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
            if len(xs)>0:
                left_idx = np.argmin(xs); right_idx = np.argmax(xs)
                top_idx = np.argmin(ys); bottom_idx = np.argmax(ys)
                for idx in [left_idx, right_idx, top_idx, bottom_idx]:
                    py_sam2 = ys[idx] * SAM2_INPUT_SIZE / orig_H
                    px_sam2 = xs[idx] * SAM2_INPUT_SIZE / orig_W
                    point_coords.append([px_sam2, py_sam2]); point_labels.append(1)
        nearby_neg_points = []
        for nx_orig, ny_orig, cls_name in neg_points_orig:
            dist_orig = np.sqrt((cx_orig-nx_orig)**2 + (cy_orig-ny_orig)**2)
            max_dist = max(orig_H, orig_W) * SAM2_NEG_POINT_DIST_RATIO
            if dist_orig < max_dist and dist_orig > 5:
                nearby_neg_points.append((dist_orig, nx_orig, ny_orig, cls_name))
        nearby_neg_points.sort(key=lambda x: x[0])
        for _, nx_orig, ny_orig, cls_name in nearby_neg_points[:3]:
            nx_sam2 = nx_orig * SAM2_INPUT_SIZE / orig_W
            ny_sam2 = ny_orig * SAM2_INPUT_SIZE / orig_H
            point_coords.append([nx_sam2, ny_sam2]); point_labels.append(0)
        return np.array(point_coords, dtype=np.float32), np.array(point_labels, dtype=np.int32)

    def _sam2_predict_single(self, point_coords, point_labels, comp_mask_sam2_for_iou):
        masks, scores, logits = self.predictor.predict(
            point_coords=point_coords, point_labels=point_labels, multimask_output=True)
        best_idx = 0; best_score = -1
        for idx in range(len(masks)):
            sam2_iou_vs_gmm = compute_iou(masks[idx], comp_mask_sam2_for_iou)
            if sam2_iou_vs_gmm >= SAM2_IOU_FALLBACK_THRESHOLD:
                if scores[idx] > best_score:
                    best_score = scores[idx]; best_idx = idx
        refined_comp_sam2 = masks[best_idx].astype(np.uint8)
        final_score = scores[best_idx]
        final_iou_vs_gmm = compute_iou(refined_comp_sam2, comp_mask_sam2_for_iou)
        return refined_comp_sam2, final_score, final_iou_vs_gmm

    def _sam2_predict_with_fallback(self, point_coords, point_labels,
                                     comp_mask_sam2_for_iou, comp_mask_orig, orig_H, orig_W):
        try:
            refined_comp_sam2, final_score, final_iou_vs_gmm = self._sam2_predict_single(
                point_coords, point_labels, comp_mask_sam2_for_iou)
            should_fallback = False
            fallback_reason = ""
            if final_score < SAM2_SCORE_THRESHOLD:
                should_fallback = True; fallback_reason = f"score={final_score:.3f}<{SAM2_SCORE_THRESHOLD}"
            elif final_iou_vs_gmm < SAM2_IOU_FALLBACK_THRESHOLD:
                should_fallback = True; fallback_reason = f"IoU={final_iou_vs_gmm:.3f}<{SAM2_IOU_FALLBACK_THRESHOLD}"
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

    def refine_image(self, image_rgb_letter, gmm_labels_letter, panicle_class,
                     confidence_map_letter=None, return_stats=False):
        letter_H, letter_W = gmm_labels_letter.shape
        assert letter_H == letter_W == IMG_SIZE, "输入必须是 letterbox 尺寸"
        other_classes = [c for c in range(NUM_CLUSTERS) if c != panicle_class]
        leaf_class = other_classes[0]; bg_class = other_classes[1]

        panicle_components = extract_connected_components(gmm_labels_letter == panicle_class)
        leaf_components = extract_connected_components(gmm_labels_letter == leaf_class)
        bg_components = extract_connected_components(gmm_labels_letter == bg_class)

        if len(panicle_components) == 0:
            if return_stats:
                return np.zeros((letter_H, letter_W), dtype=np.uint8), {"total":0}
            return np.zeros((letter_H, letter_W), dtype=np.uint8)

        image_rgb_sam2 = cv2.resize(image_rgb_letter, (SAM2_INPUT_SIZE, SAM2_INPUT_SIZE),
                                    interpolation=cv2.INTER_LINEAR)
        try:
            self.predictor.set_image(image_rgb_sam2)
        except Exception as e:
            print(f"   [FAIL] set_image 失败: {e}")
            if return_stats:
                return mask_to_binary_panicle(gmm_labels_letter, panicle_class), {"set_image_failed":True}
            return mask_to_binary_panicle(gmm_labels_letter, panicle_class)

        neg_points = []
        for comp in leaf_components[:5]:
            neg_points.append((comp["centroid"][1], comp["centroid"][0], "leaf"))
        for comp in bg_components[:3]:
            neg_points.append((comp["centroid"][1], comp["centroid"][0], "bg"))

        eligible = [c for c in panicle_components if c["area"] >= SAM2_REFINE_MIN_AREA]
        eligible = eligible[:SAM2_REFINE_MAX_COMPONENTS]

        refined_masks = {}
        stats = {"total": len(panicle_components), "skipped_small": len(panicle_components)-len(eligible),
                 "sam2_success":0, "fallback_to_gmm":0, "sam2_failed":0,
                 "iou_before_fallback":[], "scores":[]}

        for comp_idx, comp in enumerate(eligible):
            comp_mask_letter = comp["mask"]
            point_coords, point_labels = self._get_component_prompts(
                comp, comp_idx, panicle_components, neg_points, letter_H, letter_W)
            comp_mask_sam2_for_iou = cv2.resize(comp_mask_letter.astype(np.float32),
                                                (SAM2_INPUT_SIZE, SAM2_INPUT_SIZE),
                                                interpolation=cv2.INTER_NEAREST) > 0
            refined_comp, is_fallback, final_score, final_iou, reason = self._sam2_predict_with_fallback(
                point_coords, point_labels, comp_mask_sam2_for_iou, comp_mask_letter, letter_H, letter_W)
            if final_score > 0:
                stats["iou_before_fallback"].append(final_iou)
                stats["scores"].append(final_score)
                if is_fallback: stats["fallback_to_gmm"] += 1
                else: stats["sam2_success"] += 1
            else:
                stats["sam2_failed"] += 1
            refined_masks[id(comp)] = refined_comp * 255

        final_mask = np.zeros((letter_H, letter_W), dtype=np.uint8)
        for comp in panicle_components:
            if id(comp) not in refined_masks:
                final_mask = np.maximum(final_mask, comp["mask"]*255)
        for comp in eligible:
            if id(comp) in refined_masks:
                final_mask = np.maximum(final_mask, refined_masks[id(comp)])

        if return_stats:
            return final_mask, stats
        return final_mask

    def refine_image_tta(self, image_rgb_letter, gmm_labels_letter, panicle_class,
                         confidence_map_letter=None, tta_methods=None,
                         fusion_mode="mean", return_stats=False):
        if tta_methods is None:
            tta_methods = TTA_AUGMENTATIONS
        tta_masks = []
        tta_stats = []
        for method in tta_methods:
            aug_image, _ = TTAugmentor.apply(image_rgb_letter, method)
            aug_labels, _ = TTAugmentor.apply(gmm_labels_letter, method)
            aug_conf = None
            if confidence_map_letter is not None:
                aug_conf, _ = TTAugmentor.apply(confidence_map_letter, method)
            aug_refined, stats = self.refine_image(aug_image, aug_labels, panicle_class,
                                                   aug_conf, return_stats=True)
            orig_refined = TTAugmentor.revert(aug_refined, method, orig_shape=(IMG_SIZE, IMG_SIZE))
            if orig_refined.shape != (IMG_SIZE, IMG_SIZE):
                orig_refined = cv2.resize(orig_refined.astype(np.float32), (IMG_SIZE, IMG_SIZE),
                                          interpolation=cv2.INTER_NEAREST)
                orig_refined = (orig_refined > 127).astype(np.uint8)*255
            tta_masks.append(orig_refined)
            tta_stats.append({"method":method, **stats})
        if fusion_mode == "mean":
            stack = np.stack([m.astype(np.float32)/255.0 for m in tta_masks], axis=0)
            fused = (stack.mean(axis=0) > 0.5).astype(np.uint8)*255
        elif fusion_mode == "vote":
            stack = np.stack([m>127 for m in tta_masks], axis=0)
            fused = (stack.sum(axis=0) >= (len(tta_masks)/2)).astype(np.uint8)*255
        else:
            raise ValueError(f"未知融合模式: {fusion_mode}")
        if return_stats:
            return fused, {"tta_methods":tta_methods, "fusion_mode":fusion_mode,
                           "individual_stats":tta_stats}
        return fused

    def refine_batch(self, image_records, image_raw_dict, gmm_results, panicle_class,
                     use_tta=False, crf_processor=None, pad_info_dict=None):
        results = {"sam2":{}}
        if crf_processor is not None and CRF_ENABLED:
            results["sam2_crf"] = {}
        if use_tta and TTA_ENABLED:
            results["sam2_tta"] = {}
            if crf_processor is not None and CRF_ENABLED:
                results["sam2_tta_crf"] = {}
        for record in tqdm(image_records, desc="SAM2 processing"):
            path = record["image_path"]
            raw_rgb = image_raw_dict.get(path)
            gmm_data = gmm_results.get(path)
            pad_info = pad_info_dict.get(path)
            if any(x is None for x in [raw_rgb, gmm_data, pad_info]):
                continue
            try:
                sam2_mask_letter, stats = self.refine_image(
                    image_rgb_letter=gmm_data["image_letter"],
                    gmm_labels_letter=gmm_data["labels"],
                    panicle_class=panicle_class,
                    confidence_map_letter=gmm_data.get("confidence"),
                    return_stats=True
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
                        confidence_map_letter=gmm_data.get("confidence"),
                        return_stats=True
                    )
                    sam2_tta_orig = Letterbox.unletterbox_mask(sam2_tta_letter, pad_info)
                    results["sam2_tta"][path] = sam2_tta_orig

                    if crf_processor is not None and CRF_ENABLED:
                        sam2_tta_crf_letter = crf_processor.process(sam2_tta_letter, gmm_data["image_letter"])
                        sam2_tta_crf_orig = Letterbox.unletterbox_mask(sam2_tta_crf_letter, pad_info)
                        results["sam2_tta_crf"][path] = sam2_tta_crf_orig
            except Exception as e:
                print(f"   [FAIL] {path}: {e}")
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
        print("\n" + "="*70)
        print("  多阶段稻穗分割 IoU 对比报告 (v7.2 Letterbox)")
        print("="*70)
        valid = [(name,label) for name,label in self.STAGE_NAMES.items() if name in self.results and len(self.results[name])>0]
        if not valid:
            print("  [WARN] 没有有效的 IoU 数据")
            return
        print("\n  ┌──────────────────────┬────────────┬──────────┐")
        print("  │ 阶段                  │   mIoU     │   样本数  │")
        print("  ├──────────────────────┼────────────┼──────────┤")
        baseline = None
        for name,label in valid:
            miou = np.mean(self.results[name])
            n = len(self.results[name])
            if baseline is None:
                baseline = miou
                imp_str = "  (baseline)"
            else:
                imp = (miou-baseline)/baseline*100
                imp_str = f"  (+{imp:.2f}%)" if imp>=0 else f"  ({imp:.2f}%)"
            print(f"  │ {label:<20} │ {miou:.6f}  │ {n:>6}   │{imp_str}")
        print("  └──────────────────────┴────────────┴──────────┘")
    def save_csv(self, output_path):
        filename_to_ious = OrderedDict()
        for stage_name in self.STAGE_NAMES.keys():
            if stage_name not in self.details: continue
            for filename, iou, _ in self.details[stage_name]:
                filename_to_ious.setdefault(filename, OrderedDict())[stage_name] = iou
        with open(output_path, "w") as f:
            headers = ["filename"] + list(self.STAGE_NAMES.keys())
            f.write(",".join(headers)+"\n")
            for filename in sorted(filename_to_ious.keys()):
                row = [filename] + [str(filename_to_ious[filename].get(stage,"")) for stage in self.STAGE_NAMES.keys()]
                f.write(",".join(row)+"\n")
            row = ["_MEAN_"] + [f"{np.mean(self.results[stage]):.6f}" if stage in self.results and len(self.results[stage])>0 else "" for stage in self.STAGE_NAMES.keys()]
            f.write(",".join(row)+"\n")
        print(f"[OK] CSV 已保存: {output_path}")
    def save_text_report(self, output_path):
        with open(output_path, "w") as f:
            f.write("="*70+"\n")
            f.write("  DINOv2+GMM+CLIP+SAM2+CRF+TTA 分割报告 (v7.2 Letterbox)\n")
            f.write("="*70+"\n\n")
            valid = [(name,label) for name,label in self.STAGE_NAMES.items() if name in self.results and len(self.results[name])>0]
            baseline = None
            for name,label in valid:
                miou = np.mean(self.results[name])
                n = len(self.results[name])
                f.write(f"[{label}]\n  mIoU: {miou:.6f} (N={n})\n")
                if baseline is None:
                    baseline = miou
                    f.write("  (baseline)\n")
                else:
                    imp = (miou-baseline)/baseline*100
                    f.write(f"  相对 GMM 提升: {imp:+.2f}%\n")
                arr = np.array(self.results[name])
                f.write(f"  分布: 均值={arr.mean():.6f}, Std={arr.std():.6f}, min={arr.min():.6f}, max={arr.max():.6f}, median={np.median(arr):.6f}\n\n")
            f.write("="*70+"\n")
        print(f"[OK] 文本报告: {output_path}")


def create_comparison_image_v7(raw_rgb, gmm_mask, gmm_crf_mask=None, sam2_mask=None,
                                sam2_crf_mask=None, sam2_tta_crf_mask=None, gt_path=None):
    try:
        from PIL import Image, ImageDraw, ImageFont
        H, W = gmm_mask.shape
        raw_pil = Image.fromarray(raw_rgb).resize((W,H))
        panels = [raw_pil, Image.fromarray(gmm_mask).convert("RGB")]
        labels = ["Original", "GMM+CLIP"]
        if gmm_crf_mask is not None:
            panels.append(Image.fromarray(gmm_crf_mask).convert("RGB")); labels.append("GMM+CRF")
        if sam2_mask is not None:
            panels.append(Image.fromarray(sam2_mask).convert("RGB")); labels.append("SAM2 v7.1")
        if sam2_crf_mask is not None:
            panels.append(Image.fromarray(sam2_crf_mask).convert("RGB")); labels.append("SAM2+CRF")
        if sam2_tta_crf_mask is not None:
            panels.append(Image.fromarray(sam2_tta_crf_mask).convert("RGB")); labels.append("SAM2+TTA+CRF")
        if gt_path and os.path.exists(gt_path):
            gt = Image.open(gt_path).convert("L").resize((W,H))
            panels.append(gt.convert("RGB")); labels.append("Ground Truth")
        total_w = W * len(panels)
        label_h = 35
        canvas = Image.new("RGB", (total_w, H+label_h), (255,255,255))
        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except:
            font = ImageFont.load_default()
        for i, (panel, label) in enumerate(zip(panels, labels)):
            canvas.paste(panel, (i*W, label_h))
            draw = ImageDraw.Draw(canvas)
            bbox = draw.textbbox((0,0), label, font=font)
            tw = bbox[2]-bbox[0]
            draw.text((i*W + (W-tw)//2, 5), label, fill=(0,0,0), font=font)
        return canvas
    except Exception as e:
        print(f"对比图生成失败: {e}")
        return None


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print(f"输入分辨率 (letterbox): {IMG_SIZE}x{IMG_SIZE}")
    print(f"SAM2 内部分辨率: {SAM2_INPUT_SIZE}x{SAM2_INPUT_SIZE}")

    print(f"\nv7.2 关键参数:")
    print(f"  - 图像预处理: 等比例缩放+填充至 {IMG_SIZE}x{IMG_SIZE}")
    print(f"  - SAM2_SCORE_THRESHOLD: {SAM2_SCORE_THRESHOLD}")
    print(f"  - SAM2_IOU_FALLBACK_THRESHOLD: {SAM2_IOU_FALLBACK_THRESHOLD}")
    print(f"  - CRF_ENABLED: {CRF_ENABLED}, 后端: {CRF_BACKEND}")
    print(f"  - TTA_ENABLED: {TTA_ENABLED}, 方法: {TTA_AUGMENTATIONS}")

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
        ("comparison",      os.path.join(BASE_OUTPUT_DIR, "v7_2_comparison_all_stages")),
    ])
    for d in dirs.values(): ensure_dir(d)


    print("\n加载 DINOv2 ViT-S/14...")
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    dinov2.to(device).eval()
    clip_model, clip_processor = load_clip(device)
    crf_processor = CRFPostProcessor() if CRF_ENABLED else None

    sam2_refiner = None
    if SAM2_AVAILABLE:
        try:
            sam2_refiner = SAM2MultiClassRefiner(SAM2_LOCAL_CONFIG, SAM2_LOCAL_CHECKPOINT, device=SAM2_DEVICE)
        except Exception as e:
            print(f"[FAIL] SAM2 加载失败: {e}")

    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    dataset = LetterboxDataset(TEST_DIR, target_size=IMG_SIZE, transform=transform, limit=TRAIN_SAMPLE_LIMIT)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)


    print("\n[Stage 1a] 采集 DINOv2 特征训练 GMM (letterbox 尺寸)...")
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
    gmm_clf = GaussianMixture(n_components=NUM_CLUSTERS, covariance_type="diag", random_state=42)
    gmm_clf.fit(train_data)
    print("[OK] GMM 训练完成")


    print("\n[Stage 1b] GMM 推理 + CLIP 全局类别验证 (letterbox 尺寸)...")
    image_records = []
    image_raw_dict = {}
    image_letter_dict = {}
    pad_info_dict = {}
    gmm_results = {}
    global_clip_score_sum = np.zeros((NUM_CLUSTERS, len(CLIP_TEXTS)), dtype=np.float64)
    global_clip_count = np.zeros((NUM_CLUSTERS,), dtype=np.float64)

    with torch.no_grad():
        for img_tensor, path, img_raw_np, img_letter_np, pad_info in tqdm(dataloader, desc="GMM + CLIP"):

            if torch.is_tensor(img_letter_np):
                img_letter = img_letter_np.cpu().numpy()
                if img_letter.ndim == 3 and img_letter.shape[0] == 3:
                    img_letter = img_letter.transpose(1,2,0)
                if img_letter.max() <= 1.0:
                    img_letter = (img_letter * 255).astype(np.uint8)
                else:
                    img_letter = img_letter.astype(np.uint8)
            else:
                img_letter = img_letter_np
                if img_letter.ndim == 3 and img_letter.shape[0] == 3:
                    img_letter = img_letter.transpose(1,2,0)

            if torch.is_tensor(img_raw_np):
                img_raw = img_raw_np.cpu().numpy()
                if img_raw.ndim == 3 and img_raw.shape[0] == 3:
                    img_raw = img_raw.transpose(1,2,0)
                if img_raw.max() <= 1.0:
                    img_raw = (img_raw * 255).astype(np.uint8)
                else:
                    img_raw = img_raw.astype(np.uint8)
            else:
                img_raw = img_raw_np
                if img_raw.ndim == 3 and img_raw.shape[0] == 3:
                    img_raw = img_raw.transpose(1,2,0)


            pad_info_dict[path[0]] = pad_info


            img_tensor = img_tensor.to(device)
            feats_dict = dinov2.forward_features(img_tensor)
            patch_tokens = feats_dict["x_norm_patchtokens"]
            B,N,C = patch_tokens.shape
            H_patch = int(N**0.5)
            feat_map = patch_tokens.permute(0,2,1).reshape(B,C,H_patch,H_patch)
            upsampled = F.interpolate(feat_map, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            feat_hr = upsampled.permute(0,2,3,1).reshape(-1,C)
            feat_hr = F.normalize(feat_hr, dim=1, p=2).cpu().numpy()
            labels = gmm_clf.predict(feat_hr).reshape(IMG_SIZE, IMG_SIZE).astype(np.uint8)
            probs = gmm_clf.predict_proba(feat_hr)
            confidence = probs[:,:].max(axis=1).reshape(IMG_SIZE, IMG_SIZE)


            save_name = os.path.splitext(os.path.basename(path[0]))[0] + ".png"
            color_mask = Image.fromarray(labels, mode="P")
            color_mask.putpalette(get_palette())
            color_mask.save(os.path.join(dirs["gmm_color"], save_name))
            np.save(os.path.join(dirs["raw_npy"], os.path.splitext(os.path.basename(path[0]))[0] + ".npy"), labels)


            sims = compute_clip_class_scores(img_letter, labels, clip_model, clip_processor, device, NUM_CLUSTERS)
            for c in range(NUM_CLUSTERS):
                if np.sum(labels==c) >= 10:
                    global_clip_score_sum[c] += sims[c]
                    global_clip_count[c] += 1

            gmm_results[path[0]] = {
                "labels": labels,
                "confidence": confidence,
                "image_letter": img_letter
            }
            image_records.append({"image_path": path[0], "save_name": save_name})
            image_raw_dict[path[0]] = img_raw
            image_letter_dict[path[0]] = img_letter


    global_clip_mean = np.zeros_like(global_clip_score_sum)
    for c in range(NUM_CLUSTERS):
        if global_clip_count[c] > 0:
            global_clip_mean[c] = global_clip_score_sum[c] / global_clip_count[c]
        else:
            global_clip_mean[c] = -999.0
    panicle_text_idx = CLIP_TEXTS.index("Rice panicle")
    global_panicle_class = int(np.argmax(global_clip_mean[:, panicle_text_idx]))
    print(f"\n[OK] 全局稻穗类别: Class {global_panicle_class}")


    print("\n[Stage 1c] 生成 GMM 二值 mask (原始尺寸)...")
    gmm_masks_orig = {}
    for rec in tqdm(image_records, desc="GMM unletterbox"):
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


    print("\n[Stage 1d] GMM + CRF (原始尺寸)...")
    gmm_crf_masks_orig = {}
    if crf_processor is not None and CRF_ENABLED:
        for rec in tqdm(image_records, desc="GMM+CRF"):
            path = rec["image_path"]
            bin_letter = mask_to_binary_panicle(gmm_results[path]["labels"], global_panicle_class)
            img_letter = gmm_results[path]["image_letter"]
            crf_letter = crf_processor.process(bin_letter, img_letter)
            crf_orig = Letterbox.unletterbox_mask(crf_letter, pad_info_dict[path])
            gmm_crf_masks_orig[path] = crf_orig
            Image.fromarray(crf_orig).save(os.path.join(dirs["gmm_crf"], rec["save_name"]))
        iou_reporter.add_stage_results("gmm_crf", gmm_crf_masks_orig, gt_loader_fn)


    if sam2_refiner is not None:
        print("\n[Stage 2-4] SAM2 + CRF + TTA 精化 (v7.1 调优版)")
        use_tta = TTA_ENABLED and SAM2_AVAILABLE
        batch_results = sam2_refiner.refine_batch(
            image_records=image_records,
            image_raw_dict=image_letter_dict,
            gmm_results=gmm_results,
            panicle_class=global_panicle_class,
            use_tta=use_tta,
            crf_processor=crf_processor,
            pad_info_dict=pad_info_dict
        )

        print("  保存 SAM2 结果...")
        for path, mask in batch_results.get("sam2", {}).items():
            rec = next((r for r in image_records if r["image_path"]==path), None)
            if rec:
                Image.fromarray(mask).save(os.path.join(dirs["sam2_refined"], rec["save_name"]))
        iou_reporter.add_stage_results("sam2", batch_results.get("sam2", {}), gt_loader_fn)

        if "sam2_crf" in batch_results:
            print("  保存 SAM2+CRF 结果...")
            for path, mask in batch_results["sam2_crf"].items():
                rec = next((r for r in image_records if r["image_path"]==path), None)
                if rec:
                    Image.fromarray(mask).save(os.path.join(dirs["sam2_crf"], rec["save_name"]))
            iou_reporter.add_stage_results("sam2_crf", batch_results["sam2_crf"], gt_loader_fn)

        if "sam2_tta" in batch_results:
            print("  保存 SAM2+TTA 结果...")
            for path, mask in batch_results["sam2_tta"].items():
                rec = next((r for r in image_records if r["image_path"]==path), None)
                if rec:
                    Image.fromarray(mask).save(os.path.join(dirs["sam2_tta"], rec["save_name"]))
            iou_reporter.add_stage_results("sam2_tta", batch_results["sam2_tta"], gt_loader_fn)

        if "sam2_tta_crf" in batch_results:
            print("  保存 SAM2+TTA+CRF 结果...")
            for path, mask in batch_results["sam2_tta_crf"].items():
                rec = next((r for r in image_records if r["image_path"]==path), None)
                if rec:
                    Image.fromarray(mask).save(os.path.join(dirs["sam2_tta_crf"], rec["save_name"]))
            iou_reporter.add_stage_results("sam2_tta_crf", batch_results["sam2_tta_crf"], gt_loader_fn)


        print("\n[Visualization] 生成多阶段对比图...")
        for rec in tqdm(image_records, desc="Comparison"):
            path = rec["image_path"]
            raw_orig = image_raw_dict[path]
            gmm_mask = gmm_masks_orig.get(path)
            gmm_crf_mask = gmm_crf_masks_orig.get(path)
            sam2_mask = batch_results.get("sam2", {}).get(path)
            sam2_crf_mask = batch_results.get("sam2_crf", {}).get(path)
            sam2_tta_crf_mask = batch_results.get("sam2_tta_crf", {}).get(path)
            gt_path = find_gt_path(GT_DIR, path)
            comp = create_comparison_image_v7(raw_orig, gmm_mask, gmm_crf_mask,
                                              sam2_mask, sam2_crf_mask, sam2_tta_crf_mask, gt_path)
            if comp:
                comp.save(os.path.join(dirs["comparison"], rec["save_name"]))


    iou_reporter.print_report()
    csv_path = os.path.join(BASE_OUTPUT_DIR, "comparison_results_v7_2.csv")
    iou_reporter.save_csv(csv_path)
    report_path = os.path.join(BASE_OUTPUT_DIR, "final_report_v7_2.txt")
    iou_reporter.save_text_report(report_path)

    print(f"\n[OK] v7.2 全部完成！输出目录: {BASE_OUTPUT_DIR}")
    for name, path in dirs.items():
        has_files = len(os.listdir(path)) > 0 if os.path.exists(path) else False
        print(f"  {'✓' if has_files else '○'} {name}: {path}")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
