import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import multiprocessing


IMG_SOURCE_DIR = r"E:\dataset\RiceSEG\class3_extracted\split_8_2\val\filtered_images"


MASK_SOURCE_DIR = r"E:\dataset\RiceSEG\class3_extracted\split_8_2\val\DINO_PREDICTION\mask_output_all_methods\02_GMM_TTA_Fused_white"


OUTPUT_DIR = r"E:\dataset\RiceSEG\class3_extracted\split_8_2\val\DINO_PREDICTION\mask_output_all_methods\02_GMM_TTA_Fused_white_filter_bw"


NUM_CLASSES = 2


RADIUS = 16


EPS = 1e-4


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


class GuidedFilter:
    def __init__(self, I, radius, eps):
        self.r = radius
        self.eps = eps
        self.I = I
        self.mean_I = cv2.boxFilter(I, cv2.CV_64F, (radius, radius))
        self.cov_I = cv2.boxFilter(I * I, cv2.CV_64F, (radius, radius)) - (self.mean_I * self.mean_I)

    def filter(self, p):
        mean_p = cv2.boxFilter(p, cv2.CV_64F, (self.r, self.r))
        mean_Ip = cv2.boxFilter(self.I * p, cv2.CV_64F, (self.r, self.r))
        cov_Ip = mean_Ip - self.mean_I * mean_p

        a = cov_Ip / (self.cov_I + self.eps)
        b = mean_p - a * self.mean_I

        mean_a = cv2.boxFilter(a, cv2.CV_64F, (self.r, self.r))
        mean_b = cv2.boxFilter(b, cv2.CV_64F, (self.r, self.r))

        q = mean_a * self.I + mean_b
        return q


def process_single_image(args):
    mask_file, img_source_dir, mask_source_dir, output_dir = args

    mask_path = os.path.join(mask_source_dir, mask_file)
    img_name_no_ext = os.path.splitext(mask_file)[0]

    found_img_path = None
    for ext in ['.jpg', '.png', '.jpeg', '.bmp']:
        possible_path = os.path.join(img_source_dir, img_name_no_ext + ext)
        if os.path.exists(possible_path):
            found_img_path = possible_path
            break

    if found_img_path is None:
        return f"Skip: Image not found for {mask_file}"


    pil_mask = Image.open(mask_path)
    mask = np.array(pil_mask)


    if len(mask.shape) == 3:
        mask = mask[:, :, 0]


    mask = (mask > 0).astype(np.uint8)


    img_rgb = np.array(Image.open(found_img_path).convert("RGB"))


    if mask.shape != img_rgb.shape[:2]:
        img_rgb = cv2.resize(img_rgb, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)


    I = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0


    gf = GuidedFilter(I, RADIUS, EPS)
    H, W = mask.shape
    refined_probs = np.zeros((NUM_CLASSES, H, W), dtype=np.float64)

    for c in range(NUM_CLASSES):

        p = (mask == c).astype(np.float64)
        refined_probs[c] = gf.filter(p)


    final_mask = np.argmax(refined_probs, axis=0).astype(np.uint8)


    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)


    final_mask_vis = final_mask * 255


    save_img = Image.fromarray(final_mask_vis, mode='L')
    save_img.save(os.path.join(output_dir, mask_file))

    return None


def run_opencv_refinement():
    ensure_dir(OUTPUT_DIR)

    mask_files = [f for f in os.listdir(MASK_SOURCE_DIR) if f.endswith('.png')]
    print(f"🚀 开始黑白掩膜优化...")
    print(f"📁 输入路径: {MASK_SOURCE_DIR}")
    print(f"💾 输出路径: {OUTPUT_DIR}")

    tasks = []
    for f in mask_files:
        tasks.append((f, IMG_SOURCE_DIR, MASK_SOURCE_DIR, OUTPUT_DIR))

    with multiprocessing.Pool(processes=os.cpu_count()) as pool:
        results = list(tqdm(pool.imap(process_single_image, tasks), total=len(tasks)))

    errors = [r for r in results if r is not None]
    if errors:
        print(f"⚠️ 警告: {len(errors)} 张图片处理出错")

    print("\n✅ 处理完成！输出图片为标准黑白二值图 (0=黑, 255=白)。")


if __name__ == '__main__':
    multiprocessing.freeze_support()
    run_opencv_refinement()
