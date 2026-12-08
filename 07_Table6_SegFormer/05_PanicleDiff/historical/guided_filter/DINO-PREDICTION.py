import os
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.cluster import MiniBatchKMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
import cv2


try:
    from skimage.segmentation import slic

    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    print("⚠️ 未检测到 scikit-image，SLIC 相关策略将跳过。请安装: pip install scikit-image")


TEST_DIR = r"E:\dataset\RiceSEG\class3_extracted\split_8_2\val\filtered_images"
BASE_OUTPUT_DIR = r"E:\dataset\RiceSEG\class3_extracted\split_8_2\val\DINO_PREDICTION\mask_output_all_methods"

NUM_CLUSTERS = 3
IMG_SIZE = 896
TRAIN_SAMPLE_LIMIT = None


class SingleFolderDataset(Dataset):
    def __init__(self, folder, transform=None, limit=None):
        self.files = []
        if not os.path.exists(folder):
            print(f"⚠️ 警告: 文件夹不存在 {folder}")
        else:
            for root, _, filenames in os.walk(folder):
                for f in filenames:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        self.files.append(os.path.join(root, f))
        if limit:
            self.files = self.files[:limit]
        self.transform = transform
        print(f"📊 数据集加载: {len(self.files)} 张图片来自 {folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        try:
            img_pil = Image.open(path).convert("RGB")
            if self.transform:
                img_tensor = self.transform(img_pil)

            return img_tensor, path, np.array(img_pil)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return torch.zeros((3, IMG_SIZE, IMG_SIZE)), path, np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def get_palette():

    palette = [
        0, 0, 0,
        34, 139, 34,
        255, 215, 0,
        0, 0, 255,
        255, 0, 0
    ]
    palette += [0, 0, 0] * (256 - len(palette) // 3)
    return palette


def opencv_crf_approximation(labels, original_img_np, num_classes):
    pass
    h, w = labels.shape
    refined_probs = np.zeros((h, w, num_classes), dtype=np.float32)

    for c in range(num_classes):
        prob_map = (labels == c).astype(np.float32)

        refined_map = cv2.bilateralFilter(prob_map, d=9, sigmaColor=75, sigmaSpace=75)
        refined_probs[:, :, c] = refined_map

    return np.argmax(refined_probs, axis=2)


def run_slic_kmeans(features_high_res, original_img_np, global_clf, num_segments=400):
    pass
    if not SKIMAGE_AVAILABLE:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)


    segments = slic(original_img_np, n_segments=num_segments, compactness=10, start_label=0)


    final_mask = np.zeros(segments.shape, dtype=np.uint8)


    h, w = segments.shape
    feat_map = features_high_res.reshape(h, w, -1)


    segment_ids = np.unique(segments)


    sp_features_list = []

    for sp_id in segment_ids:

        mask_bool = (segments == sp_id)


        mean_feat = feat_map[mask_bool].mean(axis=0)
        sp_features_list.append(mean_feat)


    sp_features_arr = np.array(sp_features_list)
    sp_features_arr = F.normalize(torch.from_numpy(sp_features_arr), dim=1, p=2).numpy()


    sp_labels = global_clf.predict(sp_features_arr)


    for i, sp_id in enumerate(segment_ids):
        final_mask[segments == sp_id] = sp_labels[i]

    return final_mask


def run_spectral_clustering(patch_tokens, num_clusters):
    pass


    feats = patch_tokens.squeeze(0)


    feats = F.normalize(feats, dim=1, p=2).cpu().numpy()


    sc = SpectralClustering(n_clusters=num_clusters, affinity='nearest_neighbors', n_neighbors=15,
                            assign_labels='kmeans', random_state=42)
    labels = sc.fit_predict(feats)


    mask_patch = labels.reshape(32, 32)


    mask_high_res = cv2.resize(mask_patch.astype('uint8'), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

    return mask_high_res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 使用设备: {device} | 分辨率: {IMG_SIZE}x{IMG_SIZE}")
    ensure_dir(BASE_OUTPUT_DIR)


    print("📦 加载 DINOv2 (ViT-Small)...")
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    model.to(device)
    model.eval()

    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = SingleFolderDataset(TEST_DIR, transform=transform, limit=TRAIN_SAMPLE_LIMIT)


    print(f"🔍 [Training Phase] 采集特征训练全局聚类器...")
    fit_loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

    collected_features = []
    MAX_SAMPLES = 100000

    with torch.no_grad():
        total_pixels = 0
        for img_tensor, _, _ in tqdm(fit_loader, desc="Collecting Features"):
            if total_pixels >= MAX_SAMPLES: break

            img_tensor = img_tensor.to(device)
            features_dict = model.forward_features(img_tensor)
            patch_tokens = features_dict['x_norm_patchtokens']


            feats = patch_tokens.reshape(-1, 384)
            feats = F.normalize(feats, dim=1, p=2)


            feats_np = feats.cpu().numpy()
            indices = np.random.choice(feats_np.shape[0], size=min(feats_np.shape[0], 2000), replace=False)
            collected_features.append(feats_np[indices])
            total_pixels += len(indices)

    train_data = np.concatenate(collected_features, axis=0)
    print(f"✅ 训练数据就绪: {train_data.shape}")


    strategies = [
        ("01_Spherical_KMeans", "kmeans_base", True),
        ("02_GMM", "gmm_base", True),
        ("03_KMeans_OpenCV_Refined", "opencv_refine", True),
        ("04_SLIC_KMeans", "slic_kmeans", True),
        ("05_Spectral_Clustering", "spectral", False)
    ]


    global_models = {}

    print("🧠 正在训练全局 K-Means...")
    kmeans_clf = MiniBatchKMeans(n_clusters=NUM_CLUSTERS, batch_size=4096, n_init="auto", random_state=42)
    kmeans_clf.fit(train_data)
    global_models['kmeans'] = kmeans_clf

    print("🧠 正在训练全局 GMM...")
    gmm_clf = GaussianMixture(n_components=NUM_CLUSTERS, covariance_type='diag', random_state=42)
    gmm_clf.fit(train_data)
    global_models['gmm'] = gmm_clf


    inference_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    palette = get_palette()

    for name, algo_type, needs_global_model in strategies:
        if algo_type == "slic_kmeans" and not SKIMAGE_AVAILABLE:
            continue

        print(f"\n⚡ 正在执行策略: {name}")
        current_output_dir = os.path.join(BASE_OUTPUT_DIR, name)
        ensure_dir(current_output_dir)

        with torch.no_grad():
            for img_tensor, path, original_img_tensor in tqdm(inference_loader, desc=f"Inference {name}"):
                img_tensor = img_tensor.to(device)


                original_img_np = original_img_tensor[0].numpy().astype(np.uint8)


                if original_img_np.shape[:2] != (IMG_SIZE, IMG_SIZE):
                    original_img_np = np.array(Image.fromarray(original_img_np).resize((IMG_SIZE, IMG_SIZE)))


                features_dict = model.forward_features(img_tensor)
                patch_tokens = features_dict['x_norm_patchtokens']

                mask_array = None


                if algo_type == "spectral":
                    mask_array = run_spectral_clustering(patch_tokens, NUM_CLUSTERS)


                else:

                    B, N, C = patch_tokens.shape
                    H_patch = W_patch = int(N ** 0.5)
                    feature_map = patch_tokens.permute(0, 2, 1).reshape(B, C, H_patch, W_patch)
                    upsampled = F.interpolate(feature_map, size=(IMG_SIZE, IMG_SIZE), mode='bilinear',
                                              align_corners=False)

                    features_high_res = upsampled.permute(0, 2, 3, 1).reshape(-1, C)

                    features_high_res = F.normalize(features_high_res, dim=1, p=2).cpu().numpy()


                    if algo_type == "slic_kmeans":
                        mask_array = run_slic_kmeans(features_high_res, original_img_np, global_models['kmeans'])


                    elif algo_type == "kmeans_base":
                        labels = global_models['kmeans'].predict(features_high_res)
                        mask_array = labels.reshape(IMG_SIZE, IMG_SIZE)


                    elif algo_type == "gmm_base":
                        labels = global_models['gmm'].predict(features_high_res)
                        mask_array = labels.reshape(IMG_SIZE, IMG_SIZE)


                    elif algo_type == "opencv_refine":
                        labels = global_models['kmeans'].predict(features_high_res)
                        base_mask = labels.reshape(IMG_SIZE, IMG_SIZE)
                        mask_array = opencv_crf_approximation(base_mask, original_img_np, NUM_CLUSTERS)


                if mask_array is not None:
                    mask_array = mask_array.astype(np.uint8)
                    mask_img = Image.fromarray(mask_array, mode='P')
                    mask_img.putpalette(palette)

                    original_filename = os.path.basename(path[0])
                    save_name = os.path.splitext(original_filename)[0] + ".png"
                    save_path = os.path.join(current_output_dir, save_name)
                    mask_img.save(save_path)

    print(f"\n✅ 所有 5 种策略执行完毕！结果保存在: {BASE_OUTPUT_DIR}")


if __name__ == '__main__':
    import multiprocessing

    multiprocessing.freeze_support()
    main()
