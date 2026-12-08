import os
import cv2
import numpy as np
import argparse


def load_binary_mask(path, threshold=127):
    pass


    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    binary_mask = (mask > threshold).astype(np.uint8)
    return binary_mask


def calculate_metrics(gt_mask, pred_mask, resize_gt=True):
    pass


    if gt_mask.shape != pred_mask.shape:
        if resize_gt:
            print(f"[Resize] gt: {gt_mask.shape} -> pred: {pred_mask.shape}")
            gt_mask = cv2.resize(
                gt_mask,
                dsize=(pred_mask.shape[1], pred_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )
        else:
            raise ValueError(f"图像尺寸不一致: gt={gt_mask.shape}, pred={pred_mask.shape}")

    gt = gt_mask.astype(bool)
    pred = pred_mask.astype(bool)

    TP = np.logical_and(pred, gt).sum()
    FP = np.logical_and(pred, np.logical_not(gt)).sum()
    FN = np.logical_and(np.logical_not(pred), gt).sum()
    TN = np.logical_and(np.logical_not(pred), np.logical_not(gt)).sum()

    eps = 1e-8
    fg_iou = TP / (TP + FP + FN + eps)
    fg_precision = TP / (TP + FP + eps)
    fg_recall = TP / (TP + FN + eps)
    fg_f1 = 2 * fg_precision * fg_recall / (fg_precision + fg_recall + eps)
    oa = (TP + TN) / (TP + FP + FN + TN + eps)

    return TP, FP, FN, TN, fg_iou, fg_precision, fg_recall, fg_f1, oa


def is_image_file(filename):
    exts = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
    return os.path.splitext(filename)[1].lower() in exts


def find_fuzzy_matched_mask(gt_filename, pred_files):
    pass


    gt_name = os.path.splitext(gt_filename)[0]
    matched_files = []

    for pred_file in pred_files:
        pred_name = os.path.splitext(pred_file)[0]
        if gt_name in pred_name:
            matched_files.append(pred_file)

    if len(matched_files) == 0:
        return None
    if len(matched_files) > 1:
        print(f"[警告] {gt_filename} 匹配到多个预测文件: {matched_files}")
        print(f"       默认使用第一个: {matched_files[0]}")
    return matched_files[0]


def find_fuzzy_matched_image(gt_filename, img_files):
    pass
    gt_name = os.path.splitext(gt_filename)[0]
    matched = [f for f in img_files if gt_name in os.path.splitext(f)[0]]
    if len(matched) == 0:
        return None
    if len(matched) > 1:
        print(f"[警告] {gt_filename} 匹配到多个原图文件: {matched}，默认取第一个: {matched[0]}")
    return matched[0]


def overlay_diff_on_original(orig_bgr, gt_mask, pred_mask, alpha=0.45):
    pass


    h, w = orig_bgr.shape[:2]


    if gt_mask.shape != (h, w):
        gt_mask = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if pred_mask.shape != (h, w):
        pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    gt = gt_mask.astype(bool)
    pred = pred_mask.astype(bool)

    fn_mask = (gt & (~pred))
    fp_mask = ((~gt) & pred)
    tp_mask = (gt & pred)

    red = np.array([0, 0, 255], dtype=np.float32)
    blue = np.array([255, 0, 0], dtype=np.float32)
    purple = np.array([128, 0, 128], dtype=np.float32)

    out = orig_bgr.astype(np.float32)

    if np.any(fn_mask):
        out[fn_mask] = out[fn_mask] * (1 - alpha) + red * alpha

    if np.any(fp_mask):
        out[fp_mask] = out[fp_mask] * (1 - alpha) + blue * alpha

    if np.any(tp_mask):
        out[tp_mask] = out[tp_mask] * (1 - alpha) + purple * alpha

    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", default=r'F:\SAM2_CLIP\pythonProject1\DINOv2_FNIAL\ablation\ABLATION_RESULTS\CVRP\Only4Configs\SAM2 + Fallback (+Score Filter + IoU Fallback)\masks', help="真值 mask 文件夹路径")
    parser.add_argument("--pred_dir", default=r'F:\SAM2_CLIP\pythonProject1\DINOv2_FNIAL\ablation\ABLATION_RESULTS\CVRP\Only4Configs\SAM2 + Fallback + P\N (Full SAM2 core)\masks', help="预测 mask 文件夹路径")
    parser.add_argument("--orig_dir", default=r'F:\Rice_seg\CVRP\FieldImages\field_scenes\Images', help="原图文件夹路径（用于可视化叠加）")
    parser.add_argument("--viz_dir", default=r'./viz_best_worst', help="可视化结果保存目录")
    parser.add_argument("--threshold", type=int, default=127, help="二值化阈值，默认 127")
    parser.add_argument("--topk", type=int, default=10, help="输出效果最好/最差的图片数量，默认 10")
    parser.add_argument("--alpha", type=float, default=0.4, help="透明度，默认 0.4")
    args = parser.parse_args()

    gt_dir = args.gt_dir
    pred_dir = args.pred_dir
    orig_dir = args.orig_dir
    viz_dir = args.viz_dir
    threshold = args.threshold
    topk = args.topk
    alpha = args.alpha

    if not os.path.isdir(gt_dir):
        raise NotADirectoryError(f"真值路径不是文件夹: {gt_dir}")
    if not os.path.isdir(pred_dir):
        raise NotADirectoryError(f"预测路径不是文件夹: {pred_dir}")
    if orig_dir is not None and not os.path.isdir(orig_dir):
        raise NotADirectoryError(f"原图路径不是文件夹: {orig_dir}")

    os.makedirs(viz_dir, exist_ok=True)

    gt_files = sorted([f for f in os.listdir(gt_dir) if is_image_file(f)])
    pred_files = sorted([f for f in os.listdir(pred_dir) if is_image_file(f)])

    if len(gt_files) == 0:
        raise RuntimeError(f"真值文件夹中没有找到图像文件: {gt_dir}")
    if len(pred_files) == 0:
        raise RuntimeError(f"预测文件夹中没有找到图像文件: {pred_dir}")

    orig_files = []
    if orig_dir is not None:
        orig_files = sorted([f for f in os.listdir(orig_dir) if is_image_file(f)])
        if len(orig_files) == 0:
            print(f"[警告] 原图目录中没有找到图像文件: {orig_dir}，将不会生成可视化。")
            orig_files = []

    total_TP = 0
    total_FP = 0
    total_FN = 0
    total_TN = 0
    valid_count = 0
    missing_count = 0


    valid_results = []
    print("===== 开始批量计算 =====")

    for filename in gt_files:
        gt_path = os.path.join(gt_dir, filename)

        matched_pred_file = find_fuzzy_matched_mask(filename, pred_files)
        if matched_pred_file is None:
            print(f"[跳过] 找不到对应预测文件，GT: {filename}")
            missing_count += 1
            continue

        pred_path = os.path.join(pred_dir, matched_pred_file)

        gt_mask = load_binary_mask(gt_path, threshold)
        pred_mask = load_binary_mask(pred_path, threshold)

        TP, FP, FN, TN, iou, precision, recall, f1, oa = calculate_metrics(gt_mask, pred_mask)

        total_TP += TP
        total_FP += FP
        total_FN += FN
        total_TN += TN
        valid_count += 1

        valid_results.append({
            "gt": filename,
            "pred": matched_pred_file,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "oa": oa,
            "gt_path": gt_path,
            "pred_path": pred_path
        })

        print(
            f"GT: {filename} | Pred: {matched_pred_file} | "
            f"IoU={iou:.6f}, Precision={precision:.6f}, Recall={recall:.6f}, "
            f"F1={f1:.6f}, OA={oa:.6f}"
        )

    if valid_count == 0:
        raise RuntimeError("没有成功匹配并计算的图像，请检查文件名是否存在包含关系。")


    valid_results_sorted_desc = sorted(valid_results, key=lambda x: x["iou"], reverse=True)
    valid_results_sorted_asc = list(reversed(valid_results_sorted_desc))

    bestk = valid_results_sorted_desc[:min(topk, len(valid_results_sorted_desc))]
    worstk = valid_results_sorted_asc[:min(topk, len(valid_results_sorted_asc))]

    print(f"\n===== 效果最好Top{len(bestk)}（按IoU降序） =====")
    for idx, r in enumerate(bestk, 1):
        print(f"{idx:02d}. GT={r['gt']} | Pred={r['pred']} | IoU={r['iou']:.6f}")

    print(f"\n===== 效果最差Top{len(worstk)}（按IoU升序） =====")
    for idx, r in enumerate(worstk, 1):
        print(f"{idx:02d}. GT={r['gt']} | Pred={r['pred']} | IoU={r['iou']:.6f}")


    if orig_dir is None or len(orig_files) == 0:
        print("\n[提示] 未提供 --orig_dir 或原图目录为空，因此不会生成红/紫可视化。")
    else:
        print(f"\n===== 开始生成可视化（保存到: {viz_dir}）=====")

        def save_one(r, tag, idx):
            orig_name = find_fuzzy_matched_image(r["gt"], orig_files)
            if orig_name is None:
                print(f"[跳过可视化] 找不到原图: GT={r['gt']}")
                return

            orig_path = os.path.join(orig_dir, orig_name)
            orig_bgr = cv2.imread(orig_path, cv2.IMREAD_COLOR)
            if orig_bgr is None:
                print(f"[跳过可视化] 无法读取原图: {orig_path}")
                return

            gt_mask = load_binary_mask(r["gt_path"], threshold)
            pred_mask = load_binary_mask(r["pred_path"], threshold)

            vis = overlay_diff_on_original(orig_bgr, gt_mask, pred_mask, alpha=alpha)


            stem = os.path.splitext(r["gt"])[0]
            out_path = os.path.join(viz_dir, f"{tag}_{idx:02d}_{stem}_iou{r['iou']:.4f}.png")
            cv2.imwrite(out_path, vis)

        all_to_viz = [(r, "best", i) for i, r in enumerate(bestk, 1)] + [(r, "worst", i) for i, r in enumerate(worstk, 1)]
        for r, tag, i in all_to_viz:
            save_one(r, tag, i)

        print("===== 可视化完成 =====")


    eps = 1e-8
    mean_iou = total_TP / (total_TP + total_FP + total_FN + eps)
    mean_precision = total_TP / (total_TP + total_FP + eps)
    mean_recall = total_TP / (total_TP + total_FN + eps)
    mean_f1 = 2 * mean_precision * mean_recall / (mean_precision + mean_recall + eps)
    mean_oa = (total_TP + total_TN) / (total_TP + total_FP + total_FN + total_TN + eps)

    print("\n===== 总体结果 Micro-average =====")
    print(f"有效图像数量: {valid_count}")
    print(f"缺失预测数量: {missing_count}")
    print(f"TP: {total_TP}")
    print(f"FP: {total_FP}")
    print(f"FN: {total_FN}")
    print(f"TN: {total_TN}")
    print(f"Foreground IoU:       {mean_iou:.6f}")
    print(f"Foreground Precision: {mean_precision:.6f}")
    print(f"Foreground Recall:    {mean_recall:.6f}")
    print(f"Foreground F1-score:  {mean_f1:.6f}")
    print(f"Overall Accuracy OA:  {mean_oa:.6f}")


if __name__ == "__main__":
    main()
