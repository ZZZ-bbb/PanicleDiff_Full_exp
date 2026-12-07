import os
import numpy as np
from PIL import Image
from tqdm import tqdm


INPUT_DIR = r"E:\dataset\RiceSEG\class3_extracted\split_8_2\val\DINO_PREDICTION\mask_output_all_methods\02_GMM"


OUTPUT_DIR = r"E:\dataset\RiceSEG\class3_extracted\split_8_2\val\DINO_PREDICTION\mask_output_all_methods\02_GMM_TTA_Fused_white"


TARGET_SIZE = (256, 256)


TARGET_CLASS_ID = 0


FOREGROUND_COLOR = [255, 255, 255]
BACKGROUND_COLOR = [0, 0, 0]


def process_masks():
    if not os.path.exists(INPUT_DIR):
        print(f"❌ 错误：找不到输入文件夹: {INPUT_DIR}")
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"📂 创建输出文件夹: {OUTPUT_DIR}")

    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.bmp'))]
    print(f"🔍 找到 {len(files)} 张图片，开始处理...")
    print(f"🎨 处理逻辑: ID={TARGET_CLASS_ID} 变白色，其他变黑色")

    for filename in tqdm(files, desc="Processing"):
        img_path = os.path.join(INPUT_DIR, filename)
        save_path = os.path.join(OUTPUT_DIR, filename)

        try:


            img = Image.open(img_path)


            img_resized = img.resize(TARGET_SIZE, resample=Image.NEAREST)


            mask_array = np.array(img_resized)


            h, w = mask_array.shape
            rgb_array = np.zeros((h, w, 3), dtype=np.uint8)


            target_mask = (mask_array == TARGET_CLASS_ID)


            rgb_array[target_mask] = FOREGROUND_COLOR


            final_img = Image.fromarray(rgb_array, mode='RGB')
            final_img.save(save_path)

        except Exception as e:
            print(f"⚠️ 处理 {filename} 时出错: {e}")

    print("\n" + "=" * 50)
    print("✅ 处理完成！")
    print(f"💾 结果保存在: {OUTPUT_DIR}")
    print("💡 检查提示：打开一张新图片，应该只有黑底和白色的稻穗。")
    print("   如果全是黑色，请将代码中的 TARGET_CLASS_ID 改为 1 再试一次。")
    print("=" * 50)


if __name__ == '__main__':
    process_masks()
