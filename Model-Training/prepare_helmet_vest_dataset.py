"""
Script to prepare specialized 4-Class / 2-Class PPE Dataset for YOLO11 Fine-Tuning.
Target Mapping Options:
Option A (4-Class - Recommended for compliance):
  0: Hardhat
  1: NO-Hardhat
  2: Safety Vest
  3: NO-Safety Vest

Option B (2-Class - Positive only):
  0: Hardhat
  1: Safety Vest
"""

import os
import shutil

SOURCE_DIR = os.path.abspath('Model-Training/Dataset')
TARGET_DIR = os.path.abspath('Model-Training/Dataset_Helmet_Vest_Only')

# Mapping from original 10 classes to specialized 4 classes:
# 0: Hardhat -> 0
# 2: NO-Hardhat -> 1
# 7: Safety Vest -> 2
# 4: NO-Safety Vest -> 3
CLASS_MAP = {
    0: 0,  # Hardhat
    2: 1,  # NO-Hardhat
    7: 2,  # Safety Vest
    4: 3   # NO-Safety Vest
}

CLASS_NAMES = ['Hardhat', 'NO-Hardhat', 'Safety-Vest', 'NO-Safety-Vest']

def prepare_dataset():
    print(f"Preparing specialized dataset at: {TARGET_DIR}")
    for split in ['train', 'valid', 'test']:
        src_img_dir = os.path.join(SOURCE_DIR, split, 'images')
        src_lbl_dir = os.path.join(SOURCE_DIR, split, 'labels')
        
        dst_img_dir = os.path.join(TARGET_DIR, split, 'images')
        dst_lbl_dir = os.path.join(TARGET_DIR, split, 'labels')
        
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_lbl_dir, exist_ok=True)
        
        if not os.path.exists(src_lbl_dir):
            continue
            
        count = 0
        for lbl_file in os.listdir(src_lbl_dir):
            if not lbl_file.endswith('.txt'):
                continue
            src_lbl = os.path.join(src_lbl_dir, lbl_file)
            
            new_lines = []
            with open(src_lbl, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    cls_id = int(parts[0])
                    if cls_id in CLASS_MAP:
                        new_cls = CLASS_MAP[cls_id]
                        new_lines.append(f"{new_cls} " + " ".join(parts[1:]))
                        
            # Write new label
            dst_lbl = os.path.join(dst_lbl_dir, lbl_file)
            with open(dst_lbl, 'w') as f:
                f.write("\n".join(new_lines) + "\n" if new_lines else "")
                
            # Copy or symlink image
            for ext in ['.jpg', '.jpeg', '.png']:
                img_name = os.path.splitext(lbl_file)[0] + ext
                src_img = os.path.join(src_img_dir, img_name)
                if os.path.exists(src_img):
                    dst_img = os.path.join(dst_img_dir, img_name)
                    if not os.path.exists(dst_img):
                        # Use copyfile
                        shutil.copyfile(src_img, dst_img)
                    break
            count += 1
            if count % 500 == 0:
                print(f"  Processed {count} images in {split}...")
        print(f"Finished {split}: {count} images processed.")

    # Write data.yaml
    yaml_content = f"""path: {TARGET_DIR.replace(chr(92), '/')}
train: train/images
val: valid/images
test: test/images

names:
  0: Hardhat
  1: NO-Hardhat
  2: Safety-Vest
  3: NO-Safety-Vest

nc: 4
"""
    yaml_path = os.path.join(TARGET_DIR, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"Created dataset config at: {yaml_path}")

if __name__ == '__main__':
    prepare_dataset()
