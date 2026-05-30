import json
import os
import glob

def coco_to_yolo(coco_json_path, output_dir):
    if not os.path.exists(coco_json_path):
        print(f"Skipping {coco_json_path}, not found.")
        return
        
    with open(coco_json_path, 'r') as f:
        data = json.load(f)
        
    img_map = {img['id']: img for img in data['images']}
    
    # Remove existing .txt labels first if any
    for txt_file in glob.glob(os.path.join(output_dir, "*.txt")):
        os.remove(txt_file)
        
    annotated_count = 0
    for ann in data['annotations']:
        img = img_map[ann['image_id']]
        img_w, img_h = img['width'], img['height']
        
        x_min, y_min, w, h = ann['bbox']
        
        # Convert to center coords & normalize
        x_center = (x_min + w / 2.0) / img_w
        y_center = (y_min + h / 2.0) / img_h
        w_norm = w / img_w
        h_norm = h / img_h
        
        # Clip to ensure valid values [0, 1]
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        w_norm = max(0.0, min(1.0, w_norm))
        h_norm = max(0.0, min(1.0, h_norm))
        
        base_name = os.path.splitext(os.path.basename(img['file_name']))[0]
        txt_path = os.path.join(output_dir, f"{base_name}.txt")
        
        with open(txt_path, 'a') as txt_file:
            txt_file.write(f"{ann['category_id']} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
        
        annotated_count += 1
            
    print(f"Generated YOLO annotations for {annotated_count} bounding boxes in {output_dir}")

def clean_caches():
    for f in glob.glob('dataset/**/*.cache', recursive=True):
        os.remove(f)
        print(f"Removed old cache: {f}")

if __name__ == "__main__":
    clean_caches()
    coco_to_yolo('dataset/train/_annotations.coco.json', 'dataset/train')
    coco_to_yolo('dataset/test/_annotations.coco.json', 'dataset/test')
