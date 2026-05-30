import os
import yaml
import json
from pathlib import Path

# Define the 8 specific classes required for RF-DETR tracking
CATEGORY_MAP = {
    'ball': 0,
    'robot_blue': 1,
    'robot_red': 2,
    'robot_unknown': 3,
    'goalpost': 4,
    'L-intersection': 5,
    'T-intersection': 6,
    'X-intersection': 7
}

CATEGORIES = [{'id': v, 'name': k} for k, v in CATEGORY_MAP.items()]

def determine_category(annotation):
    """Map TORSO-21 labels to our 8 specific classes."""
    ann_type = annotation.get('type')
    
    if not ann_type:
        return None
        
    # Standardize intersection casing
    if ann_type == 'L-Intersection':
        ann_type = 'L-intersection'
    elif ann_type == 'T-Intersection':
        ann_type = 'T-intersection'
    elif ann_type == 'X-Intersection':
        ann_type = 'X-intersection'
        
    if ann_type == 'robot':
        color = annotation.get('color', 'unknown')
        if color == 'blue':
            return CATEGORY_MAP['robot_blue']
        elif color == 'red':
            return CATEGORY_MAP['robot_red']
        else:
            return CATEGORY_MAP['robot_unknown']
            
    if ann_type in CATEGORY_MAP:
        return CATEGORY_MAP[ann_type]
        
    return None

def convert_torso_to_coco(yaml_path, output_json):
    """Reads a TORSO-21 annotations.yaml and writes a COCO JSON format."""
    print(f"Loading {yaml_path}...")
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
        
    images_dict = data.get('images', {})
    
    coco_output = {
        'images': [],
        'annotations': [],
        'categories': CATEGORIES
    }
    
    image_id_map = {}
    annotation_id = 0
    current_image_id = 0
    
    for filename, img_data in images_dict.items():
        if filename not in image_id_map:
            image_id_map[filename] = current_image_id
            
            coco_output['images'].append({
                'id': current_image_id,
                'file_name': filename,
                'width': img_data.get('width', 640),
                'height': img_data.get('height', 480)
            })
            current_image_id += 1
            
        img_id = image_id_map[filename]
        
        for ann in img_data.get('annotations', []):
            if not ann.get('in_image', True):
                continue
                
            cat_id = determine_category(ann)
            if cat_id is None:
                continue # Skip types we don't care about
                
            vector = ann.get('vector')
            if not vector or len(vector) != 2:
                continue
                
            x1, y1 = vector[0]
            x2, y2 = vector[1]
            
            width = x2 - x1
            height = y2 - y1
            area = width * height
            
            # Use base_footprint if available as keypoint representation if needed
            # (RF-DETR focuses on bounding boxes natively)
            
            coco_output['annotations'].append({
                'id': annotation_id,
                'image_id': img_id,
                'category_id': cat_id,
                'bbox': [x1, y1, width, height],
                'segmentation': [],
                'area': area,
                'iscrowd': 0
            })
            annotation_id += 1
            
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    print(f"Writing {len(coco_output['annotations'])} annotations to COCO JSON at {output_json}...")
    with open(output_json, 'w') as f:
        json.dump(coco_output, f, indent=2)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Convert TORSO-21 YAML to COCO JSON")
    parser.add_argument("--yaml", type=str, required=True, help="Path to input annotations.yaml")
    parser.add_argument("--output", type=str, required=True, help="Path to output _annotations.coco.json")
    args = parser.parse_args()
    
    convert_torso_to_coco(args.yaml, args.output)
