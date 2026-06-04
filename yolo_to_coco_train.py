import os
import json
from PIL import Image



val_images_dir = r"C:\Users\erdog\datasets\VisDrone\images\train"
val_labels_dir = r"C:\Users\erdog\datasets\VisDrone\labels\train"

image_files = os.listdir(val_images_dir)

images = []
annotations = []
annotation_id = 1
image_id = 1

categories = [
    {"id": 0, "name": "pedestrian"},
    {"id": 1, "name": "people"},
    {"id": 2, "name": "bicycle"},
    {"id": 3, "name": "car"},
    {"id": 4, "name": "van"},
    {"id": 5, "name": "truck"},
    {"id": 6, "name": "tricycle"},
    {"id": 7, "name": "awning-tricycle"},
    {"id": 8, "name": "bus"},
    {"id": 9, "name": "motor"}
]


for image_file in image_files:
    image_path = os.path.join(val_images_dir, image_file)
    label_txt = os.path.splitext(image_path)[0] + '.txt'
    label_path = os.path.join(val_labels_dir, os.path.basename(label_txt))

    with Image.open(image_path) as img:
        width, height = img.size

    images.append({
        "id": image_id,
        "file_name": image_file,
        "width": width,
        "height": height
    })

    if not os.path.exists(label_path):
        image_id += 1
        continue

    with open(label_path, 'r') as f:
        for line in f:

            if not line.strip():
                continue
            
            part = line.strip().split()
            if len(part) != 5:
                continue
            
            class_id, x_center, y_center, bbox_width, bbox_height = map(float, part)
            category_id = int(class_id)

            x_min = (x_center - bbox_width / 2) * width
            y_min = (y_center - bbox_height / 2) * height
            bbox_width = bbox_width * width
            bbox_height = bbox_height * height

            if bbox_width <= 0 or bbox_height <= 0:
                continue

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [x_min, y_min, bbox_width, bbox_height],
                "area": bbox_width * bbox_height,
                "iscrowd": 0
            })
            annotation_id += 1
    image_id += 1

coco_dict = {
    "images": images,
    "annotations": annotations,
    "categories": categories
}

with open('visdrone_train_coco.json', 'w') as json_file:
    json.dump(coco_dict, json_file, indent=4)
print("Conversion completed. COCO JSON saved as 'visdrone_train_coco.json'.")
print(f"Total images: {len(images)}")
print(f"Total annotations: {len(annotations)}")
