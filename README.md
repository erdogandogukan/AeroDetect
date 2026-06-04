# AeroDetect: Small Object Detection on VisDrone with YOLOv11s + SAHI

A computer vision project comparing YOLOv11s baseline, SAHI inference, and SAHI fine-tuning for small object detection in drone imagery.

## Results

| Configuration | mAP50-95 (all) | mAP50-95 (small) |
| --- | --- | --- |
| Baseline (no slicing) | 0.190 | 0.099 |
| SAHI inference (512) | 0.222 | 0.173 |
| SAHI fine-tune + inference | 0.297 | 0.203 |

SAHI more than doubled the small object detection accuracy (0.099 → 0.203 mAP50-95). Fine-tuning on sliced data improved the overall mAP from 0.190 to 0.297.

## Demo
![Demo](assets/demo.png)

The Streamlit demo lets users upload a drone image and see SAHI detections in real time.

## Method

- **Baseline:** Trained YOLOv11s on VisDrone at 640px.
- **SAHI inference:** Ran the same model with SAHI sliced inference at 512px slices.
- **SAHI fine-tune:** Sliced the training set and retrained YOLOv11s on the sliced images.

## Problem

VisDrone is difficult because the objects are very small. Standard models downscale the image, so they become even harder to detect. SAHI solves this by slicing the image into smaller pieces, so the objects appear larger in each slice.

## Setup

```bash
# Create environment
conda create -n aerodetect python=3.11 -y
conda activate aerodetect

# Install dependencies
pip install ultralytics sahi streamlit

# Run the demo
streamlit run app.py
```