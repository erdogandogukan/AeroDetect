from sahi.slicing import slice_coco


sliced_coco = slice_coco(
    coco_annotation_file_path="visdrone_train_coco.json",
    image_dir="C:/Users/erdog/datasets/VisDrone/images/train",
    output_coco_annotation_file_name="visdrone_train_sliced",
    output_dir=r"C:\Users\erdog\datasets\VisDrone_sliced\train",
    slice_height=512,
    slice_width=512,
    overlap_height_ratio=0.2,
    overlap_width_ratio=0.2,
    min_area_ratio=0.1,
)

