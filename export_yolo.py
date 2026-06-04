from sahi.utils.coco import Coco

if __name__ == "__main__":
    
    train_coco = Coco.from_coco_dict_or_path(
        r"C:\Users\erdog\datasets\VisDrone_sliced\train\visdrone_train_sliced_coco.json",
        image_dir=r"C:\Users\erdog\datasets\VisDrone_sliced\train"
    )
    train_coco.export_as_yolo(
        output_dir=r"C:\Users\erdog\datasets\VisDrone_sliced_yolo",
        train_split_rate=1,
        disable_symlink = True
    )

    
    val_coco = Coco.from_coco_dict_or_path(
        r"C:\Users\erdog\datasets\VisDrone_sliced\val\visdrone_val_sliced_coco.json",
        image_dir=r"C:\Users\erdog\datasets\VisDrone_sliced\val"
    )
    val_coco.export_as_yolo(
        output_dir=r"C:\Users\erdog\datasets\VisDrone_sliced_yolo",
        train_split_rate=0,
        disable_symlink = True
    )