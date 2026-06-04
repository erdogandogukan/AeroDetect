from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO('yolo11s.pt')
    results = model.train(data=r"C:\Users\erdog\datasets\VisDrone_sliced_yolo\data.yml", epochs=30, imgsz=640, batch=16, patience=10, seed=0, device=0, project= "aerodetect", name="sahi_finetune")