from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO('yolo11s.pt')
    results = model.train(data='visdrone.yaml', epochs=1, imgsz=640, batch=8)
