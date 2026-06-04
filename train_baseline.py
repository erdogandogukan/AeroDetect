from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO('yolo11s.pt')
    results = model.train(data='visdrone.yaml', epochs=100, imgsz=640, batch=16, patience=20, seed=0, device=0, project= "aerodetect", name="baseline_640")