
from ultralytics import YOLO

if __name__ == "__main__":

    model = YOLO(r"C:\Users\erdog\aerodetect-project\runs\detect\aerodetect\sahi_finetune\weights\best.pt")
    model.export(format="onnx", opset=17, simplify=True, dynamic=True, half=False)