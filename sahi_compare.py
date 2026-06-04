from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction


if __name__ == "__main__":

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=r"C:\Users\erdog\aerodetect-project\runs\detect\aerodetect\baseline_640\weights\best.pt",
        confidence_threshold=0.25,
        device="cuda:0"
    )


    image_path1 = r"C:\Users\erdog\datasets\VisDrone\images\val\0000242_01475_d_0000007.jpg"
    

    prediction1 = get_prediction(image_path1, model)
    
    prediction2 = get_prediction(image_path1, model)
    sliced_prediction = get_sliced_prediction(image_path1, model, slice_height=640, slice_width=640, overlap_height_ratio=0.2, overlap_width_ratio=0.2)

    prediction2.export_visuals(export_dir=r"C:\Users\erdog\aerodetect-project\runs\detect\aerodetect\baseline_640\predictions", file_name="output_standard.jpg", hide_conf=True)
    sliced_prediction.export_visuals(export_dir=r"C:\Users\erdog\aerodetect-project\runs\detect\aerodetect\baseline_640\predictions", file_name="output_sliced.jpg", hide_conf=True)

    print("Standard Prediction time:", prediction2.durations_in_seconds)
    print("Sliced Prediction time:", sliced_prediction.durations_in_seconds)