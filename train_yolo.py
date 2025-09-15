from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")  # or yolov8s.pt for better accuracy

# Train
model.train(
    data="dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16
)

# Export best weights
model.export(format="onnx")  # optional: ONNX/TensorRT
