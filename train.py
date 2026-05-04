from ultralytics import YOLO


model = YOLO("yolov8n.pt")


model.train(
    data="dataset/dataset.yaml",
    epochs=15,
    imgsz=640,
    batch=4,
    plots=True,
    workers=2,
    name="openimages_fast"
)

# Validate model
metrics = model.val()

print("\n📊 FINAL RESULTS")
print("mAP@50:", metrics.box.map50)
print("mAP@50-95:", metrics.box.map) 