import fiftyone.zoo as foz
import fiftyone.types as fot   # ✅ FIX

classes = [
    "Person", "Man", "Woman", "Boy", "Girl",
    "Car", "Bus", "Truck", "Bicycle", "Motorcycle",
    "Airplane", "Boat", "Train",
    "Dog", "Cat", "Horse", "Elephant",
    "Bird",
    "Bottle", "Wine glass", "Plate", "Bowl",
    "Spoon", "Fork", "Knife",
    "Chair", "Table", "Bed",
    "Laptop", "Mobile phone", "Mouse",
    "Clock", "Watch",
    "Handbag", "Backpack", "Suitcase",
    "Sunglasses", "Hat",
    "Book", "Pen",
    "Flower", "Plant"
]

dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="train",
    label_types=["detections"],
    classes=classes,
    max_samples=2000
)

dataset.export(
    export_dir="dataset",
    dataset_type=fot.YOLOv5Dataset   # ✅ FIXED
)