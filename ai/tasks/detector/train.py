"""Train the card detector (ultralytics YOLOv8n). Its weights initialize the distillation student.

Run from the repository root:

    python -m ai.tasks.detector.train
"""

from ultralytics import YOLO

from paths import DATASET_DIR, RUNS_DIR, WEIGHTS_DIR

PRETRAINED_WEIGHTS = WEIGHTS_DIR / "yolov8n_detector.pt"
DATA_YAML = DATASET_DIR / "detector_dataset" / "data.yaml"
SAMPLE_IMAGE = DATASET_DIR / "pred_test.jpg"  # optional sanity-check image


def train_detection():
    model = YOLO(PRETRAINED_WEIGHTS)
    # model = YOLO("yolov8n.yaml")
    model.train(data=str(DATA_YAML), batch=8, project=str(RUNS_DIR / "detector"))

    if SAMPLE_IMAGE.exists():
        model.predict(str(SAMPLE_IMAGE))[0].save()


if __name__ == "__main__":
    train_detection()
