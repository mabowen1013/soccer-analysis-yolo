from ultralytics import YOLO

model = YOLO("models/last.pt")

result = model.predict(
    "input_videos/08fd33_4.mp4",
    save=True,
    project="output_videos",
    name="last",
)


