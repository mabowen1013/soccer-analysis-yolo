# Soccer Analysis with YOLOv8

End-to-end soccer match video analysis: detects and tracks players, referees, and the ball with a custom-trained YOLOv8 model, classifies players into teams via jersey-color clustering, compensates for camera motion, projects positions to court coordinates, and computes per-player speed and total distance covered.

![demo](assets/demo.gif)

## Features

| Module | Purpose |
| --- | --- |
| `trackers/tracker.py` | YOLOv8 detection + ByteTrack multi-object tracking |
| `team_assigner/` | K-means clustering on jersey pixels to assign each player a team |
| `player_ball_assigner/` | Resolves which player is in possession of the ball each frame |
| `camera_movement_estimator/` | Lucas-Kanade optical flow to subtract global camera motion from positions |
| `view_transformer/` | Perspective transform from image space to a court coordinate system |
| `speed_and_distance_estimator/` | Sliding-window velocity + cumulative distance per tracked player |
| `utils/` | Video I/O and bounding-box helpers |
| `training/soccer_training_yolo.ipynb` | Notebook used to fine-tune YOLO on the Roboflow dataset |
| `development_and_analysis/` | Exploratory notebook for the team-color clustering step |

## Requirements

- Python 3.10+
- CUDA-capable GPU recommended (the pipeline runs on CPU but is slow at 1080p)

```bash
pip install -r requirements.txt
```

## Model Weights

Weights are not committed to this repo (each `.pt` file is several hundred MB).

- `yolov8x.pt` — base YOLOv8 weights, automatically downloaded by `ultralytics` on first run.
- `models/best.pt` — custom-trained weights used by `Tracker`. Train your own with `training/soccer_training_yolo.ipynb` (uses the [Roboflow football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) dataset) and place the resulting `best.pt` in `models/`.

## Input Video

The sample clip used in development is also not committed. Place your input video at `input_videos/08fd33_4.mp4` (or change the path in `main.py:20`). Any 1080p soccer broadcast clip works; the pipeline assumes 24 fps.

## Run

```bash
python main.py
```

On the first run it generates and caches:

- `stubs/tracks_stubs.pkl` — detections + tracking IDs
- `stubs/camera_movement_sub.pkl` — per-frame camera motion

Subsequent runs reuse the caches, so iterating on the visualization or downstream metrics is fast. Delete the `stubs/` folder to force a full re-run.

The annotated output is written to `output_videos/output_video.avi`.

## Project Structure

```
soccer_analysis_yolo/
├── main.py                          # pipeline entry point
├── trackers/                        # detection + tracking
├── team_assigner/                   # team color classification
├── player_ball_assigner/            # ball possession
├── camera_movement_estimator/       # optical-flow camera comp
├── view_transformer/                # court-space projection
├── speed_and_distance_estimator/    # speed / distance metrics
├── utils/                           # video I/O + bbox helpers
├── training/                        # training notebook + dataset descriptor
├── development_and_analysis/        # exploratory notebooks
├── scripts/make_demo_gif.py         # generates assets/demo.gif from output video
├── assets/demo.gif                  # README preview
├── input_videos/                    # (gitignored) input clips
├── output_videos/                   # (gitignored) annotated outputs
├── models/                          # (gitignored) trained weights
└── stubs/                           # (gitignored) pickled run caches
```

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for detection
- [supervision](https://github.com/roboflow/supervision) for ByteTrack and detection utilities
- [Roboflow football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) for the training dataset
