from ultralytics import YOLO
import supervision as sv
import pickle
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
from utils import get_center_of_bbox, get_width_of_bbox, get_foot_position
import cv2
import numpy as np
import pandas as pd

class Tracker:
    def __init__(self):
        self.model = YOLO("models/best.pt")
        self.tracker = sv.ByteTrack()

    def add_position_to_tracks(self, tracks):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info["bbox"]
                    if object == "ball":
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[object][frame_num][track_id]["position"] = position
        

    def detect_frames(self, frames):
        batch_size=20
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(frames[i:i+batch_size],conf=0.1)
            detections+=detections_batch
        return detections
    
    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                tracks = pickle.load(f)
                return tracks

        detections = self.detect_frames(frames)

        # 使用dict存储所有的每一帧的tracks信息
        """
        tracks = {
            "player": [
                {  # frame 0
                    1: {"bbox": [100, 200, 150, 300]},  # player with track_id 1
                    2: {"bbox": [400, 200, 450, 300]},  # player with track_id 2
                    5: {"bbox": [600, 200, 650, 300]}   # player with track_id 5
                },
                {  # frame 1
                    1: {"bbox": [102, 205, 152, 305]},  # same player (id=1) in next frame
                    2: {"bbox": [405, 205, 455, 305]},  # same player (id=2) in next frame
                    5: {"bbox": [605, 205, 655, 305]}   # same player (id=5) in next frame
                },
                # ... more frames ...
            ],
        }
        """
        tracks = {
            "player": [{} for _ in range(len(frames))],  # 为每一帧创建空字典
            "referee": [{} for _ in range(len(frames))],
            "ball": [{} for _ in range(len(frames))]
        }

        # detection包含了当前frame检测出来的所有bbox
        for frame_num, detection in enumerate(detections):
            # 3. 获取类别名称映射字典 (例如: {0: 'person', 1: 'car', ...})
            cls_names = detection.names
            # 4. 创建反向映射字典 (例如: {'person': 0, 'car': 1, ...})
            class_names_inv = {v: k for k, v in cls_names.items()}
            # convert detection to sv.Detections
            detection_supervision = sv.Detections.from_ultralytics(detection)

            # convert goalkeeper to player
            for object_index, class_id in enumerate(detection_supervision.class_id):
                if class_id == class_names_inv["goalkeeper"]:
                    detection_supervision.class_id[object_index] = class_names_inv["player"]

            # 开始正式track object
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)


            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                class_id = frame_detection[3]
                track_id = frame_detection[4]

                if class_id == class_names_inv["player"]:
                    tracks["player"][frame_num][track_id] = {"bbox": bbox}
                if class_id == class_names_inv["referee"]:
                    tracks["referee"][frame_num][track_id] = {"bbox": bbox}

            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                class_id = frame_detection[3]

                if class_id == class_names_inv["ball"]:
                    tracks["ball"][frame_num][1] = {"bbox": bbox}

        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(tracks, f)

        return tracks

    def draw_shape(self, frame, bbox, color, track_id=None):
        box_width = int(get_width_of_bbox(bbox))
        center_x, center_y = get_center_of_bbox(bbox)
        bottom_y = int(bbox[3])

        # draw ellipse
        cv2.ellipse(
            frame,
            center=(int(center_x), bottom_y),
            axes=(box_width, int(0.35*box_width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,            
            thickness=2,
            lineType=cv2.LINE_4
        )

        box_width = 40
        box_height = 20
        x1_box = center_x - box_width//2
        x2_box = center_x + box_width//2
        y1_box = (bottom_y - box_height//2)+15
        y2_box = (bottom_y + box_height//2)+15

        if track_id is not None:
            cv2.rectangle(
                frame,
                (int(x1_box),int(y1_box)),
                (int(x2_box),int(y2_box)),
                color,
                cv2.FILLED,
                lineType=cv2.LINE_4,
            )

            x1_text = x1_box + 12
            if track_id > 99:
                x1_text -= 6
            
            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_box+15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0,0,0),
                2
            )

        return frame

    def draw_triangle(self, frame, bbox, color):
        y = int(bbox[1])
        x, _ = get_center_of_bbox(bbox)
   
        triangle_points = np.array([
            [x,y],
            [x-10,y-20],
            [x+10,y-20]
        ])

        cv2.drawContours(
            frame,
            [triangle_points],
            0,
            color,
            cv2.FILLED,
        )

        return frame
    
    def draw_annotations(self, video_frames, tracks):
        output_video_frames = []

        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["player"][frame_num]
            referee_dict = tracks["referee"][frame_num]
            ball_dict = tracks["ball"][frame_num]

            # draw player shape
            for track_id, player in player_dict.items():
                bbox = player["bbox"]
                frame = self.draw_shape(frame, bbox, tracks["player"][frame_num][track_id]["team_color"], track_id)

                if player.get("has_ball", False):
                    frame = self.draw_triangle(frame, bbox, (0,0,255))

            # draw referee shape
            for track_id, referee in referee_dict.items():
                bbox = referee["bbox"]
                frame = self.draw_shape(frame, bbox, (0,255,0))

            for track_id, ball in ball_dict.items():
                bbox = ball["bbox"]
                frame = self.draw_triangle(frame, bbox, (255,0,0))

            output_video_frames.append(frame)

        return output_video_frames

    def interpolate_ball(self, ball_positions):
        ball_positions = [x.get(1,{}).get('bbox',[]) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1','y1','x2','y2'])

        # df_ball_positions = df_ball_positions.round().astype(int)

        df_ball_positions = df_ball_positions.interpolate(limit_direction='both')

        df_ball_positions = df_ball_positions.bfill().ffill()

        ball_positions = [{1:{"bbox":x}} for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions
