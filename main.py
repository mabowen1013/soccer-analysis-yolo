from utils import read_video, save_video, get_foot_position
from trackers import Tracker
import os
import cv2
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistanceEstimator





def main():

    os.makedirs("stubs", exist_ok=True)
    
    # read video
    video_frames = read_video("input_videos/08fd33_4.mp4")
    stub_path = "stubs/tracks_stubs.pkl"

    tracker = Tracker()
    
    # 第一次运行：生成并保存数据
    if not os.path.exists(stub_path):
        print("First run: Generating and saving tracks data...")
        tracks = tracker.get_object_tracks(video_frames,
                                         read_from_stub=False,
                                         stub_path=stub_path)
        print(f"Tracks data saved to {stub_path}")
    else:
        # 后续运行：直接读取保存的数据
        print("Loading saved tracks data...")
        tracks = tracker.get_object_tracks(video_frames,
                                         read_from_stub=True,
                                         stub_path=stub_path)
        
    # get object position
    tracker.add_position_to_tracks(tracks)

    # 计算相机运动
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement = camera_movement_estimator.get_camera_movement(video_frames, read_from_stub=True, stub_path="stubs/camera_movement_sub.pkl")
    
    camera_movement_estimator.add_adjust_position_to_tracks(tracks, camera_movement)


    # 添加view transformer
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)

    # 插值球的位置
    tracks['ball'] = tracker.interpolate_ball(tracks['ball'])

    # speed and distance estimator
    speed_and_distance_estimator = SpeedAndDistanceEstimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # team assigner 
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks['player'][0]) # get all players' color
    for frame_num, player_track in enumerate(tracks['player']):
        for player_id, track in player_track.items():
            # team = 1 or 2
            team = team_assigner.get_player_team(
                video_frames[frame_num],
                track['bbox'],
                player_id
            )
            tracks['player'][frame_num][player_id]['team'] = team
            tracks['player'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]

    # assign ball to player
    player_ball_assigner = PlayerBallAssigner()
    for frame_num, player_track in enumerate(tracks['player']):
        ball_bbox = tracks['ball'][frame_num][1]['bbox']
        assigned_player_id = player_ball_assigner.assign_ball_to_player(player_track, ball_bbox)

        if assigned_player_id != -1:
            tracks['player'][frame_num][assigned_player_id]['has_ball'] = True
       
    # draw annotations
    video_frames = tracker.draw_annotations(video_frames, tracks)

    # draw camera movement
    video_frames = camera_movement_estimator.draw_camera_movement(video_frames, camera_movement)
   
    # draw speed and distance
    video_frames = speed_and_distance_estimator.draw_speed_and_distance(video_frames, tracks)
    # save video
    save_video(video_frames, "output_videos/output_video.avi")

if __name__ == "__main__":
    main()