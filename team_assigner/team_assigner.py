import cv2
import numpy as np
from sklearn.cluster import KMeans

class TeamAssigner:
    def __init__(self):
        self.team_colors = {} # key: team_id, value: team_color
        self.player_team_dict = {} # key: player_id, value: team_id

    def get_clustering_model(self, image):
        Z = np.float32(image.reshape((-1,3)))

        # 2. 定义K-means的参数
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        k = 2

        # 3. 应用K-means
        ret, labels, centers = cv2.kmeans(Z, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        # 4. 将标签重塑为原始图像形状
        clustered_image = labels.reshape(image.shape[:2])
        return clustered_image, centers
    
    def get_player_color(self, frame, bbox):
        image = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]

        top_half_image = image[:image.shape[0]//2, :]

        clustered_image, centers = self.get_clustering_model(top_half_image)

        corner_clusters = [clustered_image[0,0], clustered_image[1,0], clustered_image[0,1], clustered_image[1,1]]
        non_player_clusters = max(set(corner_clusters), key=corner_clusters.count)

        player_cluster = 1 - non_player_clusters

        # get the color of the player cluster
        player_color = centers[player_cluster]
        return player_color

    def assign_team_color(self, frame, player_detections):
        # 收集所有球员的颜色
        player_colors = []
        for index_id, player_detection in player_detections.items():
            bbox = player_detection["bbox"]
            player_color = self.get_player_color(frame, bbox)
            player_colors.append(player_color)

        # 使用OpenCV的K-means
        player_colors = np.float32(player_colors)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        ret, labels, centers = cv2.kmeans(
            player_colors, 
            2, 
            None, 
            criteria, 
            10, 
            cv2.KMEANS_RANDOM_CENTERS
        )
        
        self.team_colors = {
            1: tuple(map(int, centers[0])),  # 转换为元组
            2: tuple(map(int, centers[1]))   # 转换为元组
        }

        # 保存标签映射用于后续预测
        self.labels = labels
        self.centers = centers

        
    def get_player_team(self, frame, player_bbox, player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]
        
        # 获取球员的颜色
        player_color = self.get_player_color(frame, player_bbox)

        # 计算到两个中心点的距离
        distances = np.linalg.norm(player_color - self.centers, axis=1)
        team_id = np.argmin(distances) + 1
        
        self.player_team_dict[player_id] = team_id
        return team_id


