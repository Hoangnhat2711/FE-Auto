# improved file

import cv2
import supervision as sv
from loguru import logger
import numpy as np  

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.mhe04.detection import Detection
from cloud_app.internal.controller.mhe04.track import Track
from cloud_app.internal.pkg.box import get_box_xcenter, get_box_center, get_box_area
from cloud_app.internal.pkg.position import is_moving
from cloud_app.internal.pkg.point import compute_distance
from cloud_app.common.uts_warehouse import is_pallet
from cloud_app.common.config import cfg
import math

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.ignore_track_ids = []

    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        TrackType=Track,
        DetectionType=Detection,
        video_url: str = None,
        frame=None,  ## only used for testing
        testing=False,
    ):
        display_frame = super().update_tracks(
            detections=detections,
            frame_id=frame_id,
            video_url=video_url,
            TrackType=TrackType,
            DetectionType=DetectionType,
            frame=frame,
            testing=testing,
        )
        return display_frame

    def confidence_calculating(self, cluster: list[Track], current_examine_pallet: Track) -> float:
        """
        Calculate confidence score for event detection

        Args:
            cluster (list[Track]): list of pallets in cluster

        Returns:
            float: confidence score
        """

        alpha = self.config.get("confidence_alpha", 0.25)
        beta = self.config.get("confidence_beta", 0.25)
        gamma = self.config.get("confidence_gamma", 0.25)
        delta = self.config.get("confidence_delta", 0.25)

        detection_confidence = self.detection_confidence(cluster)
        cluster_cohesion = self.cluster_cohesion(cluster = cluster, current_examine_pallet = current_examine_pallet)
        motion_confidence = self.motion_confidence(cluster)
        pallet_count_confidence = self.pallet_count_confidence(cluster)

        confidence = alpha * detection_confidence + beta * cluster_cohesion + gamma * motion_confidence + delta * pallet_count_confidence

        logger.info(f"Detection confidence: {detection_confidence} - Cluster cohesion: {cluster_cohesion} - Motion confidence: {motion_confidence} - Pallet count confidence: {pallet_count_confidence} - Confidence: {confidence}")

        return confidence
    
    def detection_confidence(self, cluster: list[Track]) -> float:
        """
        Calculate detection confidence score

        Args:
            cluster (list[Track]): list of pallets in cluster

        Returns:
            float: detection confidence score
        """
        detection_confidence = sum([track.detections[-1].confidence for track in cluster]) / len(cluster)
        return detection_confidence
    
    def cluster_cohesion(self, cluster: list[Track], current_examine_pallet: Track) -> float:
        """
        Calculate cluster cohesion score with O(C) complexity.
        It measures the average distance from each pallet to the cluster's centroid.
        A smaller average distance means a more cohesive cluster.

        Args:
            cluster (list[Track]): list of pallets in cluster
            current_examine_pallet (Track): The main track being examined, used for scaling.

        Returns:
            float: cluster cohesion score
        """
        if len(cluster) < 2:
            return 1.0

        centers = [get_box_center(t.detections[-1].bbox) for t in cluster]
        centroid = np.mean(centers, axis=0)

        total_distance = sum(compute_distance(center, centroid) for center in centers)
        avg_distance_to_centroid = total_distance / len(cluster)

        max_distance_threshold = (current_examine_pallet.detections[-1].bbox[3] - current_examine_pallet.detections[-1].bbox[1])
        if max_distance_threshold == 0:
            return 0.0

        cohesion_score = 1 - (avg_distance_to_centroid / max_distance_threshold)
        cohesion_score = max(0.0, min(1.0, cohesion_score))

        return cohesion_score

    def motion_confidence(self, cluster: list[Track]) -> float:
        """
        Calculate motion confidence - measures consistency of movement
        """
        if len(cluster) == 0:
            return 0.0
        
        motion_distances = []
        for track in cluster:
            if len(track.detections) < 2:
                motion_distances.append(0)
                continue
                
            lookback = min(15, len(track.detections))
            lookback = max(lookback, 2)

            old_center = get_box_center(track.detections[-lookback].bbox)
            curr_center = get_box_center(track.detections[-1].bbox)
            
            motion_distances.append(compute_distance(old_center, curr_center))

        if not motion_distances or max(motion_distances) == 0:
            return 0.0
        
        mean_motion = sum(motion_distances) / len(motion_distances)
        std_motion = (sum((x - mean_motion)**2 for x in motion_distances) / len(motion_distances))**0.5
        
        # Pallets di chuyển đồng đều → std thấp → confidence cao
        cv = std_motion / mean_motion if mean_motion > 0 else 0
        motion_confidence = max(0.0, 1.0 - cv)
        
        return motion_confidence

    def pallet_count_confidence(self, cluster: list[Track]) -> float:
        """
        Calculate pallet count confidence score
        
        Args:
            cluster (list[Track]): list of pallets in cluster

        Returns:
            float: pallet count confidence score
        """

        N = len(cluster)
        mu = self.config["pallet_count_confidence_mu"] # mu = 9
        sigma = self.config["pallet_count_confidence_sigma"] # sigma = 1

        pallet_count_confidence = math.exp(-((N - mu)**2) / (2 * sigma**2))

        return pallet_count_confidence

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []

        for track in self.tracked_objects:
            if not is_pallet(track.class_name):
                continue
            if track.track_id in self.ignore_track_ids:
                continue
            if not self.advance_is_moving(track):
                continue

            cluster = self.pallet_cluster_checking(track)

            if cfg.deploy_env not in ["PRODUCTION"]:
                logger.info(f"Track id: {track.track_id} - Pallets in cluster: {len(cluster)} - Cam id: {self.cam_id}")

            if len(cluster) >= self.config.get("max_pallet_number", 9):
                event_confidence = self.confidence_calculating(cluster, track)
                bbox = self.merge_bbox(cluster)
                
                event_detection = track.detections[-1]
                event_detection.bbox = bbox
                
                event_detections.append([event_detection])
                event_confs.append(event_confidence)

                self.ignore_track_ids.extend(t.track_id for t in cluster)

                logger.info(f"Event detected: {len(cluster)} pallets - Cam id: {self.cam_id} - Frame id: {frame_id}")

        return event_detections, event_confs, frame

    def pallet_cluster_checking(self, seed_track: Track) -> list[Track]:
        """
        Tối ưu hóa thuật toán cluster formation và splitting với O(C log C).
        Trả về ĐÚNG 1 cluster chứa seed_track.
        
        Args:
            seed_track: Pallet cần kiểm tra (track gốc)
            candidates: Danh sách pallets ứng viên (đã được filter). 
                    Nếu None, sẽ dùng self.tracked_objects
        
        Returns:
            list[Track]: Cluster chứa seed_track sau khi đã split
        """
        
        # Bước 1: Form raw cluster - Gộp tất cả pallets theo "làn" dọc
        raw_cluster = self._form_raw_cluster(seed_track)
        
        # Bước 2: Split cluster dựa trên khoảng cách và chỉ giữ cluster chứa seed_track
        final_cluster = self._split_and_keep_seed_cluster(raw_cluster, seed_track)
        
        return final_cluster

    def _form_raw_cluster(self, seed_track: Track) -> list[Track]:
        """
        Forms a raw cluster of vertically-aligned pallets around a seed_track.
        Độ phức tạp: O(C) với C là số lượng candidates
        """
        raw_cluster = [seed_track]
        
        seed_bbox = seed_track.detections[-1].bbox
        part_pallet_width = (seed_bbox[2] - seed_bbox[0]) / 4
        cluster_center_padding_left = seed_bbox[0] + part_pallet_width
        cluster_center_padding_right = seed_bbox[2] - part_pallet_width
        seed_track_area = get_box_area(seed_bbox)

        for t in self.tracked_objects:
            if t.track_id == seed_track.track_id:
                continue

            if t.track_id in self.ignore_track_ids:
                continue

            if len(t.detections) < 2:
                continue

            t_bbox = t.detections[-1].bbox
            t_center_x = get_box_xcenter(t_bbox)

            # Kiểm tra nằm trong "làn" dọc
            if cluster_center_padding_left < t_center_x < cluster_center_padding_right:
                t_area = get_box_area(t_bbox)
                
                # Kiểm tra diện tích và movement
                if 0.6 * seed_track_area < t_area < 1.4 * seed_track_area:
                    if is_moving(t.detections[-1].bbox, t.detections[-2].bbox):
                        raw_cluster.append(t)
        
        return raw_cluster

    def _split_and_keep_seed_cluster(self, raw_cluster: list[Track], seed_track: Track) -> list[Track]:
        """
        Split cluster dựa trên khoảng cách và CHỈ GIỮ cluster chứa seed_track.
        Độ phức tạp: O(C log C) do sorting
        """
        if len(raw_cluster) <= 1:
            return raw_cluster

        # Sắp xếp và cache centers một lần: O(C log C + C)
        raw_cluster.sort(key=lambda x: get_box_center(x.detections[-1].bbox)[1])
        
        # Pre-compute tất cả centers - tính 1 lần thay vì C lần
        centers = [get_box_center(t.detections[-1].bbox) for t in raw_cluster]
        
        # Ngưỡng khoảng cách
        split_threshold = 2 * (seed_track.detections[-1].bbox[3] - seed_track.detections[-1].bbox[1])
        
        # Tìm vị trí của seed_track - handle edge case
        try:
            seed_track_index = next(i for i, t in enumerate(raw_cluster) if t.track_id == seed_track.track_id)
        except StopIteration:
            logger.warning(f"Seed track {seed_track.track_id} not found in cluster")
            return raw_cluster
        
        # Tìm điểm bắt đầu (đi ngược từ seed_track)
        start_idx = seed_track_index
        for i in range(seed_track_index - 1, -1, -1):
            if compute_distance(centers[i], centers[i + 1]) > split_threshold:
                break
            start_idx = i
        
        # Tìm điểm kết thúc (đi xuôi từ seed_track)
        end_idx = seed_track_index
        for i in range(seed_track_index + 1, len(raw_cluster)):
            if compute_distance(centers[i - 1], centers[i]) > split_threshold:
                break
            end_idx = i
        
        return raw_cluster[start_idx:end_idx + 1]
    
    def merge_bbox(self, cluster: list[Track], extend_ratio=0.15):
        """Merge bboxes with correct extension formula"""
        if not cluster:
            return [0, 0, 0, 0]
        
        # Merge all bboxes
        x1 = min(t.detections[-1].bbox[0] for t in cluster)
        y1 = min(t.detections[-1].bbox[1] for t in cluster)
        x2 = max(t.detections[-1].bbox[2] for t in cluster)
        y2 = max(t.detections[-1].bbox[3] for t in cluster)
        
        # Calculate extension (lưu width/height TRƯỚC)
        width = x2 - x1
        height = y2 - y1
        
        # Extend bbox
        x1 = int(x1 - extend_ratio * width)
        y1 = int(y1 - extend_ratio * height)
        x2 = int(x2 + extend_ratio * width)
        y2 = int(y2 + extend_ratio * height)
        
        # Clamp to image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(self.config["cam_resolution"][0], x2)
        y2 = min(self.config["cam_resolution"][1], y2)
        
        return [x1, y1, x2, y2]
    
    def advance_is_moving(self, track: Track, max_history=100) -> bool:
        """
        Check if track is moving significantly
        Chỉ check max_history frames gần nhất thay vì toàn bộ history
        """
        if len(track.detections) < 2:
            return False
        
        current_bbox = track.detections[-1].bbox
        current_center = get_box_center(current_bbox)
        movement_threshold = current_bbox[2] - current_bbox[0]
        
        # Chỉ check trong max_history frames gần đây
        start_idx = max(0, len(track.detections) - max_history)
        
        for det in track.detections[start_idx:]:
            distance = compute_distance(current_center, get_box_center(det.bbox))
            if distance > movement_threshold:
                return True
        
        return False