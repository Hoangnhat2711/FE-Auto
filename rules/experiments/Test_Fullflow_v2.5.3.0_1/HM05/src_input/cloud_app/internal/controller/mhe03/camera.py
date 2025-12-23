from shapely.geometry import Polygon, LineString
import cv2
import numpy as np
from loguru import logger

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.mhe03.detection import Detection
from cloud_app.internal.controller.mhe03.track import Track
from cloud_app.internal.pkg.geometry import is_line_crossing_polygon
from cloud_app.internal.pkg.position import is_not_moving
from cloud_app.internal.pkg.point import get_center_point, compute_distance
from cloud_app.internal.pkg.box import get_box_center_bottom, draw_line
from cloud_app.common.uts_warehouse import is_forklift_vehicle


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)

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
            TrackType=TrackType,
            DetectionType=DetectionType,
            video_url=video_url,
            frame=frame,
            testing=testing,
        )
        for track in self.tracked_objects:
            classname = track.class_name.lower().replace(" ", "_")
            if is_forklift_vehicle(classname):
                self.update_speed(track)

        return display_frame

    def update_speed(self, track: Track):
        if len(track.detections) > 2:
            new_speed = compute_distance(get_box_center_bottom(track.detections[-1].bbox), get_box_center_bottom(track.detections[-2].bbox))
            if new_speed != 0:
                track.speed.append(new_speed)

    def confidence_calculating(self, track: Track) -> float:
        # Detection Confidence
        detection_confidence = np.mean(track.confidence_list)

        # Speed Consistency
        if len(track.speed) < 10:
            speed_consistency = 0
        else:
            speed_list = list(track.speed)  # Ensure track.speed is a list
            group_speeds = [sum(speed_list[i:i + 5]) for i in range(0, len(speed_list), 5)]
            std_dev = np.std(group_speeds)
            max_speed_threshold = max(group_speeds)
            speed_consistency = 1 - std_dev / max_speed_threshold
            speed_consistency = max(speed_consistency, 0)

        # Intersection Trigger Confidence
        if len(track.speed) < 10:
            intersection_trigger_confidence = 0
        else:
            speed_list = list(track.speed)  # Ensure track.speed is a list
            group_speeds = [sum(speed_list[i:i + 5]) for i in range(0, len(speed_list), 5)]
            group_min_speed = min(group_speeds)
            ideal_speed = 70
            sigma = 10
            intersection_trigger_confidence = np.exp(-((group_min_speed - ideal_speed) ** 2) / (2 * sigma ** 2))

        # Event Confidence Score
        alpha = self.config["event_confidence_alpha"]
        beta = self.config["event_confidence_beta"]
        gamma = self.config["event_confidence_gamma"]

        confidence = alpha * detection_confidence + beta * speed_consistency + gamma * intersection_trigger_confidence

        logger.info(f"Confidence calculation: Detection Confidence: {detection_confidence}, Speed Consistency: {speed_consistency}, Intersection Trigger Confidence: {intersection_trigger_confidence}, Confidence: {confidence}")

        return confidence

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []
        for track in self.tracked_objects:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < 0.5
            ):
                continue
            classname = track.class_name.lower().replace(" ", "_")
            if not is_forklift_vehicle(classname):
                continue

            track.confidence_list.append(track.detections[-1].confidence)

            # check minimum number of detection in track
            if len(track.detections) < self.config["min_detection"]:
                continue

            intersection_lines = self.config["intersection"]
            #get the line of the nearest frame and 5 frames away (equal to 1s with frame rate (5))
            track_line = LineString([get_box_center_bottom(track.detections[-1].bbox), get_box_center_bottom(track.detections[-5].bbox)])
            event_detections = []
            for line in intersection_lines:
                linestring = LineString(line)
                #if track_line intersects with any intersection line, check this track's speed list
                if track_line.intersects(linestring):
                    speed_list = list(track.speed)[-25:]  # Convert deque to list and get the last 25 elements or fewer if not available (25 frames == 5s)
                    if len(speed_list) < 15:
                        continue  # Skip if there are fewer than 15 elements (15 frames == 3s)

                    five_speed_each = [speed_list[i:i + 5] for i in range(0, len(speed_list), 5)]
                    total_speed_each = []
                    for five_speed in five_speed_each:
                        if len(five_speed) < 5:
                            continue
                        total_speed = sum(five_speed)
                        total_speed_each.append(total_speed)
                    
                    medium_speed = sum(speed_list) / len(speed_list)
                    if medium_speed <= 55:
                        continue

                    if min(total_speed_each) != total_speed_each[-1] and min(total_speed_each) != total_speed_each[-2]:
                        event_detections.append(track.detections[-50:])

                        event_confs.append(self.confidence_calculating(track)) # Confidence calculation

                        logger.info(f"Violent detected in cam {self.cam_id} at frame {frame_id}, track {track.track_id}")
                        logger.info(f"Video url: {track.detections[-1].video_url}")
                        self.ignore_track_ids.append(track.track_id)
                        track.speed.clear()
                        track.confidence_list.clear()


                    logger.info(f"Feature working log: Track {track.track_id} intersects with line {linestring}, medium speed: {medium_speed}")
                    logger.info(f"Video URL: {track.detections[-1].video_url}")

                    # for testing
                    # frame = draw_line(frame, linestring, color=(255, 0, 0), thickness=2)
                    # track_coords = list(track_line.coords)
                    # frame = draw_line(frame, track_coords, color=(0, 0, 255), thickness=2)

        return event_detections, event_confs, frame
    