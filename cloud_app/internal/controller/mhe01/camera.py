import math
import cv2
import numpy as np
from loguru import logger

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.mhe01.detection import Detection
from cloud_app.internal.controller.mhe01.track import Track
from cloud_app.internal.pkg.point import compute_distance, get_center_point
from cloud_app.internal.pkg.position import is_moving
from cloud_app.internal.pkg.box import iou, merge_two_xyxy_boxes
from cloud_app.common.logs_track import logs_infor, event_logs
from cloud_app.common.config import cfg
from cloud_app.common.uts_warehouse import is_person

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)

        image_points = np.array(self.config["image_points"])
        real_points = np.array(self.config["real_points"])
        self.homo_matrix, _ = cv2.findHomography(
            image_points, real_points, cv2.RANSAC, 5.0
        )
        self.min_distance_MHE_vs_MHE = self.config["min_distance_MHE_vs_MHE"]
        self.min_distance_MHE_vs_person = self.config["min_distance_MHE_vs_person"]
        
        self.current_extra_information = {}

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
        return super().update_tracks(
            detections=detections,
            frame_id=frame_id,
            TrackType=TrackType,
            DetectionType=DetectionType,
            video_url=video_url,
            frame=frame,
            testing=testing,
        )

    def merge_box_two_track(self, track_detections_1, track_detections_2):
        """
        Merges bounding boxes from two sets of track detections if they occur in the same frame 
        and correspond to the same video.

        Args:
            detections_track_1 (list): List of detections from the first track.
            detections_track_2 (list): List of detections from the second track.

        Returns:
            list: Updated list of detections with merged bounding boxes for overlapping frames.
        """
        for idx, det_1 in enumerate(track_detections_1):
            frame_id_1 = det_1.frame_id
            video_url_1 = det_1.video_url
            
            for det_2 in track_detections_2:
                frame_id_2 = det_2.frame_id
                video_url_2 = det_2.video_url

                # Merge the bounding boxes for matching frame and video
                if frame_id_1 == frame_id_2 and video_url_1 == video_url_2:
                    track_detections_1[idx].bbox = merge_two_xyxy_boxes(det_1.bbox,det_2.bbox)
        return track_detections_1

    def get_miss_time(self, detections, frame_id):
        timestamp_last_box = int(detections[-1].extra_information["startTime"]) + (detections[-1].frame_id // 25)
        current_time = int(self.current_extra_information["startTime"]) +  (frame_id // 25)
        return current_time - timestamp_last_box

    def calculate_confidence(self, distance, iou_val):
        sigma = 2
        confidence = math.exp(-((distance - 2) ** 2) / (2 * (sigma ** 2)))
        confidence = 0.8*confidence + 0.2*(1 - iou_val)
        return confidence

    def is_driving(self):
        person_tracks = [t for t in self.tracked_objects if is_person(t.class_name)]
        MHE_tracks = [t for t in self.tracked_objects if not is_person(t.class_name)]
        for person_track in person_tracks:
            if person_track.track_id in self.ignore_track_ids:
                continue
            for MHE_track in MHE_tracks:
                iou_val = iou(person_track.detections[-1].bbox, MHE_track.detections[-1].bbox)
                if iou_val > 0.05:
                    self.ignore_track_ids.append(person_track.track_id)
                    break
                
    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []
        tracks_trans_pos = {}
        if cfg.deploy_env not in ["PRODUCTION"]:
            logs_infor(self, frame_id)

        self.is_driving()

        for _, track in enumerate(self.tracked_objects):

            # Only check boxes detected in the current frame  #        
            # if self.get_miss_time(track.detections, frame_id) >= self.config["miss_time"]:
            #     continue
            if track.detections[-1].frame_id != frame_id:
                continue

            if not (track.detections[-1].class_name in self.config["target_class"]):
                continue

            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < 0.5
            ): 
                continue
            # Check forklt is moving
            if len(track.detections) < 5:
                continue
            box_pevious=min(len(track.detections) - 1,5)
            if not is_moving(
                track.detections[-1].bbox, track.detections[-box_pevious].bbox, distance_threshold = 0.2
            ):
                continue

            # they get the center point of the bbox
            center_point = get_center_point(track.detections[-1].bbox)
            # If the object is a reach truck, the center point is divided by 2
            if track.detections[-1].class_name == "reach_truck":
                center_point = (center_point[0], center_point[1] // 2)

            # reshape center point
            reshape_center_point = np.float32(
                [[center_point[0], center_point[1]]]
            ).reshape(-1, 1, 2)

            # get transform position
            trans_pos = cv2.perspectiveTransform(
                reshape_center_point, self.homo_matrix
            )
            trans_pos = (trans_pos[0][0][0], trans_pos[0][0][1])

            # get violate objects
            if len(tracks_trans_pos) > 0:
                for c_track, c_trans_pos in tracks_trans_pos.items():
                    
                    if is_person(track.class_name) and is_person(c_track.class_name): continue

                    distance = compute_distance(
                        [c_trans_pos[0], c_trans_pos[1]],
                        [trans_pos[0], trans_pos[1]],
                    )
                    distance = round(distance, 2)
                    # Avoid cases where 2 boxes are duplicated
                    iou_val = iou(track.detections[-1].bbox, c_track.detections[-1].bbox)

                    if is_person(track.class_name) or is_person(c_track.class_name):
                        min_distance = self.min_distance_MHE_vs_person
                    else: min_distance = self.min_distance_MHE_vs_MHE

                    if distance < min_distance and iou_val < 0.2:
                        track.violent_count += 1
                    else:
                        track.violent_count = 0
                    if track.violent_count > self.config["violent_count"]:
                        merged_bbox = self.merge_box_two_track(track.detections[-50:], c_track.detections[-50:])
                        event_detections.append(merged_bbox)

                        event_conf = self.calculate_confidence(distance, iou_val)
                        event_confs.append(event_conf)

                        self.ignore_track_ids.append(track.track_id)
                        self.ignore_track_ids.append(c_track.track_id)
                        # self.tracked_objects.remove(track)
                        break

            # If the track is violated, the distance is no longer counted. 
            if track in self.tracked_objects:
                tracks_trans_pos[track] = trans_pos

        return event_detections, event_confs, frame