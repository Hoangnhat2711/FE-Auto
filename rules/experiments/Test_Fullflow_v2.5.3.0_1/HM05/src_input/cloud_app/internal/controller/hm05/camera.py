import cv2
import numpy as np
from loguru import logger
from shapely.geometry import Point, Polygon

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.hm05.detection import Detection
from cloud_app.internal.controller.hm05.track import Track
from cloud_app.internal.pkg.box import is_two_boxs_intersecting, get_box_center, get_box_center_bottom, get_intersect_box, get_box_area, extend_bbox
from cloud_app.internal.pkg.geometry import is_point_inside_polygon
from cloud_app.internal.pkg.point import compute_distance
from cloud_app.common.uts_warehouse import is_person, is_forklift_vehicle
from cloud_app.common.config import cfg

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.mhe_track: list[Track] = []
        self.product_track: list[Track] = []

    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        video_url: str = None,
        DetectionType=Detection,
        TrackType=Track,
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
        ## draw no walking zones
        if "no_walking_zones" in self.config and display_frame is not None:
            for zone in self.config["no_walking_zones"]:
                display_frame = cv2.polylines(
                    display_frame,
                    [np.array(zone)],
                    isClosed=True,
                    color=(0, 255, 0),
                    thickness=2,
                )
        
        self.mhe_track = []
        self.product_track = []
        for track in self.tracked_objects:
            if is_forklift_vehicle(track.class_name) or is_forklift_vehicle(track.detections[-1].class_name): # fix track wrong class name error
                if track.class_name == "hand_pallet_jack":
                    track.detections[-1].bbox = extend_bbox(track.detections[-1].bbox, margin_ratio=0.4)
                self.mhe_track.append(track)
            elif track.class_name == "product_package":
                self.product_track.append(track)

        return display_frame
    
    def base_check_track(self, track: Track) -> bool:
        if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < self.config["confidence_threshold"]
            ):
                return False
        
        if not is_person(track.class_name):
            return False

        if track.class_name != track.detections[-1].class_name:
            return False

        if len(track.missed_frames) > 0:
            return False

        return True
    
    def confidence_calculating(self, track: Track, number_of_violent_frames: int) -> float:
        mean_detection_confidence = np.mean(track.confidence_list)
        mhe_intersect_score = max(0.0, 1.0 - (track.number_of_frames_operating_forklift / (number_of_violent_frames / self.config["number_frame_intersect_mhe_threshold"])))
        product_intersect_score = max(0.0, 1.0 - (track.number_of_frames_intersect_product / (number_of_violent_frames / self.config["number_frame_intersect_product_threshold"])))

        alpha = self.config["confidence_score_alpha"]
        beta = self.config["confidence_score_beta"]
        gamma = self.config["confidence_score_gamma"]

        confidence = alpha * mean_detection_confidence + beta * mhe_intersect_score + gamma * product_intersect_score

        logger.info(f"Track {track.track_id} - confidence: {confidence} - mean_detection_confidence: {mean_detection_confidence}, mhe_intersect_score: {mhe_intersect_score}, product_intersect_score: {product_intersect_score}")

        return confidence

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []
        for person in self.tracked_objects:
            if not self.base_check_track(person):
                continue

            if not self.check_in_non_walking_zone(person):
                person.first_violent_bbox = 0
                person.max_distane = 0
                person.number_of_frames_operating_forklift = 0
                person.number_of_frames_intersect_product = 0
                person.confidence_list.clear()
                continue

            if person.first_violent_bbox == 0:
                person.first_violent_bbox = len(person.detections) - 1
                continue
            else:
                distance = compute_distance(
                    get_box_center(person.detections[person.first_violent_bbox].bbox),
                    get_box_center(person.detections[-1].bbox),
                )
                if distance > person.max_distane:
                    person.max_distane = distance

            person.confidence_list.append(person.detections[-1].confidence)

            person_area = get_box_area(person.detections[-1].bbox)

            for mhe in self.mhe_track:
                if is_two_boxs_intersecting(person.detections[-1].bbox, mhe.detections[-1].bbox):
                    intersect_box = get_intersect_box(person.detections[-1].bbox, mhe.detections[-1].bbox)
                    intersect_area = get_box_area(intersect_box)
                    if intersect_area / person_area > self.config["mhe_intersect_area_threshold"]:
                        person.number_of_frames_operating_forklift += 1
                        break

            for product in self.product_track:
                if is_two_boxs_intersecting(person.detections[-1].bbox, product.detections[-1].bbox):
                    intersect_box = get_intersect_box(person.detections[-1].bbox, product.detections[-1].bbox)
                    intersect_area = get_box_area(intersect_box)
                    if intersect_area / person_area > self.config["product_intersect_area_threshold"]:
                        person.number_of_frames_intersect_product += 1
                        break

            box_height = person.detections[-1].bbox[3] - person.detections[-1].bbox[1]

            number_of_violent_frames = (len(person.detections) - 1) - person.first_violent_bbox

            if cfg.deploy_env not in ["PRODUCTION"]:
                logger.info(f"Feature working log: cam {self.cam_id}, person {person.track_id}, number_of_violent_frames: {number_of_violent_frames}, max_distane: {person.max_distane}, number_of_frames_operating_forklift: {person.number_of_frames_operating_forklift}, number_of_frames_intersect_product: {person.number_of_frames_intersect_product}")

            if person.max_distane > (self.config["person_moved_distance_threshold"] * box_height):
                if person.number_of_frames_operating_forklift < number_of_violent_frames // self.config["number_frame_intersect_mhe_threshold"] and person.number_of_frames_intersect_product < number_of_violent_frames // self.config["number_frame_intersect_product_threshold"]:
                    video_url = person.detections[-1].video_url
                    logger.info(f"Track {person.track_id} is violent - Frame: {frame_id} - video url: {video_url} - number_of_violent_frames: {number_of_violent_frames} - threshold: {number_of_violent_frames // 4}, max_distane: {person.max_distane}, number_of_frames_operating_forklift: {person.number_of_frames_operating_forklift}, number_of_frames_intersect_product: {person.number_of_frames_intersect_product}")
                    confidence = self.confidence_calculating(person, number_of_violent_frames)

                    event_detections.append(person.detections[-50:])

                    ##TODO: update event confidence
                    event_confs.append(confidence)

                    person.confidence_list.clear()
                self.ignore_track_ids.append(person.track_id)

        if len(event_detections) > 0:
            logger.info(
                f"Violent detected in cam {self.cam_id} at frame {frame_id}, number of detections: {len(event_detections)}")
            logger.info(
                f"Video url: {person.detections[-1].video_url}")

        return event_detections, event_confs, frame

    def check_in_non_walking_zone(self, track: Track) -> bool:
        for zone in self.config["no_walking_zones"]:
            if is_point_inside_polygon(
                Point(get_box_center_bottom(track.bbox)),
                Polygon(zone),
            ):
                return True
        return False