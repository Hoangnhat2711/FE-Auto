from shapely.geometry import Polygon, LineString
import cv2
import numpy as np
from loguru import logger

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.mhe09.detection import Detection
from cloud_app.internal.controller.mhe09.track import Track
from cloud_app.internal.pkg.position import is_not_moving, is_moving
from cloud_app.internal.pkg.point import get_center_point, compute_distance
from cloud_app.internal.pkg.box import get_box_center_bottom, draw_line, is_two_boxs_intersecting, merge_two_xyxy_boxes, draw_box_simple
from cloud_app.internal.pkg.geometry import direction_two_lines
from cloud_app.common.uts_warehouse import is_forklift_vehicle, is_product
from shapely.geometry import LineString
from loguru import logger

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        
        self.MHE_tracks = []
        self.product_tracks = []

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

        self.MHE_tracks = []
        self.product_tracks = []
        for track in self.tracked_objects:
            if is_forklift_vehicle(track.class_name):
                self.MHE_tracks.append(track)
            if is_product(track.class_name):
                self.product_tracks.append(track)

        return display_frame

    def basic_check_track(self, track: Track, frame_id: int) -> bool:
        if (
            track.track_id in self.ignore_track_ids
            or track.detections[-1].confidence < self.config["bbox_confidence"]
        ):
            return False

        if track.detections[-1].frame_id != frame_id:
            return False

        if track.class_name != track.detections[-1].class_name:
            return False

        if len(track.detections) < self.config["min_length_bboxes"]:
            return False

        if is_not_moving(track.detections[-1].bbox, track.detections[-2].bbox):
            return False

        return True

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

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []
        for MHE_track in self.MHE_tracks:

            if not self.basic_check_track(MHE_track, frame_id):
                continue
            
            MHE_current_bbox = MHE_track.detections[-1].bbox
            MHE_center_point = get_center_point(MHE_current_bbox)
            MHE_moving_line = MHE_track.get_simple_moving_line_string()

            person_height_measure = MHE_current_bbox[3] - MHE_current_bbox[1]
            video_name = MHE_track.detections[-1].video_url.split('/')[-1]
            # logger.info(f"MHE ID: {MHE_track.track_id} - Height: {person_height_measure} - Video_url: {video_name} - Length of product: {len(self.product_tracks)}")
            if MHE_track.class_name in self.config["person_scale_on_MHE"]:
                person_height_measure = int(person_height_measure * self.config["person_scale_on_MHE"][MHE_track.class_name])

            for product_track in self.product_tracks:
                
                if not self.basic_check_track(product_track, frame_id):
                    continue
                
                product_current_bbox = product_track.detections[-1].bbox

                if is_two_boxs_intersecting(MHE_current_bbox, product_current_bbox):
                    product_center_point = get_center_point(product_current_bbox)
                    product_moving_line = product_track.get_simple_moving_line_string()
                    
                    line_to_product = LineString([MHE_center_point, product_center_point])
                    direction_degrees1 = direction_two_lines(MHE_moving_line, product_moving_line)
                    direction_degrees2 = direction_two_lines(MHE_moving_line, line_to_product)
                    # logger.info(f"MHE ID: {MHE_track.track_id} - ProID: {product_track.track_id} - Direction_MHE_Prod: {direction_degrees1} - Direction_MHE_2: {direction_degrees2}")
                    if direction_degrees1 < self.config["degrees_threshold"] and direction_degrees2 < self.config["degrees_threshold"]:
                        product_ymin = product_current_bbox[1]
                        height_difference = product_ymin - (MHE_current_bbox[3] - person_height_measure)
                        person_height_threshold = int(person_height_measure * self.config["height_difference_threshold"])
                        logger.info(f"MHE ID: {MHE_track.track_id} - person_height_measure: {person_height_measure} - Height_diff: {height_difference} - person_height_threshold: {person_height_threshold} - VC: {MHE_track.violent_count}")

                        if height_difference < person_height_threshold:
                            MHE_track.violent_count += 1

                            if MHE_track.violent_count >= self.config["violent_count"]:
                                merge = self.merge_box_two_track(MHE_track.detections[-50:], product_track.detections[-50:])
                                event_detections.append(merge)

                                #TODO: update event confidence
                                event_confs.append(0.8)

                                logger.info(f"Event deteted in cam {self.cam_id} at frame {frame_id}")
                                logger.info(f"Video url: {MHE_track.detections[-1].video_url}")
                                self.ignore_track_ids.append(MHE_track.track_id)
                                self.ignore_track_ids.append(product_track.track_id)

        return event_detections, event_confs, frame
    