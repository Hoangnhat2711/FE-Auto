from shapely.geometry import Polygon, LineString
import cv2
import numpy as np
from loguru import logger

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.mhe10.detection import Detection
from cloud_app.internal.controller.mhe10.track import Track
from cloud_app.internal.pkg.position import is_not_moving, is_moving
from cloud_app.internal.pkg.point import get_center_point, compute_distance
from cloud_app.internal.pkg.box import get_box_center_bottom, draw_line, is_two_boxs_intersecting, merge_two_xyxy_boxes, draw_box_simple, get_intersect_box, get_box_area, iou
from cloud_app.internal.pkg.geometry import direction_two_lines
from cloud_app.common.uts_warehouse import is_forklift_vehicle, is_product
from cloud_app.common.config import cfg
import requests

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        
        self.MHE_tracks = []
        self.product_tracks = []
        self.dictionary_product_map_with_mhe = {}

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
            class_name = track.class_name.lower().replace(" ", "_")
            if is_forklift_vehicle(class_name):
                self.MHE_tracks.append(track)
                track.confidence_list.append(track.detections[-1].confidence)
            if is_product(class_name):
                self.product_tracks.append(track)
                track.confidence_list.append(track.detections[-1].confidence)

        self.update_product_map_with_mhe()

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
        
        if track in self.MHE_tracks and track.class_name.lower().replace(" ", "_") not in self.config["MHE_target_class"]:
            return False

        if len(track.detections) < self.config["min_length_bboxes"]:
            return False

        if is_not_moving(track.detections[-1].bbox, track.detections[-2].bbox):
            return False
        
        height = track.detections[-1].bbox[3] - track.detections[-1].bbox[1]
        min_height = self.config["cam_resolution"][1] * self.config["min_height_threshold"]
        max_height = self.config["cam_resolution"][1] * self.config["max_height_threshold"]

        width = track.detections[-1].bbox[2] - track.detections[-1].bbox[0]
        min_width = self.config["cam_resolution"][0] * self.config["min_width_threshold"]
        max_width = self.config["cam_resolution"][0] * self.config["max_width_threshold"]

        if height <= min_height or width <= min_width:
            return False
        
        if height >= max_height or width >= max_width:
            return False

        return True
    
    def update_product_map_with_mhe(self):
        list_product_tracks_id = []
        for product_track in self.product_tracks:
            list_product_tracks_id.append(product_track.track_id)
            # Add new product track to dictionary
            if product_track.track_id not in self.dictionary_product_map_with_mhe:
                self.dictionary_product_map_with_mhe[product_track.track_id] = {}

            # Check if product package is moving, if not moving then do not update dictionary for this product package
            if len(product_track.detections) < 2:
                continue

            if is_not_moving(product_track.detections[-1].bbox, product_track.detections[-2].bbox):
                continue

            # Remove product track that has been ignored
            if product_track.track_id in self.ignore_track_ids and product_track.track_id in self.dictionary_product_map_with_mhe:
                del self.dictionary_product_map_with_mhe[product_track.track_id]

            for MHE_track in self.MHE_tracks:
                if len(MHE_track.detections) < 2:
                    continue

                if len(product_track.detections) < 2:
                    continue

                if is_two_boxs_intersecting(product_track.detections[-1].bbox, MHE_track.detections[-1].bbox):
                    if MHE_track.track_id not in self.dictionary_product_map_with_mhe[product_track.track_id]:
                        self.dictionary_product_map_with_mhe[product_track.track_id][MHE_track.track_id] = 0
                    self.dictionary_product_map_with_mhe[product_track.track_id][MHE_track.track_id] += 1

        # Remove product track that has been removed cause of reaching the max missing frame
        keys_to_delete = [key for key in self.dictionary_product_map_with_mhe if key not in list_product_tracks_id]
        for key in keys_to_delete:
            del self.dictionary_product_map_with_mhe[key]
        
    def is_product_package_map_with_this_mhe(self, product_track: Track, MHE_track: Track) -> bool:
        max_frame = 0
        for key, val in self.dictionary_product_map_with_mhe[product_track.track_id].items():
            if val > max_frame:
                max_frame = val
        
        if self.dictionary_product_map_with_mhe[product_track.track_id].get(MHE_track.track_id, 0) == max_frame:
            return True

        return False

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
    
    def get_custom_number_frame_moving_line(self, track: Track, number_frame=8):
        detections = track.detections[-number_frame:]
        return LineString([get_box_center_bottom(detections[0].bbox), get_box_center_bottom(detections[-1].bbox)])

    def confidence_calculating(self, mhe_track: Track, product_track: Track, mhe_moving_line: LineString, product_moving_line: LineString, distance_y: float, height_threshold: float) -> float:
        """
        Calculate the confidence score for the event based on the MHE and Product Package tracks.

        Args:
            mhe_track (Track): MHE track object.
            product_track (Track): Product Package track object.
            mhe_moving_line (LineString): Line representing the movement of the MHE.
            product_moving_line (LineString): Line representing the movement of the Product Package.
            distance_y (float): Vertical distance between the MHE and the Product Package.
            height_threshold (float): Minimum vertical distance required to start contributing confidence.

        Returns:
            float: Confidence score for the event.
        """
        # Confidence weights
        alpha = self.config["event_confidence_alpha"] #0.2
        beta = self.config["event_confidence_beta"] #0.3
        gamma = self.config["event_confidence_gamma"] #0.3
        delta = self.config["event_confidence_delta"] #0.2

        # MHE confidence
        mhe_confidence = np.mean(mhe_track.confidence_list)

        # Product confidence
        product_confidence = np.mean(product_track.confidence_list)

        # Angle between the movement vectors
        theta = direction_two_lines(mhe_moving_line, product_moving_line)

        # Confidence based on vertical distance
        R_y = min(1, distance_y / height_threshold - 1 )

        # Event confidence score
        event_confidence = alpha * mhe_confidence + beta * product_confidence + gamma * R_y + delta * (1 - theta / 180)

        logger.info(f"Cam id: {self.cam_id} - MHE track id: {mhe_track.track_id} - Product track id: {product_track.track_id} - MHE confidence: {mhe_confidence} - Product confidence: {product_confidence} - R_y: {R_y} - Theta: {(1 - theta / 180)} - Event confidence: {event_confidence}")

        return event_confidence

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        """
        Event conditions:
        - MHE and product package intersect
        - MHE moves at least half the horizontal width of the product package
        - Product package moves vertically at least half the vertical width of the product package
        - Product package moves horizontally at least half the horizontal width of the product package
        - The angle created by the movement vectors of the product package and MHE is not more than self.config["degrees_threshold"] (default 75 degrees)
        - The vertical distance between the product package and MHE is greater than self.config["base_y_distance"] * product_height (default 1 times the height of the product package)
        """
        event_detections = []
        event_confs = []
        for MHE_track in self.MHE_tracks:

            if not self.basic_check_track(MHE_track, frame_id):
                continue
            
            MHE_current_bbox = MHE_track.detections[-1].bbox
            MHE_moving_line = self.get_custom_number_frame_moving_line(MHE_track)

            for product_track in self.product_tracks:
                
                if not self.basic_check_track(product_track, frame_id):
                    continue
                
                product_current_bbox = product_track.detections[-1].bbox

                if is_two_boxs_intersecting(MHE_current_bbox, product_current_bbox):
                    if not self.is_product_package_map_with_this_mhe(product_track, MHE_track):
                        continue

                    product_moving_line = self.get_custom_number_frame_moving_line(product_track)
                    
                    direction_degrees_1 = direction_two_lines(MHE_moving_line, product_moving_line)

                    #video_url = product_track.detections[-1].video_url
                    if cfg.deploy_env not in ["PRODUCTION"]:
                        logger.info(f"Cam id: {self.cam_id} - MHE track id: {MHE_track.track_id} - Product track id: {product_track.track_id} - Direction degrees 1: {direction_degrees_1}")

                    if direction_degrees_1 > self.config["degrees_threshold"]:
                        continue

                    product_height = product_current_bbox[3] - product_current_bbox[1]

                    product_width = product_current_bbox[2] - product_current_bbox[0]

                    mhe_width = MHE_current_bbox[2] - MHE_current_bbox[0]

                    mhe_height = MHE_current_bbox[3] - MHE_current_bbox[1]

                    # kiểm tra tương quan giữa product package và MHE

                    if product_height < mhe_height * 0.2:
                        continue

                    last_fifty_frames_mhe = MHE_track.detections[-50:]
                    last_fifty_frames_product = product_track.detections[-50:]

                    max_moved_distance_mhe = 0
                    # max_moved_distance_product = 0
                    
                    max_moved_x_distance_product = 0
                    # max_moved_y_distance_product = 0

                    for i in range(0, len(last_fifty_frames_mhe) - 1):
                        for j in range(i + 1, len(last_fifty_frames_mhe)):
                            distance = compute_distance(
                                get_center_point(last_fifty_frames_mhe[i].bbox),
                                get_center_point(last_fifty_frames_mhe[j].bbox),
                            )
                            if distance > max_moved_distance_mhe:
                                max_moved_distance_mhe = distance

                    for i in range(0, len(last_fifty_frames_product) - 1):
                        for j in range(i + 1, len(last_fifty_frames_product)):
                            # distance = compute_distance(
                            #     get_center_point(last_fifty_frames_product[i].bbox),
                            #     get_center_point(last_fifty_frames_product[j].bbox),
                            # )

                            # y_distance = abs(last_fifty_frames_product[i].bbox[3] - last_fifty_frames_product[j].bbox[3])
                            x_distance = abs(last_fifty_frames_product[i].bbox[2] - last_fifty_frames_product[j].bbox[2])

                            if x_distance > max_moved_x_distance_product:
                                max_moved_x_distance_product = x_distance

                            # if y_distance > max_moved_y_distance_product:
                            #     max_moved_y_distance_product = y_distance

                            # if distance > max_moved_distance_product:
                            #     max_moved_distance_product = distance
                    
                    prd_move_threshold = self.config["prd_move_threshold"]
                    if cfg.deploy_env not in ["PRODUCTION"]:
                        logger.info(f"Cam id: {self.cam_id} - MHE track id: {MHE_track.track_id} - Product track id: {product_track.track_id} - Max moved distance MHE: {max_moved_distance_mhe} - MHE move threshold: {prd_move_threshold * product_width} - Max moved x distance product: {max_moved_x_distance_product} - Move x product threshold: {prd_move_threshold * product_width}")

                    if max_moved_distance_mhe >= self.config["prd_move_threshold"] * product_width and max_moved_x_distance_product >= self.config["prd_move_threshold"] * product_width:
                        y_aixs_line = LineString([(0, 0), (0, 1)])

                        MHE_moving_axis = self.get_custom_number_frame_moving_line(MHE_track, 2)
                        product_moving_axis = self.get_custom_number_frame_moving_line(product_track, 2)
                        
                        direction_mhe = direction_two_lines(y_aixs_line, MHE_moving_axis)
                        direction_product = direction_two_lines(y_aixs_line, product_moving_axis)
                        
                        if cfg.deploy_env not in ["PRODUCTION"]:
                            logger.info(f"Direction MHE: {direction_mhe} - Direction product: {direction_product}")

                        product_height = product_current_bbox[3] - product_current_bbox[1]

                        if direction_mhe > 135 or direction_product > 135 or direction_mhe < 45 or direction_product < 45:
                            height_threshold = self.config["increased_y_distance"] * product_height
                        else:
                            height_threshold = self.config["base_y_distance"] * product_height

                        distance_y = MHE_current_bbox[3] - product_current_bbox[3]

                        if cfg.deploy_env not in ["PRODUCTION"]:
                            logger.info(f"Cam id: {self.cam_id} - MHE track id: {MHE_track.track_id} - Product track id: {product_track.track_id} - Distance y: {distance_y} - Height threshold: {height_threshold}")

                        if distance_y > height_threshold:
                            validate_third_party = None
                            try:
                                MHE_last_five_bbox = [det.to_dict() for det in MHE_track.detections[-5:]]
                                product_last_five_bbox = [det.to_dict() for det in product_track.detections[-5:]]
                                feature_dict = {"MHE": MHE_last_five_bbox, "Product": product_last_five_bbox}
                                checking_url = cfg.mhe10_postprocess_event_checking_url
                                response = requests.post(checking_url, json=feature_dict)
                                if response.status_code == 200:
                                    prediction = response.json()["prediction"]
                                    if prediction:
                                        logger.info(f"Validate event by MHE10 postprocess return True")
                                        validate_third_party = True
                                    else:
                                        logger.info(f"Validate event by MHE10 postprocess return False")
                                        validate_third_party = False
                                else:
                                    logger.info(f"Erorr when validate event by MHE10 postprocess")
                            except Exception as e:
                                logger.info(f"Error when validate event by MHE10 postprocess: {e}")

                            if validate_third_party is None or validate_third_party: # If catch exception or validate by MHE10 postprocess return True then raise event
                                merge = self.merge_box_two_track(MHE_track.detections[-3:], product_track.detections[-3:])
                                event_detections.append(merge)

                                event_confidence = self.confidence_calculating(MHE_track, product_track, MHE_moving_line, product_moving_line, distance_y, height_threshold)

                                event_confs.append(event_confidence)

                                logger.info(f"Event detected in cam {self.cam_id} at frame {frame_id}")
                                logger.info(f"Video url: {product_track.detections[-1].video_url}")
                                self.ignore_track_ids.append(product_track.track_id)
                                self.ignore_track_ids.append(MHE_track.track_id)
                                product_track.confidence_list.clear()
                                MHE_track.confidence_list.clear()

        return event_detections, event_confs, frame
    