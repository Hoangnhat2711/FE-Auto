from typing import Union

import cv2
import numpy as np
from shapely.geometry import LineString

from cloud_app.internal.controller.base.track import BaseTrack
from cloud_app.internal.controller.oth02.detection import Detection
from cloud_app.internal.pkg.box import get_intersect_box, get_box_area
from cloud_app.internal.pkg.point import get_center_point
from cloud_app.internal.pkg.box import get_box_ycenter
from cloud_app.internal.pkg.position import is_moving

class Track(BaseTrack):
    def __init__(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        detections: list[Detection] = [],
    ):
        super().__init__(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
        )
        self.detections = detections
        self.using_alcohol_tool = False

    def check_using_alcohol_test_machine(
        self,
        frame_id: int,
        alcohol_test_tools: list[Detection],
        iou_threshold=0.3,
    ):
        """

        Args:
            frame_id (int): [description]
            alcohol_test_tools (list[Detection]):
            iou_threshold (float, optional): threshold for iou to check if person is using alcohol test machine. Defaults to 0.5.
        """
        if self.detections[-1].frame_id != frame_id:
            return None
        for alcohol_detection in alcohol_test_tools:
            alcohol_box = alcohol_detection.bbox
            intersect_box = get_intersect_box(
                self.detections[-1].bbox, alcohol_box
            )
            if (
                get_box_area(intersect_box) / get_box_area(alcohol_box)
                > iou_threshold
            ):
                self.using_alcohol_tool = True
                return None

    def is_come_in(
        self,
        frame_id: int
    ):
        if len(self.detections) > 2:
            if get_box_ycenter(self.detections[0].bbox) < get_box_ycenter(self.detections[-1].bbox) + 10:
                return True
        return False
    
    def is_stop(
        self,
        n_frame_stop: int
    ):  
        frame_stop = 0
        for idx, det in enumerate(self.detections[1:]):
            if not is_moving(
                det.bbox, self.detections[-1].bbox, distance_threshold = 0.2
            ):
                frame_stop += 1
            else:
                if frame_stop >= n_frame_stop:
                    return True
                frame_stop = 0
        
        if frame_stop >= n_frame_stop:
            return True

        return False


    @staticmethod
    def create(detection: Detection, track_id: int, frame_id: int):
        return Track(
            class_id=detection.class_id,
            class_name=detection.class_name,
            track_id=track_id,
            detections=[detection],
        )
