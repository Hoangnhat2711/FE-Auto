import supervision as sv
from shapely.geometry import LineString, Point, Polygon
import time
import json 
import cv2
import numpy as np
from collections import defaultdict
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.prd03.track import Track
from cloud_app.internal.controller.prd03.detection import Detection
from cloud_app.internal.pkg.utils_geometry import iou


class Camera(BaseCamera):
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.box_status = {}
        self.handled_bboxes = []
        self.lst_count_time_box = {}
        self.frame_fall = None
        self.out_side_ids = defaultdict(int)
        
    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        TrackType=Track,
        DetectionType=Detection,
        video_url: str = None,
        frame=None,  
        testing=False,
    ):
        return super().update_tracks(
            detections=detections,
            frame_id=frame_id,
            video_url=video_url,
            TrackType=TrackType,
            DetectionType=DetectionType,
            frame=frame,
            testing=testing,
        )

    def get_box_bottom_center(self, bbox):
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        bottom_y = y2
        return (center_x, bottom_y)

    def is_bbox_handled(self, new_bbox):
        for old_bbox in self.handled_bboxes:
            if iou(old_bbox, new_bbox) >= self.config.get("iou_threshold", 0.75):
                return True
        return False

    def event_checking(self, frame_id: int, frame=None):
        coords = self.config["conveyor_polygon"]
        left_edge = LineString([coords[0], coords[1]])   # P1 → P2
        right_edge = LineString([coords[3], coords[2]]) 
        event_detections = []
        event_conf = []
        lst_id = []
        for track in self.tracked_objects:
            lst_id.append(track.track_id)
            if self.frame_fall is not None and frame_id - self.frame_fall <= self.config["frame_distance_threshold"]:
                if track.track_id in list(self.out_side_ids.keys()) and self.out_side_ids[track.track_id] - self.frame_fall <= self.config["frame_distance_threshold"]:
                    self.lst_count_time_box[track.track_id] = {
                        "status": "bottom_crossed_edge",
                        "fall_time": int(time.time()),
                        "fall_time_frame": frame_id,
                        "detections": track.detections[-5:] if len(track.detections) >= 5 else [track.detections[-1]],
                        "picked_up": 0
                    }
            if track.track_id in list(self.lst_count_time_box.keys()):
                self.lst_count_time_box[track.track_id]["detections"].append(track.detections[-1])
            if hasattr(self, "ignore_track_ids") and track.track_id in self.ignore_track_ids:
                continue
            if track.class_name not in self.config["target_class"]:
                continue
            if track.detections[-1].confidence < self.config["confidence_threshold"]:
                continue

            detection = track.detections[-1]
            bbox = detection.bbox
            x1, y1, x2, y2 = bbox
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            tid = track.track_id
            if tid not in self.out_side_ids and self.is_box_inside_polygon(x1,y1,x2,y2,self.config["outside"]):
                self.out_side_ids[tid] = frame_id
            bottom_center = Point(self.get_box_bottom_center(bbox))
            dist_left = left_edge.distance(bottom_center)
            dist_right = right_edge.distance(bottom_center)

            if (dist_left <= self.config["edge_threshold"] or dist_right <= self.config["edge_threshold"]) and not self.is_bbox_handled(bbox):
                self.handled_bboxes.append(bbox)
                self.frame_fall = frame_id
        if self.frame_fall is not None and frame_id - self.frame_fall > 300:  
            self.frame_fall = None
        data_info = []
        #logger.info("lst count", self.lst_count_time_box.keys())
        for k, v in self.lst_count_time_box.items():
            if k not in lst_id:
                #print("FOUND")
                self.lst_count_time_box[k]["picked_up"] += 1
            if self.lst_count_time_box[k]["picked_up"] >= 3:
                #print("FOUND real")
                event_detections.extend(v["detections"])
                event_conf.append(0.8)
            conveyor_id = v["detections"][-1].extra_information.get("conveyorId", "Unknown")
            data = int(time.time())
            details = (
                f"Conveyor ID: [{conveyor_id}], "
                f"Opening time: [{v['fall_time']}], "
                f"Closing time: [{data}], "
                f"Number of boxes: [1]"
            )
            params = {
                "conveyorId": conveyor_id,
                "openingTime": v['fall_time'],
                "closingTime": data,
                "numberOfBoxes": 1
            }

            data_info.append({
                "detectionRuleCode": "PRD03",
                "details": details,
                "params": json.dumps(params)
            })
        return event_detections, event_conf, frame, data_info
    
   
    def is_box_inside_polygon(self, x1, y1, x2, y2, polygon):
        x = (x1+x2)//2
        y = (y1+y2)//2
        result = cv2.pointPolygonTest(np.array(polygon, np.int32), (x, y), False)
        return result >= 0  # Returns True if inside or on the edge
