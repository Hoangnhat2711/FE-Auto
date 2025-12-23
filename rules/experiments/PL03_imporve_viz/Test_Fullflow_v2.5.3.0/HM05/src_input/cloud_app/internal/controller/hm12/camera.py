import supervision as sv
from shapely.geometry import Point, Polygon
from collections import deque
import numpy as np
import cv2
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.hm12.track import Track
from cloud_app.internal.controller.hm12.detection import Detection
from cloud_app.internal.controller.hm12.models.bluelight_engine import BlueLightEngineSVM

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict):
        super().__init__(cam_id, config)
        self.helmet_status = {}  
        self.warned_track_ids = []  
        self.active_persons = set()
        self.missing_frames = {}
        self.tracker = sv.ByteTrack()
        self.light_off_counter = 0
        self._bluelight_engine = None
        self._light_buffers = None
        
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

    def _bluelight_engine_init(self):
        if self._bluelight_engine is None:
            bl_cfg = self.config.get("bluelight", {})
            if bl_cfg.get("model_path"):
                hog_config = bl_cfg.get("hog_config", {}).copy()
                hog_config.update({
                    "visualize": False,      
                    "feature_vector": True   
                })
                
                if "pixels_per_cell" in hog_config and isinstance(hog_config["pixels_per_cell"], list):
                    hog_config["pixels_per_cell"] = tuple(hog_config["pixels_per_cell"])
                if "cells_per_block" in hog_config and isinstance(hog_config["cells_per_block"], list):
                    hog_config["cells_per_block"] = tuple(hog_config["cells_per_block"])
                
                resize = bl_cfg.get("resize", (16, 16))
                if isinstance(resize, list):
                    resize = tuple(resize)
                
                self._bluelight_engine = BlueLightEngineSVM(
                    model_path=bl_cfg["model_path"],
                    hog_config=hog_config,
                    resize=resize,
                    v_bins=bl_cfg.get("v_bins", 8),
                    smooth_win=bl_cfg.get("smooth_win", 5)
                )
                self._bluelight_engine.init_buffers(len(self.config.get("bluelight", {}).get("boxes", [])))
        return self._bluelight_engine
    
    def _is_night(self, frame: np.ndarray) -> bool:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2].mean() < self.config.get("bluelight", {}).get("brightness_thresh", 60)
    
    def _has_blue_helmet(self, frame: np.ndarray, bbox_xyxy) -> bool:
        x1, y1, x2, y2 = bbox_xyxy
        hat_h = int((y2 - y1) * self.config.get("bluelight", {}).get("hat_region_ratio", 0.25))
        if hat_h <= 0:
            return False
        
        roi = frame[max(0, y1): y1 + hat_h, max(0, x1): x2]
        if roi.size == 0:
            return False
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        ranges = [self.config.get("bluelight", {}).get("blue_night", ((24, 7, 89), (111, 83, 182)))] if (self.config.get("bluelight", {}).get("auto_detect_night", True) and self._is_night(frame)) else [self.config.get("bluelight", {}).get("blue_day", ((98, 22, 55), (119, 209, 243)))]
        if not self.config.get("bluelight", {}).get("auto_detect_night", True):
            ranges = [self.config.get("bluelight", {}).get("blue_day", ((98, 22, 55), (119, 209, 243))), self.config.get("bluelight", {}).get("blue_night", ((24, 7, 89), (111, 83, 182)))]
        
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lower, upper in ranges:
            mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))
        
        return (cv2.countNonZero(mask) / mask.size) >= self.config.get("bluelight", {}).get("pixel_ratio_thresh", 0.20)
    
    def process_bluelight(self, frame: np.ndarray) -> list[bool]:
        if not self.config.get("bluelight", {}).get("boxes", []):
            return []
        
        engine = self._bluelight_engine_init()
        if engine is None:
            return [False] * len(self.config.get("bluelight", {}).get("boxes", []))
        
        rois = []
        position_indices = []
        
        for idx, (x1, y1, x2, y2) in enumerate(self.config.get("bluelight", {}).get("boxes", [])):
            roi = frame[y1:y2, x1:x2]
            rois.append(roi)
            position_indices.append(idx)
        
        return engine.predict_with_smoothing(rois, position_indices)
    
    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []
        event_types = []
        
        if frame is not None:
            light_status = self.process_bluelight(frame)
        else:
            light_status = getattr(self, 'light_status', [])
        
        self.light_status = light_status
        
        polygon = self.config.get("polygon")
        any_light_on = any(light_status) if light_status else False
        confirm_frames = self.config.get("light_off_confirm_frames", 60)
        
        if any_light_on:
            self.light_off_counter = 0
        else:
            self.light_off_counter += 1
            
        effective_light_on = any_light_on or (self.light_off_counter < confirm_frames)
        self.effective_light_on = effective_light_on
        
        for track in self.tracked_objects:
            tid = track.track_id
            if tid in self.ignore_track_ids:
                continue 
            if track.class_name.lower() != "person":
                continue
            if len(track.detections) < self.config.get("min_track_length", 30):
                continue  
            if track.detections[-1].confidence < self.config.get("confidence_threshold", 0.7):
                continue
            bbox = track.detections[-1].bbox
            wearing_blue = self._has_blue_helmet(frame, bbox) if frame is not None else False
            
            if wearing_blue:
                self.helmet_status[tid] = self.config.get("helmet_persist_frames", 30)
            else:
                if tid not in self.helmet_status:
                    self.helmet_status[tid] = 0
                else:
                    self.helmet_status[tid] = max(0, self.helmet_status[tid] - 1)
            
            helmet_ok = self.helmet_status.get(tid, 0) > 0
            x1, y1, x2, y2 = bbox
            centroid = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            in_polygon = False
            if polygon is not None:
                in_polygon = Polygon(polygon).contains(Point(centroid))
            warned = tid in self.warned_track_ids
            
            #violation = effective_light_on and in_polygon and not helmet_ok
            violation =  in_polygon
            if violation:
                if not warned:
                    self.warned_track_ids.append(tid)
                    self.ignore_track_ids.append(tid)
                    sub_event_type = self.config["sub_event_type"]
                    num_to_update = min(50, len(track.detections))
                    for i in range(1, num_to_update):
                        track.detections[-i].params = {"subType": sub_event_type}
                    event_detections.append(track.detections[-50:])
                    event_confs.append(track.detections[-1].confidence)
                    
                    event_types.append(sub_event_type)

        return event_detections, event_confs, event_types, frame