from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.hm09.detection import Detection
from cloud_app.internal.controller.hm09.track import Track
from cloud_app.internal.pkg.box import get_box_center
from cloud_app.internal.pkg.point import compute_distance
import supervision as sv
from loguru import logger
import numpy as np

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.active_vehicles = {}
        self.warned_track_ids = []
        self.tracker = sv.ByteTrack()

    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        video_url: str = None,
        DetectionType=Detection,
        TrackType=Track,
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

    def calculate_motion(self, positions, window_size=5):
        if len(positions) < window_size:
            return 0.0
        recent_positions = positions[-(window_size):]
        total_distance = 0
        for i in range(1, len(recent_positions)):
            total_distance += compute_distance(recent_positions[i - 1], recent_positions[i])
        return total_distance / (len(recent_positions) - 1) if len(recent_positions) > 1 else 0.0

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []
        event_types = []
        
        try:
            logger.info(f"[{self.cam_id}] Event checking for {len(self.tracked_objects)} tracked objects.")
        except Exception as e:
            logger.warning(f"[{self.cam_id}] Failed to log tracked objects count: {e}")

        for track in self.tracked_objects:
            if track.track_id in self.ignore_track_ids or track.track_id in self.warned_track_ids:
                continue

            if len(track.detections) == 0 or \
               track.detections[-1].confidence < self.config.get("confidence_threshold", 0.5) or \
               track.class_name not in self.config.get("target_class"):
                continue
            
            det = track.detections[-1]
            if getattr(det, "frame_id", frame_id) != frame_id:
                logger.debug(
                    f"[SKIP] track_id={track.track_id} det.frame_id="
                    f"{getattr(det, 'frame_id', None)} != current={frame_id}"
                )
                continue
            box = track.detections[-1].bbox
            center = get_box_center(box)
            track_id = track.track_id
            
            if track_id not in self.active_vehicles:
                self.active_vehicles[track_id] = { "positions": [center], "status": "new" }
                continue 
                
            vehicle_data = self.active_vehicles[track_id]
            vehicle_data["positions"].append(center)
            
            current_status = vehicle_data["status"]
            
            min_frames = self.config.get("min_frames_for_activity", 10)
            if len(vehicle_data["positions"]) < min_frames:
                try:
                    logger.info(f"[{self.cam_id}] Track {track_id} has only {len(vehicle_data['positions'])}/{min_frames} frames, less than min_frames_for_activity.")
                except Exception as e:
                    logger.warning(f"[{self.cam_id}] Failed to log frame count for track {track_id}: {e}")
                continue

            motion = self.calculate_motion(vehicle_data["positions"])
            motion_threshold = self.config.get("motion_threshold", 5.0)
            
            try:
                logger.info(f"[{self.cam_id}] Track {track_id} has motion: {motion:.2f}, threshold: {motion_threshold}")
            except Exception as e:
                logger.warning(f"[{self.cam_id}] Failed to log motion for track {track_id}: {e}")
            
            if current_status == "new":
                if motion > motion_threshold:
                    
                    recent_detections = track.detections[-50:]
                    
                    if len(recent_detections) >= 2:
                        iou_not_moved_threshold = self.config["iou_threshold"]
                        
                        box_current = np.array(recent_detections[-1].bbox).reshape(1, -1)
                        box_past = np.array(recent_detections[0].bbox).reshape(1, -1)
                        
                        iou = sv.box_iou_batch(box_current, box_past)[0][0]
                        
                        if iou < iou_not_moved_threshold:
                            vehicle_data["status"] = "moving"
                            logger.info(f"Track {track_id} of cam {self.cam_id} started moving -> CREATE EVENT (Motion: {motion:.2f}, IOU: {iou:.2f})")
                            
                            self.warned_track_ids.append(track_id)
                            self.ignore_track_ids.append(track_id)
                            
                            sub_event_type = self.config.get("sub_event_type", "")
                            num_to_update = min(50, len(track.detections))
                            for i in range(1, num_to_update + 1):
                                track.detections[-i].params = {"subType": sub_event_type}
                             
                            event_detections.append(track.detections[-50:])
                            event_confs.append(track.detections[-1].confidence)
                            event_types.append(sub_event_type)

        return event_detections, event_confs, event_types, frame