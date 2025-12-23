import json
import numpy as np
import time
import supervision as sv
from loguru import logger
from collections import defaultdict
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.ppe04.detection import Detection
from cloud_app.internal.controller.ppe04.track import Track

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]
    
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.person_tracks = []
        self.forklift_tracks = []
        self.tracked_objects = []
        self.ignore_track_ids: list[int] = []
        self.warned_track_ids: list[int] = []
        self.tracker = sv.ByteTrack()
        
        self._helmet_streak = defaultdict(int)
        self._clothing_streak = defaultdict(int) 
        self._combined_streak = defaultdict(int)  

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

    def calculate_confident_score_helmet(self, track):
        scores = []
        for det in track.detections[-50:]:
            person_conf = det.confidence
            not_helmet = 1 - det.get_helmet_score()
            scores.append(person_conf * not_helmet)
        return sum(scores) / len(scores) if scores else 0.0

    def calculate_confident_score_clothing(self, track):
        scores = []
        for det in track.detections[-50:]:
            person_conf = det.confidence
            vest_score = det.get_safety_vest_score()
            coverall_score = det.get_coverall_score()
            not_clothing = (1 - vest_score) * (1 - coverall_score)
            scores.append(person_conf * not_clothing)
        return sum(scores) / len(scores) if scores else 0.0

    def calculate_confident_score_combined(self, track):
        scores = []
        for det in track.detections[-50:]:
            person_conf = det.confidence
            not_helmet = 1 - det.get_helmet_score()
            vest_score = det.get_safety_vest_score()
            coverall_score = det.get_coverall_score()
            not_clothing = (1 - vest_score) * (1 - coverall_score)
            total_violation = not_helmet * not_clothing
            scores.append(person_conf * total_violation)
        return sum(scores) / len(scores) if scores else 0.0

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_types = []
        
        self.person_tracks: list[Track] = []
        for track_obj in self.tracked_objects:
            if (
                track_obj.track_id in self.ignore_track_ids
                or track_obj.detections[-1].confidence < 0.5
            ):
                continue
            det = track_obj.detections[-1]
            if getattr(det, "frame_id", frame_id) != frame_id:
                logger.debug(
                    f"[SKIP] Track {track_obj.track_id}: det.frame_id={getattr(det, 'frame_id', None)} "
                    f"≠ current frame_id={frame_id}"
                )
                continue
            if track_obj.class_name in self.config["target_class"]:
                self.person_tracks.append(track_obj)

        event_detections = []
        event_confs = []
        threshold = self.config["threshold"]
        violent_count = self.config["violent_count"] 
        for person_track in self.person_tracks:
            if (
                person_track.track_id in self.ignore_track_ids
                or person_track.track_id in self.warned_track_ids
                or person_track.already_warning
            ):
                continue

            nh = person_track.check_not_wearing_helmet(frame_id=frame_id, threshold=threshold)
            nv = person_track.check_not_wearing_safety_vest(frame_id=frame_id, threshold=threshold)
            nc = person_track.check_not_wearing_coverall(frame_id=frame_id, threshold=threshold)


            helmet_violation = (nh is True)
            clothing_violation = (nv is True) and (nc is True)
            combined_violation = helmet_violation and clothing_violation

            if combined_violation:
                self._combined_streak[person_track.track_id] += 1
                self._helmet_streak[person_track.track_id] = 0
                self._clothing_streak[person_track.track_id] = 0

                if self._combined_streak[person_track.track_id] >= violent_count:
                    person_track.already_warning = True
                    self.warned_track_ids.append(person_track.track_id)
                    
                    num_to_update = min(50, len(person_track.detections))
                    for i in range(1, num_to_update + 1):
                        person_track.detections[-i].params = {"subType":"NO HARDHAT & VEST/COVERALL"}
                        
                    last_det = person_track.detections[-1]
                    logger.debug(
                        f"[EVENT DETECTED] frame_id={frame_id} | track_id={person_track.track_id} | "
                        f"type=NO HARDHAT & VEST/COVERALL | conf={last_det.confidence:.3f} | "
                        f"bbox={getattr(last_det, 'bbox', None)} | "
                        f"params={getattr(last_det, 'params', None)}"
                    )
                    event_detections.append(person_track.detections[-50:])
                    event_confs.append(self.calculate_confident_score_combined(person_track))
                    event_types.append("NO HARDHAT & VEST/COVERALL")
                    self.ignore_track_ids.append(person_track.track_id)
                    self._combined_streak[person_track.track_id] = 0

            elif helmet_violation:
                self._helmet_streak[person_track.track_id] += 1
                self._clothing_streak[person_track.track_id] = 0

                if self._helmet_streak[person_track.track_id] >= violent_count:
                    person_track.already_warning = True
                    self.warned_track_ids.append(person_track.track_id)
                    
                    num_to_update = min(50, len(person_track.detections))
                    for i in range(1, num_to_update + 1):
                        person_track.detections[-i].params = {"subType":"NO HARDHAT"}
                        
                    last_det = person_track.detections[-1]
                    logger.debug(
                        f"[EVENT DETECTED] frame_id={frame_id} | track_id={person_track.track_id} | "
                        f"type=NO HARDHAT | conf={last_det.confidence:.3f} | "
                        f"bbox={getattr(last_det, 'bbox', None)} | "
                        f"params={getattr(last_det, 'params', None)}"
                    )
                    event_detections.append(person_track.detections[-50:])
                    event_confs.append(self.calculate_confident_score_helmet(person_track))
                    event_types.append("NO HARDHAT")
                    self.ignore_track_ids.append(person_track.track_id)
                    self._helmet_streak[person_track.track_id] = 0

            elif clothing_violation:
                self._clothing_streak[person_track.track_id] += 1
                self._helmet_streak[person_track.track_id] = 0

                if self._clothing_streak[person_track.track_id] >= violent_count:
                    person_track.already_warning = True
                    self.warned_track_ids.append(person_track.track_id)
                    
                    num_to_update = min(50, len(person_track.detections))
                    for i in range(1, num_to_update + 1):
                        person_track.detections[-i].params = {"subType":"NO VEST/COVERALL"}
                        
                    last_det = person_track.detections[-1]
                    logger.debug(
                        f"[EVENT DETECTED] frame_id={frame_id} | track_id={person_track.track_id} | "
                        f"type=NO VEST/COVERALL | conf={last_det.confidence:.3f} | "
                        f"bbox={getattr(last_det, 'bbox', None)} | "
                        f"params={getattr(last_det, 'params', None)}"
                    )
                    event_detections.append(person_track.detections[-50:])
                    event_confs.append(self.calculate_confident_score_clothing(person_track))
                    event_types.append("NO VEST/COVERALL")
                    self.ignore_track_ids.append(person_track.track_id)
                    self._clothing_streak[person_track.track_id] = 0
                    

        return event_detections, event_confs, event_types, frame