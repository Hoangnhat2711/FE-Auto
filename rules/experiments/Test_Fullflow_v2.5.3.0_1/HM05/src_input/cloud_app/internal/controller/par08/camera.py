import supervision as sv
from loguru import logger
from cloud_app.common.uts_warehouse import is_forklift_vehicle, is_person
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.par08.detection import Detection
from cloud_app.internal.controller.par08.track import Track


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.person_tracks = []
        self.tracked_objects = []
        self.ignore_track_ids: list[int]
        self.tracker = sv.ByteTrack()
        self.model = self.config["model"]
        self.person_height = self.config["person_height"]
        self.threshold_height = self.config["threshold_height"]
        self.minimum_length = self.config["minimum_length"]
        self.violent_count = self.config["violent_count"]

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
            video_url=video_url,
            TrackType=TrackType,
            DetectionType=DetectionType,
            frame=frame,
            testing=testing,
        )

    def calculate_confident_score(self, track):
        scores = []
        # for det in track.detections[-50:]:
        #     person = det.confidence
        #     phone = det.get_phone_score()
        #     scores.append(person*phone)
        return 0.8

    def is_climbing(self, track: Track):
        a, b, c = self.model 
        x, y, w, real_h = track.detections[-1].bbox
        x_center, y_bottom = x, y + real_h//2
        precit_height = a * x_center + b * y_bottom + c

        height_per_px = self.person_height / precit_height
        residual = real_h - precit_height
        pred_height_cm = residual * height_per_px

        if pred_height_cm > precit_height:
            logger.warning(f"Predicted height {pred_height_cm} cm is larger than predicted height {precit_height} cm")
            logger.warning(f"Track ID: {track.track_id}, BBox: {track.detections[-1].bbox}")
            track.n_frame_climbing += 1
        if track.max_height < pred_height_cm:
            track.max_height = pred_height_cm
            
    def event_checking(self, frame_id: int, frame=None) -> tuple:
        self.person_tracks: list[Track] = []

        for track_obj in self.tracked_objects:
            if (
                track_obj.track_id in self.ignore_track_ids
                or track_obj.detections[-1].confidence < 0.5
            ):
                continue

            if is_person(track_obj.class_name):
                self.person_tracks.append(track_obj)

        event_detections = []
        event_confs = []
        
        
        for person_track in self.person_tracks:
            if (
                person_track.track_id in self.ignore_track_ids
            ):
                continue
            
            if person_track.detections[-1].frame_id != frame_id:
                continue

            self.is_climbing(person_track)
            if (
                person_track.n_frame_climbing > self.violent_count
                and len(person_track.detections) > self.minimum_length 
                and person_track.max_height > self.threshold_height
            ):
                event_detections.extend(person_track.detections[-30:])
                event_confs.append(self.calculate_confident_score(person_track))
                self.ignore_track_ids.append(person_track.track_id)
        return event_detections, event_confs, frame