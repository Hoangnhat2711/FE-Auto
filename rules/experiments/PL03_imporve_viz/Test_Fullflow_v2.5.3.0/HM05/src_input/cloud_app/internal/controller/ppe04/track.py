from collections import deque
from cloud_app.internal.controller.base.track import BaseTrack
from cloud_app.internal.controller.ppe04.detection import Detection


class Track(BaseTrack):
    def __init__(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        detections: list[Detection] = [],
        violent_count: int = 0,
    ):
        super().__init__(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
            detections=detections,
            violent_count=violent_count,
        )
        self.not_wearing_helmet: bool = False
        self.not_wearing_safety_vest: bool = False
        self.not_wearing_coverall: bool = False

        self.not_wearing_helmet_score: float = 0.0
        self.not_wearing_safety_vest_score: float = 0.0
        self.not_wearing_coverall_score: float = 0.0

        self.confidence_list = deque(maxlen=100)

    def update_detection(self, detection: Detection):
        super().update_detection(detection)

    def add_missed_frame(self, frame_id: int):
        super().add_missed_frame(frame_id)

    def reset_miss(self):
        super().reset_miss()

    def check_not_wearing_helmet(self, frame_id: int, threshold=0.3):
        if not self.detections:
            self.not_wearing_helmet = False
            return None

        last_det = self.detections[-1]
        if frame_id != last_det.frame_id:
            self.wearing_helmet = False
            return None

        self.helmet_score = last_det.get_helmet_score()
        self.not_wearing_helmet = self.helmet_score < threshold
        return self.not_wearing_helmet
    def check_not_wearing_safety_vest(self, frame_id: int, threshold=0.3):
        if not self.detections:
            self.not_wearing_safety_vest = False
            return None

        last_det = self.detections[-1]
        if frame_id != last_det.frame_id:
            self.wearing_safety_vest = False
            return None

        self.safety_vest_score = last_det.get_safety_vest_score()
        self.not_wearing_safety_vest = self.safety_vest_score < threshold
        return self.not_wearing_safety_vest

    def check_not_wearing_coverall(self, frame_id: int, threshold=0.3):
        if not self.detections:
            self.not_wearing_coverall = False
            return None

        last_det = self.detections[-1]
        if frame_id != last_det.frame_id:
            self.wearing_coverall = False
            return None

        self.coverall_score = last_det.get_coverall_score()
        self.not_wearing_coverall = self.coverall_score < threshold
        return self.not_wearing_coverall


    @staticmethod
    def create(detection: Detection, track_id: int, frame_id: int):
        return Track(
            class_id=detection.class_id,
            class_name=detection.class_name,
            track_id=track_id,
            detections=[detection],
        )