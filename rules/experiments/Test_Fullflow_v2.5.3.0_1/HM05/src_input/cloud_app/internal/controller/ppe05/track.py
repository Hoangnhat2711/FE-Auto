from cloud_app.internal.controller.base.track import BaseTrack
from cloud_app.internal.controller.ppe05.detection import Detection
from collections import deque


# from .ai_service import predict_par_onnx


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
        self.not_wearing_shoes = False
        self.not_wearing_shoes_score = 0
        self.confidence_list = deque(maxlen=100)

    def update_detection(self, detection: Detection):
        super().update_detection(detection)

    def add_missed_frame(self, frame_id: int):
        super().add_missed_frame(frame_id)

    def reset_miss(self):
        super().reset_miss()

    def check_not_wearing_shoes(self, frame_id: int, threshold=0.5):
        if not self.detections:
            self.not_wearing_shoes = False
            return None

        last_det = self.detections[-1]
        if frame_id != last_det.frame_id:
            self.wearing_shoes = False
            return None

        self.shoes_score = last_det.get_shoes_score()
        self.not_wearing_shoes = self.shoes_score < threshold
        return self.not_wearing_shoes

    @staticmethod
    def create(detection: Detection, track_id: int, frame_id: int):
        return Track(
            class_id=detection.class_id,
            class_name=detection.class_name,
            track_id=track_id,
            detections=[detection],
        )