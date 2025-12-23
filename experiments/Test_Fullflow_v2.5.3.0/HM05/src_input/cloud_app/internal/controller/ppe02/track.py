from cloud_app.internal.controller.base.track import BaseTrack
from cloud_app.internal.controller.ppe02.detection import Detection


class Track(BaseTrack):
    violent_count = None

    def __init__(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        violent_count: int = -1,
        detections: list[Detection] = None,
    ):
        super().__init__(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
            detections=detections,
            violent_count=violent_count,
        )
        self.safety_shoe = False

    def update_detection(self, detection: Detection):
        super().update_detection(detection)

    def add_missed_frame(self, frame_id):
        super().add_missed_frame(frame_id)

    def reset_miss(self):
        super().reset_miss()

    def check_using_safety_shoe(self, frame_id: int, threshold=0.4):
        if not self.detections:
            self.safety_shoe = False
            return None

        last_det = self.detections[-1]
        if frame_id != last_det.frame_id:
            self.safety_shoe = False
            return None

        shoe_class = last_det.classifier
        shoe_score = last_det.classifier_prob
        if shoe_class != "not_safety_shoes":
            return None
        self.safety_shoe = shoe_score > threshold
        return self.safety_shoe

    @classmethod
    def create(cls,detection: Detection, track_id: int, frame_id: int):
        return cls(
            class_id=detection.class_id,
            class_name=detection.class_name,
            track_id=track_id,
            detections=[detection],
        )
