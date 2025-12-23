from cloud_app.internal.controller.base.track import BaseTrack
from cloud_app.internal.controller.cnt03.detection import Detection

class Track(BaseTrack):
    def __init__(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        detections: list[Detection] = None,
        confidence_list=None,
        appearance: int = 0,
        start_count_frame: int = 0
    ):
        super().__init__(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
            detections=detections,
        )
        self.confidence_list = confidence_list or []
        self.appearance = appearance
        self.start_count_frame = start_count_frame

    def update_detection(self, detection: Detection):
        super().update_detection(detection)

    def add_missed_frame(self, frame_id: int):
        super().add_missed_frame(frame_id)

    def reset_miss(self):
        super().reset_miss()

    def check_door_open(self, threshold=0.5):
        if not self.detections:
            return False
        last_det = self.detections[-1]
        return last_det.door_score() > threshold

    @staticmethod
    def create(detection: Detection, track_id: int, frame_id: int):
        return Track(
            class_id=detection.class_id,
            class_name=detection.class_name,
            track_id=track_id,
            detections=[detection],
        )