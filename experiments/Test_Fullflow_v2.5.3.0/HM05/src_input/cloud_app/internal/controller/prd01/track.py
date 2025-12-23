from shapely.geometry import Point, LineString
from collections import deque
from cloud_app.internal.controller.base.track import BaseTrack
from cloud_app.internal.controller.prd01.detection import Detection

class Track(BaseTrack):
    def __init__(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        detections: list[Detection] = [],
        violent_count: int = 0
    ):
        super().__init__(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
            detections=detections,
            violent_count=violent_count
        )
        self.already_warning = False
        self.confidence_list = deque(maxlen=100)

    def update_detection(self, detection: Detection):
        super().update_detection(detection)

    def add_missed_frame(self, frame_id: int):
        super().add_missed_frame(frame_id)

    def reset_miss(self):
        super().reset_miss()

    def check_box_fall(
        self,
        left_edge: LineString,
        right_edge: LineString,
        edge_threshold: float,
        is_bbox_handled_fn
    ) -> bool:
        if not self.detections:
            return False

        bbox = self.detections[-1].bbox
        bottom_center = Point((bbox[0] + bbox[2]) / 2, bbox[3])

        if (
            left_edge.distance(bottom_center) <= edge_threshold
            or right_edge.distance(bottom_center) <= edge_threshold
        ) and not is_bbox_handled_fn(bbox):
            return True
        return False

    @staticmethod
    def create(detection: Detection, track_id: int, frame_id: int):
        return Track(
            track_id=track_id,
            class_id=detection.class_id,
            class_name=detection.class_name,
            detections=[detection]
        )
