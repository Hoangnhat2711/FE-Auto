from loguru import logger

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.tcount.detection import Detection
from cloud_app.internal.controller.tcount.track import Track
import supervision as sv

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        start_line, end_line = config["line"]["start_line"], config["line"]["end_line"]
        self.start_line, self.end_line = sv.Point(x=start_line[0], y=start_line[1]), sv.Point(x=end_line[0], y=end_line[1])
        self.line_zone = sv.LineZone(start=self.start_line, end=self.end_line, triggering_anchors=(sv.Position.CENTER,sv.Position.CENTER))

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
        sv_detections = DetectionType.detections_to_sv_detections(
            detections
        )
        sv_detections = self.tracker.update_with_detections(sv_detections)
        self.line_zone.trigger(sv_detections)
        
    def event_checking(self, *args) -> tuple:
        pass