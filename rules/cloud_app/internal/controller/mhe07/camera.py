from loguru import logger

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.mhe07.detection import Detection
from cloud_app.internal.controller.mhe07.track import Track
from cloud_app.internal.pkg.position import is_moving
from cloud_app.internal.controller.mhe07.utils.uts_geometry import (
    check_point_in_polygon,
)
import numpy as np


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)

    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        video_url: str = None,
        DetectionType=Detection,
        TrackType=Track,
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

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []
        for track in self.tracked_objects:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < 0.5
            ):
                continue
            if len(track.detections) >= 2:
                if not is_moving(
                    track.detections[-1].bbox, track.detections[-2].bbox
                ):
                    track.violent_count += 1
                else:
                    track.violent_count = 0
            if track.violent_count > self.config["violent_count"]:
                x1, _, x2, y2 = track.detections[-1].bbox
                last_foot_position = ((x1 + x2) / 2, y2)
                zones = self.config["zones"]
                if check_point_in_polygon(
                    np.array(last_foot_position), np.array(zones + [zones[0]])
                ):
                    logger.info(f"{track.track_id} is violent")
                    event_detections.extend(track.detections)
                    
                    #TODO: update event confidence
                    event_confs.extend(0.8)

                    self.tracked_objects.remove(track)
                    self.ignore_track_ids.append(track.track_id)
        return event_detections, event_confs, frame
