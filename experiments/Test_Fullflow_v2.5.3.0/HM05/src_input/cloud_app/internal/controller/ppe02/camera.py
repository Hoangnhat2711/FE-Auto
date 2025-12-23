from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.ppe02.detection import Detection
from cloud_app.internal.controller.ppe02.track import Track
from cloud_app.common.logs_track import logs_infor, event_logs
from cloud_app.common.config import cfg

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
        if cfg.deploy_env not in ["PRODUCTION"]:
            logs_infor(self, frame_id)
        for track in self.tracked_objects:
            if (
                track.track_id in self.ignore_track_ids
            ):
                continue
            if track.track_id in self.warned_track_ids:
                continue
            if track.already_warning:
                continue
            is_using_safety_shoe = track.check_using_safety_shoe(frame_id=frame_id, threshold=self.config["conf_threshold_classify"])
            if is_using_safety_shoe:
                track.violent_count += 1
                if track.violent_count > self.config["violent_count"]:
                    event_logs(track)
                    track.already_warning = True
                    self.warned_track_ids.append(track.track_id)
                    event_detections.append(track.detections[-50:])

                    #TODO: update event confidence
                    event_confs.append(0.8)

                    self.ignore_track_ids.append(track.track_id)
        return event_detections, event_confs, frame
