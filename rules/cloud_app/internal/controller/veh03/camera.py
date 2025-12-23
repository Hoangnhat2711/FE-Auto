from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.veh03.detection import Detection
from cloud_app.internal.controller.veh03.track import Track
import time
from cloud_app.common.logs_track import logs_infor, event_logs
from cloud_app.common.config import cfg
from collections import defaultdict

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.count_frame = -1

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
        self.count_frame += 1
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
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < 0.5
            ):
                continue

            # [NOTICE] after change deepstream models or change classname -> need to update target_class in config
            if track.class_name not in self.config["target_class"]:
                continue
            else:
                if len(track.detections) < 2:
                    continue

            timestamp_begin = int(track.detections[0].extra_information["startTime"]) + int(track.detections[0].frame_id / 25)
            timestamp_end = int(track.detections[-1].extra_information["startTime"]) + int(track.detections[-1].frame_id / 25)

            track_time = (timestamp_end - timestamp_begin)

            # check detect_time > 1h
            if track_time >= self.config["limit_time"]:
                event_logs(track)
                
                events_by_video = defaultdict(list)
                tmp_event_detection = []
                for event in track.detections:
                    events_by_video[event.video_url].append(event)

                for _, event in events_by_video.items():
                    if len(event) > 1:
                        tmp_event_detection.append(event[0])
                    tmp_event_detection.append(event[-1])
                    
                event_detections.append(tmp_event_detection) 

                #TODO: update event confidence
                event_confs.append(0.8)

                self.ignore_track_ids.append(track.track_id)
                # self.tracked_objects.remove(track)
        return event_detections, event_confs, frame