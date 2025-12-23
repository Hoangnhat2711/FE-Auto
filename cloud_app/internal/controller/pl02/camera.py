from loguru import logger

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.pl02.detection import Detection
from cloud_app.internal.controller.pl02.track import Track
from cloud_app.internal.pkg.position import is_moving
from cloud_app.common.uts_warehouse import is_pallet
from cloud_app.internal.pkg.geometry import is_point_inside_polygon
from cloud_app.common.config import cfg
from collections import defaultdict


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.tracker.lost_track_buffer = self.config['max_miss']
        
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
        # filter detections outside camera area
        detections = [det for det in detections if self.check_in_camera_area(det)]
        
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
        event_conf = []
        for track in self.tracked_objects:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < 0.5
            ):
                continue
            if not (track.class_name in self.config["target_class"]):
                continue
            if not self.check_in_floor(track):
                track.start_count_frame = len(track.detections) - 1
                track.appearance = 0
            track.appearance += 1
            timestrame_begin = int(track.detections[track.start_count_frame].extra_information["startTime"]) + int(track.detections[track.start_count_frame].frame_id / 25)
            timestrame_end = int(track.detections[-1].extra_information["startTime"]) + int(track.detections[-1].frame_id / 25)
            diff_time = timestrame_end - timestrame_begin
            if cfg.deploy_env not in ["PRODUCTION"]:
                if diff_time > self.config["violent_count"]:
                    logger.info(f"Cam: {self.cam_id}, {track.track_id} is violent. Time violent:  {diff_time}")
                elif diff_time > self.config["violent_count"]//3:
                    logger.info(f"Cam: {self.cam_id}, {track.track_id} is monitoring. Time violent:  {diff_time}")

            if diff_time > self.config["violent_count"]:
                detections_event = track.detections[track.start_count_frame:]
                len_events = (len(track.detections) - track.start_count_frame) + 1
                avg_det = sum([det.confidence for det in track.detections[track.start_count_frame:]])/len_events
                score = (track.appearance/len_events + avg_det)/2
                event_conf.append(score)
                events_by_video = defaultdict(list)
                for event in detections_event:
                    events_by_video[event.video_url].append(event)
                all_box_per_track = []
                for _, event in events_by_video.items():
                    if len(event) > 1:
                        all_box_per_track.append(event[0])
                    all_box_per_track.append(event[-1])
                event_detections += [all_box_per_track]
                track.violent_count = 0
                self.ignore_track_ids.append(track.track_id)
        return event_detections, event_conf, frame

    def check_in_floor(self, track: Track) -> bool:
        for zone in self.config["cam_zones"]:
            if is_point_inside_polygon(track.detections[-1].center, zone):
                return True
        return False