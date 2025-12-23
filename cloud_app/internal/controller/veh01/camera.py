from loguru import logger

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.veh01.detection import Detection
from cloud_app.internal.controller.veh01.track import Track
from cloud_app.internal.pkg.geometry import is_two_lines_intersect


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)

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
            if track.class_name != self.config["target_class"]:
                continue
            curr_index = len(track.detections) - 1
            detection = track.detections[curr_index]
            box = detection.bbox
            tail_line = [(box[0], box[1]), (box[0], box[3])]
            if is_two_lines_intersect(self.config["lines"][0], tail_line):
                logger.info(
                    f"Track {track.track_id} of cam {self.cam_id} is crossing the line 0"
                )
                track.event_start_index = curr_index
            if is_two_lines_intersect(self.config["lines"][1], tail_line):
                logger.info(
                    f"Track {track.track_id} of cam {self.cam_id} is crossing the line 1"
                )
                if track.event_start_index == -1:
                    for t_track in self.tracked_objects[::-1]:
                        t_start_index = t_track.event_start_index
                        if t_start_index == -1:
                            continue
                        t_detections = t_track.detections
                        if (
                            t_detections[t_start_index].detect_time
                            - detection.detect_time
                        ) < self.config["register_time"]:
                            logger.info(
                                f"Track {t_track.track_id} of cam {self.cam_id} is violating"
                            )
                            fn_detections = t_detections + track.detections
                            event_detections.extend(fn_detections)
                            
                            #TODO: update event confidence
                            event_confs.append(0.8)

                            self.tracked_objects.remove(t_track)
                            self.tracked_objects.remove(track)
                            self.ignore_track_ids.append(t_track.track_id)
                            self.ignore_track_ids.append(track.track_id)
                            break
                else:
                    if (
                        len(track.detections) - track.event_start_index
                        < self.config["register_time"]
                    ):
                        logger.info(
                            f"Track {track.track_id} of cam {self.cam_id} is violating"
                        )
                        event_detections.extend(track.detections)

                        #TODO: update event confidence
                        event_confs.append(0.8)

                        self.ignore_track_ids.append(track.track_id)
                        self.tracked_objects.remove(track)
        return event_detections, event_confs, frame
