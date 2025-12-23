import supervision as sv
from loguru import logger
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.ppe01.detection import Detection
from cloud_app.internal.controller.ppe01.track import Track


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.person_tracks = []
        self.forklift_tracks = []
        self.tracked_objects = []
        self.ignore_track_ids: list[int]
        self.tracker = sv.ByteTrack()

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

    def calculate_confident_score(self, track):
        scores = []
        for det in track.detections[-50:]:
            person = det.confidence
            not_helmet = 1-det.get_helmet_score()
            scores.append(person*not_helmet)
        return sum(scores)/len(scores)

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        self.person_tracks: list[Track] = []

        for track_obj in self.tracked_objects:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                track_obj.track_id in self.ignore_track_ids
                or track_obj.detections[-1].confidence < 0.5
            ):
                continue
            if track_obj.class_name in self.config["target_class"]:
                self.person_tracks.append(track_obj)

        event_detections = []
        event_confs = []
        # logger.info(
        #     f"Number of track {len(self.tracked_objects)} person track: {len(self.person_tracks)}"
        # )
        for person_track in self.person_tracks:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                person_track.track_id in self.ignore_track_ids
                or (1-person_track.detections[-1].get_helmet_score()) < 0.5
            ):
                continue
            if person_track.track_id in self.warned_track_ids:
                continue
            if person_track.already_warning:
                continue
            is_not_wearing_helmet = person_track.check_not_wearing_helmet(frame_id=frame_id, threshold=self.config["threshold"])
            if is_not_wearing_helmet:
                person_track.violent_count += 1
                if person_track.violent_count > self.config["violent_count"]:
                    person_track.already_warning = True
                    self.warned_track_ids.append(person_track.track_id)
                    event_detections.extend(person_track.detections[-30:])
                    event_confs.append(self.calculate_confident_score(person_track))
                    self.ignore_track_ids.append(person_track.track_id)
        return event_detections, event_confs, frame