import supervision as sv
from loguru import logger
from cloud_app.common.uts_warehouse import is_forklift_vehicle, is_person
from cloud_app.internal.pkg.position import is_moving
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.par01.detection import Detection
from cloud_app.internal.controller.par01.track import Track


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
            phone = det.get_phone_score()
            scores.append(person*phone)
        return sum(scores)/len(scores)

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        self.person_tracks: list[Track] = []
        self.forklift_tracks: list[Track] = []

        for track_obj in self.tracked_objects:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                track_obj.track_id in self.ignore_track_ids
                or track_obj.detections[-1].confidence < 0.5
            ):
                continue
            if is_forklift_vehicle(track_obj.class_name):
                self.forklift_tracks.append(track_obj)
            if is_person(track_obj.class_name):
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
                or person_track.detections[-1].get_phone_score() < 0.5
            ):
                continue
            if person_track.track_id in self.warned_track_ids:
                continue
            if person_track.already_warning:
                continue
            if len(self.forklift_tracks) < 1:
                continue

            is_using_phone = person_track.check_using_phone(frame_id=frame_id, threshold=self.config["threshold"])
            forklift = self.check_forklift_person_belongs(person_track.detections[-1].bbox, self.forklift_tracks) 
            logger.info(f"Forklift found {str(forklift.detections[-1])}")
            if is_using_phone and forklift is not None:
                if len(forklift.detections) < 2:
                    continue
                if not is_moving(forklift.detections[-1].bbox, forklift.detections[-2].bbox, 0.9, 0.02):
                    continue
                person_track.violent_count += 1
                if person_track.violent_count > self.config["violent_count"]:
                    person_track.already_warning = True
                    self.warned_track_ids.append(person_track.track_id)
                    event_detections.extend(person_track.detections[-50:])
                    event_confs.append(self.calculate_confident_score(person_track))
                    self.ignore_track_ids.append(person_track.track_id)
        return event_detections, event_confs, frame

    def check_forklift_person_belongs(self, box1, forklift_tracks):
        for forklift_track in forklift_tracks:
            box2 = forklift_tracks.detections[-1].bbox
            if self.check_overlap(box1, box2):
                return forklift_track
        return None
    
    def check_overlap(self, box1, box2):
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        if x1_max < x2_min or x1_min > x2_max or y1_max < y2_min or y1_min > y2_max:
            return False
        return True 
