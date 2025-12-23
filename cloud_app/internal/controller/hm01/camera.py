from cloud_app.common.uts_warehouse import (
    is_person,
    is_truck,
)
from loguru import logger
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.hm01.detection import Detection
from cloud_app.internal.controller.hm01.track import Track
from cloud_app.internal.controller.hm01.uts_hm01 import (
    check_person_climb_on_object,
    check_person_jump_off_object,
)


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
        display_frame = super().update_tracks(
            detections=detections,
            frame_id=frame_id,
            video_url=video_url,
            TrackType=TrackType,
            DetectionType=DetectionType,
            frame=frame,
            testing=testing,
        )
        return display_frame

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        person_tracks = [
            track
            for track in self.tracked_objects
            if is_person(track.class_name)
        ]
        truck_tracks = [
            track
            for track in self.tracked_objects
            if is_truck(track.class_name)
        ]
        if not person_tracks or not truck_tracks:
            return [], [], frame

        for person in person_tracks:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                person.track_id in self.ignore_track_ids
                or person.detections[-1].confidence < 0.5
            ):
                continue
            for truck in truck_tracks:
                if person.detections[-1].frame_id == truck.detections[-1].frame_id:
                    if check_person_climb_on_object(
                        person_track=person, obj_track=truck
                    ):
                        event_detections.extend(person.detections)
                        event_detections.extend(truck.detections)
                        self.ignore_track_ids.append(person.track_id)
                        return event_detections, [], frame
        return [], [], frame
