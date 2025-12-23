from cloud_app.common.uts_warehouse import (
    is_person,
    is_truck,
)
from loguru import logger
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.hm02.detection import Detection
from cloud_app.internal.controller.hm02.track import Track
from cloud_app.internal.controller.hm02.uts_hm02 import (
    check_person_climb_on_object,
    check_person_jump_off_object,
    check_person_cross_line
)
from cloud_app.internal.pkg.geometry import is_point_inside_polygon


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
        event_confs = []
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

        for person in person_tracks:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                person.track_id in self.ignore_track_ids
                or person.detections[-1].confidence < 0.5
            ):
                continue
            
            if check_person_cross_line(person, truck_tracks, self.config["line"]):
                logger.info(f"Cam {self.cam_id}, person {person.track_id} is violent. Check camzones")
                if not self.check_in_camzone(person):
                    continue
                event_detections.extend(person.detections)

                #TODO: update event confidence
                event_confs.extend(0.8)

                logger.info(f"Cam {self.cam_id}, person {person.track_id} is violent")
                self.ignore_track_ids.append(person.track_id)
        return event_detections, event_confs, frame
    
    def check_in_camzone(self, track: Track) -> bool:
        for zone in self.config["cam_zones"]:
            if is_point_inside_polygon(track.detections[-1].center, zone) and is_point_inside_polygon(track.detections[-20].center, zone) and is_point_inside_polygon(track.detections[-10].center, zone):
                return True
        return False