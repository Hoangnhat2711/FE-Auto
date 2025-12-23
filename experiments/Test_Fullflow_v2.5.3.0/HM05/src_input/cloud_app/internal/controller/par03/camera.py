from shapely import LineString
import numpy as np

from cloud_app.common.uts_warehouse import (
    is_alcohol_tool,
    is_face,
    is_person,
)

from cloud_app.internal.pkg.position import is_moving, is_not_moving
from cloud_app.internal.pkg.box import iou
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.par03.detection import Detection
from cloud_app.internal.controller.par03.track import Track
from cloud_app.internal.controller.par03.utils import (
    calculate_avg_height,
    filter_overlapped_tracks,
    are_bboxes_forming_crowd,
)


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.tracked_objects = []
        self.ignore_track_ids: list[int]
        self.min_num_people = config["min_num_people"]
        self.max_distance_ratio = config["max_distance_ratio"]
        self.min_num_standing = config["min_num_standing"]
        self.min_standing_time = config["min_standing_time"]
        self.max_distance = 0
        self.avg_height = 0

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
        display_frame = super().update_tracks(
            detections=detections,
            frame_id=frame_id,
            TrackType=TrackType,
            DetectionType=DetectionType,
            video_url=video_url,
            frame=frame,
            testing=testing,
        )
        return display_frame

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []
        # Get the current list of person tracks
        person_tracks = []
        for track in self.tracked_objects:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < 0.5
            ):
                continue
            if is_person(track.class_name):
                person_tracks.append(track)

        if not person_tracks:
            return event_detections, event_confs, frame

        # Update person standing time
        for track in person_tracks:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < 0.5
            ):
                continue
            if len(track.detections) < 2:
                continue

            if is_not_moving(
                box1=track.detections[-1].bbox,
                box2=track.detections[-2].bbox,
                distance_threshold=0.6,
            ):
                track.standing_time += 1
                track.is_standing = True
            else:
                track.standing_time = 0
                track.is_standing = False

        # Calculate average height
        self.avg_height = calculate_avg_height(person_tracks)

        self.max_distance = self.max_distance_ratio * self.avg_height

        clusters, cluster_counts = are_bboxes_forming_crowd(
            tracked_people=person_tracks,
            min_num_people=self.min_num_people,
            max_distance=self.max_distance,
        )

        if not clusters:
            return event_detections, event_confs, frame

        # Get dictionary to check if everyone in the cluster is_standing
        cluster_standing = {}
        all_min_standing = {}
        for person_track, cluster_label in clusters:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                person_track.track_id in self.ignore_track_ids
                or person_track.detections[-1].confidence < 0.5
            ):
                continue
            # Initialize the dictionaries
            if cluster_label not in cluster_standing:
                cluster_standing[cluster_label] = []
                all_min_standing[cluster_label] = False  # Initialize to False

            cluster_standing[cluster_label].append(person_track.is_standing)

            if (
                cluster_standing[cluster_label].count(True)
                >= self.min_num_standing
            ):
                all_min_standing[cluster_label] = (
                    True  # Set to True if count of True >= config['min_num_standing']
                )

        for person_track, cluster_label in clusters:
            # TODO: check why they use the last detection confidence to filter out the track?
            if (
                person_track.track_id in self.ignore_track_ids
                or person_track.detections[-1].confidence < 0.5
            ):
                continue
            if cluster_label == -1:

                continue
            # Check if the cluster is more than min_num_people and if number of people in the cluster standing is more than min_num_standing
            if cluster_counts[cluster_label] >= self.min_num_people:
                if (
                    person_track.standing_time >= self.min_standing_time
                    and all_min_standing[cluster_label]
                ):
                    event_detections.extend(person_track.detections)
                    #TODO: update event confidence
                    event_confs.extend(0.8)

                    self.tracked_objects.remove(track)
                    self.ignore_track_ids.append(track.track_id)
        return event_detections, event_confs, frame
