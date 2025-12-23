import supervision as sv
from shapely.geometry import LineString, Point
from loguru import logger  
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.prd01.track import Track
from cloud_app.internal.controller.prd01.detection import Detection
from cloud_app.internal.pkg.utils_geometry import iou

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.tracker = sv.ByteTrack()
        self.tracked_objects = []
        self.ignore_track_ids: list[int] = []
        self.warned_track_ids: list[int] = []
        self.handled_bboxes = []

    def is_bbox_handled(self, new_bbox):
        for old_bbox in self.handled_bboxes:
            if iou(old_bbox, new_bbox) >= self.config["iou_threshold"]:
                return True
        return False

    def event_checking(self, frame_id: int, frame=None):
        box_tracks = []
        for track in self.tracked_objects:
            if (
                track.track_id in self.ignore_track_ids
                or track.class_name != "box"
                or track.detections[-1].confidence < self.config["confidence_threshold"]
            ):
                continue
            box_tracks.append(track)

        event_detections = []
        event_confs = []

        left_edge = LineString(self.config["conveyor_zone"]["left_edge"])
        right_edge = LineString(self.config["conveyor_zone"]["right_edge"])
        edge_threshold = self.config["edge_threshold"]

        for box_track in box_tracks:
            track_id = box_track.track_id
            detection = box_track.detections[-1]
            bbox = detection.bbox
            confidence = detection.confidence

            logger.debug(f"[Frame {frame_id}] Track {track_id}: BBox = {bbox}, Confidence = {confidence:.2f}")

            if (
                track_id in self.ignore_track_ids
                or track_id in self.warned_track_ids
                or box_track.already_warning
            ):
                logger.debug(f"[Frame {frame_id}] Track {track_id}: Ignored (already processed or warned)")
                continue

            bottom_center = Point((bbox[0] + bbox[2]) / 2, bbox[3])
            dist_left = left_edge.distance(bottom_center)
            dist_right = right_edge.distance(bottom_center)

            logger.debug(f"[Frame {frame_id}] Track {track_id}: Distance to edges - Left: {dist_left:.2f}, Right: {dist_right:.2f}")

            if self.is_bbox_handled(bbox):
                logger.debug(f"[Frame {frame_id}] Track {track_id}: Already handled bbox")
                continue

            if box_track.check_box_fall(
                left_edge,
                right_edge,
                edge_threshold,
                self.is_bbox_handled
            ):
                logger.info(f"[Frame {frame_id}] Track {track_id}: FALL DETECTED")

                self.handled_bboxes.append(bbox)
                box_track.violent_count += 1

                if box_track.violent_count > self.config["violent_count"]:
                    box_track.already_warning = True
                    self.warned_track_ids.append(track_id)
                    self.ignore_track_ids.append(track_id)

                    logger.warning(f"[Frame {frame_id}] Track {track_id}: Triggered Warning — Violent Count = {box_track.violent_count}")

                    event_detections.append(detection)
                    event_confs.append(confidence)

        return event_detections, event_confs, frame
