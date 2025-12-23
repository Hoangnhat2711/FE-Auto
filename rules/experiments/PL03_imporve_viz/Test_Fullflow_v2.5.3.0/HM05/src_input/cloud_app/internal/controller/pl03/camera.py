from loguru import logger

from datetime import datetime
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.pl03.detection import Detection
from cloud_app.internal.controller.pl03.track import Track
from cloud_app.internal.pkg.position import is_moving
from cloud_app.common.uts_warehouse import is_pallet
from cloud_app.internal.pkg.geometry import is_point_inside_polygon
from cloud_app.internal.pkg.box import iou
from cloud_app.common.config import cfg
from collections import defaultdict


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]
    # ignore_track_dict: dict
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.tracker.lost_track_buffer = self.config['max_miss']
        self.pending_event =[]
        self.ignore_zones = []
        self.trigger_flag = 0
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

    def base_check(self, track: Track) -> bool:
        
        if (track.detections[-1].confidence < 0.5):
            return False
        if not (track.class_name in self.config["target_class"]):
            return False

        if track.track_id in self.ignore_track_ids:
            # logger.info(f"Cam: {self.cam_id}, {track.track_id} is ignored due to ignore_track_ids")
            return False
        ignore_zone_bbox = [zone_info["bbox"] for zone_info in self.ignore_zones]

        if is_moving(track.detections[-1].bbox, track.detections[0].bbox, 0.1):
            logger.info(f"Cam: {self.cam_id}, {track.track_id} is moving, ignore it")
            return False
        is_checked = 0
        for ig_bbox in ignore_zone_bbox:
            for check_det in track.detections[-20:]:
                check_bbox = check_det.bbox
                if iou(check_bbox, ig_bbox) > 0.3:
                    is_checked += 1

        if is_checked:
            logger.info(f"Track {track.track_id} is ignored due to overlap with ignore zone with {is_checked} bbox")
            return False
        return True

    def event_checking(self, frame_id: int, frame=None) -> tuple:

        event_detections = []
        event_conf = []

        #upadte ignore zones
        if len(self.ignore_zones):
            logger.info(f"Cam: {self.cam_id}, current ignore zones: {len(self.ignore_zones)}")
        for zone_info in self.ignore_zones:
            zone_info["n_exist"] += 1
            # logger.info(f"Cam: {self.cam_id}, ignore zone {zone_info['bbox']} has existed for {zone_info['n_exist']} frames")

        self.ignore_zones = [zone_info for zone_info in self.ignore_zones if zone_info["n_exist"] <  self.config["rewaiting_count"]]

        floor_check = True
        for track in self.tracked_objects:
            if not self.base_check(track):
                continue
            idx_moving = max(len(track.detections) - 12, 0)
            if not self.check_in_floor(track) or is_moving(track.detections[-1].bbox, track.detections[idx_moving].bbox, 0.3):
                track.start_count_frame = len(track.detections) - 1
                track.appearance = 0
                continue
            
            floor_check = False

            track.appearance += 1
            timestrame_begin = int(track.detections[track.start_count_frame].extra_information["startTime"]) + int(track.detections[track.start_count_frame].frame_id / 25)
            timestrame_end = int(track.detections[-1].extra_information["startTime"]) + int(track.detections[-1].frame_id / 25)
            diff_time = timestrame_end - timestrame_begin
            # if diff_time > 30:
            #     logger.info(f"Cam: {self.cam_id}, {track.track_id} is violent. Time violent:  {diff_time}")

            if diff_time > self.config["violent_count"]:
                detections_event = track.detections[track.start_count_frame:]
                len_events = (len(track.detections) - track.start_count_frame)
                avg_det = sum([det.confidence for det in track.detections[track.start_count_frame:]])/len_events
                score = (track.appearance/len_events + avg_det)/2

                logger.info(f"CHECK DETECTION: -----------------------------------------------")
                ignore_zone_bbox = [zone_info["bbox"] for zone_info in self.ignore_zones]
                is_checked = 0
                for ig_bbox in ignore_zone_bbox:
                    for check_det in track.detections[-50:]:
                        check_bbox = check_det.bbox
                        if iou(check_bbox, ig_bbox) > 0.3:
                            is_checked += 1
                if is_checked > 5:
                    logger.info(f"FAIL - EVENT DETECTION: Track {track.track_id} is ignored due to overlap with ignore zone with {is_checked} bbox")
                else:
                    logger.info(f"PASS - EVENT DETECTION: With the box overlap {is_checked} -----------------------------------------------")
                    self.ignore_track_ids.append(track.track_id)
                    self.pending_event.append({
                        "detections": detections_event,
                        "start_time": timestrame_begin,
                        "end_time": timestrame_end,
                        "score": score,
                        "n_exist": 0
                    })
                    for det in detections_event[::10]:
                        self.ignore_zones.append({
                            "bbox": det.bbox,
                            "frame_id": frame_id,
                            "n_exist": 0
                        })
        
        if floor_check: 
            self.trigger_flag += 1
        else:
            self.trigger_flag = 0

        waiting_frame = self.config.get("waiting_frame", 60)
        if self.trigger_flag >= waiting_frame and len(self.pending_event):
            logger.info(f"Cam: {self.cam_id}, trigger flag = {self.trigger_flag}, pending event: {len(self.pending_event)}")
            self.trigger_flag = 0
            event_detections = [d for det in self.pending_event for d in det["detections"]]
            event_conf = [det["score"] for det in self.pending_event]
            logger.info(f"Cam: {self.cam_id}, event detection: {len(event_detections)}")
            # for det in event_detections:
            #     logger.info(f"Cam: {self.cam_id}, event detection: {det.frame_id}")
            self.pending_event = []
            self.trigger_flag = 0

        return event_detections, event_conf, frame

    def check_in_floor(self, track: Track) -> bool:
        detections = track.detections
        n = len(detections)

        if n == 0:
            return False
        sample_size = 60
        if n <= sample_size:
            sampled = detections
        else:
            step = n / sample_size
            sampled = [detections[min(int(i * step), n - 1)] for i in range(sample_size)]

        for zone in self.config["cam_zones"]:
            for det in sampled:
                if not is_point_inside_polygon(det.center_bottom, zone):
                    return False
        return True