from shapely import LineString

from cloud_app.common.uts_warehouse import (
    is_alcohol_tool,
    is_face,
    is_person,
)
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.oth02.detection import Detection
from cloud_app.internal.controller.oth02.track import Track
from cloud_app.common.logs_track import logs_infor, event_logs
from cloud_app.common.config import cfg
from loguru import logger

class Camera(BaseCamera):
    tracked_objects: list[Track]
    alcohol_tools: list[Track]
    ignore_track_ids: list[int]
    alcohol_tool_tracks: list[Track]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.person_tracks = []
        self.tracked_objects = []
        self.alcohol_tool_tracks = []
        self.ignore_track_ids = []

        ## config parameters
        self.alcohol_test_area = config["alcohol_test_area"]
        self.alcohol_iou_threshold = config["alcohol_iou_threshold"]
        self.n_frame_stop = config["n_frame_stop"]   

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
        self.person_tracks = []
        self.alcohol_tool_tracks = []
        self.truck_tracks = []
        for track in self.tracked_objects:
            if is_face(track.class_name) or is_person(track.class_name):
                self.person_tracks.append(track)
            if is_alcohol_tool(track.class_name):
                self.alcohol_tool_tracks.append(track)
            if "truck" in track.class_name:
                self.truck_tracks.append(track)
        return display_frame
    
    def event_checking_cam_6(self, frame_id: int, frame=None) -> tuple:
        start_line = LineString(self.alcohol_test_area["start_line"])
        end_line = LineString(self.alcohol_test_area["end_line"])
        event_detections = []
        event_confs = []

        # logger.info(f"Len of truck tracks: {len(self.truck_tracks)}")
        for truck_track in self.truck_tracks:
            logger.info(f"Truck ID: {truck_track.track_id} - Len of detections: {len(truck_track.detections)}")
            if truck_track.track_id in self.ignore_track_ids:
                continue
            #get moving line of truck
            if len(truck_track.detections) < 2:
                continue
            start_point = (truck_track.detections[0].bbox[0], truck_track.detections[0].bbox[3])
            end_point = (truck_track.detections[-1].bbox[0], truck_track.detections[-1].bbox[3])
            moving_line =  truck_track.get_simple_moving_line_string()
            logger.info(f"Truck ID: {truck_track.track_id} - Moving line: {moving_line}")
            if not moving_line:
                logger.info(f"Truck ID: {truck_track.track_id} - Moving line is None")
                continue
            
            # if moving_line.crosses(start_line):
            #     logger.info(f"Truck ID: {truck_track.track_id} is cross start line")

            if moving_line.crosses(start_line) and truck_track.is_come_in(frame_id):
                logger.info(f"Truck ID: {truck_track.track_id} is cross tow line and is come in")

                if len(truck_track.missed_frames) >= self.config["max_miss"] - 5:
                    logger.info(f"Truck ID: {truck_track.track_id} - Missed frames: {len(truck_track.missed_frames)} - Checkingg..........")
                    if not truck_track.is_stop(n_frame_stop=self.n_frame_stop):
                        event_detections.append(truck_track.detections[-150:])

                        confidence_values = [det.confidence for det in truck_track.detections[-50:]]
                        confidence_values.sort()
                        mean_conf = sum(confidence_values) / len(confidence_values)
                        median_conf = confidence_values[(len(confidence_values) // 2)]

                        event_conf = 0.5 * mean_conf + 0.5 * median_conf 
                        event_confs.append(event_conf)

                        event_confs.append(event_conf)
                        event_logs(truck_track)
                        self.ignore_track_ids.append(truck_track.track_id)
                        return event_detections, event_confs, frame
        return [], [], frame

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        if cfg.deploy_env not in ["PRODUCTION"]:
            logs_infor(self, frame_id)
        
        if self.cam_id == "linfox_DCBN-192_168_10_6":
            return self.event_checking_cam_6(frame_id, frame)
        else:
            start_line = LineString(self.alcohol_test_area["start_line"])
            end_line = LineString(self.alcohol_test_area["end_line"])

            alcohol_tool_boxes = [
                track.detections[-1] for track in self.alcohol_tool_tracks if track.detections[-1].frame_id == frame_id
            ]
            event_detections = []
            event_confs = []
            for person_track in self.person_tracks:
                # TODO: check why they use the last detection confidence to filter out the track?
                if (
                    person_track.track_id in self.ignore_track_ids
                    or person_track.detections[-1].confidence < 0.3
                ):
                    continue
                moving_line = person_track.get_simple_moving_line_string()
                ## if person is already warned, skip
                if person_track.already_warning:
                    print("already warned")
                    continue

                person_track.check_using_alcohol_test_machine(
                    frame_id=frame_id,
                    alcohol_test_tools=alcohol_tool_boxes,
                    iou_threshold=self.config["alcohol_iou_threshold"],
                )

                ## if person not moving, skip
                if not moving_line:
                    logger.info(f"Track ID: {person_track.track_id} - Moving line is None")
                    continue
                logger.info(f"Track ID: {person_track.track_id} - IsComein: {person_track.is_come_in(frame_id)} - CrossSL: {moving_line.crosses(start_line)} - CrossEL: {moving_line.crosses(end_line)}")
                ## only warn if person has left the test area, never use alcohol tool and not already warned -> warning
                if (
                    moving_line.crosses(start_line)
                    and moving_line.crosses(end_line)
                    and not person_track.using_alcohol_tool
                    and person_track.is_come_in(frame_id)
                ):
                    event_logs(person_track)
                    person_track.already_warning = True
                    event_detections.append(person_track.detections[-50:])

                    confidence_values = [det.confidence for det in person_track.detections[-50:]]
                    confidence_values.sort()
                    mean_conf = sum(confidence_values) / len(confidence_values)
                    median_conf = confidence_values[(len(confidence_values) // 2)]

                    event_conf = 0.5 * mean_conf + 0.5 * median_conf 
                    event_confs.append(event_conf)

                    event_confs.append(event_conf)

                    self.ignore_track_ids.append(person_track.track_id)
            return event_detections, event_confs, frame
