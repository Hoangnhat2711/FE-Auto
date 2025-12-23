import time
from loguru import logger
from collections import Counter
import copy
import uuid
from collections import defaultdict
import supervision as sv
from datetime import datetime, timedelta

from shapely.geometry import Point, Polygon
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.hm11.track import Track
from cloud_app.internal.controller.hm11.detection import Detection
from cloud_app.internal.pkg.box import get_box_center
from cloud_app.internal.pkg.geometry import is_point_inside_polygon

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)

        polygon_pts = self.config.get("polygon", [])
        self.frame_id_raw = -6
        self.meeting_polygon = (
            Polygon(polygon_pts) if (polygon_pts and len(polygon_pts) >= 3) else None
        )
        self.decrease_person_threshold = self.config.get("decrease_person_threshold", 2)
        self.stop_threshold = self.config.get("stop_threshold", 15)
        self.num_frames = self.config.get("num_frames", 3000)
        self.increase_frame = self.config.get("increase_frame", 5)
        self.fps = self.config.get("fps", 12)
        self.num_frame_show = self.config.get("num_frame_show", 20)
        self.hours_zone = self.config.get("hours_zone", 6)
        self.scale = self.config.get("scale", 1.2)
        self.tmp_evidence = defaultdict(list)
        self.tmp_poly = []
        self.tmp_poly_infor = []
        self.duration = []
        self.lst_per_in_meet = []
        self.counter_stop = 0
        self.counter_stop_2 = 0
        self.confirm_meet = self.config.get("confirm_meet", 0)
        self.confirm_meet_conter = 0
        self.last_frame = -1
        self.box_show = self.config.get("box_show", [50, 50, 2, 52])
        self.information = {
            "startTime": None,
            "endTime": None,
            "duration": 0,
            "maxPersonInMeeting": 0,
            "numLateComing": 0,
            "numEarlyLeaving": 0
        }
        self._end_meeting_counter = 0
        self.real_time_catch = {
            "startTime": None,
            "endTime": None,
            "frameId": None,
            "realTime": None
        }
        self.inner = []
        self.tracker = sv.ByteTrack()

    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        TrackType=Track,
        DetectionType=Detection,
        video_url: str = None,
        frame=None,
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

    def _count_persons_in_polygon(self, frame_id: int):
        persons = []
        poly_track = None
        for track in self.tracked_objects:
            det = track.detections[-1]
            if getattr(det, "frame_id", frame_id) != frame_id:
                continue
            poly_track = track
            if (
                track.track_id in self.ignore_track_ids
                or not track.detections
                or track.detections[-1].confidence
                < self.config.get("confidence_threshold", 0.1)
            ):
                continue
            if str(getattr(track, "class_name", "")).lower() != "person":
                continue

            cx, cy = get_box_center(det.bbox)
            if is_point_inside_polygon((cx, cy), self.meeting_polygon):
                persons.append(track)
        return persons, poly_track

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        if self.frame_id_raw > 1000000: self.frame_id_raw = -6
        self.frame_id_raw += 6
        self.update_time(frame_id, self.frame_id_raw)
        persons, tmp_track = self._count_persons_in_polygon(frame_id)
        frame_id = self.frame_id_raw
        logger.debug(f"Person Extract {persons[0].detections[0].extra_information} in polygon at frame {frame_id}" if len(persons) > 0 else f"No person in polygon at frame {frame_id}")
        tmp_xper = [p.track_id for p in persons]
        if len(self.lst_per_in_meet) > 0:
            logger.debug(f"{len(self.lst_per_in_meet)}, {len(persons)}, {len(self.lst_per_in_meet[-1])}  lst_per_in_meet persons in polygon at frame {frame_id}")
            logger.debug(f"Duration: {(self.duration[-1] - self.duration[0])//self.fps if len(self.duration) > 0 else 0} (s)")
        event_detections, event_confs, event_types = [], [], []
        if len(persons) <= 1:
            self.counter_stop += 1
        else:
            self.counter_stop = 0
        if len(self.lst_per_in_meet) > 0 and self.information["startTime"] is None:
            self.information["startTime"] = self.real_time_catch["realTime"]
            logger.debug(f"Start Meeting at {self.information['startTime']} at frame {frame_id}")
        if self.counter_stop >= self.stop_threshold:
            for pid, evidence in self.tmp_evidence.items():
                if len(evidence) > 0:
                    x = [e.params.get("subType", "") for e in evidence]
                    if "EarlyLeaving" in x and "LateComing" in x:
                        for i, e in enumerate(evidence[0:len(evidence)//2+1]):
                            event_detections.append(evidence[i])
                            evidence[i].params = {"subType": "LateComing"}
                        for i, e in enumerate(evidence[len(evidence)//2:]):
                            evidence[i].params = {"subType": "EarlyLeaving"}
                            event_detections.append(evidence[i])
                    elif "EarlyLeaving" in x:
                        for i, e in enumerate(evidence[-self.num_frame_show:]):
                            evidence[i].params = {"subType": "EarlyLeaving"}
                            event_detections.append(evidence[i])
                    elif "LateComing" in x:
                        for i, e in enumerate(evidence[:self.num_frame_show+1]):
                            evidence[i].params = {"subType": "LateComing"}
                            event_detections.append(evidence[i])
                    # event_detections.extend(evidence)
                    event_confs.append(1.0)
                    event_types.append("Invalid Time")
            logger.debug(f"End Meeting at {self.real_time_catch['realTime']} at frame {frame_id}")
            fmt = "%Y-%m-%d %H:%M:%S"
            if self.information["startTime"] is not None:
                start_dt = datetime.strptime(self.information["startTime"], fmt)
                duration = abs((self.duration[-1] - self.duration[0])//self.fps)
                start_tmp_time = start_dt - timedelta(hours=self.hours_zone)
                end_dt = start_tmp_time + timedelta(seconds=duration)
                self.information["endTime"] = end_dt.strftime(fmt)
                self.information["startTime"] = start_tmp_time.strftime(fmt)
                self.information["duration"] = duration
            prefix = ""
            if len(self.duration) > 2 and abs((self.duration[-1] - self.duration[0])) < self.num_frames:
                prefix = "Less than 2m _"
            # elif len(self.duration) > 2 and abs(self.duration[-1] - self.duration[0]) >= self.num_frames:
            #     prefix = "Valid Meeting"
            for i, poly in enumerate(self.tmp_poly):
                self.tmp_poly[i].params = {"subType": f"{prefix}Duration: {duration} (s)"}
            event_detections.extend(self.tmp_poly)
            event_confs.append(1.0)
            event_types.append(prefix)
            for i, poly in enumerate(self.tmp_poly_infor):
                self.tmp_poly_infor[i].params = {"subType": f"{self.infor2str()}"}
                self.tmp_poly_infor[i].confidence = 1.0
            event_detections.extend(self.tmp_poly_infor)
            event_confs.append(1.0)
            event_types.append(prefix)
            event_detections = [event_detections]
            self.reset()
            return event_detections, event_confs, event_types, frame  
        # elif len(self.duration) > 2 and abs(self.duration[-1] - self.duration[0]) >= self.num_frames:
        #     for pid, evidence in self.tmp_evidence.items():
        #         if len(evidence) > 0:
        #             event_detections.extend(evidence)
        #             event_confs.append(1.0)
        #             event_types.append("Invalid Time")
        #     for i, poly in enumerate(self.tmp_poly):
        #         self.tmp_poly[i].params = {"subType": f"Valid Meeting _ Duration: {(self.duration[-1] - self.duration[0])//self.fps} (s)"}
        #     event_detections.extend(self.tmp_poly)
        #     event_confs.append(1.0)
        #     event_types.append("Less Than 2m")   
        #     self.tmp_evidence = defaultdict(list)
        #     self.tmp_poly = []
        #     self.duration = []
        #     self.lst_per_in_meet = []
        #     self.inner = []
        #     self.counter_stop = 0
        #     event_detections = [event_detections]
        #     return event_detections, event_confs, event_types, frame
        if len(persons) >= 1:
            num_person = len(persons)
            if len(self.lst_per_in_meet) <= self.confirm_meet and len(persons) >= 2:
                self.lst_per_in_meet.append(persons)
                bbox_new = self.process_box([person.detections[-1].bbox for person in persons])
                # x = copy.deepcopy(persons[0])
                # x = x.detections[-1]
                # x.track_id = -1
                # x.bbox = bbox_new
                # self.tmp_poly.append(x)
                self.set_tmp_poly(persons[0], -1, bbox_new, infor=False)
                self.set_tmp_poly(persons[0], -2, self.box_show, infor=True)
                self.duration.append(frame_id)
                return event_detections, event_confs, event_types, frame
            if len(self.lst_per_in_meet) <= self.confirm_meet:
                return event_detections, event_confs, event_types, frame
            
            if num_person < len(self.lst_per_in_meet[-1]):
                decrease_num = self.check_decrease_person(num_person)
                if decrease_num >= self.decrease_person_threshold:
                    num_out = self.find_person_out()
                    self.information["numEarlyLeaving"] = max([self.information["numEarlyLeaving"], num_out])
                    
            else:
                increase_num = self.check_increase_person(num_person)
                if increase_num >= self.decrease_person_threshold:
                    num_in = self.find_person_in()
                    self.information["numLateComing"] = max([self.information["numLateComing"], num_in])
            self.lst_per_in_meet.append(persons)
            self.duration.append(frame_id)
            bbox_new = self.process_box([person.detections[-1].bbox for person in persons])
            # x = copy.deepcopy(persons[0])
            # x = x.detections[-1]
            # x.track_id = -1
            # x.bbox = bbox_new
            # self.tmp_poly.append(x)
            self.set_tmp_poly(persons[0], -1, bbox_new, infor=False)
            self.set_tmp_poly(persons[0], -2, self.box_show, infor=True)
            self.information["maxPersonInMeeting"] = max([self.information["maxPersonInMeeting"], len(persons)])
        for pid in self.inner:
            self.find_person(pid, "LateComing")
        return event_detections, event_confs, event_types, frame    
    
    def process_box(self, boxes):
        xmins = [b[0] for b in boxes]
        ymins = [b[1] for b in boxes]
        xmaxs = [b[2] for b in boxes]
        ymaxs = [b[3] for b in boxes]
        return [min(xmins), min(ymins), max(xmaxs), max(ymaxs)]

    def check_decrease_person(self, current):
        num = 0
        for i in range(len(self.lst_per_in_meet)):
            if len(self.lst_per_in_meet[-(i + 1)]) > current:
                num += 1
            else: break
        return num

    def find_bbox(self, bbox, scale):
        minx, miny, maxx, maxy = bbox
        cx = (minx + maxx) / 2
        cy = (miny + maxy) / 2
        w = (maxx - minx)
        h = (maxy - miny)
        new_minx = cx - (w * scale) // 2
        new_maxx = cx + (w * scale) // 2
        new_miny = cy - (h * scale) // 2
        new_maxy = cy + (h * scale) // 2
        return [new_minx, new_miny, new_maxx, new_maxy]

    def check_increase_person(self, current):
        num = 0
        for i in range(len(self.lst_per_in_meet)-1):
            if len(self.lst_per_in_meet[-(i + 1)]) <= current:
                num += 1
            else: break
        return num
    
    def find_person_out(self):
        T = self.decrease_person_threshold
        lst_person = [[track.track_id for track in frame] for frame in self.lst_per_in_meet]
        if len(lst_person) <= T:
            return 0
        recent_frames = lst_person[-T:] 
        previous_frames = lst_person[:-T]
        recent_ids = set().union(*recent_frames)
        previous_ids = [pid for frame in previous_frames for pid in frame]
        count_prev = Counter(previous_ids)
        person_out = [pid for pid, cnt in count_prev.items() if cnt >= 1 and pid not in recent_ids]
        for pid in person_out:
            self.find_person(pid, "EarlyLeaving")
        return min(self.information["maxPersonInMeeting"], len(set(person_out)))
    
    def find_person(self, pid, event):
        T = self.decrease_person_threshold
        for idx in range(len(self.lst_per_in_meet)-1, 0, -1):
            for track in self.lst_per_in_meet[-idx]:
                if int(track.track_id) == int(pid):
                    tmp = []
                    for i in range(min(50, len(track.detections)-1)):
                        if event == "LateComing":
                            if track.detections[-(i+1)].params.get("subType", "") == "":
                                track.detections[-(i+1)].params = {"subType": event}
                                tmp.append(track.detections[-(i+1)])
                            continue
                        try:
                            if track.detections[-(i+1)].params["subType"] != "": 
                                continue
                        except: 
                            track.detections[-(i+1)].params = {"subType": event}
                            tmp.append(track.detections[-(i+1)])
                    self.tmp_evidence[pid].extend(tmp)

    def find_person_in(self):
        T = self.increase_frame
        lst_person = [[track.track_id for track in frame] for frame in self.lst_per_in_meet]
        if len(lst_person) <= T:
            return 0
        recent_frames = lst_person[-T:] 
        previous_frames = lst_person[:-T]
        recent_ids = [pid for frame in recent_frames for pid in frame]
        previous_ids = set().union(*previous_frames)
        count_recent = Counter(recent_ids)
        person_in = [pid for pid, cnt in count_recent.items() if cnt >= 1 and pid not in previous_ids]
        for pid in person_in:
            self.inner.append(pid)
            self.find_person(pid, "LateComing")
        return len(set(person_in))

    def set_tmp_poly(self, person, id, bbox_new, infor=False):
        x = copy.deepcopy(person)
        x = x.detections[-1]
        x.track_id = id
        x.bbox = bbox_new
        if infor:
            self.tmp_poly_infor.append(x)
        else:
            self.tmp_poly.append(x)

    def update_time(self, cur_frame_id, frame_id):
        for track in self.tracked_objects:
            det = track.detections[-1]
            if getattr(det, "frame_id", cur_frame_id) != cur_frame_id:
                continue
            endTime = det.extra_information["endTime"]
            startTime = det.extra_information["startTime"]
            if self.real_time_catch["startTime"] is None or int(self.real_time_catch["startTime"])!= int(startTime):
                self.real_time_catch["startTime"] = startTime
                self.real_time_catch["endTime"] = endTime
                self.real_time_catch["frameId"] = frame_id
            start_dt = datetime.fromtimestamp(startTime)
            elapsed_seconds = (frame_id - self.real_time_catch["frameId"]) //self.fps
            current_dt = start_dt + timedelta(seconds=elapsed_seconds)
            current_time_str = current_dt.strftime("%Y-%m-%d %H:%M:%S")
            self.real_time_catch["realTime"] = current_time_str
            break

    def infor2str(self):
        info = f"Start Time: {self.information['startTime']}\nEnd Time: {self.information['endTime']}\nDuration: {self.information['duration']} (s)\nMax Person In Meeting: {self.information['maxPersonInMeeting']}\nNum Late Coming: {self.information['numLateComing']}\nNum Early Leaving: {self.information['numEarlyLeaving']}"
        return info

    def reset(self):
        self.tmp_evidence = defaultdict(list)
        self.tmp_poly = []
        self.tmp_poly_infor = []
        self.duration = []
        self.lst_per_in_meet = []
        self.counter_stop = 0
        self.counter_stop_2 = 0
        self.confirm_meet = self.config.get("confirm_meet", 0)
        self.confirm_meet_conter = 0
        self.last_frame = -1
        self.box_show = self.config.get("box_show", [50, 50, 150, 150])
        self.information = {
            "startTime": None,
            "endTime": None,
            "duration": 0,
            "maxPersonInMeeting": 0,
            "numLateComing": 0,
            "numEarlyLeaving": 0
        }
        self._end_meeting_counter = 0
        self.real_time_catch = {
            "startTime": None,
            "endTime": None,
            "frameId": None,
            "realTime": None
        }
        self.inner = []