import time
from loguru import logger
import math
import copy
import uuid
from collections import defaultdict
import supervision as sv
from shapely.geometry import Point, Polygon
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.hm23.track import Track
from cloud_app.internal.controller.hm23.detection import Detection
from cloud_app.internal.pkg.box import get_box_center
from cloud_app.internal.pkg.geometry import is_point_inside_polygon
from datetime import datetime, timedelta
from collections import deque

MAX_DISTANCE = 500
MIN_BOXES_IN_GROUP = 2 
def orientation(p, q, r):
    """Finds orientation of ordered triplet (p, q, r)."""
    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    if math.isclose(val, 0): return 0
    return 1 if val > 0 else 2

def segments_intersect(a, b, p1, p2):
    """
    Checks if segment 'ab' intersects with segment 'p1p2'.
    """
    o1 = orientation(a, b, p1)
    o2 = orientation(a, b, p2)
    o3 = orientation(p1, p2, a)
    o4 = orientation(p1, p2, b)

    # General case
    if o1 != o2 and o3 != o4:
        return True

    # # Special Cases (Collinear)
    # if o1 == 0 and is_point_on_segment(p1, a, b): return True
    # if o2 == 0 and is_point_on_segment(p2, a, b): return True
    # if o3 == 0 and is_point_on_segment(a, p1, p2): return True
    # if o4 == 0 and is_point_on_segment(b, p1, p2): return True

    return False

def check_segments_intersect(a, b, p1, p2):
    """
    Checks if segment AB intersects segment P1P2.
    """
    intersects = segments_intersect(a, b, p1, p2)
    # print("--- Checking Interpretation 2 (Segments INTERSECT) ---")
    # print(f"Segment AB = {a} to {b}")
    # print(f"Segment P1P2 = {p1} to {p2}")
    # print(f"Do segment AB and segment P1P2 intersect? {intersects}")
    # print("-" * 30)
    return intersects
def calculate_distance(point1, point2):
    """
    Calculates the Euclidean distance between two points [x, y].
    """
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def find_neighbors(points, point_index, epsilon):
    """
    Find all points within 'epsilon' distance of the point at 'point_index'.
    """
    neighbors = []
    for i in range(len(points)):
        if i == point_index:
            continue
        if calculate_distance(points[point_index], points[i]) < epsilon:
            neighbors.append(i)
    return neighbors

def group_boxes_by_distance(boxes, epsilon, min_pts):
    """
    Groups a list of boxes ([x1, y1, x2, y2]) based on the distance between their centers.
    
    :param boxes: Your "input list boxes" (as a list of [x1, y1, x2, y2], e.g., [[x1a, y1a, x2a, y2a], ...])
    :param epsilon: The maximum distance between two box *centers* to be considered "neighbors".
    :param min_pts: The minimum number of boxes required to form a dense region (a cluster).
             noise: A list of boxes that didn't belong to any cluster.
    """
    
    # Convert boxes [x1, y1, x2, y2] to center points [x, y]
    # The DBSCAN logic will run on these points, but the output will be the original boxes.
    points = []
    for box in boxes:
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        points.append([center_x, center_y])

    # Keep track of which point has been visited.
    # -1 = unvisited, 0 = noise, >0 = cluster_id
    labels = [-1] * len(points)
    cluster_id = 0
    
    for i in range(len(points)):
        # If this point has already been visited, skip it
        if labels[i] != -1:
            continue
            
        # Find all neighbors of the current point
        neighbors = find_neighbors(points, i, epsilon)
        
        # If it doesn't have enough neighbors, mark as noise (for now)
        if len(neighbors) < min_pts:
            labels[i] = 0 # Mark as noise
            continue
            
        # --- This point is a good starting point for a new cluster ---
        cluster_id += 1
        labels[i] = cluster_id
        
        # Create a queue to process all neighbors
        queue = list(neighbors)
        
        while queue:
            current_point_index = queue.pop(0)
            
            # If this point was marked as noise, it's now part of this cluster
            if labels[current_point_index] == 0:
                labels[current_point_index] = cluster_id
            
            # If this point is unvisited, process it
            if labels[current_point_index] == -1:
                labels[current_point_index] = cluster_id
                
                # Find *its* neighbors and add them to the queue
                new_neighbors = find_neighbors(points, current_point_index, epsilon)
                
                # If it has enough neighbors, expand the cluster
                if len(new_neighbors) >= min_pts:
                    # Add all new, unvisited neighbors to the queue
                    for neighbor_index in new_neighbors:
                        if labels[neighbor_index] == -1:
                            queue.append(neighbor_index)
                            
    # --- Post-processing: Format the output ---
    clusters = []
    noise = []
    
    for j in range(1, cluster_id + 1):
        clusters.append([]) # Add a new empty list for this cluster
        
    for i in range(len(labels)):
        if labels[i] == 0:
            noise.append(boxes[i]) # Append the original box
        elif labels[i] > 0:
            clusters[labels[i] - 1].append(boxes[i]) # Append the original box
            
    return clusters, noise

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]
    
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)

        self.original_fps = self.config.get("original_fps", 24)
        polygon_pts = self.config.get("polygon", [])
        self.region = (
            Polygon(polygon_pts) if (polygon_pts and len(polygon_pts) >= 3) else None
        )
        # polygon_pts = zone_config.get("polygon", [])
        self.lines = self.config.get("lines", [])
        self.points = self.config.get("points", [])
        self.first_start = None
        self.tmp_evidence = []
        self.tmp_out_evidence = []
        self.num_in = []
        self.num_out = []
        self.tmp_poly = []
        self.box_show = [20, 50, 20, 50]
        self.draw = False
        self.len_check = self.config.get("len_check", 8)
        self.frame_id_raw = -6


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
    
    def _count_persons_in_polygon(self, frame_id):
        persons = []
        persons_in_pol = []
        for track in self.tracked_objects:
            det = track.detections[-1]
            if getattr(det, "frame_id", frame_id) != frame_id:
                continue
            if (
                track.track_id in self.ignore_track_ids or track.detections[-1].confidence < self.config.get("confidence_threshold", 0.1)
            ):
                continue
            if str(getattr(track, "class_name", "")).lower() != "person":
                continue
            persons.append(track)
            cx, cy = get_box_center(det.bbox)
            if is_point_inside_polygon((cx, cy), self.region):
                persons_in_pol.append(track)
        return persons, persons_in_pol

    def process_box(self, boxes):
        xmins = [b[0] for b in boxes]
        ymins = [b[1] for b in boxes]
        xmaxs = [b[2] for b in boxes]
        ymaxs = [b[3] for b in boxes]
        return [min(xmins), min(ymins), max(xmaxs), max(ymaxs)]

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        if self.frame_id_raw > 1000000: self.frame_id_raw = -6
        self.frame_id_raw += 6
        # frame_id = self.frame_id_raw + 1
        event_detections, event_confs, event_types = [], [], []
        persons, persons_in_pol = self._count_persons_in_polygon(frame_id)
        frame_id = self.frame_id_raw
        for track in persons_in_pol:
            for det in track.detections[-50:]:
                if det.params.get("subType", "") != "": continue
                det.params = {"subType": " "}
                self.tmp_evidence.append(det)
        logger.debug(f"LEN PERSON: {len(persons)}, {frame_id}")
        if len(persons) == 0:
            return event_detections, event_confs, event_types, frame
        in_per, out_per = self.find_in_and_out(persons)
        if self.first_start is None and len(in_per) > 0:
            self.first_start = frame_id
        logger.info(f"IN PER {len(in_per)}, OUT PER {len(out_per)}")
        for track in in_per:
            if track.track_id not in self.num_in: 
                for det in track.detections[-50:]:
                    det.params = {"subType": "StartMonitoring"}
                    self.tmp_evidence.append(det)
                self.num_in.append(track.track_id)
        all_boxes = [track.detections[-1].bbox for track in persons]
        grouped_boxes, noise = group_boxes_by_distance(all_boxes, MAX_DISTANCE, MIN_BOXES_IN_GROUP)
        for i, bboxes in enumerate(grouped_boxes):
            bbox = self.process_box(bboxes)
            self.set_tmp_poly(persons[0], -(i+2), bbox)
        
        if self.first_start is not None and (frame_id - self.first_start)//self.original_fps > 60 * 60:
            if len(self.tmp_out_evidence) > 0:
                event_detections.extend(self.tmp_evidence)
                event_detections.extend(self.tmp_out_evidence)
                event_detections.extend(self.tmp_poly)
                event_confs.append(1.0)
                event_types.append("MAINTENANCE")
                event_detections = [event_detections]
                self.tmp_out_evidence = []
                self.reset()
                return event_detections, event_confs, event_types, frame
            self.reset() 

        # if len(out_per) == 0 and len(self.tmp_out_evidence) > 0:
        #     event_detections.extend(self.tmp_evidence)
        #     event_detections.extend(self.tmp_out_evidence)
        #     event_detections.extend(self.tmp_poly)
        #     event_confs.append(1.0)
        #     event_types.append("MAINTENANCE")
        #     event_detections = [event_detections]
        #     self.tmp_out_evidence = []
        #     return event_detections, event_confs, event_types, frame
        
        for track in out_per:
            if track.track_id in self.num_in:
                self.num_in.remove(track.track_id)
                for det in track.detections[-50:]:
                    det.params = {"subType": "DoneMaintenance"}
                    self.tmp_out_evidence.append(det)
                continue
            if track.track_id not in self.num_out: 
                for det in track.detections[-50:]:
                    det.params = {"subType": "DoneMaintenance"}
                    self.tmp_out_evidence.append(det)
                self.num_out.append(track.track_id)
        if len(self.num_in) == len(self.num_out):
            if len(self.tmp_out_evidence) > 0:
                event_detections.extend(self.tmp_evidence)
                event_detections.extend(self.tmp_out_evidence)
                event_detections.extend(self.tmp_poly)
                event_confs.append(1.0)
                event_types.append("MAINTENANCE")
                event_detections = [event_detections]
                self.tmp_out_evidence = []
                self.reset()
                return event_detections, event_confs, event_types, frame
            self.reset()
            
        
        return event_detections, event_confs, event_types, frame
    
    def find_in_and_out(self, tracks):
        in_per, out_per = [], []
        for track in tracks:
            # logger.info(f"CHECKING LLLLINEEE {self.lines}")
            status = self.check_person_orient(track)
            if status == "IN":
                in_per.append(track)
            elif status == "OUT":
                out_per.append(track)
        return in_per, out_per
    
    def check_person_orient(self, track):
        for i, line in enumerate(self.lines):
            point_same, point_dif = None, None
            # logger.info(f"CHEKING {line}")
            for j, det in enumerate(track.detections[-20:][::-1]):
                cx, cy = get_box_center(det.bbox)
                # logger.info(f"CHECK BOX {[[cx, cy], self.points[i], line[0], line[1]]}, {check_segments_intersect([cx, cy], self.points[i], line[0], line[1])}")
                if point_same is None and not check_segments_intersect([cx, cy], self.points[i], line[0], line[1]):
                    point_same = (det, j)
                if point_dif is None and check_segments_intersect([cx, cy], self.points[i], line[0], line[1]):
                    point_dif = (det, j) 
                if point_dif is not None and point_same is not None:
                    if point_same[1] > point_dif[1]: return "IN"
                    else: return "OUT"
        return "None"
    
    def reset(self):
        self.tmp_poly = []
        self.first_start = None
        self.tmp_evidence = []
        self.tmp_out_evidence = []
        self.num_in = []
        self.num_out = []
        self.tmp_poly = []
        self.box_show = [20, 50, 20, 50]

    def raise_event(self):
        events = []
        for track in self.prev_lst[-1]:
            det = track.detections[-1]
            cx, cy = get_box_center(det.bbox)
            if is_point_inside_polygon((cx, cy), self.polygon):
                continue
            for detect in track.detections[-50:]:
                detect.params = {"subType": "GoingOut"}
                events.append(detect)
        if self.first_start is not None:
            events.append(self.first_start[-1][0].detections[-1])
        return events

    def is_transferin(self):
        a = self.prev_poly_lst_num[-self.len_check]/(self.prev_lst_num[-self.len_check]+1)
        b = self.prev_poly_lst_num[-1]/(self.prev_lst_num[-1]+1)
        if a < b:
            return True
        else:
            return False
    
    def is_transferout(self):
        a = self.prev_poly_lst_num[-self.len_check]/(self.prev_lst_num[-self.len_check]+1)
        b = self.prev_poly_lst_num[-1]/(self.prev_lst_num[-1]+1)
        if a > b:
            return True
        else:
            return False

    def is_goingout(self):
        if sum(self.prev_lst_num[-self.len_check:]) == 0: return True
        return False

    def set_tmp_poly(self, person, id, bbox_new):
        x = copy.deepcopy(person)
        x = x.detections[-1]
        x.track_id = id
        x.bbox = bbox_new
        x.confidence = 1.0
        self.tmp_poly.append(x)