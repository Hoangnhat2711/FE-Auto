from .track import Track
from cloud_app.internal.pkg.box import (
    is_two_boxs_intersecting,
    iou,
    get_box_ycenter,
)
from cloud_app.internal.pkg.geometry import is_point_inside_polygon, is_two_lines_intersect
from cloud_app.internal.pkg.point import get_center_point

def check_person_jump_off_object(person_track: Track, obj_track: Track):
    if len(person_track.detections) < 10 or len(obj_track.detections) < 10:
        return False
    if not is_two_boxs_intersecting(
        person_track.detections[-10].bbox, obj_track.detections[-10].bbox
    ):
        return False
    previous_box = person_track.detections[-10].bbox
    current_box = person_track.detections[-1].bbox
    if iou(previous_box, current_box) > 0.3:
        return False
    if get_box_ycenter(current_box) > get_box_ycenter(previous_box):
        return False
    return True


def check_person_climb_on_object(person_track: Track, obj_track: Track):
    if len(person_track.detections) < 10 or len(obj_track.detections) < 10:
        return False
    if not is_two_boxs_intersecting(
        person_track.detections[-1].bbox, obj_track.detections[-1].bbox
    ):
        return False
    previous_box = person_track.detections[-10].bbox
    current_box = person_track.detections[-1].bbox

    if iou(current_box, obj_track.detections[-1].bbox) > 0.3:
        return False
    if iou(previous_box, current_box) > 0.3:
        return False
    if get_box_ycenter(current_box) < get_box_ycenter(previous_box):
        return False
    return True

def check_person_cross_line(person_track: Track, truck_track: list[Track], line: list):
    if len(person_track.detections) < 20:
        return False

    center1 = get_center_point(person_track.detections[-1].bbox)
    center2 = get_center_point(person_track.detections[-10].bbox)
    x1, y1, x2, y2 = person_track.detections[-1].bbox
    line_person1 = [center1, center2]
    line_person2 = [person_track.detections[-20].bbox[-2:], person_track.detections[-1].bbox[-2:]]


    if is_two_lines_intersect(line_person1, line) and is_two_lines_intersect(line_person2, line):
        for track in truck_track:
            a, b, c, d = track.detections[-1].bbox
            polygon = [[a, b], [c, b], [c, d], [a, d]]
            if is_point_inside_polygon((x1, y2), polygon) and track.detections[-1].frame_id == person_track.detections[-1].frame_id:
                return False
        return True
    return False