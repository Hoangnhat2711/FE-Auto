from .track import Track
from cloud_app.internal.pkg.box import (
    is_two_boxs_intersecting,
    iou,
    get_box_ycenter,
)
from cloud_app.internal.pkg.geometry import is_point_inside_polygon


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
    if get_box_ycenter(current_box) > get_box_ycenter(
        obj_track.detections[-10].bbox
    ):
        return False
    if get_box_ycenter(previous_box) < get_box_ycenter(
        obj_track.detections[-10].bbox
    ):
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
    if get_box_ycenter(previous_box) > get_box_ycenter(
        obj_track.detections[-1].bbox
    ):
        return False
    if get_box_ycenter(current_box) < get_box_ycenter(
        obj_track.detections[-1].bbox
    ):
        return False
    return True
