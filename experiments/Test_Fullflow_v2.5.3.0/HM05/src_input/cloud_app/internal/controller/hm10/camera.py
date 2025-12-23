import cv2
import math
from loguru import logger
from shapely.geometry import Point, Polygon
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.hm10.detection import Detection
from cloud_app.internal.controller.hm10.track import Track
from cloud_app.internal.pkg.box import get_box_center, get_box_center_bottom


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.person_tracks = []
        self.forklift_tracks = []
        self.tracked_objects = []
        self.ignore_track_ids = []     # danh sách forklift đã tạo event 
        self.overlap_pairs = {}      # {(pid, fid): state}
        self.forklift_states = {}    # {fid: {"frames": n, "last_event": frame_id}}
        logger.info(f"[HM10] Camera {cam_id} initialized")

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

    #  UTILITIES
    # @staticmethod
    def _is_forklift_moving(self, track: Track, window: int = 20) -> bool:
        """Kiểm tra xe có di chuyển không."""
        if len(track.detections) < 2:
            return False
        start = track.detections[-window] if len(track.detections) > window else track.detections[0]
        end = track.detections[-1]
        sx, sy = get_box_center(start.bbox)
        ex, ey = get_box_center(end.bbox)
        dist = math.hypot(ex - sx, ey - sy)
        fx1, fy1, fx2, fy2 = track.bbox
        move_thresh = max(fx2 - fx1, fy2 - fy1) * 0.25
        return dist > move_thresh

    def _are_velocities_similar(self, vec1, vec2, cos_th=0.8, mag_ratio_th=0.5) -> bool:
        """So sánh vector vận tốc (hướng + tốc độ)."""
        vx1, vy1 = vec1
        vx2, vy2 = vec2
        mag1 = math.hypot(vx1, vy1)
        mag2 = math.hypot(vx2, vy2)
        if mag1 == 0 or mag2 == 0:
            return False
        cos_sim = (vx1 * vx2 + vy1 * vy2) / (mag1 * mag2)
        mag_ratio = abs(mag1 - mag2) / max(mag1, mag2)
        return cos_sim > cos_th and mag_ratio < mag_ratio_th

    def _spatial_overlap(self, person_bbox, forklift_bbox) -> bool:
        """Kiểm tra người có ở trong vùng xe (cabin hoặc càng)."""
        fx1, fy1, fx2, fy2 = forklift_bbox
        px1, py1, px2, py2 = person_bbox

        iou_th = self.config.get("hm10_iou_threshold", 0.1)
        inter_ratio_th = self.config.get("hm10_inter_ratio_threshold", 0.2)

        # Intersection
        inter_x1 = max(px1, fx1)
        inter_y1 = max(py1, fy1)
        inter_x2 = min(px2, fx2)
        inter_y2 = min(py2, fy2)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        person_area = max(1, (px2 - px1) * (py2 - py1))
        forklift_area = max(1, (fx2 - fx1) * (fy2 - fy1))
        iou = inter_area / float(person_area + forklift_area - inter_area)
        inter_ratio = inter_area / person_area

        forklift_poly = Polygon([
            (fx1, fy1), (fx2, fy1),
            (fx2, fy2), (fx1, fy2)
        ])
        person_center = Point(*get_box_center(person_bbox))
        person_bottom = Point(*get_box_center_bottom(person_bbox))

        return (
            forklift_poly.contains(person_center)
            or forklift_poly.contains(person_bottom)
            or iou > iou_th
            or inter_ratio > inter_ratio_th
        )

    #  OVERLAP PAIR STATE MANAGEMENT
    def _update_overlap_pairs(self, frame_id: int, persons: list[Track], forklifts: list[Track]):
        """Cập nhật danh sách các cặp (person, forklift) đang overlap."""
        active_pairs = {}
        active_keys = set()

        for fk in forklifts:
            for ps in persons:
                pid, fid = ps.track_id, fk.track_id
                if not self._spatial_overlap(ps.bbox, fk.bbox):
                    continue
                p_det = ps.detections[-1]
                f_det = fk.detections[-1]

                #  Kiểm tra cùng frame_id và video_url
                if p_det.frame_id != f_det.frame_id or p_det.video_url != f_det.video_url:
                    continue

                #  Kiểm tra overlap (dùng spatial_overlap )
                if not self._spatial_overlap(ps.bbox, fk.bbox):
                    continue

                key = (pid, fid)
                active_keys.add(key)
                person_center = get_box_center(ps.bbox)
                forklift_center = get_box_center(fk.bbox)

                if key not in self.overlap_pairs:
                    # bắt đầu overlap
                    self.overlap_pairs[key] = {
                        "start_frame": frame_id,
                        "person_history": [person_center],
                        "forklift_history": [forklift_center],
                        "last_seen": frame_id,
                    }
                else:
                    # cập nhật lịch sử vị trí
                    self.overlap_pairs[key]["person_history"].append(person_center)
                    self.overlap_pairs[key]["forklift_history"].append(forklift_center)
                    self.overlap_pairs[key]["last_seen"] = frame_id

                active_pairs[key] = self.overlap_pairs[key]
        # loại bỏ các cặp không còn overlap
        ended_keys = set(self.overlap_pairs.keys()) - active_keys
        for k in ended_keys:
            del self.overlap_pairs[k]

        return active_pairs

    #  MAIN EVENT CHECKING
    def event_checking(self, frame_id: int, frame=None):
        event_detections = []
        event_confs = []

        forklifts = [t for t in self.tracked_objects if t.class_name == "forklift"]
        persons = [t for t in self.tracked_objects if t.class_name == "person"]

        # cập nhật các cặp overlap hiện tại
        active_pairs = self._update_overlap_pairs(frame_id, persons, forklifts)
        # Map: {fid: [(pid, velocity_similar)]}
        onboard_map = {}

        cos_th = self.config.get("hm10_cos_threshold", 0.8)
        mag_ratio_th = self.config.get("hm10_mag_ratio_thresh", 0.5)
        confidence_th = self.config.get("confidence_threshold", 0.3)

        for (pid, fid), st in active_pairs.items():
            p_track = next((p for p in persons if p.track_id == pid), None)
            f_track = next((f for f in forklifts if f.track_id == fid), None)
            if not p_track or not f_track:
                continue
            if p_track.detections[-1].confidence < confidence_th:
                continue

            #  So khớp lại cùng frame/video trước khi xét vận tốc
            p_det = p_track.detections[-1]
            f_det = f_track.detections[-1]
            if p_det.frame_id != f_det.frame_id or p_det.video_url != f_det.video_url:
                continue
            
            p_hist = st["person_history"]
            f_hist = st["forklift_history"]

            if len(p_hist) >= 3 and len(f_hist) >= 3:
                # tính vector vận tốc trung bình
                vx_p = (p_hist[-1][0] - p_hist[0][0]) / len(p_hist)
                vy_p = (p_hist[-1][1] - p_hist[0][1]) / len(p_hist)
                vx_f = (f_hist[-1][0] - f_hist[0][0]) / len(f_hist)
                vy_f = (f_hist[-1][1] - f_hist[0][1]) / len(f_hist)

                same_vel = self._are_velocities_similar((vx_p, vy_p), (vx_f, vy_f), cos_th=cos_th, mag_ratio_th=mag_ratio_th)
                onboard_map.setdefault(fid, []).append((pid, same_vel))

        fps = self.config.get("camera_fps", 4)
        confirm_frames = int(self.config.get("number_of_seconds_to_confirm", 3) * fps)

        # Kiểm tra từng xe
        for fk in forklifts:
            fid = fk.track_id

            #  Nếu xe này đã có event, bỏ qua 
            if fid in self.ignore_track_ids:
                continue

            is_moving = self._is_forklift_moving(fk)
            person_list = onboard_map.get(fid, [])
            onboard_count = len(person_list)
            same_direction_count = sum(1 for _, ok in person_list if ok)

            if fid not in self.forklift_states:
                self.forklift_states[fid] = {"frames": 0, "last_event": -9999}

            # Điều kiện tích lũy frame
            if is_moving and onboard_count >= 2 and same_direction_count >= 2:
                self.forklift_states[fid]["frames"] += 1
            else:
                self.forklift_states[fid]["frames"] = 0

            logger.debug(
                f"[HM10] fid={fid} moving={is_moving} onboard={onboard_count} "
                f"same_dir={same_direction_count} frames={self.forklift_states[fid]['frames']} "
                f"confirm={confirm_frames}"
            )

            # Nếu xe đang di chuyển, có >=2 người và cùng hướng đủ thời gian → vi phạm
            if (
                is_moving
                and onboard_count >= 2
                and same_direction_count >= 2
                and self.forklift_states[fid]["frames"] >= confirm_frames
            ):
                logger.success(
                    f"[HM10] VIOLATION → Forklift {fid} moving with {onboard_count} people (same direction)"
                )

                event_detections.extend(fk.detections[-50:])
                 # === EXTEND BOX NGƯỜI ===
                for pid, same_vel in onboard_map.get(fid, []):
                    p_track = next((p for p in persons if p.track_id == pid), None)
                    if not p_track or not p_track.detections:
                        continue

                    p_det = p_track.detections[-1]
                    f_det = fk.detections[-1]

                    # kiểm tra cùng frame và video
                    if p_det.frame_id != f_det.frame_id or p_det.video_url != f_det.video_url:
                        continue

                    if not same_vel:
                        continue

                    event_detections.extend(p_track.detections[-50:])
                event_confs.append(0.95)
                self.ignore_track_ids.append(fid)  #  Đánh dấu xe đã bắn event
                self.forklift_states[fid]["last_event"] = frame_id

        return event_detections, event_confs, frame
