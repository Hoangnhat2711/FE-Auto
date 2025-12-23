from datetime import datetime
from cloud_app.internal.controller.base.detection import BaseDetection
import supervision as sv
import numpy as np


class Detection(BaseDetection):
    def __init__(
        self,
        msg: dict,
        frame_id: int,
        cam_id: str,
        video_url: str,
        image_size=(1920, 1080),
    ):
        super().__init__(
            msg=msg,
            frame_id=frame_id,
            cam_id=cam_id,
            video_url=video_url,
            image_size=image_size,
        )

    @classmethod
    def detections_to_sv_detections(
        cls,
        ds_detections: list,
    ) -> sv.Detections:
        """
        Convert current app detections to sv.Detections
        """
        xyxy_list = np.array([det.bbox for det in ds_detections]).reshape(-1, 4)
        class_ids = np.array([det.class_id for det in ds_detections])
        confidence_scores = np.array([det.confidence for det in ds_detections])

        class_names = [det.class_name for det in ds_detections]
        frame_ids = [det.frame_id for det in ds_detections]
        cam_ids = [det.cam_id for det in ds_detections]
        detect_times = [det.detect_time for det in ds_detections]
        video_urls = [det.video_url for det in ds_detections]

        data = {
            "class_name": class_names,
            "frame_id": frame_ids,
            "cam_id": cam_ids,
            "detect_time": detect_times,
            "video_url": video_urls,
        }

        sv_detections = sv.Detections(
            xyxy=xyxy_list,
            confidence=confidence_scores,
            class_id=class_ids,
            data=data,
        )
        return sv_detections