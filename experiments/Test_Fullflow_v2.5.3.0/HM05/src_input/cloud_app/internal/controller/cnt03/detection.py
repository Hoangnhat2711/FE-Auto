import numpy as np
import supervision as sv
from loguru import logger
from datetime import datetime
from cloud_app.internal.controller.base.detection import BaseDetection

class Detection(BaseDetection):
    def __init__(
        self,
        msg: dict,
        frame_id: int,
        cam_id: str,
        video_url: str,
        image_size=(1920, 1080),
        extra_information: dict = {}
    ):
        super().__init__(
            msg=msg,
            frame_id=frame_id,
            cam_id=cam_id,
            video_url=video_url,
            image_size=image_size,
            extra_information=extra_information
        )
        self.door_scores = msg.get("door_scores")

    def door_score(self):
        door_score = self.door_scores
        return door_score

    def get_center(self):
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def to_dict(self):
        return {
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "track_id": self.track_id,
            "bbox": self.bbox,
            "detect_time": self.detect_time,
            "frame_id": self.frame_id,
            "door_scores": self.door_scores,
            "cam_id": self.cam_id,
            "video_url": self.video_url,
            "extra_information": self.extra_information
        }

    @classmethod
    def detections_to_sv_detections(cls, ds_detections: list) -> sv.Detections:
        xyxy_list = np.array([det.bbox for det in ds_detections])
        class_ids = np.array([det.class_id for det in ds_detections])
        confidence_scores = np.array([det.confidence for det in ds_detections])

        data = {
            "class_name": [det.class_name for det in ds_detections],
            "frame_id": [det.frame_id for det in ds_detections],
            "cam_id": [det.cam_id for det in ds_detections],
            "detect_time": [det.detect_time for det in ds_detections],
            "video_url": [det.video_url for det in ds_detections],
            "door_scores": [det.door_scores for det in ds_detections],
            "extra_informations": [det.extra_information for det in ds_detections],
        }

        return sv.Detections(
            xyxy=xyxy_list,
            confidence=confidence_scores,
            class_id=class_ids,
            data=data,
        )

    @classmethod
    def sv_detections_to_detections(cls, sv_detections: sv.Detections) -> list:
        if len(sv_detections) == 0:
            return []

        detections = []
        for i in range(len(sv_detections.xyxy)):
            try:
                detections.append(
                    cls(
                        msg={
                            "xyxy": sv_detections.xyxy[i].tolist(),
                            "confidence": sv_detections.confidence[i],
                            "class_id": sv_detections.class_id[i],
                            "class_name": sv_detections.data["class_name"][i],
                            "track_id": sv_detections.tracker_id[i],
                            "detect_time": sv_detections.data["detect_time"][i],
                            "door_scores": sv_detections.data["door_scores"][i]
                        },
                        frame_id=sv_detections.data["frame_id"][i],
                        cam_id=sv_detections.data["cam_id"][i],
                        video_url=sv_detections.data["video_url"][i],
                        extra_information=sv_detections.data["extra_informations"][i]
                    )
                )
            except Exception as e:
                logger.error(f"Parse sv detection error: {e}")
        return detections