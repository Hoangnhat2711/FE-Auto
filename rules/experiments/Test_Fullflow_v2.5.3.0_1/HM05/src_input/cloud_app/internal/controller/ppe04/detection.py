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
        self.helmet_scores = msg["helmet_scores"]
        self.safety_vest_scores = msg["safety_vest_scores"]
        self.coverall_scores = msg["coverall_scores"]
        self.params = {}
    def get_helmet_score(self):
        return self.helmet_scores

    def get_safety_vest_score(self):
        return self.safety_vest_scores
    
    def get_coverall_score(self):
        return self.coverall_scores
    
    def to_dict(self):
        return {
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "track_id": self.track_id,
            "bbox": self.bbox,
            "detect_time": self.detect_time,
            "frame_id": self.frame_id,
            "helmet_scores": self.helmet_scores,
            "safety_vest_scores": self.safety_vest_scores,
            "coverall_scores": self.coverall_scores,
            "cam_id": self.cam_id,
            "video_url": self.video_url,
            "extra_information": self.extra_information,
            "params": self.params
        }

    @classmethod
    def detections_to_sv_detections(
        cls,
        ds_detections: list,
    ) -> sv.Detections:
        """
        Convert current app detections to sv.Detections
        """
        xyxy_list = np.array([det.bbox for det in ds_detections])
        class_ids = np.array([det.class_id for det in ds_detections])
        # track_ids = np.array([det.track_id for det in ds_detections])
        confidence_scores = np.array([det.confidence for det in ds_detections])

        class_names = [det.class_name for det in ds_detections]
        frame_ids = [det.frame_id for det in ds_detections]
        cam_ids = [det.cam_id for det in ds_detections]
        detect_times = [det.detect_time for det in ds_detections]
        video_urls = [det.video_url for det in ds_detections]
        helmet_scores = [det.helmet_scores for det in ds_detections]
        safety_vest_scores = [det.safety_vest_scores for det in ds_detections]
        coverall_scores = [det.coverall_scores for det in ds_detections]
        extra_informations = [det.extra_information for det in ds_detections]
        # print("det to sv_det: track_id", track_ids)

        data = {
            "class_name": class_names,
            "frame_id": frame_ids,
            "cam_id": cam_ids,
            "detect_time": detect_times,
            "video_url": video_urls,
            "helmet_scores": helmet_scores,
            "safety_vest_scores": safety_vest_scores,
            "coverall_scores": coverall_scores,
            "extra_informations": extra_informations
        }
        return sv.Detections(
            xyxy=xyxy_list,
            confidence=confidence_scores,
            class_id=class_ids,
            data=data,
        )

    @classmethod
    def sv_detections_to_detections(
        cls,
        sv_detections: sv.Detections,
    ) -> list:
        """
        Convert sv.Detections to current app detections
        """
        if len(sv_detections) == 0:
            # logger.info("No detections in sv_detections")
            return []
        detections = []
        xyxy_list = sv_detections.xyxy.tolist()
        confidence_scores = sv_detections.confidence.tolist()
        class_ids = sv_detections.class_id.tolist()
        track_ids = sv_detections.tracker_id.tolist()
        class_names = sv_detections.data["class_name"]
        frame_ids = sv_detections.data["frame_id"]
        cam_ids = sv_detections.data["cam_id"]
        detect_times = sv_detections.data["detect_time"]
        video_urls = sv_detections.data["video_url"]
        helmet_scores = sv_detections.data["helmet_scores"]
        safety_vest_scores = sv_detections.data["safety_vest_scores"]
        coverall_scores = sv_detections.data["coverall_scores"]
        confidence_scores = sv_detections.confidence
        extra_informations = sv_detections.data["extra_informations"]

        # labels = [f"#{tracker_id}" for tracker_id in sv_detections.tracker_id]
        # print("sv_det to det: Labels {}".format(labels))
        # print("sv_det to det: len detection {}".format(len(sv_detections)))

        for i in range(len(xyxy_list)):
            try:
                detections.append(
                    cls(
                        msg={
                            "xyxy": xyxy_list[i],
                            "confidence": confidence_scores[i],
                            "class_id": class_ids[i],
                            "class_name": class_names[i],
                            "track_id": track_ids[i],
                            "detect_time": detect_times[i],
                            "helmet_scores": helmet_scores[i],
                            "safety_vest_scores": safety_vest_scores[i],
                            "coverall_scores": coverall_scores[i]
                        },
                        frame_id=frame_ids[i],
                        cam_id=cam_ids[i],
                        video_url=video_urls[i],
                        extra_information=extra_informations[i]
                    )
                )
            except Exception as e:
                logger.error(f"Parse sv detection error: {e}")
        return detections