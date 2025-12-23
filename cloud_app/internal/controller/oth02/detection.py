from datetime import datetime
from cloud_app.internal.controller.base.detection import BaseDetection
from cloud_app.internal.pkg.box import extend_bbox


class Detection(BaseDetection):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @classmethod
    def process_bbox(cls, bbox, image_size=(1920, 1080)):
        bbox = extend_bbox(bbox, margin_ratio=0.1)
        x1, y1, x2, y2 = bbox
        x1 = x1 * image_size[0] / 1920
        x2 = x2 * image_size[0] / 1920
        y1 = y1 * image_size[1] / 1080
        y2 = y2 * image_size[1] / 1080
        bbox = [x1, y1, x2, y2]
        return bbox
