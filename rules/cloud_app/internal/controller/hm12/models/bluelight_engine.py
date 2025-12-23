import joblib
import numpy as np
import cv2
from collections import deque
from typing import Dict, List, Tuple, Optional

class BlueLightEngineSVM:
    def __init__(
        self,
        model_path: str,
        hog_config: Dict,
        resize: Tuple[int, int] = (16, 16),
        v_bins: int = 8,
        smooth_win: int = 5,
        clahe_cliplimit: float = 2.0,
        clahe_tilegrid: Tuple[int, int] = (4, 4),
    ):
        self.model = joblib.load(model_path)
        self.hog_config = hog_config or {}
        self.resize = (int(resize[0]), int(resize[1]))  # (w, h)
        self.v_bins = int(v_bins)
        self.smooth_win = int(smooth_win)
        self.clahe_cliplimit = float(clahe_cliplimit)
        self.clahe_tilegrid = (int(clahe_tilegrid[0]), int(clahe_tilegrid[1]))
        self._hog = self._build_hog_descriptor(self.resize, self.hog_config)
        self._hog_dim = int(self._hog.getDescriptorSize())
        self._light_buffers: List[deque] = []
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_cliplimit,
            tileGridSize=self.clahe_tilegrid,
        )
    @staticmethod
    def _as_size(x: Tuple[int, int]) -> Tuple[int, int]:
        return (int(x[0]), int(x[1]))

    def _build_hog_descriptor(self, resize: Tuple[int, int], cfg: Dict) -> cv2.HOGDescriptor:
   
        orientations = int(cfg.get("orientations", 9))
        ppc = cfg.get("pixels_per_cell", (4, 4))
        cpb = cfg.get("cells_per_block", (2, 2))
        transform_sqrt = bool(cfg.get("transform_sqrt", True)) 

        cellSize = (int(ppc[0]), int(ppc[1]))          
        blockSize = (cellSize[0] * int(cpb[0]), cellSize[1] * int(cpb[1]))  
        blockStride = cellSize                           
        winSize = (int(resize[0]), int(resize[1]))     
        nbins = orientations

        hog = cv2.HOGDescriptor(
            _winSize=winSize,
            _blockSize=blockSize,
            _blockStride=blockStride,
            _cellSize=cellSize,
            _nbins=nbins,
            _derivAperture=1,
            _winSigma=-1.0,
            _histogramNormType=0,   # 0 = L2-Hys
            _L2HysThreshold=0.2,
            _gammaCorrection=transform_sqrt,
            _nlevels=64,
            _signedGradient=False,  # unsigned (0..180°) giống skimage default
        )
        return hog

    def init_buffers(self, num_positions: int):
        self._light_buffers = [deque(maxlen=self.smooth_win) for _ in range(num_positions)]

    def reset_buffers(self):
        for buff in self._light_buffers:
            buff.clear()

    def _empty_feature(self) -> np.ndarray:
        return np.zeros(self._get_feature_dim(), dtype=np.float64)

    def _get_feature_dim(self) -> int:
        return int(self._hog_dim + self.v_bins)

    def extract_features(self, roi_bgr: Optional[np.ndarray]) -> np.ndarray:
        if roi_bgr is None or roi_bgr.size == 0:
            return self._empty_feature()

        roi_resized = cv2.resize(roi_bgr, self.resize, interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        v_eq = self._clahe.apply(v_channel)
        hog_vec = self._hog.compute(v_eq).reshape(-1).astype(np.float64)  

        hist, _ = np.histogram(v_eq, bins=self.v_bins, range=(0, 256))
        hist = hist.astype(np.float64)
        hist = hist / (hist.sum() + 1e-6)

        feat = np.hstack([hog_vec, hist])  
        return feat

    def predict_single(self, roi_bgr: Optional[np.ndarray]) -> Tuple[int, float]:
        feat = self.extract_features(roi_bgr)

        if hasattr(self.model, "predict_proba"):
            prob = self.model.predict_proba([feat])[0]
            pred = int(np.argmax(prob))
            conf = float(prob[pred])
            return pred, conf

        pred = int(self.model.predict([feat])[0])
        if hasattr(self.model, "decision_function"):
            decision = self.model.decision_function([feat])[0]
            conf = float(1.0 / (1.0 + np.exp(-decision)))
        else:
            conf = 1.0 if pred == 1 else 0.0
        return pred, conf

    def predict_with_smoothing(self, rois_bgr: List[np.ndarray], position_indices: List[int]) -> List[bool]:
        if not self._light_buffers:
            max_pos = max(position_indices) if position_indices else -1
            self.init_buffers(max_pos + 1 if max_pos >= 0 else 0)

        results: List[bool] = []

        for roi, pos_idx in zip(rois_bgr, position_indices):
            pred, _ = self.predict_single(roi)

            if 0 <= pos_idx < len(self._light_buffers):
                self._light_buffers[pos_idx].append(pred)
                buf = self._light_buffers[pos_idx]
                if len(buf) > 0:
                    vote = sum(buf)
                    size = len(buf)
                    smoothed = (vote >= (size // 2 + 1))
                else:
                    smoothed = bool(pred)
            else:
                smoothed = bool(pred)

            results.append(smoothed)

        return results
