"""프레임 -> 관절 좌표.

키트에서는 YoloPose만 DX-RT로 .dxnn 모델을 돌리는 클래스로 바꾼다.
나머지 코드는 Person만 쓰므로 그대로 둔다.
"""

from dataclasses import dataclass

import numpy as np

# COCO 17개 관절 번호
L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]  # fmt: skip


@dataclass
class Person:
    xy: np.ndarray  # (17, 2) 픽셀 좌표, y는 아래로 갈수록 커진다
    conf: np.ndarray  # (17,)
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    frame: float = 640.0  # 화면의 긴 변(픽셀)


class YoloPose:
    def __init__(self, model: str = "yolo26n-pose.pt", imgsz: int = 640, conf: float = 0.3):
        from ultralytics import YOLO

        self.model = YOLO(model)
        self.imgsz = imgsz
        self.conf = conf
        self.ms = (0.0, 0.0, 0.0)  # 마지막 장면의 전처리, 추론, 후처리 시간

    def __call__(self, frame: np.ndarray) -> Person | None:
        """가장 크게 잡힌 한 사람. 없으면 None."""
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=[0], verbose=False)[0]
        self.ms = tuple(r.speed[k] for k in ("preprocess", "inference", "postprocess"))
        if r.boxes is None or len(r.boxes) == 0:
            return None
        boxes = r.boxes.xyxy.cpu().numpy()
        i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        return Person(
            xy=r.keypoints.xy[i].cpu().numpy(),
            conf=r.keypoints.conf[i].cpu().numpy(),
            box=tuple(float(v) for v in boxes[i]),
            frame=float(max(frame.shape[:2])),
        )
