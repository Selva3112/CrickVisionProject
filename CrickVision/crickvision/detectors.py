"""Ultralytics YOLOv8 adapters. Import heavy dependencies only for real inference."""
from .types import Detection

ALIASES = {
    'cricketball': 'ball', 'cricket_ball': 'ball', 'sports ball': 'ball',
    'sports_ball': 'ball', 'ball': 'ball', 'batsman': 'batter',
    'batsmen': 'batter', 'batter': 'batter', 'player': 'batter',
    'stump': 'stumps', 'stumps': 'stumps', 'wickets': 'stumps',
    'pitch': 'pitch',
}


def normalize_label(value):
    v = str(value).strip().lower().replace('-', '_')
    return ALIASES.get(v, v)


class YOLODetector:
    def __init__(self, weights: str, conf: float = 0.22, imgsz: int = 640, device: str = 'auto'):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError('Install requirements: python -m pip install -r requirements.txt') from exc
        self.model = YOLO(str(weights))
        self.conf, self.imgsz = conf, imgsz
        self.device = None if device == 'auto' else device
        names = self.model.names
        self.names = {int(k): normalize_label(v) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
        if 'ball' not in self.names.values():
            raise ValueError(f'Weights do not contain a ball class: {self.names}. Train the supplied four-class data.yaml or use remapped weights.')

    def detect(self, frame, roi=None) -> list[Detection]:
        h, w = frame.shape[:2]
        if roi is None:
            im, offx, offy = frame, 0, 0
        else:
            x1,y1,x2,y2 = map(int, roi)
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                return []
            im, offx, offy = frame[y1:y2, x1:x2], x1, y1
        result = self.model.predict(im, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        out = []
        if result.boxes is None:
            return out
        for box in result.boxes:
            cls = int(box.cls.item())
            label = self.names.get(cls, str(cls))
            if label not in {'ball', 'batter', 'pitch', 'stumps'}:
                continue
            x1,y1,x2,y2 = [float(z) for z in box.xyxy[0].tolist()]
            out.append(Detection(label, (x1+offx,y1+offy,x2+offx,y2+offy),
                                 float(box.conf.item()), 'roi' if roi is not None else 'full_frame'))
        return out


class FPVClassifier:
    """Optional separately trained classifier with classes fpv and non_fpv.

    No default heuristics are mislabeled as a trained FPV classifier.
    """
    def __init__(self, weights, confidence_threshold=0.65):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.threshold = confidence_threshold

    def accept(self, frame):
        r = self.model.predict(frame, verbose=False)[0]
        if r.probs is None:
            raise ValueError('FPV weights must be a YOLO classification model, not a detector.')
        idx, prob = int(r.probs.top1), float(r.probs.top1conf)
        name = (r.names[idx] if isinstance(r.names, dict) else r.names[idx]).lower().replace('-', '_')
        return name in ('fpv', 'front_pitch', 'front_pitch_view') and prob >= self.threshold, prob

class BallAndContextDetector:
    """Keep the specialist's ball detections and the scene model's context boxes."""
    def __init__(self, context, ball):
        self.context = context
        self.ball = ball

    def detect(self, frame, roi=None):
        balls = [d for d in self.ball.detect(frame, roi) if d.label == 'ball']
        if roi is not None:
            return balls
        return balls + [d for d in self.context.detect(frame) if d.label != 'ball']
