"""DeepSORT association for real video; explicitly separate demo tracker."""
from .types import TrackPoint
import math


class DeepSortBallTracker:
    def __init__(self, max_age=7, n_init=2):
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
        except ImportError as exc:
            raise RuntimeError('Install deep-sort-realtime from requirements.txt') from exc
        self.DeepSort = DeepSort
        self.max_age, self.n_init = max_age, n_init
        self.reset()

    def reset(self):
        if hasattr(self,'tracker'):
            self.tracker.delete_all_tracks()
            self.previous_id=None
            return
        self.tracker = self.DeepSort(max_age=self.max_age, n_init=self.n_init,
                                     embedder='mobilenet', bgr=True)
        self.previous_id = None

    def update(self, frame, ball_detections) -> TrackPoint | None:
        raw = []
        for d in ball_detections:
            x1,y1,x2,y2 = d.xyxy
            raw.append(([x1, y1, max(1.0,x2-x1), max(1.0,y2-y1)], d.confidence, 'ball'))
        tracks = self.tracker.update_tracks(raw, frame=frame, others=[d.source for d in ball_detections])
        eligible = [t for t in tracks if t.is_confirmed() and t.time_since_update <= self.max_age]
        if not eligible:
            return None
        # Only one ball trajectory is retained per delivery.
        eligible.sort(key=lambda t: (t.time_since_update, str(t.track_id) != str(self.previous_id)))
        t = eligible[0]
        original = t.to_ltrb(orig=True, orig_strict=True)
        observed = original is not None
        bb = original if observed else t.to_ltrb()
        if bb is None:
            return None
        x1,y1,x2,y2 = [float(v) for v in bb]
        self.previous_id = t.track_id
        conf = t.get_det_conf() if observed else None
        return TrackPoint(str(t.track_id), (x1+x2)/2, (y1+y2)/2,
                          float(conf) if conf is not None else None,
                          'observed' if observed else 'predicted', (x1,y1,x2,y2),
                          source=t.get_det_supplementary() if observed else 'kalman', gap_frames=t.time_since_update)


class DemoNearestTracker:
    """Small deterministic tracker used ONLY in synthetic-demo mode.

    Do not use this to claim DeepSORT quality, IDF1, or speed.
    """
    def __init__(self, max_age=7, n_init=1):
        self.max_age = max_age
        self.reset()

    def reset(self):
        self.last = None
        self.prev = None
        self.missed = 0
        self.track_counter = 0

    def update(self, frame, ball_detections):
        if ball_detections:
            if self.last is None:
                chosen = max(ball_detections, key=lambda d: d.confidence)
                self.track_counter += 1
            else:
                chosen = min(ball_detections, key=lambda d: math.dist(d.center, self.last.center))
            self.prev, self.last = self.last, chosen
            self.missed = 0
            x,y = chosen.center
            return TrackPoint(str(self.track_counter), x, y, chosen.confidence,
                              'observed', chosen.xyxy, source=chosen.source)
        if self.last is None or self.missed >= self.max_age:
            self.last = None
            return None
        self.missed += 1
        # Demo prediction intentionally simple, never treated as a detection.
        dx = dy = 0.0
        if self.prev is not None:
            dx = self.last.center[0] - self.prev.center[0]
            dy = self.last.center[1] - self.prev.center[1]
        x,y = self.last.center
        x += dx*self.missed
        y += dy*self.missed
        w = self.last.xyxy[2]-self.last.xyxy[0]
        h = self.last.xyxy[3]-self.last.xyxy[1]
        return TrackPoint(str(self.track_counter),x,y,None,'predicted',
                          (x-w/2,y-h/2,x+w/2,y+h/2),gap_frames=self.missed)
