"""Camera cut detection via adjacent-frame color histograms."""
import cv2

class SceneCutDetector:
    def __init__(self, threshold: float = 0.52):
        self.threshold = float(threshold)
        self.prev = None

    def update(self, frame) -> tuple[bool, float]:
        mini = cv2.resize(frame, (120, 72), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(mini, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        if self.prev is None:
            self.prev = hist
            return False, 0.0
        distance = cv2.compareHist(self.prev, hist, cv2.HISTCMP_BHATTACHARYYA)
        self.prev = hist
        return distance >= self.threshold, float(distance)
