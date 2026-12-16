"""Compact front-pitch-view classifier, trained on reviewed still images."""
import json
from pathlib import Path
import cv2
import numpy as np

def features(frame):
    small = cv2.resize(frame, (64, 40), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    grid = cv2.resize(lab, (8, 5), interpolation=cv2.INTER_AREA).astype(float) / 255
    return grid.ravel()

class ViewModel:
    def __init__(self, path):
        model = json.loads(Path(path).read_text())
        self.weights = np.array(model['weights'])
        self.bias = model['bias']
        self.threshold = model['threshold']

    def accept(self, frame):
        score = np.clip(features(frame) @ self.weights + self.bias, -40, 40)
        probability = float(1 / (1 + np.exp(-score)))
        return probability >= self.threshold, probability
