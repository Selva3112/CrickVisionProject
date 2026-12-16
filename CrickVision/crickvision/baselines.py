"""Detection-only and SORT baselines for the paper's controlled ablations."""
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from .types import TrackPoint

class DetectionOnly:
    unassociated=True
    def reset(self):
        pass

    def update(self, frame, detections):
        if not detections:return None
        box=max(detections,key=lambda d:d.confidence)
        return TrackPoint('unassociated',*box.center,box.confidence,'observed',box.xyxy,box.source)

def measurement(box):
    x1,y1,x2,y2=box
    w,h=max(1,x2-x1),max(1,y2-y1)
    return np.float32([[(x1+x2)/2],[(y1+y2)/2],[w*h],[w/h]])

def rectangle(state):
    x,y,area,ratio=state[:4,0]
    w=np.sqrt(max(1,area)*max(.01,ratio))
    h=max(1,area)/w
    return (float(x-w/2),float(y-h/2),float(x+w/2),float(y+h/2))

def overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-x*y
    return x*y/max(1,union)

class MotionTrack:
    def __init__(self, key, detection):
        self.key=key
        self.filter=cv2.KalmanFilter(7,4)
        self.filter.transitionMatrix=np.eye(7,dtype=np.float32)
        transition=self.filter.transitionMatrix.copy()
        transition[0,4]=transition[1,5]=transition[2,6]=1
        self.filter.transitionMatrix=transition
        self.filter.measurementMatrix=np.eye(4,7,dtype=np.float32)
        self.filter.processNoiseCov=np.diag([1,1,1,.01,.01,.01,.0001]).astype('float32')
        self.filter.measurementNoiseCov=np.diag([1,1,10,10]).astype('float32')
        self.filter.errorCovPost=np.diag([10,10,10,10,1000,1000,1000]).astype('float32')
        self.filter.statePost=np.vstack([measurement(detection.xyxy),np.zeros((3,1),np.float32)])
        self.hits=1;self.gap=0;self.detection=detection;self.box=detection.xyxy

    def predict(self):
        self.box=rectangle(self.filter.predict())
        self.gap+=1;self.detection=None

    def correct(self,detection):
        self.filter.correct(measurement(detection.xyxy))
        self.gap=0;self.hits+=1;self.box=detection.xyxy;self.detection=detection

class SortBallTracker:
    def __init__(self,max_age=7):
        self.max_age=max_age
        self.reset()

    def reset(self):
        self.tracks=[];self.serial=0;self.previous=None

    def update(self,frame,detections):
        for t in self.tracks:t.predict()
        assigned=set()
        if self.tracks and detections:
            scores=np.array([[overlap(t.box,d.xyxy) for d in detections] for t in self.tracks])
            ri,ci=linear_sum_assignment(-scores)
            for r,c in zip(ri,ci):
                if scores[r,c]>=.3:
                    self.tracks[r].correct(detections[c]);assigned.add(c)
        for j,d in enumerate(detections):
            if j not in assigned:
                self.serial+=1;self.tracks.append(MotionTrack(str(self.serial),d))
        self.tracks=[t for t in self.tracks if t.gap<=self.max_age]
        confirmed=[t for t in self.tracks if t.hits>=2]
        if not confirmed:return None
        t=min(confirmed,key=lambda t:(t.gap,t.key!=self.previous))
        self.previous=t.key
        x1,y1,x2,y2=t.box
        return TrackPoint(t.key,(x1+x2)/2,(y1+y2)/2,t.detection.confidence if t.detection else None,
                          'observed' if t.detection else 'predicted',t.box,
                          t.detection.source if t.detection else 'kalman',t.gap)
