"""Batter-centered MediaPipe Pose and frame-space proximity cues."""
import math
import cv2
from .types import PoseObservation

SELECTED = {
    'left_shoulder':11, 'right_shoulder':12,
    'left_hip':23, 'right_hip':24,
    'left_knee':25, 'right_knee':26,
    'left_ankle':27, 'right_ankle':28,
    'left_wrist':15, 'right_wrist':16,
}


class MediaPipeBatterPose:
    def __init__(self):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError('Pose requires mediapipe==0.10.21 (see requirements.txt)') from exc
        if not hasattr(mp, 'solutions'):
            raise RuntimeError('MediaPipe legacy solutions API missing. Install mediapipe==0.10.21 as pinned.')
        self.processor = mp.solutions.pose.Pose(static_image_mode=False,
                    model_complexity=1, min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

    def reset(self):
        # At a scene cut use the same model, but avoid inaccurate pose pairing
        # via segment-reset in pipeline. It will reacquire on the next crop.
        self.processor.reset()

    def predict(self, frame, batter_box=None):
        if batter_box is None:
            return PoseObservation()
        h,w=frame.shape[:2]
        x1,y1,x2,y2 = batter_box
        pad_x=max(10,int((x2-x1)*0.15)); pad_y=max(10,int((y2-y1)*0.12))
        x1=max(0,int(x1)-pad_x); x2=min(w,int(x2)+pad_x)
        y1=max(0,int(y1)-pad_y); y2=min(h,int(y2)+pad_y)
        if x2-x1 < 30 or y2-y1 < 50:
            return PoseObservation()
        crop=frame[y1:y2,x1:x2]
        rgb=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
        result=self.processor.process(rgb)
        if not result.pose_landmarks:
            return PoseObservation()
        landmarks={}
        for k, idx in SELECTED.items():
            lm=result.pose_landmarks.landmark[idx]
            landmarks[k]=(float(x1+lm.x*(x2-x1)),float(y1+lm.y*(y2-y1)),float(lm.visibility))
        return PoseObservation(landmarks)

    def close(self):
        self.processor.close()


def normalized_ball_foot_distance(ball_xy, landmarks, min_visibility=0.5):
    """Relative image-plane distance, NOT calibrated physical distance or LBW."""
    def valid(name):
        obj=landmarks.get(name)
        return obj is not None and obj[2]>=min_visibility
    feet=[landmarks[k] for k in ('left_ankle','right_ankle') if valid(k)]
    shoulders=[landmarks[k] for k in ('left_shoulder','right_shoulder') if valid(k)]
    hips=[landmarks[k] for k in ('left_hip','right_hip') if valid(k)]
    if not (feet and shoulders and hips):
        return None
    foot=min(feet,key=lambda p:math.hypot(ball_xy[0]-p[0],ball_xy[1]-p[1]))
    shoulder=(sum(p[0] for p in shoulders)/len(shoulders),sum(p[1] for p in shoulders)/len(shoulders))
    hip=(sum(p[0] for p in hips)/len(hips),sum(p[1] for p in hips)/len(hips))
    scale=math.dist(shoulder, hip)
    if scale<5:
        return None
    return float(math.hypot(ball_xy[0]-foot[0],ball_xy[1]-foot[1])/(scale+1e-6))
