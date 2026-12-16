"""Delivery evidence is a hypothesis, never a confirmed cricket ruling."""
from collections import deque
from .types import EventHypothesis


def point_inside(point, box, margin=12):
    if box is None:
        return False
    x,y=point; x1,y1,x2,y2=box
    return x1-margin<=x<=x2+margin and y1-margin<=y<=y2+margin


class DeliveryEventEngine:
    def __init__(self, proximity_threshold=0.75):
        self.proximity_threshold=proximity_threshold
        self.reset()

    def reset(self):
        self.history=deque(maxlen=4)
        self.active_id=None
        self.seen_release=False
        self.last_bounce=-10000
        self.last_proximity=-10000
        self.events=[]

    def update(self, frame_idx, fps, segment, track, foot_distance, pitch_box):
        if track is None or track.status != 'observed':
            self.history.clear()  # never infer events over a detection gap
            return []
        if track.track_id != self.active_id:
            self.reset()
            self.active_id=track.track_id
        proposed=[]
        self.history.append((frame_idx,track.x,track.y,float(track.confidence or 0)))
        if len(self.history)>=3 and not self.seen_release:
            first=self.history[0]
            proposed.append(EventHypothesis('release_review_candidate',first[0],first[0]/fps,segment,
                round(min(0.65,0.4+0.25*first[3]),3),
                'First three consecutive ball detections; true hand-release not established'))
            self.seen_release=True
        if len(self.history)>=3 and frame_idx-self.last_bounce>12:
            a,b,c=list(self.history)[-3:]
            # Strictly adjacent observed frames and visible pitch context.
            if b[0]==a[0]+1 and c[0]==b[0]+1:
                dy1=b[2]-a[2]; dy2=c[2]-b[2]
                if dy1>2.5 and dy2 < -2.5 and point_inside((b[1],b[2]),pitch_box):
                    proposed.append(EventHypothesis('bounce_review_candidate',b[0],b[0]/fps,segment,
                        round(min(0.69,min(a[3],b[3],c[3])*0.65),3),
                        'Image-plane y-direction change inside detected pitch; not calibrated ground contact'))
                    self.last_bounce=frame_idx
        if (foot_distance is not None and foot_distance<=self.proximity_threshold
                and frame_idx-self.last_proximity>10 and (track.confidence or 0)>0.4):
            proposed.append(EventHypothesis('proximity_review_candidate',frame_idx,frame_idx/fps,segment,
                round(min(0.75,(track.confidence or 0)*0.7),3),
                'Image-plane ball/ankle normalized proximity; not bat/pad contact or LBW'))
            self.last_proximity=frame_idx
        self.events.extend(proposed)
        return proposed
