"""Generate an intentionally synthetic cricket-like animation and scripted labels."""
import argparse
import json
import math
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from crickvision.types import Detection, PoseObservation
from crickvision.pipeline import run_video
from crickvision.tracking import DemoNearestTracker

FRAME_W,FRAME_H=800,450


def _ball(frame):
    j=frame if frame<65 else frame-65
    # Segment 1: path has synthetic y-direction reversal near frame 31.
    if frame<65:
        x=130+8.8*j
        y=(165+7.5*j if j<=30 else (390-5*(j-30) if j<=36 else 360+0.6*(j-36)))
    else:
        x=145+10*j
        y=155+6*j
    return (float(x),float(y))


def draw_frame(frame):
    im=np.full((FRAME_H,FRAME_W,3),(30,98,35),np.uint8)
    im[90:418,95:705]=(76,167,182)
    cv2.rectangle(im,(110,190),(700,410),(125,175,195),-1)
    cv2.rectangle(im,(640,102),(660,405),(235,235,235),-1)
    cv2.rectangle(im,(95,90),(705,418),(255,255,255),2)
    # Batter placed at far right; pose points align with illustrative body.
    cv2.circle(im,(665,207),23,(180,180,225),-1)
    cv2.line(im,(664,226),(655,304),(170,170,205),19)
    cv2.line(im,(655,298),(643,373),(220,195,180),13)
    cv2.line(im,(655,300),(683,383),(220,195,180),13)
    cv2.line(im,(652,247),(620,287),(160,160,220),12)
    cv2.putText(im,f'SYNTHETIC frame {frame}',(12,40),cv2.FONT_HERSHEY_SIMPLEX,.62,(245,245,245),2)
    if frame>=65:
        # Abrupt scene palette switch to test scene-cut resetting.
        im[:,:]=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
        im[:,:,0]=(im[:,:,0]+85)%180
        im=cv2.cvtColor(im,cv2.COLOR_HSV2BGR)
    if frame not in (12,13,34,35,71):
        x,y=_ball(frame)
        cv2.circle(im,(int(x),int(y)),6,(235,235,235),-1)
    return im


class ScriptedDetector:
    """Uses known generated coordinates (NOT computer-vision predictions)."""
    def __init__(self):self.frame=0
    def detect(self,im,roi=None):
        i=self.frame
        # called once per frame in synthetic demo; no ROI refinement used
        x,y=_ball(i)
        missed=i in (12,13,34,35,71)
        boxes=[Detection('pitch',(95,90,705,418),.98),
               Detection('batter',(602,170,711,407),.95)]
        if not missed and 0<=x<FRAME_W and 0<=y<FRAME_H:
            boxes.append(Detection('ball',(x-7,y-7,x+7,y+7),.90 if i%7 else .78))
        self.frame+=1
        return boxes


class ScriptedPose:
    def predict(self,frame,box):
        # Known fixed ground-truth-like design points. Not MediaPipe output.
        pts={'left_shoulder':(651.,238.,.98),'right_shoulder':(672.,238.,.98),
             'left_hip':(651.,295.,.97),'right_hip':(670.,297.,.95),
             'left_ankle':(643.,374.,.98),'right_ankle':(683.,383.,.97),
             'left_knee':(646.,338.,.95),'right_knee':(676.,340.,.95)}
        return PoseObservation(pts)
    def close(self):pass


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='outputs/sample_demo')
    p.add_argument('--frames',type=int,default=92)
    a=p.parse_args()
    output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    if a.frames<6:p.error('--frames must be at least 6')
    path=output/'synthetic_input.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),25,(FRAME_W,FRAME_H))
    if not writer.isOpened():raise RuntimeError('Cannot create demo video; OpenCV MP4 codec unavailable')
    for i in range(a.frames):writer.write(draw_frame(i))
    writer.release()
    summary=run_video(path,output,ScriptedDetector(),DemoNearestTracker(),pose=ScriptedPose(),
                      mode='synthetic_demo',scene_cut_threshold=.50)
    (output/'DEMO_NOT_RESEARCH_RESULTS.txt').write_text(
        'SYNTHETIC DEMONSTRATION ONLY\n\nVideo frames, bounding boxes and body keypoints are programmatically created.\n'
        'No YOLOv8, DeepSORT or MediaPipe model was run.\n'
        'The output proves export and event-pipeline logic only, not detection accuracy, tracking accuracy,\n'
        'physical bounce localization, or performance on real cricket broadcasts.\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
