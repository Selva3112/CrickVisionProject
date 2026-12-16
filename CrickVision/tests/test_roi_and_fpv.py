import cv2
import numpy as np
from crickvision.types import Detection
from crickvision.tracking import DemoNearestTracker
from crickvision.pipeline import run_video

class RoiRecover:
    def __init__(self):self.frames=0;self.rois=0
    def detect(self,frame,roi=None):
        if roi is not None:
            self.rois+=1
            return [Detection('ball',(15,15,21,21),.8,source='roi')]
        self.frames+=1
        if self.frames==1:return [Detection('ball',(12,12,18,18),.9)]
        return []

class RejectAll:
    def accept(self,frame):return (False,.8)


def video(path):
    wr=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),25,(100,100))
    assert wr.isOpened()
    for i in range(6):wr.write(np.zeros((100,100,3),dtype=np.uint8))
    wr.release()


def test_roi_retries_after_full_frame_miss(tmp_path):
    path=tmp_path/'vid.mp4';video(path)
    detector=RoiRecover()
    result=run_video(path,tmp_path/'out',detector,DemoNearestTracker(),
        roi_refine=True,mode='synthetic_demo')
    assert detector.rois>0
    assert result['frames_with_observed_ball']==6


def test_fpv_rejects_all_without_fake_observations(tmp_path):
    path=tmp_path/'vid.mp4';video(path)
    result=run_video(path,tmp_path/'out2',RoiRecover(),DemoNearestTracker(),
        fpv_classifier=RejectAll(),mode='synthetic_demo')
    assert result['rejected_views']==6
    assert result['frames_with_observed_ball']==0
