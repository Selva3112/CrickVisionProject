"""Optional manually calibrated *2-D normalized pitch plane* only.

A homography is invalid when the camera pans or a replay changes its view.
No depth, true bounce height, m/s speed, or LBW is estimated.
"""
import json
from pathlib import Path
import cv2
import numpy as np

class PitchCalibration:
    def __init__(self, config):
        data=json.loads(Path(config).read_text(encoding='utf-8'))
        if data.get('coordinate_system')!='normalized_pitch_plane':
            raise ValueError('Pitch calibration must declare coordinate_system=normalized_pitch_plane')
        self.transforms={}
        self.frame_sizes={}
        for key,spec in data['segments'].items():
            corners=np.asarray(spec['source_corners_xy'],dtype=np.float32)
            if corners.shape!=(4,2):raise ValueError('source_corners_xy needs four [x,y] points')
            if not cv2.isContourConvex(corners.reshape(-1,1,2).astype(np.int32)):
                raise ValueError('Pitch corners must form a convex four-point polygon')
            target=np.array([[0,0],[1,0],[1,1],[0,1]],np.float32)
            self.transforms[int(key)]=cv2.getPerspectiveTransform(corners,target)
            self.frame_sizes[int(key)]=tuple(spec['image_size'])

    def project(self,point,segment_id,frame_size):
        if segment_id not in self.transforms or tuple(frame_size)!=self.frame_sizes[segment_id]:return None
        original=np.array([[[float(point[0]),float(point[1])]]],np.float32)
        projected=cv2.perspectiveTransform(original,self.transforms[segment_id])[0,0]
        if not np.isfinite(projected).all():return None
        return (float(projected[0]),float(projected[1]))
