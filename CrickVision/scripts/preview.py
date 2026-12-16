"""Export four evenly spaced annotated frames to one contact sheet."""
import argparse
from pathlib import Path
import cv2
import numpy as np

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    cap=cv2.VideoCapture(str(args.folder/'annotated.mp4'))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total<1:raise ValueError('Video has no frames')
    frames=[]
    for index in np.linspace(0,total-1,4).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
        ok,frame=cap.read()
        if not ok:raise ValueError(f'Could not read frame {index}')
        h,w=frame.shape[:2]
        frames.append(cv2.resize(frame,(480,round(480*h/w))))
    cap.release()
    sheet=np.vstack([np.hstack(frames[:2]),np.hstack(frames[2:])])
    cv2.imwrite(str(args.folder/'preview_contact_sheet.png'),sheet)
if __name__=='__main__':main()
