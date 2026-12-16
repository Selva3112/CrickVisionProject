"""Optional binary FPV classifier; needs your own front-pitch/non-front-pitch images.

Folder layout:
 data/fpv/train/fpv/*.jpg, data/fpv/train/non_fpv/*.jpg
 data/fpv/val/fpv/*.jpg, data/fpv/val/non_fpv/*.jpg
"""
from pathlib import Path
import argparse


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/fpv')
    p.add_argument('--device',default='cpu')
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--imgsz',type=int,default=224)
    a=p.parse_args()
    folder=Path(a.data)
    for subset in ('train','val'):
        for label in ('fpv','non_fpv'):
            if not (folder/subset/label).is_dir():
                p.error(f'Missing {folder/subset/label}; supply your own labeled FPV classification images')
    from ultralytics import YOLO
    model=YOLO('yolov8n-cls.pt')
    model.train(data=str(folder.resolve()),epochs=a.epochs,batch=a.batch,imgsz=a.imgsz,
                device=a.device,project='runs/crickvision',name='fpv_classifier',seed=42)
    print('FPV validation results are in model run directory. Evaluate on a separate held-out video set.')

if __name__=='__main__':main()
