"""YOLOv8-Small training; weights will only exist AFTER training."""
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/context/data.yaml')
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--device',default='cpu',help="Use '0' if a CUDA GPU works in PyTorch")
    p.add_argument('--weights',default='models/yolov8s.pt',help='YOLOv8s pretrained start point, then fine-tuned on your dataset')
    p.add_argument('--project',default='runs/crickvision')
    p.add_argument('--name',default='ball_detector')
    args=p.parse_args()
    if not Path(args.data).is_file():
        p.error(f'Dataset YAML missing: {args.data}. Run scripts/prepare_dataset.py first.')
    from ultralytics import YOLO
    model=YOLO(args.weights)
    _=model.train(data=str(Path(args.data).resolve()),epochs=args.epochs,imgsz=args.imgsz,
        batch=args.batch,device=args.device,project=args.project,name=args.name,
        exist_ok=False,seed=42,deterministic=True,plots=True)
    location=Path(model.trainer.save_dir)
    print('Training logs:',location)
    print('Actual checkpoint:',location/'weights'/'best.pt')
    print('IMPORTANT: Training loss alone is NOT accuracy. Run evaluate_detector.py on held-out test labels.')

if __name__=='__main__':main()
