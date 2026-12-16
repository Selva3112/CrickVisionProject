"""Real inference: trained YOLOv8 checkpoint + DeepSORT + optional MediaPipe."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from crickvision.detectors import YOLODetector, FPVClassifier, BallAndContextDetector
from crickvision.tracking import DeepSortBallTracker
from crickvision.pipeline import run_video
from crickvision.view_model import ViewModel
from crickvision.calibration import PitchCalibration


def main():
    p=argparse.ArgumentParser(description='CrickVision: analyze real video using TRAINED ball YOLOv8 weights')
    p.add_argument('--video',required=True,help='Input cricket video (MP4, AVI...)')
    p.add_argument('--weights',required=True,help='Path to trained ball-aware best.pt')
    p.add_argument('--ball-weights',help='Optional specialist ball-only YOLO checkpoint')
    p.add_argument('--output',default='outputs/real_run')
    p.add_argument('--device',default='auto',help='cpu, 0 (CUDA GPU), or auto')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--conf',type=float,default=.22)
    p.add_argument('--fpv-weights',default=None,help='Optional separate FPV YOLO classification checkpoint')
    p.add_argument('--require-pitch-context',action='store_true',help='Experimental view filter requiring detector pitch class')
    p.add_argument('--roi-refine',action='store_true',help='Retry ball detection on predicted-centred ROI after a miss')
    p.add_argument('--pitch-calibration',default=None,
                   help='Optional per-scene four-corner calibration JSON; outputs 2D normalized pitch positions only')
    p.add_argument('--no-pose',action='store_true',help='Disable MediaPipe, useful for headless debugging')
    p.add_argument('--scene-cut-threshold',type=float,default=.52)
    p.add_argument('--variant',choices=list('ABCDEFG'),help='Optional Table I configuration; keep weights fixed for every variant')
    p.add_argument('--max-frames',type=int,default=None)
    args=p.parse_args()
    if not Path(args.weights).exists():
        p.error(f'Model checkpoint missing: {args.weights}. Train first (scripts/train_yolo.py).')
    variant=args.variant
    if variant:
        args.roi_refine=variant in ('E','F','G')
        args.no_pose=variant not in ('F','G')
        if variant in ('A','B','C'):
            args.fpv_weights=None
            args.require_pitch_context=False
            args.scene_cut_threshold=2.0
        elif not args.fpv_weights and not args.require_pitch_context:
            p.error('Variants D-G require --fpv-weights or --require-pitch-context')
    from crickvision.baselines import DetectionOnly, SortBallTracker
    tracker_factory={'A':DetectionOnly,'B':SortBallTracker}.get(variant,DeepSortBallTracker)
    pose=None
    if not args.no_pose:
        from crickvision.pose import MediaPipeBatterPose
        pose=MediaPipeBatterPose()
    detector=YOLODetector(args.weights,conf=args.conf,imgsz=args.imgsz,device=args.device)
    if args.ball_weights:
        ball=YOLODetector(args.ball_weights,conf=args.conf,imgsz=args.imgsz,device=args.device)
        detector=BallAndContextDetector(detector,ball)
    result=run_video(args.video,args.output,
        detector=detector,
        tracker=tracker_factory(),pose=pose,
        enable_events=variant in (None,'F','G'),quality_gate=variant=='G',
        fpv_classifier=(ViewModel(args.fpv_weights) if args.fpv_weights.endswith('.json') else FPVClassifier(args.fpv_weights)) if args.fpv_weights else None,
        mode='real_inference',roi_refine=args.roi_refine,
        require_pitch_context=args.require_pitch_context,
        scene_cut_threshold=args.scene_cut_threshold,
        min_ball_confidence=args.conf,max_frames=args.max_frames,
        pitch_calibration=PitchCalibration(args.pitch_calibration) if args.pitch_calibration else None,
        model_checkpoint=args.weights)
    result['table_i_variant']=variant
    result['ball_specialist_checkpoint']=args.ball_weights
    result['fpv_weights']=args.fpv_weights
    result['ball_confidence_threshold']=args.conf
    result['roi_enabled']=args.roi_refine
    (Path(args.output)/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
