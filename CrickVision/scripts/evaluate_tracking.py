"""Identity-aware MOT evaluation against MANUALLY annotated frame-level ball tracks.

Requires optional `pip install motmetrics>=1.4,<2`.
Ground truth columns: frame,segment_id,track_id,x,y
Predicted CSV is produced by run_analysis.py; predicted-only Kalman points
are excluded (they are NOT detections).
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np


def readrows(path):
    with open(path,newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description='MOTA/IDF1 with explicit pixel-distance threshold')
    p.add_argument('--ground-truth',required=True,help='CSV frame,segment_id,track_id,x,y')
    p.add_argument('--predictions',required=True,help='outputs/real_run/frame_observations.csv')
    p.add_argument('--distance-threshold',type=float,default=18,help='max Euclidean center error (image pixels)')
    p.add_argument('--output',default='outputs/tracking_evaluation.json')
    a=p.parse_args()
    try:import motmetrics as mm
    except ImportError as exc:raise SystemExit('Run: python -m pip install "motmetrics>=1.4,<2"') from exc
    gt=readrows(a.ground_truth);pr=readrows(a.predictions)
    if not gt:raise SystemExit('Ground-truth file is empty')
    for col in ('frame','segment_id','track_id','x','y'):
        if col not in gt[0]:raise SystemExit(f'Ground-truth column missing: {col}')
    by_gt=defaultdict(list);by_pr=defaultdict(list)
    for r in gt:by_gt[(int(r['segment_id']),int(r['frame']))].append(r)
    for r in pr:
        if r['status']=='observed' and r['ball_x'] and r['ball_y']:
            by_pr[(int(r['segment_id']),int(r['frame']))].append(r)
    accum=mm.MOTAccumulator(auto_id=True)
    keys=sorted(set(by_gt)|set(by_pr))
    gt_map={};pr_map={}
    for key in keys:
        a_gt=by_gt[key];a_pr=by_pr[key]
        g_ids=[f"{key[0]}:{r['track_id']}" for r in a_gt]
        p_ids=[r['track_id'] for r in a_pr]
        distances=np.full((len(g_ids),len(p_ids)),np.nan)
        for i,g in enumerate(a_gt):
            for j,pred in enumerate(a_pr):
                d=np.hypot(float(g['x'])-float(pred['ball_x']),
                           float(g['y'])-float(pred['ball_y']))
                if d<=a.distance_threshold:distances[i,j]=d
        accum.update([gt_map.setdefault(k,len(gt_map)) for k in g_ids],
                     [pr_map.setdefault(k,len(pr_map)) for k in p_ids],distances)
    mh=mm.metrics.create()
    metric_names=['mota','idf1','num_switches','num_fragmentations','motp','num_misses','num_false_positives','precision','recall']
    result=mh.compute(accum,metrics=metric_names,name='crickvision').loc['crickvision']
    out={k:None if np.isnan(float(result[k])) else float(result[k]) for k in metric_names}
    out.update({'ground_truth':str(a.ground_truth),
        'predicted':str(a.predictions),'distance_threshold_px':a.distance_threshold,
        'evaluation_policy':'Only observed detections count; rejected/predicted positions excluded',
        'hota':'See scripts/evaluate_hota.py for single-ball box-based HOTA.'})
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
