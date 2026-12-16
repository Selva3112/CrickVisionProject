"""IoU HOTA for one visible ball and at most one reported track per frame.
With at most one pair per frame, the assignment at each IoU threshold is unique.
Provide annotation for the entire video, including all visible ball observations.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

def load(path, prediction):
    rows={}
    with open(path,newline='') as f:
        for row in csv.DictReader(f):
            if prediction and row['status']!='observed':continue
            frame=int(row['frame'])
            if frame in rows:raise ValueError(f'Expected one ball per frame: {frame}')
            track=(row['segment_id'],row['track_id'])
            prefix='ball_' if prediction else ''
            box=np.array([float(row[prefix+k]) for k in ('x1','y1','x2','y2')])
            if not np.isfinite(box).all() or (box[2:]<=box[:2]).any():raise ValueError(f'Invalid box at {frame}')
            rows[frame]=(track,box)
    return rows

def iou(a,b):
    intersection=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return intersection/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersection)

def evaluate(gt,pr):
    if not gt:raise ValueError('Ground truth has no visible observations')
    g=Counter(v[0] for v in gt.values());p=Counter(v[0] for v in pr.values())
    matches=[(gt[i][0],pr[i][0],iou(gt[i][1],pr[i][1])) for i in gt.keys() & pr.keys()]
    by_threshold=[]
    for alpha in np.arange(1,20)/20:
        pairs=Counter((a,b) for a,b,overlap in matches if overlap+1e-12>=alpha)
        tp=sum(pairs.values()); det=tp/(len(gt)+len(pr)-tp)
        assoc=sum(n*n/(g[a]+p[b]-n) for (a,b),n in pairs.items())/tp if tp else 0.
        by_threshold.append(dict(iou=round(float(alpha),2),hota=float(np.sqrt(det*assoc)),det_a=det,ass_a=assoc))
    return dict(HOTA=float(np.mean([r['hota'] for r in by_threshold])),by_threshold=by_threshold,
                policy='Visible GT, observed predictions, one ball per frame; fraction scale 0..1.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ground-truth',required=True);p.add_argument('--predictions',required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    report=evaluate(load(a.ground_truth,False),load(a.predictions,True))
    Path(a.output).write_text(json.dumps(report,indent=2));print(report['HOTA'])
