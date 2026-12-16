"""Ground-truth event matching with frame tolerance; no invented scores."""
import argparse,csv,json
from pathlib import Path


def score_events(predicted,ground_truth,tolerance):
    p=sorted(predicted,key=lambda x:(x['kind'],int(x['frame'])))
    g=sorted(ground_truth,key=lambda x:(x['kind'],int(x['frame'])))
    used=set(); errors=[]; hits=0
    for e in p:
        candidates=[(abs(int(e['frame'])-int(x['frame'])),j)
                   for j,x in enumerate(g) if j not in used and x['kind']==e['kind']
                   and str(x.get('segment_id',''))==str(e.get('segment_id',''))
                   and abs(int(e['frame'])-int(x['frame']))<=tolerance]
        if candidates:
            err,j=min(candidates); used.add(j);hits+=1;errors.append(err)
    precision=hits/len(p) if p else (1.0 if not g else 0.0)
    recall=hits/len(g) if g else (1.0 if not p else 0.0)
    return {'predicted_events':len(p),'ground_truth_events':len(g),'true_positives':hits,
            'false_positives':len(p)-hits,'false_negatives':len(g)-hits,
            'precision':precision,'recall':recall,
            'f1':2*precision*recall/(precision+recall) if precision+recall else 0.,
            'mean_absolute_frame_error':sum(errors)/len(errors) if errors else None,
            'tolerance_frames':tolerance}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--predictions',required=True,help='delivery_events.json')
    p.add_argument('--ground-truth',required=True,help='CSV with kind,frame,segment_id')
    p.add_argument('--tolerance',type=int,default=3)
    p.add_argument('--output',default='outputs/event_evaluation.json')
    a=p.parse_args()
    predicted=json.loads(Path(a.predictions).read_text())['events']
    with open(a.ground_truth,newline='',encoding='utf-8') as f:
        truth=list(csv.DictReader(f))
    needed={'kind','frame','segment_id'}
    if truth and not needed.issubset(truth[0]):p.error('Ground truth CSV must include kind,frame,segment_id')
    score=score_events(predicted,truth,a.tolerance)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(score,indent=2),encoding='utf-8')
    print(json.dumps(score,indent=2))

if __name__=='__main__':main()
