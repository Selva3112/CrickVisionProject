"""Paper figures and per-segment evidence derived from the current run."""
import csv
import json
from itertools import groupby
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def write_evidence(output, rows, events, mode, deliveries):
    intervals = []
    for segment, grouped in groupby(rows, key=lambda r: r['segment_id']):
        frames = list(grouped)
        intervals.append(dict(segment_id=segment, first_frame=frames[0]['frame'],
                              last_frame=frames[-1]['frame'], accepted_frames=sum('rejected' not in r['view_status'] for r in frames),
                              events=[e for e in events if e['segment_id'] == segment]))
    (output/'delivery_events.json').write_text(json.dumps(dict(mode=mode, intervals=intervals, deliveries=deliveries,
        events=events, warning='Intervals follow camera segments; candidates require review.'),indent=2))
    with (output/'audit_log.csv').open('w',newline='') as stream:
        log=csv.writer(stream)
        log.writerow(['frame','segment','action','detail'])
        for r in rows:
            if r['notes']: log.writerow([r['frame'],r['segment_id'],r['notes'],r['cut_score']])
            if 'rejected' in r['view_status'] or r['status']!='observed':
                log.writerow([r['frame'],r['segment_id'],r['view_status'],r['quality_flag']])
        for e in events:
            log.writerow([e['frame'],e['segment_id'],e['kind'],e['evidence']])
    if not rows: return
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    for i, interval in enumerate(intervals):
        part=rows[interval['first_frame']:interval['last_frame']+1]
        ax.plot([r['frame'] for r in part],[r['ball_to_foot_norm'] if r['ball_to_foot_norm']!='' else np.nan for r in part],
                color='#155b77',lw=2,label='Observed proximity' if i==0 else None)
        if i: ax.axvline(part[0]['frame']-.5,color='#444',ls='--',label='Scene cut' if i==1 else None)
    first=True
    for status, group in groupby(rows,key=lambda r:r['status']):
        part=list(group)
        if status=='predicted':
            ax.axvspan(part[0]['frame']-.5,part[-1]['frame']+.5,color='#e7bd78',alpha=.45,label='Prediction gap' if first else None)
            first=False
    for e in events:
        if e['kind'] not in ('bounce_review_candidate','proximity_review_candidate'):continue
        value=rows[e['frame']]['ball_to_foot_norm']
        if value!='':
            ax.scatter(e['frame'],value,color='#984522',s=28)
            ax.annotate(e['kind'].split('_')[0]+'?',(e['frame'],value),xytext=(4,7),textcoords='offset points')
    ax.set(xlabel='Frame index (zero-based)',ylabel='Ball-to-foot distance / torso length',
           title='Synthetic delivery trace' if mode=='synthetic_demo' else 'Model-derived delivery trace')
    ax.legend(frameon=False); ax.grid(alpha=.18); fig.savefig(output/'proximity_trace.png',dpi=160);plt.close(fig)

def label_intervals(rows, events, enabled):
    """Backfill events at their evidence frame; split track runs at gaps/cuts."""
    from collections import defaultdict
    by_frame=defaultdict(list)
    for e in events:by_frame[e['frame']].append(e)
    serial=0;last_track=None;intervals=[]
    for r in rows:
        track=r['track_id'] or None
        if track and track!=last_track:
            serial+=1
            intervals.append(dict(delivery_id=serial,segment_id=r['segment_id'],
                                  first_frame=r['frame'],last_frame=r['frame'],track_id=track))
        r['delivery_id']=serial if track else ''
        if track:intervals[-1]['last_frame']=r['frame']
        state='unknown'
        if track and r['status']=='observed' and enabled:state='flight_candidate'
        if 'rejected' in r['view_status']:state='rejected_view'
        for e in by_frame[r['frame']]:
            e['delivery_id']=r['delivery_id']
            state=e['kind']
        r['delivery_state']=state
        last_track=track
    return intervals
