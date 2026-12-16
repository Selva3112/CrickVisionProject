import json
import csv
from scripts.generate_demo import main as demo
from scripts.evaluate_hota import evaluate
from crickvision.baselines import SortBallTracker
from crickvision.types import Detection
import numpy as np

def test_fig7_reproduction(tmp_path,monkeypatch):
    monkeypatch.setattr('sys.argv',['demo','--output',str(tmp_path)])
    demo()
    rows=list(csv.DictReader((tmp_path/'frame_observations.csv').open()))
    assert len(rows)==92
    assert [int(r['frame']) for r in rows if r['status']=='predicted']==[12,13,34,35,71]
    assert [r['frame'] for r in rows if r['notes']=='scene_cut']==['65']
    events=json.loads((tmp_path/'delivery_events.json').read_text())['events']
    assert [(e['kind'],e['frame']) for e in events if 'release' not in e['kind']]==[('bounce_review_candidate',30),('proximity_review_candidate',54)]
    assert all(not r['ball_to_foot_norm'] for r in rows if r['status']=='predicted')

def test_hota_identity_split():
    box=np.array([0,0,10,10])
    gt={0:('a',box),1:('a',box)}
    assert evaluate(gt,gt)['HOTA']==1
    assert np.isclose(evaluate(gt,{0:('b',box),1:('c',box)})['HOTA'],np.sqrt(.5))

def test_sort_gap():
    tr=SortBallTracker()
    det=[Detection('ball',(12,20,24,32),.9)]
    assert tr.update(None,det) is None
    assert tr.update(None,det).status=='observed'
    assert tr.update(None,[]).status=='predicted'
