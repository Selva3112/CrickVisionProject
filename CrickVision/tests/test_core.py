import math
import numpy as np
from crickvision.types import Detection,TrackPoint
from crickvision.events import DeliveryEventEngine
from crickvision.pose import normalized_ball_foot_distance
from crickvision.tracking import DemoNearestTracker
from crickvision.views import SceneCutDetector
from scripts.evaluate_events import score_events


def point(i,x,y,confidence=.9):
    return TrackPoint('0',x,y,confidence,'observed',(x-4,y-4,x+4,y+4))


def test_ball_detection_center():
    d=Detection('ball',(12,20,20,28),.94)
    assert d.center==(16,24)


def test_pose_relative_distance():
    landmarks={'left_ankle':(10,10,.9),'left_shoulder':(10,100,.99),
               'left_hip':(10,60,.99)}
    assert abs(normalized_ball_foot_distance((10,30),landmarks)-.5)<1e-5


def test_no_pose_is_unknown_not_fake_zero():
    assert normalized_ball_foot_distance((1,2),{}) is None


def test_event_engine_fires_bounce_with_pitch_context():
    engine=DeliveryEventEngine()
    for i,xy in enumerate([(30,20),(35,31),(40,24)]):
        events=engine.update(i,30,1,point(i,*xy),None,(0,0,100,100))
    assert any(x.kind=='bounce_review_candidate' for x in events)
    assert any(x.kind=='release_review_candidate' for x in engine.events)


def test_no_bounce_without_pitch_or_after_gap():
    engine=DeliveryEventEngine()
    for i,xy in enumerate([(30,20),(35,31),(40,24)]):
        engine.update(i,30,1,point(i,*xy),None,None)
    assert not any(e.kind=='bounce_review_candidate' for e in engine.events)
    engine.reset()
    engine.update(0,30,1,point(0,30,20),None,(0,0,100,100))
    engine.update(1,30,1,None,None,(0,0,100,100))
    engine.update(2,30,1,point(2,35,31),None,(0,0,100,100))
    engine.update(3,30,1,point(3,40,24),None,(0,0,100,100))
    assert not any(e.kind=='bounce_review_candidate' for e in engine.events)


def test_proximity_is_candidate_not_umpiring_result():
    eng=DeliveryEventEngine()
    events=eng.update(10,30,1,point(10,4,5),.3,(0,0,100,100))
    assert events[0].kind=='proximity_review_candidate'
    assert events[0].status=='candidate_not_verified'


def test_demo_tracker_predicted_not_observed():
    tr=DemoNearestTracker(max_age=2)
    frame=np.zeros((100,100,3),dtype=np.uint8)
    a=tr.update(frame,[Detection('ball',(12,12,20,20),.9)])
    b=tr.update(frame,[])
    assert a.status=='observed' and b.status=='predicted' and b.confidence is None
    assert tr.update(frame,[]).status=='predicted'
    assert tr.update(frame,[]) is None


def test_scene_cut_resets_on_sharp_color_switch():
    cut=SceneCutDetector(threshold=.4)
    a=np.full((90,160,3),(0,200,0),np.uint8)
    b=np.full((90,160,3),(255,0,0),np.uint8)
    assert cut.update(a)[0] is False
    assert cut.update(a)[0] is False
    yes,score=cut.update(b)
    assert yes and score>=.4


def test_event_evaluation_matching_is_one_to_one():
    pred=[{'kind':'bounce_review_candidate','frame':10,'segment_id':1},
          {'kind':'bounce_review_candidate','frame':11,'segment_id':1}]
    gt=[{'kind':'bounce_review_candidate','frame':'10','segment_id':'1'}]
    score=score_events(pred,gt,2)
    assert score['true_positives']==1 and score['false_positives']==1
    assert score['precision']==.5
