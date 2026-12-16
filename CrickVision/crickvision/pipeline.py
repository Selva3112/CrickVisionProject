"""Frame-synchronous cricket analysis with explicit evidence provenance."""
import csv
import json
import time
from collections import deque
from pathlib import Path
import cv2
from .events import DeliveryEventEngine
from .pose import normalized_ball_foot_distance
from .views import SceneCutDetector
from .plots import make_dashboard
from .reporting import write_evidence, label_intervals

FIELDS=['frame','time_s','segment_id','view_status','cut_score','status','track_id',
        'ball_x','ball_y','ball_confidence','ball_source','gap_frames',
        'ball_to_foot_norm','pose_landmarks_visible','pitch_context','pitch_x_norm','pitch_y_norm',
        'quality_flag','notes','ball_x1','ball_y1','ball_x2','ball_y2','view_probability','delivery_id','delivery_state','raw_ball_detections']


def _annotate(img, record, history, pose_landmarks, events, demo=False):
    # Overlay explicitly distinguishes predictions and observed coordinates.
    if record['ball_x']!='':
        pt=(int(record['ball_x']),int(record['ball_y']))
        observed=record['status']=='observed'
        color=(25,235,60) if observed else (0,200,255)
        cv2.circle(img,pt,7,color,2)
        cv2.putText(img,'OBSERVED' if observed else 'PREDICTED (NO DETECTION)',
                    (min(pt[0]+7,img.shape[1]-230),max(20,pt[1]-8)),
                    cv2.FONT_HERSHEY_SIMPLEX,.40,color,1,cv2.LINE_AA)
    # Do not join image paths across scene cuts and prediction gaps.
    for i in range(1,len(history)):
        a,b=history[i-1],history[i]
        cv2.line(img,(int(a[0]),int(a[1])),(int(b[0]),int(b[1])),(250,180,50),1,cv2.LINE_AA)
    for name,pt in pose_landmarks.items():
        if pt[2]>=.5:
            cv2.circle(img,(int(pt[0]),int(pt[1])),3,(250,100,245),-1)
    text=f"CrickVision  frame={record['frame']}  segment={record['segment_id']}  {record['view_status']}"
    cv2.rectangle(img,(0,0),(img.shape[1],44),(15,15,15),-1)
    cv2.putText(img,text,(10,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    cv2.putText(img, 'NOT GROUND-TRUTH | CANDIDATES ONLY' if not demo else 'SYNTHETIC DEMO - NOT TRAINED MODEL RESULTS',
                (10,37),cv2.FONT_HERSHEY_SIMPLEX,.40,(70,190,250),1)
    if events:
        cv2.putText(img,', '.join(f"{e.kind.split('_')[0]}? frame {e.frame}" for e in events),
                    (10,img.shape[0]-14),cv2.FONT_HERSHEY_SIMPLEX,.65,(40,200,250),2)
    return img


def run_video(video, output, detector, tracker, pose=None, fpv_classifier=None,
              mode='real_inference', roi_refine=False, require_pitch_context=False,
              proximity_threshold=0.75, scene_cut_threshold=.52,
              min_ball_confidence=.22, max_frames=None, pitch_calibration=None, model_checkpoint=None, enable_events=True, quality_gate=False):
    video=Path(video);output=Path(output)
    if not video.exists():
        raise FileNotFoundError(f'Input video missing: {video}')
    output.mkdir(parents=True,exist_ok=True)
    capture=cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f'Could not open video: {video}')
    fps=float(capture.get(cv2.CAP_PROP_FPS))
    if fps<=0 or fps>240: fps=30.0
    width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width==0 or height==0:
        capture.release();raise RuntimeError('Video has zero dimensions')
    writer=cv2.VideoWriter(str(output/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
    if not writer.isOpened():
        capture.release();raise RuntimeError('Cannot write MP4; confirm OpenCV video codecs are available')
    cut_detector=SceneCutDetector(scene_cut_threshold)
    events_engine=DeliveryEventEngine(proximity_threshold)
    segment=1; idx=0; rows=[]; all_events=[]; history=deque(maxlen=38)
    last_center=None; skipped=0; timings=[]
    landmarks_path=output/'pose_landmarks.jsonl'
    started=time.perf_counter()
    try:
        with landmarks_path.open('w',encoding='utf-8') as pose_file:
            while True:
                ok, frame=capture.read()
                if not ok or (max_frames is not None and idx>=max_frames):break
                tick=time.perf_counter()
                is_cut,score=cut_detector.update(frame)
                if is_cut:
                    if idx>0: segment+=1
                    if hasattr(pose,'reset'):pose.reset()
                    tracker.reset();events_engine.reset();history.clear();last_center=None
                view_status='accepted_no_trained_fpv_classifier'
                view_ok=True;view_prob=None
                if fpv_classifier is not None:
                    view_ok, view_prob=fpv_classifier.accept(frame)
                    view_status='fpv_accepted' if view_ok else 'fpv_rejected'
                after_view=time.perf_counter()
                detector_time=tracker_time=pose_time=0.0
                detections=[]; pitch=None; landmarks={}; track=None; proximity=None; new_events=[]
                if view_ok:
                    detections=detector.detect(frame)
                    pitch_candidates=[d for d in detections if d.label=='pitch']
                    pitch=max(pitch_candidates,key=lambda d:d.confidence).xyxy if pitch_candidates else None
                    if require_pitch_context and pitch is None:
                        view_ok=False;view_status='rejected_missing_pitch_detection'
                balls=[]
                if view_ok:
                    balls=[d for d in detections if d.label=='ball' and d.confidence>=min_ball_confidence]
                    if not balls and roi_refine:
                        # Bootstrap with overlapping native-resolution crops on HD inputs.
                        # Once an association exists, only retry the predicted neighborhood.
                        rois=[]
                        if last_center is not None:
                            cx,cy=last_center
                            radius=max(90,int(.17*max(width,height)))
                            rois=[(max(0,cx-radius),max(0,cy-radius),min(width,cx+radius),min(height,cy+radius))]
                        elif width>=1280:
                            cw,ch=int(width*.56),int(height*.57)
                            rois=[(x,y,x+cw,y+ch) for y in (0,height-ch) for x in (0,width-cw)]
                        candidates=[d for roi in rois for d in detector.detect(frame,roi=roi)
                                    if d.label=='ball' and d.confidence>=min_ball_confidence]
                        # Overlapping crops may observe the same physical ball.
                        for d in sorted(candidates,key=lambda box:-box.confidence):
                            if all(abs(d.center[0]-q.center[0])>(d.xyxy[2]-d.xyxy[0])*.5 or
                                   abs(d.center[1]-q.center[1])>(d.xyxy[3]-d.xyxy[1])*.5 for q in balls):
                                balls.append(d)
                    detector_time=time.perf_counter()-after_view
                    before_track=time.perf_counter()
                    track=tracker.update(frame,balls)
                    tracker_time=time.perf_counter()-before_track
                    before_pose=time.perf_counter()
                    last_center=(track.x,track.y) if track is not None else None
                    batters=[d for d in detections if d.label=='batter']
                    if batters and pose is not None:
                        selected=max(batters,key=lambda d:d.confidence)
                        landmarks=pose.predict(frame,selected.xyxy).landmarks
                    pose_time=time.perf_counter()-before_pose
                    if track is not None and track.status=='observed' and landmarks:
                        proximity=normalized_ball_foot_distance((track.x,track.y),landmarks)
                    if enable_events:
                        evidence=track
                        if quality_gate and track and (track.confidence or 0)<.65:
                            evidence=None
                        new_events=events_engine.update(idx,fps,segment,evidence,proximity,pitch)
                    all_events.extend(e.to_dict() for e in new_events)
                else:
                    detector_time=time.perf_counter()-after_view if detections else 0.0
                    skipped+=1
                    if not rows or 'rejected' not in rows[-1]['view_status']:
                        tracker.reset();events_engine.reset();history.clear();last_center=None
                        if hasattr(pose,'reset'):pose.reset()
                if track is not None and rows and rows[-1]['track_id'] != f'{segment}:{track.track_id}':
                    history.clear()
                if track is not None and track.status=='observed':
                    if getattr(tracker,'unassociated',False):history.clear()
                    history.append((track.x,track.y))
                elif track is None or track.status=='predicted':
                    history.clear()  # ensure no drawn lines across predicted gaps
                record={'frame':idx,'time_s':round(idx/fps,5),'segment_id':segment,
                    'view_status':view_status,'cut_score':round(score,4),
                    'status':track.status if track is not None else 'none',
                    'track_id':f'{segment}:{track.track_id}' if track is not None else '',
                    'ball_x':round(track.x,3) if track else '',
                    'ball_y':round(track.y,3) if track else '',
                    'ball_confidence':round(track.confidence,5) if track and track.confidence is not None else '',
                    'ball_source':track.source if track is not None else '',
                    'gap_frames':track.gap_frames if track else '',
                    'ball_to_foot_norm':round(proximity,5) if proximity is not None else '',
                    'pose_landmarks_visible':sum(p[2]>=.5 for p in landmarks.values()),
                    'pitch_context':int(pitch is not None),'pitch_x_norm':'','pitch_y_norm':'',
                    'quality_flag':('observed_high' if (track.confidence or 0)>=.65 else 'observed_low')
                         if track is not None and track.status=='observed'
                         else ('predicted_unverified' if track is not None else 'no_ball_evidence'),
                    'notes':'scene_cut' if is_cut else ''}
                record['raw_ball_detections']=len(balls)
                record['view_probability']=round(view_prob,5) if view_prob is not None else ''
                bounds=track.box if track else ('','','','')
                for key,value in zip(('ball_x1','ball_y1','ball_x2','ball_y2'),bounds):
                    record[key]=round(value,3) if value!='' else ''
                if pitch_calibration is not None and track is not None and track.status=='observed':
                    point=pitch_calibration.project((track.x,track.y),segment,(width,height))
                    if point is not None:
                        record['pitch_x_norm']=round(point[0],5)
                        record['pitch_y_norm']=round(point[1],5)
                rows.append(record)
                pose_file.write(json.dumps({'frame':idx,'segment_id':segment,'landmarks':landmarks})+'\n')
                for d in detections:
                    if d.label in {'batter','stumps','pitch'}:
                        x1,y1,x2,y2=map(int,d.xyxy)
                        cv2.rectangle(frame,(x1,y1),(x2,y2),(190,190,120),1)
                        cv2.putText(frame,d.label,(x1,max(12,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.4,(245,240,170),1)
                writer.write(_annotate(frame,record,history,landmarks,new_events,mode=='synthetic_demo'))
                idx+=1
                timings.append([idx-1,*(round(v*1000,3) for v in (after_view-tick,detector_time,tracker_time,pose_time,time.perf_counter()-tick))])
    finally:
        capture.release();writer.release()
        if pose is not None and hasattr(pose,'close'):pose.close()
    deliveries=label_intervals(rows,all_events,enable_events)
    with (output/'frame_observations.csv').open('w',newline='',encoding='utf-8') as f:
        writer_csv=csv.DictWriter(f,fieldnames=FIELDS);writer_csv.writeheader();writer_csv.writerows(rows)
    with (output/'latency_ms.csv').open('w',newline='') as f:
        log=csv.writer(f);log.writerow(['frame','view_ms','detection_ms','association_ms','pose_ms','frame_processing_ms']);log.writerows(timings)
    elapsed=time.perf_counter()-started
    n_obs=sum(r['status']=='observed' for r in rows)
    n_pred=sum(r['status']=='predicted' for r in rows)
    summary={
        'project':'CrickVision','mode':mode,'video':str(video),
        'checkpoint_path':str(model_checkpoint) if model_checkpoint else None,
        'fpv_classifier_status':'supplied_checkpoint' if fpv_classifier else 'not_provided__all_views_passed',
        'pitch_calibration_status':'user_supplied_per_segment_homography' if pitch_calibration else 'not_provided',
        'dataset_provenance':'synthetically generated positions; not trained predictions' if mode=='synthetic_demo' else 'input video; per-frame detections from supplied checkpoint',
        'evaluation_warning':'NO ground-truth labels: do not interpret as accuracy, AP, IDF1, MOTA, HOTA, or event correctness',
        'width':width,'height':height,'quality_gate':quality_gate,'events_enabled':enable_events,
        'frames_processed':idx,'source_fps':round(fps,5),'segments_seen':segment,
        'frames_with_observed_ball':n_obs,'frames_with_predicted_ball_only':n_pred,
        'frames_without_ball':idx-n_obs-n_pred,'rejected_views':skipped,
        'event_hypotheses_total':len(all_events),'events_by_kind':{kind:sum(e['kind']==kind for e in all_events)
                                     for kind in sorted(set(e['kind'] for e in all_events))},
        'measured_seconds_on_this_machine':round(elapsed,4),
        'measured_end_to_end_fps':round(idx/elapsed,3) if elapsed>0 else None,
        'real_model_accuracy':None,'ball_ap50':None,'tracking_idf1':None,
        'notes':['All candidate events are unverified hypotheses.',
                 'Predicted track positions are not ball detections.',
                 'No 3-D location, ball speed, LBW, bat contact, or physical bounce is inferred.',
                 'Scene-cut threshold and ROI policy must be evaluated on broadcast clips.']}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (output/'delivery_events.json').write_text(json.dumps({'mode':mode,'events':all_events,
        'warning':'Human review required; no ground truth supplied.'},indent=2),encoding='utf-8')
    write_evidence(output,rows,all_events,mode,deliveries)
    if rows:make_dashboard(rows,output/'analysis_dashboard.png')
    return summary
