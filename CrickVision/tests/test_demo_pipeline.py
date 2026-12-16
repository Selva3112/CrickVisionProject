from scripts.generate_demo import draw_frame,ScriptedDetector,ScriptedPose,FRAME_W,FRAME_H
from crickvision.tracking import DemoNearestTracker
from crickvision.pipeline import run_video
import cv2,json


def test_outputs_provenance_and_camera_cut(tmp_path):
    source=tmp_path/'input.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),25,(FRAME_W,FRAME_H))
    assert writer.isOpened()
    for i in range(78):writer.write(draw_frame(i))
    writer.release()
    out=tmp_path/'output'
    summary=run_video(source,out,ScriptedDetector(),DemoNearestTracker(),ScriptedPose(),
        mode='synthetic_demo',scene_cut_threshold=.5)
    assert summary['frames_processed']==78
    assert summary['real_model_accuracy'] is None
    assert summary['ball_ap50'] is None
    assert summary['segments_seen']==2
    assert summary['frames_with_observed_ball']<78
    for filename in ['annotated.mp4','frame_observations.csv','analysis_dashboard.png',
            'summary.json','delivery_events.json','pose_landmarks.jsonl']:
        assert (out/filename).stat().st_size>0
    events=json.loads((out/'delivery_events.json').read_text())['events']
    assert all(e['status']=='candidate_not_verified' for e in events)
