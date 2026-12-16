import json
from crickvision.calibration import PitchCalibration

def test_manual_homography_is_only_image_plane(tmp_path):
    f=tmp_path/'pitch.json'
    f.write_text(json.dumps({'coordinate_system':'normalized_pitch_plane',
          'segments':{'1':{'image_size':[200,100],
                          'source_corners_xy':[[10,10],[110,10],[110,90],[10,90]]}}}))
    p=PitchCalibration(f)
    assert abs(p.project((60,50),1,(200,100))[0]-.5)<.01
    assert p.project((60,50),2,(200,100)) is None
    assert p.project((60,50),1,(300,100)) is None
