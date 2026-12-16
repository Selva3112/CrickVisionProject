"""Export visible synthetic ball ground truth directly from the rendering geometry."""
from pathlib import Path
import csv
from generate_demo import _ball, ScriptedPose

def main():
    out=Path('data/synthetic');out.mkdir(parents=True,exist_ok=True)
    with (out/'ball_tracks.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['frame','segment_id','track_id','x','y','x1','y1','x2','y2'])
        for frame in range(92):
            if frame in (12,13,34,35,71):continue
            x,y=map(int,_ball(frame));writer.writerow([frame,1+int(frame>=65),1,x,y,x-6,y-6,x+6,y+6])
    with (out/'landmarks.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['frame','landmark','x','y','visibility'])
        for frame in range(92):
            for name,(x,y,v) in ScriptedPose().predict(None,None).landmarks.items():
                writer.writerow([frame,name,x,y,v])
    (out/'README.md').write_text('Frame 0 is the first video frame. The generator draws a radius-6 disk when visible. The CSVs use scripted geometry. The matching input video is outputs/sample_demo/synthetic_input.mp4. The paper describes candidate events, so this fixture does not label physical release, contact or bounce.\n')

if __name__=='__main__':main()
