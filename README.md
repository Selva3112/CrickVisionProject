# CrickVision
Cricket ball tracking and delivery analytics with YOLOv8-Small, DeepSORT and MediaPipe. Start by opening **outputs/sample_demo/annotated.mp4**. The code, datasets, model checkpoints, sample inputs and generated outputs are inside this folder.

## Run on Windows
1. Extract the ZIP. Open the extracted **CrickVision** folder that contains this README and setup_windows.bat. Click the File Explorer address bar, type **powershell**, and press Enter. All commands below run in this folder.
2. Install 64-bit Python 3.11 if needed. Confirm the launcher can find it with `py -3.11 --version`.
3. Install the project dependencies once. Internet is needed for the Python packages. Running the scripts uses the virtual environment directly.

```powershell
.\setup_windows.bat
```

4. Recreate the paper's synthetic example.

```powershell
.\run_demo.bat
.\.venv\Scripts\python.exe scripts\plot_table_ii.py
```

5. Run the learned models on the six-second sample already in **inputs/cricket.mp4**. This uses the included weights and places new outputs in **outputs/my_run**. To use a different video, pass its path as shown on the second line. Each run uses the same output folder unless you give scripts/run_analysis.py a different --output path.

```powershell
.\analyze_video.bat
.\analyze_video.bat "D:\Videos\match.mp4"
```

For a short first run:

```powershell
.\.venv\Scripts\python.exe scripts\run_analysis.py --video inputs/cricket.mp4 --weights models/context.pt --ball-weights models/ball.pt --fpv-weights models/view.json --roi-refine --max-frames 25 --output outputs/first_second
```

6. To train the four-class model again, run the first command below. To train the ball specialist on the **larger** 2,054-image set, use the second command. The packaged specialist used the 150-image quick-start subset with 10 epochs. Use `--data data/processed/data.yaml --epochs 10 --batch 4` to repeat that configuration.

```powershell
.\train.bat
.\.venv\Scripts\python.exe scripts\train_yolo.py --data data/ball/data.yaml --name full_ball --epochs 20 --batch 2 --device cpu
```

Training prints the actual best.pt path. Pass your new four-class checkpoint to --weights or a ball-only checkpoint to --ball-weights. The included models stay available. The starting yolov8s.pt weights are bundled. For an RTX 3050 Ti with 4 GB VRAM, start with batch 2 if CUDA is available. Check with `.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"`. Use `--device 0` on a CUDA-enabled install and `--device cpu` otherwise. If CUDA runs out of memory, reduce the batch to 1.

## Datasets and checkpoints

| Folder or file | Contents | Use |
|---|---|---|
| data/ball | 2,054 distinct real images with YOLO ball labels, manifest, preparation report, data.yaml | Larger ball-only training set. Train/validation/test counts are 1,438/308/308. |
| data/processed | 150 real source images, split 105/23/22 | Training and testing the included ball specialist. |
| data/context | 45 real frames selected from the 150. Ball labels retained, approximate context boxes added by visual review. Split 25/14/6. | Four-class YOLO training. Class IDs are 0 ball, 1 batter, 2 pitch and 3 stumps. |
| data/view | Manifest linking 94 included images to binary front-pitch-view labels. Split 55/22/17. | Training the compact FPV classifier with scripts/train_view.py. |
| data/synthetic | Visible ball boxes, identities and scripted body landmarks | Checking synchronization, export and evaluation. The renderer and sample video are included. |
| models | yolov8s.pt, context.pt, ball.pt, view.json | Pretrained starting weights, two cricket fine-tunes and a view filter. |
| inputs/cricket.mp4 | Previously supplied 150-frame broadcast clip with existing graphics and a prior FPV overlay | Real-video smoke test. Existing markings are part of the input. |

**Provenance.** The real frames come from your supplied cricket_ball_data - 2.zip and the quick-start subset derived from it. The detector and view folders overlap by design; do not pool their results as independent datasets. The main source lacks reliable match IDs and annotations for deliveries, events or player skeletons. The larger split groups by available filename patterns and removes byte-identical images. Similar broadcast frames can still occur across partitions. The smaller context and view splits group by visually recognized scene family. The extra boxes and view labels are starter annotations and need independent review before publication. “Stumps” marks the visible wicket assembly; “pitch” marks the visible playing strip where its extent is discernible. MediaPipe uses packaged pose weights. The synthetic landmark CSV is an export fixture.

## Outputs corresponding to the paper

| Paper item | File inside the project | How to read it |
|---|---|---|
| Figure 3 | outputs/sample_demo/annotated.mp4 | Ball observations, predictions, trajectory, batter box, pose and event labels. |
| Figure 4 | outputs/sample_demo/analysis_dashboard.png | Confidence, normalized ankle proximity and frame-space positions. |
| Figure 5 | frame_observations.csv, delivery_events.json, audit_log.csv in each run | Frame status, segment intervals, event candidates, missing evidence and camera cuts. |
| Figure 6 / Table II | outputs/paper_reference/figure_6.png and table_ii.csv | Historical CrickTrack frame-classification figures transcribed from the supplied PDF. |
| Figure 7 | outputs/sample_demo/proximity_trace.png | 92 frames at 25 FPS, missing measurements on frames 12, 13, 34, 35 and 71; cut before 65; bounce and proximity review candidates at 30 and 54 (zero-based). |
| Learned-model outputs | outputs/broadcast | Same export formats from YOLO, DeepSORT and MediaPipe on the supplied clip. See summary.json for counts and latency_ms.csv for timings. |

The normalized proximity is the nearest visible ankle-to-ball distance divided by the shoulder-to-hip distance in image pixels. A blank means the pipeline lacked an observed ball or usable landmarks. Review the source video before interpreting an event. A camera segment can contain multiple deliveries; automatic innings-wide delivery counting remains unvalidated. Physical speed, 3-D height, LBW and bat contact require additional evidence.

## Evaluation and experiment commands

To re-evaluate each trained detector on its matching test set:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_detector.py --weights models/context.pt --data data/context/data.yaml --output outputs/context_evaluation.json
.\.venv\Scripts\python.exe scripts\evaluate_detector.py --weights models/ball.pt --data data/processed/data.yaml --output outputs/ball_evaluation.json
.\.venv\Scripts\python.exe -m pytest -q
```

The evaluator writes class precision, recall, AP50 and AP50–95. The reported 89.90% accuracy in the paper belongs to a prior frame-classification experiment. Consult **outputs/RUN_RESULTS.md** for this build's measurements.

To compare Table I configurations, run scripts/run_analysis.py with the same video, checkpoint(s), FPV weights, confidence threshold and a distinct output folder per run. Add **--variant A** through **--variant G**. A uses detector observations; B adds a SORT motion baseline; C uses DeepSORT; D activates view filtering and cut resets; E adds a search around the latest track position after a missed full-frame detection; F enables pose and event candidates; G additionally requires ball confidence of at least 0.65 for event evidence. These are implementation choices for the proposed ablations. No comparative benchmark scores are assigned without ground truth.

For an independent video, manually label visible ball centers and track IDs in a CSV with frame,segment_id,track_id,x,y; add x1,y1,x2,y2 for HOTA. Independently label events using kind,frame,segment_id and the candidate names in delivery_events.json. Use the full annotation interval for both predictions and ground truth. Run scripts/evaluate_events.py with --tolerance 3 to match within three frames. The bundled HOTA evaluator supports at most one visible ball and one output per frame. For IDF1 and fragmentation, install the optional package:

```powershell
.\.venv\Scripts\python.exe -m pip install motmetrics==1.4.0
.\.venv\Scripts\python.exe scripts\evaluate_tracking.py --ground-truth data/synthetic/ball_tracks.csv --predictions outputs/sample_demo/frame_observations.csv --output outputs/sample_demo/tracking_fixture_check.json
.\.venv\Scripts\python.exe scripts\evaluate_hota.py --ground-truth data/synthetic/ball_tracks.csv --predictions outputs/sample_demo/frame_observations.csv --output outputs/sample_demo/hota_fixture_check.json
```

The two commands above check the scripted fixture. Real-match IDF1, HOTA and event timing accuracy require independent track/event annotations. See docs/PITCH_CALIBRATION.md for optional per-camera homography instructions.
