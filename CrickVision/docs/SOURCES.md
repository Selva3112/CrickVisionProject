# Sources

- Design and historical benchmark: the attached revised CrickVision paper, reproduced in this directory.
- Ball images and original ball annotations: the user's supplied cricket_ball_data - 2.zip. Source did not provide a match-by-match manifest. The quick-start subset came from CrickTrack_QuickStart_150_Images.zip.
- Synthetic delivery: the user's CrickVision_Full_Implementation_and_Results.zip. The package regenerates the original ball and pose observations with additional audit/reporting code.
- Broadcast example: the user's six-second annotated(1).mp4. Existing broadcast graphics and prior annotations are preserved.
- Base model: Ultralytics YOLOv8-Small, https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt . The packaged context and specialist checkpoints are project-specific fine-tunes.
- Association: deep-sort-realtime 1.3.2. Pose: MediaPipe 0.10.21. Both install through requirements.txt.
