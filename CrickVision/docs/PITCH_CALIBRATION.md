# Optional normalized 2-D pitch coordinates

Use `--pitch-calibration docs/pitch_calibration_example.json` only after replacing that file with manually recorded real frame corners. For each **fixed camera segment**, mark four points at the outer visible pitch quadrilateral: `[top-left, top-right, bottom-right, bottom-left]`. Supply the **exact decoded video dimensions** as `[width, height]`. The tool maps the four points to normalized x/y values using a perspective homography and writes `pitch_x_norm`, `pitch_y_norm` in `frame_observations.csv` for **observed** ball points only.

If a camera cut or zoom changes the image, the old homography must not be reused. The example calibrates segment 1 only; later segment positions remain blank. Values outside 0..1 indicate ball locations outside the marked polygon, not a failed measurement.

This is **not** 3-D trajectory reconstruction, automatic camera calibration, physical speed measurement, bounce-ground truth, or an LBW decision. Validate geometric accuracy on independently marked pitch points before reporting results.
