# Reading the results

A detection box states where an object appears in one still image. Average precision (AP) measures the precision–recall trade-off against the box labels. AP50 uses an intersection-over-union threshold of 0.50; AP50–95 averages thresholds from 0.50 through 0.95. Inspect class_results in each evaluation JSON to distinguish ball performance from context classes.

A track needs temporal continuity. A ball detection may be logged in raw_ball_detections even when DeepSORT has too little evidence to confirm an identity. A qualified track can survive a short detector gap; those rows carry status=predicted and blank confidence and proximity fields. Predicted positions are excluded from the bundled identity evaluation. The pixel-distance threshold defaults to 18 px, so state the resolution when comparing runs.

A delivery_id follows one uninterrupted track run within a camera segment. Reacquisition can create another interval in the same physical delivery. Release means the start of consecutive visual evidence, bounce means a downward-to-upward image-direction change inside the pitch box, and proximity means a small visible ankle-to-ball separation relative to torso length. Event timestamps identify frames for review. The detector does not decide bat contact or LBW.

The view classifier is a new baseline because the source does not give the historical classifier's architecture or threshold. It uses a coarse grid of Lab-channel means and a logistic model. Validation covered 22 images; inspect the validation and test counts together. New camera styles can be rejected. Omit --fpv-weights for a diagnostic run that accepts all views; the summary records that choice.

Latency columns are wall-clock milliseconds for view screening, detector calls (including any crop), tracking, pose and total frame processing on this host. Stage times are nested in the total. Video decoding is outside the per-frame timer; the run summary includes decoding and video writing. Set identical hardware, resolution, input FPS, learned weights and thresholds for a controlled comparison.

For publishing tracking or event scores, keep all footage of a match in one partition. Collect independent annotations for the evaluation interval, including difficult occlusions, abrupt changes, and frames with no ball, and report the matching policy. The current package supplies real image labels and a synthetic tracking fixture; it contains no independent broadcast event or identity benchmark.
