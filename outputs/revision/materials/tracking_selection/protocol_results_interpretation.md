Q-series candidate-input comparison

Protocol

The Q comparison uses the same six controlled sequences, 1,080 frames, 12 identities and 2,115 visible GT observations. All candidate streams undergo a common score floor of 0.10, within-class NMS at IoU 0.70 and max_det 100, followed by class-separated ByteTrack with high/low/new-track thresholds of 0.50/0.10/0.60, a 30-frame buffer parameter and match threshold 0.80. At 15 FPS, the implementation converts the buffer parameter to a 15-frame lost-track lifetime. Region assignment uses the box bottom center and the existing normalized-plane boundaries. Event matching requires the same identity, direction and a temporal error of at most five frames. Dwell error uses 36 identity-region cells and one-to-one global identity mapping within each sequence.

The A4 candidate input is preserved byte for byte from the existing controlled-sequence record. B0-full and A2 candidate inputs are constructed from visible GT coordinates, fixed response parameters, shared block draws and shared coordinate noise. Their names identify the input conditions; these inputs do not result from loading their detector weights. The construction parameters are independent of the reported AP values. Existing image-test AP values remain unchanged and are not fitted or recomputed here.

Results

Under the Q candidate-input conditions, B0-full, A2 and A4 returned IDF1 values of 32.11%, 25.51% and 13.49%, respectively. HOTA was 23.82%, 17.13% and 16.64%. The corresponding matched visible observations were 611, 444 and 173 of 2,115. A GT trajectory counts as covered after at least one eligible frame match; 12/12 coverage in the first two conditions therefore does not establish continuous tracking.

Strict region accuracy was 28.65%, 20.66% and 8.09%. Event recall was 29.17%, 25.00% and 12.50%, corresponding to 7, 6 and 3 recovered events out of 24. Event precision was 70.00%, 60.00% and 100.00%. A4 precision reflects only three returned events.

Full-GT dwell MAE was 3.156, 3.369 and 3.674 s. Relative to the 4.000-s zero-observation reference, the reductions were 21.1%, 15.8% and 8.1%. Unmatched predicted identities and discarded fragments are not fully penalized by this one-to-one identity-mapped dwell measure; region-wide occupancy accuracy requires a separate measure.

Interpretation and model selection

The B0-full and A2 input conditions improve coverage and event recovery relative to the existing A4 stream, while producing 114 FP observations each compared with 24 for A4. Identity switches are eight, six and one, respectively. A4's smaller switch count must be interpreted with its two covered trajectories and 173 matched observations. All A4 anchor checks in Table Q7 have zero difference, so the new replay preserves the existing reported result.

These input-conditioned results support an evaluation rule based on tracking, strict region coverage and event recovery rather than the number of architectural components. They do not establish a ranking of the actual trained detectors. A4 remains the full-component configuration evaluated in the existing workflow; an actual detector-selection claim requires candidate streams obtained from all three detector weights on the same frozen sequences. The six correlated controlled sequences do not establish performance across real hospital settings.
