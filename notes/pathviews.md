# Circuit-free views of one run (POST HOC, DESCRIPTIVE; src/pathviews.py; notes/pipeline.md Dec 8)

Base zp113_f03_tf_s3; 301 checkpoints, steps 0 to 30000. Nothing here uses a Fourier basis, key frequencies or an edit.

## Path-plane loss surface

Share of the path's variance in the top 2 principal components: 0.905.
Off-plane share of the checkpoints: median 0.274, max 0.970 (0 = on the plane).
Unit = |ckpt_0 - last| = 124.7. Grid x -0.133..0.663, y -0.327..0.925, 41 x 41.
Training loss on the grid: min 2.25e-05, max 904; last checkpoint itself: training loss 1.25e-05, clean accuracy 1.000.

## Embedding cloud

Axes = top 3 principal components of the last checkpoint's centred token rows; they hold 0.421 of its variance.
Share of each checkpoint's own centred variance in those axes: step 0: 0.043; median 0.104; step 30000: 0.421.

## Answer table

Pairs: 3830 training, 2614 swapped-training, 6325 clean.
- step 0: accuracy training 0.009, swapped 0.010, clean 0.008
- step 7500: accuracy training 1.000, swapped 0.973, clean 0.001
- step 15000: accuracy training 1.000, swapped 0.951, clean 0.002
- step 22500: accuracy training 1.000, swapped 0.948, clean 0.009
- step 30000: accuracy training 1.000, swapped 1.000, clean 1.000

## Neuron surfaces

Largest |W_out column| at the last checkpoint: neuron 302; largest mean activation: neuron 401.
