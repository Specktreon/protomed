# Learning log

What was done at each step, why, and what the results mean.

## Step 1: setup and data

**What I did.** I created the project structure, a Python 3.12 virtual environment with pinned versions, the config files, the
download script and a data exploration notebook.

**Why it is built this way.**

- *Pinned versions* mean that the same code gives the same behaviour in one year.
- *One shared data config* (`configs/dataset.yml`) is used by every model. If two models saw different images, comparing
  them would mean nothing.
- *Three splits, three roles.* Training images teach the model. Validation images choose the best epoch. Test images are
  used once, at the end. If I picked the best epoch on the test set, the test score would be too optimistic.
- *Seeds* fix the random numbers (weight initialisation, image order, augmentation), so a run can be repeated.

**What the data looks like** (`notebooks/01_data_exploration.ipynb`).

- 11,959 training, 1,712 validation and 3,421 test images, in 8 classes.
- The largest class (neutrophil) has 2.7 times more images than the smallest (lymphocyte). Always answering "neutrophil"
  would give 19.5% accuracy: that is the floor any model must beat.
- Because of this imbalance I report three numbers. *Accuracy* is the share of correct answers. *Balanced accuracy* is the
  average of the per-class recalls, so small classes count as much as large ones. *Macro-F1* also punishes false alarms.
- The cell is almost always in the centre of the image. This matters in step 6: a map that always highlights the centre
  would look like a good explanation without explaining anything.
- 5 test images are exact copies of training images, and one of these pairs has two different labels. Real datasets contain
  this kind of error. It is too rare to change the conclusions.

**A practical lesson.** Training was first slowed down by image loading, not by the GPU. Checking GPU usage (about 30%) showed
the problem. Moving the images to GPU memory made an epoch many times faster.

## Step 2: the baseline CNN

**What I did.** I took a ResNet-18 already trained on ImageNet, replaced its last layer with one for 8 classes, and trained the whole
network for 12 epochs (`python -m protomed.train_baseline`). Starting from ImageNet is called *transfer learning*: the
network already knows edges, textures and shapes, so it needs less medical data.

**Result on the test set:** accuracy 99.06% (95% interval 98.74 to 99.36), balanced accuracy 99.21%, macro-F1 99.23%. That is
32 errors out of 3,421 images. Training took 6.4 minutes.

**What it means.**

- 25 of the 32 errors are between *immature granulocyte* and *neutrophil*. This makes sense: a neutrophil is what an immature
  granulocyte becomes. The boundary between the two is a gradual change, not a clear line.
- The dataset is close to solved. This is important for the rest of the project: when the baseline is at 99%, there is
  little room to see an accuracy difference, so the interesting comparison is about the *explanations*.
- The interval comes from resampling the test images 1,000 times (bootstrap). It says how much the score depends on which
  images are in the test set. It does not say how much it would change with another training seed.

## Step 3: Grad-CAM

**What I did.** I wrote Grad-CAM in `protomed/gradcam.py` and checked it against the Captum library (the maps are identical, see
`tests/test_models.py`). The figure `results/figures/gradcam_correct_and_wrong.png` shows 6 correct and 6 wrong predictions,
chosen at random with a fixed seed.

**What it means.**

- The maps fall on the cell, not on the red cells around it. That is reassuring.
- They do not say *why*. For the wrong neutrophils, Grad-CAM highlights the nucleus, exactly as it does for correct ones. A
  doctor would learn where the network looked, but not what it saw there or what confused it.
- Grad-CAM is *post-hoc*: it is computed after the decision, by a method that is not part of the model. Nothing guarantees
  that it reflects the real reasoning. This is the gap that prototype models try to close.
