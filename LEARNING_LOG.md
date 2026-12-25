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
