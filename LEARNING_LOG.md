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

## Step 4: prototype models with CaBRNet

**What I did.** I trained ProtoPNet with CaBRNet's own model, optimisers, training loop, push step and pruning
(`python -m protomed.train_proto protopnet`), on the same backbone and data as the baseline.

**First attempt, reference settings.** Test accuracy was 98.66%, close to the baseline. I could have stopped there. But the
training log showed something strange: images were on average *closer* to prototypes of other classes than to those of their
own class. So I measured the prototypes themselves:

- For only 35% of the test images, the most similar prototype belonged to the right class.
- Several classes had a prototype made of empty background. It matched every image, and it was the first thing shown in the
  explanation. These background prototypes cancel each other between classes, so accuracy does not suffer.

The lesson: **a good accuracy says nothing about the quality of the explanations. They must be measured separately.**

**The fix.** The separation cost, which pushes prototypes away from other classes, was too weak for this dataset. I compared 7
values in short trainings, looking only at validation images, and took -0.3 instead of -0.08 (see DECISIONS.md, entry 8).

**Result after the fix (test set).**

| | Reference (-0.08) | Chosen (-0.3) |
|---|---|---|
| Accuracy | 98.66% | 98.86% |
| Accuracy lost in the final push and pruning | 1.64 points | 0.03 points |
| Most similar prototype is of the right class | 35% | 98.9% |
| Distinct patches | 72 of 79 | 23 of 80 |

- The push costs almost nothing now, because prototypes were already next to real patches.
- The price is redundancy: 80 prototypes hold only 23 different patches. All 10 platelet prototypes are the same one. The
  separation cost squeezes each class into a small region. In a way this helps: the whole model can be checked by a person
  on one page (`results/figures/protopnet_all_prototypes.png`).

**A bug found in CaBRNet 1.2.** After pruning, the library fine-tunes the last layer, but the optimizer still holds the old layer, so
nothing changes. I do this step myself (DECISIONS.md, entry 7). For the reference model it recovers accuracy from 97.16%
to 98.66%.

## Step 5: explanations from the prototype model

**What I did.** For a test image, `protomed/prototypes.py` lists the prototypes that add most to the predicted class, with the training
patch each one comes from and the similarity map. Copies of the same patch are shown once, with their contributions added.
Images in the galleries are drawn at random with a fixed seed.

**What it means.**

- For most classes the explanation is convincing: a basophil is matched with the granules of another basophil, a monocyte with
  the nucleus of another monocyte.
- **Eosinophils are the counter-example.** Their prototypes are 100% pure, yet the box is *beside* the cell, on background or on
  a red cell. The network does see the cell, because each position of the 7x7 grid looks at a much larger area than
  its box. But the picture shown to the user is misleading. The boxes must not be read as exact locations.
- **On errors, similarity is low.** The median similarity is 7.2 for correct predictions and 0.7 for wrong ones. The model is
  saying "I have no similar case". This separates right from wrong with an AUROC of 0.92. The baseline's plain softmax confidence
  does as well (0.94), so this is a readable signal, not a better one.
