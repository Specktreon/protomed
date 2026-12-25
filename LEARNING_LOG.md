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
`tests/test_models.py`). The figure `results/figures/gradcam_correct_and_wrong.jpg` shows 6 correct and 6 wrong predictions,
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
  on one page (`results/figures/protopnet_all_prototypes.jpg`).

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
- **Eosinophils are the counter-example (with this seed).** Their prototypes are 100% pure, yet the box is *beside* the cell, on background or on
  a red cell. The network does see the cell, because each position of the 7x7 grid looks at a much larger area than
  its box. But the picture shown to the user is misleading. The boxes must not be read as exact locations.
- **On errors, similarity is low.** The median similarity is 7.2 for correct predictions and 0.7 for wrong ones. The model is
  saying "I have no similar case". This separates right from wrong with an AUROC of 0.92 (0.86 and 0.93 with the other seeds). The baseline's plain softmax confidence
  does as well (0.94), so this is a readable signal, not a better one.

**ProtoTree** (`python -m protomed.train_proto prototree`) reaches 98.68% test accuracy with only 15 prototypes in a tree of depth 4, and
loses nothing in the push. Its whole reasoning fits in one figure (`results/figures/prototree_global.png`). But 9 of its 15
prototypes sit on the border of the image, on background or red cells. So it has the same location problem as the
eosinophil prototypes, more often.

## Step 6: are the explanations faithful?

**What I did.** On 800 test images (100 per class) I erased or restored pixels in the order given by each map, and followed the
probability of the predicted class (`python -m protomed.faithfulness`). I also ran CaBRNet's own test, the local
perturbation analysis, on 343 test images (`python -m protomed.perturbation`).

The score below is insertion AUC minus deletion AUC, so higher is better. The right column compares each map with the "centre" control
on the same images.

| Model | Map | Score | Difference with "look at the centre" (95% interval) |
|---|---|---|---|
| CNN | Grad-CAM | 0.607 | +0.005 (0.000 to 0.010) |
| ProtoPNet | Prototype similarity (the usual display) | 0.516 | -0.084 (-0.097 to -0.070) |
| ProtoPNet | Prototype PRP | 0.611 | +0.011 (0.001 to 0.022) |
| ProtoPNet | Grad-CAM | 0.295 | -0.304 (-0.330 to -0.278) |

**What it means.**

- *Grad-CAM on the CNN is far better than random, but hardly better than the centre.* The cell is always in the middle, so
  "look at the middle" is already a very good answer. So on this dataset, a good deletion or insertion score proves little. Without the
  control I would have written "Grad-CAM reaches an insertion AUC of 0.89" and it would have sounded great.
- *The usual ProtoPNet display points at the wrong pixels.* It is significantly worse than the centre. The prototype match is real,
  but the place where it is drawn is not.
- *PRP improves this.* Same model, same prototypes, better localisation: from 0.516 to 0.611. Part of the problem was the drawing
  method, not the model.
- *Grad-CAM fails on ProtoPNet.* It averages gradients over the image, while ProtoPNet decides from the single best position. A method
  can suit one architecture and not another.
- CaBRNet's analysis agrees. With the usual display, darkening the "important" pixels lowers similarity by 2.5%, but darkening all
  the *others* lowers it by 90%. With PRP the first number rises to 41%. (The "others" cover a larger area, so part of the
  gap is expected.)
- The same analysis shows what the similarity is made of: mostly colour. Shifting the hue has the strongest effect, and a
  light blur has none. That fits stained cells, and it is a warning: a laboratory with another staining protocol could
  break the model.

**Accuracy against interpretability.** I repeated the CNN and ProtoPNet with three seeds. On average the CNN reaches 99.15% and ProtoPNet
98.99%. The gap is small (0.17 points), but the CNN is ahead with every seed, so it is probably real. This dataset is easy, and the
gap could be larger on a harder one. The biggest cost was elsewhere: tuning, checking prototypes one by one, and
finding out that the display itself could mislead.

**What the other seeds changed in my conclusions.** They confirm the main one: the nearest prototype has the right class for 27 to 44% of the images
with the reference weights, and for 99% with mine. They correct another: with seed 42, all eosinophil prototypes are beside the cell
(8 prototypes on the image border), but with seeds 43 and 44 there is only one border prototype. That weakness is
possible, not systematic.

I also repeated the deletion and insertion test on these seeds. Difference with the centre control:

| Model | Map | Seed 42 | Seed 43 | Seed 44 |
| --- | --- | --- | --- | --- |
| ResNet-18 baseline | Grad-CAM | +0.005 | +0.014 | +0.018 |
| ProtoPNet | Grad-CAM | -0.304 | -0.565 | -0.520 |
| ProtoPNet | Prototype similarity | -0.084 | -0.136 | -0.067 |
| ProtoPNet | Prototype PRP | +0.011 | -0.060 | -0.020 |

With seed 42 alone I had written that PRP "corrects" the prototype display, because it passed the centre control. With the two other seeds it
does not. What is true for all three: the usual display is worse than the centre, and PRP is better than the usual display. Grad-CAM on the
CNN is slightly but consistently better than the centre.

The lesson: **a conclusion drawn from one training can be an accident. Repeat before you claim.**

## Step 7: the demo

**What I did.** `python app.py` opens a local page: upload an image and see both predictions, the Grad-CAM map, and the three cases
that add most to ProtoPNet's score, with their contribution.

**What I noticed.** ProtoPNet often displays "100%". Its scores add up over 10 prototypes and become large, so the softmax saturates.
The similarity value is more informative: 7 means "I know a case like this", below 1 means "I do not". The page also says
that the model will answer for any image, even one that is not a blood cell.

## Step 8: quality

**What I did.** 19 tests, a GitHub Actions file that runs them on a CPU, and the README, whose tables are printed from the result files by
`python -m protomed.summarize`.

**What the tests check.**

- *Loading:* the fast GPU loader gives the same tensors as CaBRNet's transforms, and the projection set keeps its order. If that order
  changed, every prototype would be shown with the wrong source image, without any error message.
- *Models:* output shapes, Grad-CAM against Captum, and the fact that the contributions shown to the user add up to the class score.
- *The CaBRNet pruning problem:* the test fails if a future version fixes it, which tells us that the workaround can go.
- *Smoke run:* the whole pipeline on small synthetic images, without internet.

**Why it matters.** Most errors in machine learning are silent: the code runs and the numbers are wrong. A test is a claim that a machine checks for you.
