# ProtoMed

**Interpretable medical image classification with prototype-based models.**

A standard CNN can name a blood cell with 99% accuracy without giving a reason. ProtoMed trains models that justify their answer by
pointing at known cases ("this cell looks like that one"), using [CaBRNet](https://github.com/aiser-team/cabrnet), the case-based
reasoning library of CEA List. It compares them with a CNN explained by Grad-CAM, and tests whether the explanations can be trusted.

![Test images explained by their closest training cases](results/figures/protopnet_gallery.png)

*Each row: a test image, then up to three training cases that add most to the predicted class. "x9" means that nine prototypes hold the
same patch. Images drawn at random, one per class.*

## Main findings

1. **Prototype models are nearly as accurate as the CNN** on this dataset: ACC_PROTO for ProtoPNet and ACC_TREE for ProtoTree, against ACC_BASE.
2. **Good accuracy can hide useless explanations.** With the reference loss weights, ProtoPNet was accurate, but its most similar prototype
   belonged to the right class for only REF_NEAREST of test images, and several prototypes were empty background. A stronger
   separation loss raised this to NEW_NEAREST.
3. **The usual way of drawing prototypes points at the wrong pixels.** It does worse than simply highlighting the centre of the image. Prototype
   Relevance Propagation (PRP), available in CaBRNet, corrects this.
4. **On centred images, Grad-CAM cannot be shown to be faithful.** Its deletion and insertion scores look excellent, but a map that ignores the
   model and highlights the centre does as well.

## Results

All numbers come from runs in this repository. Each file in `results/` records the command, configuration, seed, commit and library versions
that produced it. The tables below are printed by `python -m protomed.summarize`.

### Classification (test set, 3,421 images)

TABLE_CLASSIFICATION

Intervals come from resampling the test images (seed 42). The last accuracy column repeats the training with seeds 42, 43 and 44.
The differences between models are small compared with these variations.

<img src="results/figures/baseline_confusion_matrix.png" width="49%"> <img src="results/figures/protopnet_confusion_matrix.png" width="49%">

Most errors of every model are between immature granulocytes and neutrophils, two stages of the same cell lineage.

### Quality of the prototypes

TABLE_PROTOTYPES

*Purity*: share of the right class among the 10 test images most similar to a prototype. *Error detection*: how well a low similarity separates
wrong answers from right ones (0.5 = not at all). The CNN's softmax confidence scores 0.94 on its own errors, so prototypes make
doubt easier to read, not better detected.

<img src="results/figures/protopnet_all_prototypes.png" width="45%">

The whole ProtoPNet rests on 23 distinct cases, which a person can review on one page. The eosinophil row shows the main weakness: the
prototypes are pure, but their boxes lie *beside* the cell.

### Are the explanations faithful?

Deletion erases pixels from most to least important, and insertion restores them on a blurred image (800 test images). Two controls ignore the model: a
random map and a centred Gaussian. The last column is paired image by image; above 0 means better than the centre control.

TABLE_FAITHFULNESS

![Deletion and insertion curves](results/figures/faithfulness_curves.png)

CaBRNet's local perturbation analysis damages either the pixels that a map calls important, or the others, and measures how much the similarity to
the prototype drops (343 test images). A good map gives high values for "important pixels" and low values for "other pixels". The other pixels
cover a larger area, so the comparison between maps is more telling than the comparison between columns.

TABLE_PERTURBATION

### ProtoTree

![Decision tree learned by ProtoTree](results/figures/prototree_global.png)

ProtoTree makes its decision with 15 prototypes. 9 of them sit on the image border, on background or red cells. Classes: 0 basophil, 1 eosinophil, 2
erythroblast, 3 immature granulocyte, 4 lymphocyte, 5 monocyte, 6 neutrophil, 7 platelet.

### Grad-CAM on the baseline

![Grad-CAM on correct and wrong predictions](results/figures/gradcam_correct_and_wrong.png)

## Method

- **Data:** BloodMNIST at 224x224 (17,092 images of single blood cells, 8 classes), with the official split. The validation set selects epochs and
  settings; the test set is used for the final numbers only.
- **Baseline:** ResNet-18 pretrained on ImageNet, fine-tuned for 12 epochs.
- **ProtoPNet:** same backbone, 10 prototypes per class, trained with CaBRNet: warm-up, joint training, push every 5 epochs, last-layer
  fine-tuning, pruning. The separation weight (-0.3 instead of -0.08) was chosen on the validation set.
- **ProtoTree:** same backbone, tree of depth 4, trained with CaBRNet.
- **Explanations:** Grad-CAM (written from scratch, checked against Captum); ProtoPNet's prototypes, located by similarity maps or by PRP.

[DECISIONS.md](DECISIONS.md) explains every choice, including what failed. [EXPLAINED.md](EXPLAINED.md) introduces the concepts and the code.

## Demo

```bash
python app.py
```

![Demo](results/figures/demo.jpg)

## Reproduce

Python 3.12. From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows; on Linux or macOS: source .venv/bin/activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU only
pip install -r requirements.txt
pip install --no-deps cabrnet==1.2

python -m protomed.data                      # download BloodMNIST (1.5 GB) and check it
python -m protomed.train_baseline            # 7 min on an RTX 4060 Laptop GPU
python -m protomed.train_proto protopnet     # 16 min
python -m protomed.train_proto prototree     # 11 min
python -m protomed.gradcam
python -m protomed.prototypes
python -m protomed.faithfulness              # 8 min
python -m protomed.perturbation
python -m protomed.summarize                 # print the tables
```

[STATUS.md](STATUS.md) lists the commands for every other result (reference model, seeds, separation screening, tree figure). Training keeps the images in GPU
memory and needs about 6 GB. Without a GPU, use [the Kaggle/Colab notebook](notebooks/02_full_training_gpu.ipynb).

**Quick check on CPU:** add `--smoke` to the training, Grad-CAM, prototype and faithfulness commands. They then use a tiny subset at 64x64 and write to
`runs/smoke/`. `pytest` runs the whole pipeline this way on synthetic images, without any download.

## Limitations

- **Not a medical device.** The cells come from healthy donors in one hospital, and no expert has reviewed the prototypes.
- **An easy dataset.** With a baseline at 99%, the cost of interpretability is hard to see. It could be larger on harder data.
- **Donors are unknown.** BloodMNIST does not say which images share a donor, so scores may be optimistic. Five test images are exact copies of
  training images.
- **Few seeds.** Three seeds for the CNN and ProtoPNet, one for ProtoTree. Faithfulness was measured on seed 42 only.
- **Redundant prototypes.** The stronger separation makes prototypes of a class alike: 80 prototypes, 23 distinct patches.
- **Approximate boxes.** A box marks a position in a 7x7 grid, and each position sees a much larger area.
- **Deletion and insertion are imperfect.** They show the model images unlike any it was trained on.
- **Colour matters.** Similarity reacts strongly to a hue shift, so another staining protocol could break the model.

## Repository

```
protomed/       data, training, explanations, evaluation (one module per step)
configs/        dataset and training settings, in CaBRNet's format
notebooks/      data exploration; full training on Kaggle or Colab
results/        metrics (JSON) and figures from the runs described above
tests/          unit tests and a smoke run of the whole pipeline
app.py          Gradio demo
```

## Credits

- **CaBRNet**: Xu-Darme et al., *CaBRNet, an open-source library for developing and evaluating Case-Based Reasoning Models*, xAI 2024.
- **ProtoPNet**: Chen et al., *This Looks Like That*, NeurIPS 2019. **ProtoTree**: Nauta et al., CVPR 2021.
- **PRP**: Gautam et al., *This looks More Like that*, Pattern Recognition, 2023. **Location problems**: Xu-Darme et al., *Sanity checks for patch
  visualisation in prototype-based image classification*, CVPR Workshops 2023.
- **Grad-CAM**: Selvaraju et al., ICCV 2017. **Deletion and insertion**: Petsiuk et al., *RISE*, BMVC 2018.
- **Images** shown here: BloodMNIST, from MedMNIST v2 (Yang et al., Scientific Data, 2023), CC BY 4.0. Original data: Acevedo et al., Data in
  Brief, 2020.
