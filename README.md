# ProtoMed

![ProtoMed: this cell looks like that one](assets/banner.png)

[![tests](https://github.com/Specktreon/protomed/actions/workflows/tests.yml/badge.svg)](https://github.com/Specktreon/protomed/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch 2.9](https://img.shields.io/badge/PyTorch-2.9-EE4C2C)
![CaBRNet 1.2](https://img.shields.io/badge/CaBRNet-1.2-5A3FC0)

A standard CNN can name a blood cell with 99% accuracy without giving a reason. ProtoMed trains models that justify their answer by
pointing at known cases ("this cell looks like that one"), using [CaBRNet](https://github.com/aiser-team/cabrnet), the case-based
reasoning library of CEA List. It compares them with a CNN explained by Grad-CAM, and tests whether the explanations can be trusted.

[Findings](#main-findings) · [Example](#what-an-explanation-looks-like) · [Results](#results) · [Method](#method) · [Demo](#demo) · [Reproduce](#reproduce) · [Limitations](#limitations)

## Main findings

1. **Prototype models are nearly as accurate as the CNN** on this dataset: 98.99% for ProtoPNet against 99.15% (means over 3 seeds), and 98.68%
   for ProtoTree (one seed).
2. **Good accuracy can hide useless explanations.** With the reference loss weights, ProtoPNet was accurate, but its most similar prototype
   belonged to the right class for only 27 to 44% of test images (3 seeds), and several prototypes were empty background. A stronger
   separation loss raised this to 99%.
3. **The usual way of drawing prototypes points at the wrong pixels.** It does worse than simply highlighting the centre of the image, with
   all 3 seeds. Prototype Relevance Propagation (PRP), available in CaBRNet, is better with all 3 seeds, but beats the centre with only one.
4. **On centred images, good faithfulness scores mean little.** Grad-CAM on the CNN looks excellent (insertion AUC 0.89), but a map that ignores
   the model and highlights the centre is almost as good (0.86).

## What an explanation looks like

![Test images explained by their closest training cases](results/figures/protopnet_gallery.jpg)

*Each row: a test image, then up to three training cases that add most to the predicted class. "x9" means that nine prototypes hold the
same patch. Images drawn at random, one per class.*

## Results

All numbers come from runs in this repository. Each file in `results/` records the command, configuration, seed, commit and library versions
that produced it. The tables below are printed by `python -m protomed.summarize`.

### Classification (test set, 3,421 images)

| Model | Accuracy (95% interval) | Balanced accuracy | Macro-F1 | Accuracy, mean ± std over 3 seeds (%) | Training |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 (baseline) | 99.06% (98.74 to 99.36) | 99.21% | 99.23% | 99.15 ± 0.08 | 6 min |
| ProtoPNet | 98.86% (98.51 to 99.21) | 98.92% | 98.94% | 98.99 ± 0.13 | 16 min |
| ProtoPNet, reference loss weights | 98.66% (98.25 to 99.04) | 98.91% | 98.81% | 98.79 ± 0.12 | 16 min |
| ProtoTree | 98.68% (98.30 to 99.04) | 98.81% | 98.76% | one seed only | 11 min |

Intervals come from resampling the test images (seed 42). The last accuracy column repeats the training with seeds 42, 43 and 44.
The CNN is ahead of ProtoPNet with every seed, but only by 0.17 points on average, about as much as one model varies between seeds.

<img src="results/figures/baseline_confusion_matrix.png" width="49%"> <img src="results/figures/protopnet_confusion_matrix.png" width="49%">

Most errors of every model are between immature granulocytes and neutrophils, two stages of the same cell lineage.

### Quality of the prototypes

| Model | Seed | Nearest prototype of the right class | Purity | Distinct patches | On the image border | Error detection by similarity (AUROC) |
| --- | --- | --- | --- | --- | --- | --- |
| ProtoPNet, reference loss weights | 42 | 35.0% | 96.6% | 72 of 79 | 9 | 0.54 |
| ProtoPNet, reference loss weights | 43 | 44.1% | 96.9% | 73 of 78 | 12 | 0.51 |
| ProtoPNet, reference loss weights | 44 | 27.1% | 96.8% | 72 of 77 | 7 | 0.45 |
| ProtoPNet | 42 | 98.9% | 98.9% | 23 of 80 | 8 | 0.92 |
| ProtoPNet | 43 | 99.0% | 95.1% | 23 of 80 | 1 | 0.86 |
| ProtoPNet | 44 | 99.1% | 100.0% | 20 of 80 | 1 | 0.93 |

*Purity*: share of the right class among the 10 test images most similar to a prototype. *Error detection*: how well a low similarity separates
wrong answers from right ones (0.5 = not at all). The CNN's softmax confidence scores 0.94 on its own errors, so prototypes make
doubt easier to read, not better detected.

<img src="results/figures/protopnet_all_prototypes.jpg" width="45%">

The whole ProtoPNet (seed 42) rests on 23 distinct cases, which a person can review on one page. The eosinophil row shows a weakness: the
prototypes are pure, but their boxes lie *beside* the cell. This depends on the seed: 8 prototypes are on the image border with seed 42, and only 1
with seeds 43 and 44.

### Are the explanations faithful?

Deletion erases pixels from most to least important, and insertion restores them on a blurred image (800 test images). Two controls ignore the model: a
random map and a centred Gaussian. The last column is paired image by image; above 0 means better than the centre control.

| Model | Map | Deletion AUC (low is good) | Insertion AUC (high is good) | Insertion minus deletion, compared with the centre control |
| --- | --- | --- | --- | --- |
| ResNet-18 baseline | Grad-CAM | 0.284 (0.272 to 0.296) | 0.890 (0.883 to 0.897) | 0.005 (0.000 to 0.010) |
| ResNet-18 baseline | Centre (control) | 0.263 (0.251 to 0.276) | 0.865 (0.856 to 0.873) | reference |
| ResNet-18 baseline | Random (control) | 0.473 (0.457 to 0.490) | 0.545 (0.527 to 0.563) | -0.530 (-0.550 to -0.510) |
| ProtoPNet | Grad-CAM | 0.258 (0.251 to 0.266) | 0.554 (0.536 to 0.573) | -0.304 (-0.330 to -0.278) |
| ProtoPNet | Prototype similarity | 0.305 (0.292 to 0.317) | 0.821 (0.812 to 0.830) | -0.084 (-0.097 to -0.070) |
| ProtoPNet | Prototype PRP | 0.243 (0.233 to 0.252) | 0.854 (0.846 to 0.861) | 0.011 (0.001 to 0.022) |
| ProtoPNet | Centre (control) | 0.237 (0.221 to 0.253) | 0.837 (0.829 to 0.845) | reference |
| ProtoPNet | Random (control) | 0.385 (0.373 to 0.396) | 0.470 (0.454 to 0.486) | -0.515 (-0.536 to -0.494) |

The same comparison with the centre control, for three trainings of each model:

| Model | Map | Seed 42 | Seed 43 | Seed 44 |
| --- | --- | --- | --- | --- |
| ResNet-18 baseline | Grad-CAM | +0.005 | +0.014 | +0.018 |
| ProtoPNet | Grad-CAM | -0.304 | -0.565 | -0.520 |
| ProtoPNet | Prototype similarity | -0.084 | -0.136 | -0.067 |
| ProtoPNet | Prototype PRP | +0.011 | -0.060 | -0.020 |

Two results hold for every seed: the usual prototype display is worse than the centre control, and PRP is better than the usual display. PRP beats the
centre control with seed 42 only. Grad-CAM on the CNN is slightly better than the centre. On ProtoPNet it does poorly.

![Deletion and insertion curves](results/figures/faithfulness_curves.png)

CaBRNet's local perturbation analysis damages either the pixels that a map calls important, or the others, and measures how much the similarity to
the prototype drops (343 test images). A good map gives high values for "important pixels" and low values for "other pixels". The other pixels
cover a larger area, so the comparison between maps is more telling than the comparison between columns.

| Perturbation | Prototype similarity: important pixels | Prototype similarity: other pixels | Prototype PRP: important pixels | Prototype PRP: other pixels |
| --- | --- | --- | --- | --- |
| blur | -3% | -8% | -8% | -9% |
| brightness | 3% | 90% | 41% | 78% |
| contrast | 28% | 81% | 52% | 47% |
| distortion | 17% | 95% | 60% | 60% |
| hue | 68% | 83% | 80% | 76% |
| saturation | 6% | 58% | 20% | 28% |

### ProtoTree

![Decision tree learned by ProtoTree](results/figures/prototree_global.png)

ProtoTree makes its decision with 15 prototypes. 9 of them sit on the image border, on background or red cells. Classes: 0 basophil, 1 eosinophil, 2
erythroblast, 3 immature granulocyte, 4 lymphocyte, 5 monocyte, 6 neutrophil, 7 platelet.

### Grad-CAM on the baseline

![Grad-CAM on correct and wrong predictions](results/figures/gradcam_correct_and_wrong.jpg)

## Method

- **Data:** BloodMNIST at 224x224 (17,092 images of single blood cells, 8 classes), with the official split. The validation set selects epochs and
  settings; the test set is used for the final numbers only.
- **Baseline:** ResNet-18 pretrained on ImageNet, fine-tuned for 12 epochs.
- **ProtoPNet:** same backbone, 10 prototypes per class, trained with CaBRNet: warm-up, joint training, push every 5 epochs, last-layer
  fine-tuning, pruning. The separation weight (-0.3 instead of -0.08) was chosen on the validation set.
- **ProtoTree:** same backbone, tree of depth 4, trained with CaBRNet.
- **Explanations:** Grad-CAM (written from scratch, checked against Captum); ProtoPNet's prototypes, located by similarity maps or by PRP.

[DECISIONS.md](DECISIONS.md) explains every choice, including what failed. [LEARNING_LOG.md](LEARNING_LOG.md) tells the project step by step, with what the results
mean.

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

<details>
<summary><b>Commands for the other results</b> (reference model, seeds, separation screening, tree figure)</summary>

```bash
# ProtoPNet with CaBRNet's reference loss weights
python -m protomed.train_proto protopnet --separation -0.08 --name protopnet_reference
python -m protomed.prototypes --name protopnet_reference

# choice of the separation weight, on the validation set (18 min)
python -m protomed.screen_separation

# other seeds: the same with 44
python -m protomed.train_baseline --seed 43 --name baseline_seed43
python -m protomed.train_proto protopnet --seed 43 --name protopnet_seed43
python -m protomed.prototypes --name protopnet_seed43 --no-figures
python -m protomed.train_proto protopnet --separation -0.08 --seed 43 --name protopnet_reference_seed43
python -m protomed.prototypes --name protopnet_reference_seed43 --no-figures
python -m protomed.faithfulness --models _seed43

# ProtoTree figure (needs the Graphviz program `dot`)
python -m cabrnet.main explain_global -c runs/prototree/final -z configs/protopnet/visualization_upsampling.yml -o runs/prototree/global_explanation -f png
```

</details>

Training keeps the images in GPU memory and needs about 6 GB. Without a GPU, a [Kaggle/Colab notebook](notebooks/02_full_training_gpu.ipynb) runs the same
steps (written, not executed there yet).

**Quick check on CPU:** add `--smoke` to the training, Grad-CAM, prototype and faithfulness commands. They then use a tiny subset at 64x64 and write to
`runs/smoke/`. `pytest` runs the whole pipeline this way on synthetic images, without any download.

## Limitations

- **Not a medical device.** The cells come from healthy donors in one hospital, and no expert has reviewed the prototypes.
- **An easy dataset.** With a baseline at 99%, the cost of interpretability is hard to see. It could be larger on harder data.
- **Donors are unknown.** BloodMNIST does not say which images share a donor, so scores may be optimistic. Five test images are exact copies of
  training images.
- **Few seeds.** Three seeds for the CNN and ProtoPNet, one for ProtoTree and for the perturbation analysis.
- **Redundant prototypes.** The stronger separation makes prototypes of a class alike: 80 prototypes, 20 to 23 distinct patches.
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
assets/         banner of this page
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

## License

The code is under the [MIT license](LICENSE). The cell images in the figures come from BloodMNIST and stay under CC BY 4.0. CaBRNet is a separate
dependency with its own license (LGPL).

Developed with the help of an AI assistant (Claude), as the commit history shows.
