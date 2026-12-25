# Decisions

Each entry: what was chosen, what else was possible, and why.

## 1. Hardware: train at full 224x224 resolution on the local GPU

- **Chosen:** NVIDIA RTX 4060 Laptop, 8 GB (found with `nvidia-smi`). All results come from this GPU.
- **Alternatives:** CPU with 64x64 or 128x128 images; Kaggle or Colab.
- **Why:** 8 GB is enough for ResNet-18 at 224x224. The Kaggle/Colab notebook is still provided, for anyone without a GPU.

## 2. Dataset: BloodMNIST, 224x224 version

| Option | Licence | Size at 224 | Verdict |
|---|---|---|---|
| **BloodMNIST** (8 blood cell types, 17,092 images) | CC BY 4.0 | 1.5 GB | **chosen** |
| DermaMNIST (7 skin lesion types, 10,015 images) | CC BY-NC 4.0 | 1.1 GB | rejected |
| PneumoniaMNIST (2 classes, 5,856 images) | CC BY 4.0 | 0.2 GB | possible, less interesting |
| BreastMNIST (2 classes, 780 images) | CC BY 4.0 | 0.03 GB | too small |
| RetinaMNIST (5 ordered grades, 1,600 images) | CC BY 4.0 | 0.1 GB | too small, and the grades are ordered |

- **Why BloodMNIST:** open licence, scripted download with an MD5 check, enough images per class. Its classes differ by
  visible features (granules, shape of the nucleus), so a person can judge whether a prototype makes sense.
- **Why not DermaMNIST:** [Abhishek et al., 2025](https://arxiv.org/abs/2401.14497) showed that photos of the same lesion
  appear in both its training and test sets. For case-based reasoning this is worse than usual: the "similar past case"
  could simply be the same lesion.
- **Known limits of BloodMNIST:** it is a rather easy dataset, so models get close to the ceiling. It gives no donor
  identifiers, so nobody can check that a donor is in one split only. The exploration notebook found 5 images that are
  identical in train and test (out of 3,421), one of them with two different labels. The official split was kept, so that
  results stay comparable with other work; 5 images can move accuracy by 0.15 points at most.

## 3. CaBRNet is installed without `pacmap`

- **What failed:** `pip install cabrnet==1.2` on Windows. Its dependency `pacmap` needs `annoy`, which has no Windows wheel
  and needs a C++ compiler.
- **Chosen:** install CaBRNet's other dependencies from `requirements.txt`, then `pip install --no-deps cabrnet==1.2`.
- **Consequence:** only CaBRNet's PaCMAP latent space plot is unavailable. This project does not use it.
- `huggingface_hub` and `pydantic` are pinned to older versions, because gradio 4.43 (the version CaBRNet asks for) does
  not start with the current ones.

## 4. Images are loaded and augmented on the GPU

- **What failed:** standard PyTorch dataloader workers. On this laptop (16 GB of RAM, shared with other programs) four
  workers saturated the CPU and memory: 135 s per epoch, with the GPU mostly waiting.
- **Chosen:** a small `GPULoader` class (`protomed/data.py`) that keeps the images on the GPU as 8-bit integers (2.6 GB)
  and prepares batches there. One pass over the training set now takes about 2 s without the model.
- **Check:** its output equals CaBRNet's own transforms (largest difference 7e-7), and a test covers this.
- **Consequence:** the augmentation is described by an `augment` key in `configs/dataset.yml`, which CaBRNet ignores.

## 5. Same backbone, data and selection rule for every model

- **Chosen:** ResNet-18 pretrained on ImageNet for the baseline, ProtoPNet and ProtoTree. Same images, same augmentation,
  same batch size. In each case the epoch with the best **validation** accuracy is kept, and the test set is used once at
  the end.
- **Alternatives:** VGG-19 or ResNet-50 (used in CaBRNet's CUB-200 configs), usually stronger but slower.
- **Why:** if the backbone changed too, a difference in accuracy could not be attributed to the prototypes.

## 6. ProtoPNet configuration

- **Chosen:** CaBRNet's own ResNet-18 architecture config (one 1x1 convolution + sigmoid, 128 channels, 10 prototypes per
  class) with the reference loss weights and learning rates.
- **Changed:** 25 epochs instead of 100, a push every 5 epochs instead of 10, 4 fine-tuning epochs per push instead of 20,
  and a scheduler factor of 0.3 instead of 0.1. BloodMNIST has about 1,500 training images per class against 30 for
  CUB-200, so each epoch does far more updates per class.

## 7. Last-layer fine-tuning after pruning is done outside CaBRNet

- **What was found:** in CaBRNet 1.2, `ProtoPNet.epilogue` prunes prototypes, then fine-tunes the last layer. But pruning
  replaces `classifier.last_layer` with a new module, while the optimizer keeps pointing to the old one. The fine-tuning
  runs without error and changes nothing (measured weight change: exactly 0). A test in `tests/test_models.py` shows it.
- **Alternative inside CaBRNet:** `disable_pruned_prototypes: True` keeps the module. But the fine-tuning then gives
  non-zero weights back to the pruned prototypes, so they influence the prediction without appearing in explanations.
- **Chosen:** let CaBRNet push and prune with 0 fine-tuning epochs, then fine-tune the new last layer in
  `protomed/train_proto.py` with a fresh optimizer.

## 8. ProtoPNet's separation weight: -0.3 instead of the reference -0.08

- **What was found:** with the reference weights, ProtoPNet was accurate but its explanations were misleading. All distances
  between image patches and prototypes shrank towards 0, and prototypes of *other* classes were on average closer to an
  image than those of its own class. Several classes had a prototype made of empty background, which matches every image.
- **How the new value was chosen:** short trainings (3 + 4 epochs) with 7 weights, judged on the **validation** set only
  (`python -m protomed.screen_separation`, numbers in `results/screen_separation.json`):

| Separation weight | Val. accuracy after push | Nearest prototype is of the right class | Prototypes on the image border | Distinct patches (of 80) |
|---|---|---|---|---|
| -0.08 (reference) | 98.4% | 35.9% | 15 | 76 |
| -0.12 | 99.1% | 58.4% | 17 | 77 |
| -0.16 | 98.0% | 33.9% | 18 | 75 |
| -0.2 | 98.9% | 67.5% | 10 | 74 |
| **-0.3** | 98.7% | **98.7%** | **0** | 39 |
| -0.4 | 98.2% | 98.2% | 0 | 39 |
| -0.8 | 98.6% | 98.5% | 0 | 29 |

- **Chosen:** -0.3, the weakest weight tested that solves the problem. Stronger ones bring nothing more and leave fewer
  distinct patches.
- **Cost:** prototypes of one class become more alike (39 distinct patches out of 80 instead of 76).
- **Alternatives not tried:** a cosine similarity, or a loss that pushes prototypes of the same class apart (as in TesNet).
  Neither is available in CaBRNet 1.2.
- The reference model was also trained in full (`protopnet_reference`) and is reported next to the chosen one.
- **Check with other seeds:** both settings were trained again with seeds 43 and 44. The nearest prototype has the right class for 27 to 44% of
  test images with the reference weight, and for 99% with -0.3.

## 9. Faithfulness: how deletion and insertion are measured

- **Chosen:** deletion replaces pixels by the ImageNet mean colour (a grey); insertion starts from a blurred image (Gaussian, sigma 20).
  32 steps, 100 random test images per class, probability of the class predicted on the intact image.
- **Why sigma 20:** the usual value (sigma 5) hides too little here. On 240 validation images, the baseline still gave its
  original answer for 84% of the images at sigma 5, 44% at sigma 10 and 20% at sigma 20 (chance is 12.5%). The value was
  fixed before any faithfulness score was computed.
- **Two controls:** a random map and a centred Gaussian, both blind to the model. Cells are always centred in BloodMNIST,
  so "look at the centre" is a strong strategy. A method that does not beat it proves nothing.
- **Why also Grad-CAM on ProtoPNet:** Grad-CAM on the baseline and prototypes on ProtoPNet differ by the model *and* by the
  method. Running both methods on ProtoPNet compares the methods alone.
- **Three seeds:** the test was repeated on three trainings, because the first result for PRP (better than the centre) turned out to depend on the
  seed.
- **PRP:** CaBRNet's authors showed ([Xu-Darme et al., 2023](https://openaccess.thecvf.com/content/CVPR2023W/XAI4CV/papers/Xu-Darme_Sanity_Checks_for_Patch_Visualisation_in_Prototype-Based_Image_Classification_CVPRW_2023_paper.pdf))
  that upsampling the similarity map can point at the wrong pixels, so their Prototype Relevance Propagation is tested too.
- **CaBRNet's own evaluation:** its local perturbation analysis is used. Its relevance analysis (pointing game) is not,
  because it needs segmentation masks and BloodMNIST has none.

## 10. Demo and Grad-CAM

- **Grad-CAM is written by hand** (about 15 lines) instead of taken from a library, because understanding it is part of
  the goal. A test checks that it gives the same maps as Captum.
- **Heatmap colours:** viridis instead of the usual rainbow, which creates false edges and is hard to read for colour-blind
  people. Opacity follows the evidence, so untouched areas of the image mean "no evidence".
- **The demo runs locally only** (127.0.0.1). Nothing is sent anywhere.
