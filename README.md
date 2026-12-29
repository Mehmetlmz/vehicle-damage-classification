# Vehicle Body Damage Classification


> **Repository layout:** core source, notebook (where available), tests, selected charts and documentation are visible directly here. The included `supporting-files.zip` restores the original directory layout (tests, documented results, and supplementary scripts). Extract the archive into the repository root before following the original reproduction commands below. No raw dataset or restricted imagery is included.

An academic computer-vision experiment comparing handcrafted Histogram of Oriented Gradients (HOG) features and a Random Forest with transfer learning using MobileNetV3-Small. The classifier operates on **preselected regions of visible vehicle-body damage**. It predicts one of three categories: scratch, dent, or visible tear/puncture.

It is not a detector, damage severity estimator, vehicle safety assessment, or insurance decision system. The dataset contains only selected damage examples, so it cannot recognize undamaged vehicles or reliably reject unfamiliar inputs.

## Method

- Deterministic dataset filtering, duplicate and near-duplicate removal, and ROI cropping using source annotations.
- Train/validation/test splits grouped by filename-derived capture day, with a cap of 12 images per class/day in the final protocol. Capture day is a proxy, not a true vehicle identifier.
- HOG on grayscale inputs + validation-selected Random Forest.
- ImageNet-initialized MobileNetV3-Small with RGB preprocessing, training-only augmentation and validation-based checkpoint selection.
- Final paired evaluation on 81 held-out ROIs from 13 capture-day groups. Total selected samples: 546 (383 train, 82 validation, 81 test). Macro-F1 is the primary metric.

## Recorded academic results

These are the archived results of the original experiment, not a new training run in this repository preparation.

| Model | Test accuracy | Test macro-F1 |
|:--|--:|--:|
| HOG + Random Forest | 50.6% | 0.502 |
| MobileNetV3-Small | 67.9% | 0.663 |

The compact neural model improves macro-F1 by approximately 16.2 percentage points in this specific experiment. Scratch recall remained low (44% for MobileNetV3). Results are dataset- and split-specific. For full aggregate metrics, confusion matrices, dataset counts and validation traces, see [recorded metrics](metrics.json).

![Confusion matrices](confusion_matrices.png)

## Reproduce locally

The original experiment used Python 3.12.16, PyTorch 2.6.0, torchvision 0.21.0, scikit-learn 1.8.0, CPU, seed 42. Set up a virtual environment and install the listed dependencies. Obtain VehiDE v2 separately under its data terms using your own authorized access, then place its archive at `data/vehide.zip`. The archive is read directly.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
# Pilot audit; exclude its held-out capture days from the final sample.
python gi35.py audit --cap 200 --out pilot
python gi35.py audit --out final_run --exclude-eval pilot/manifest_LOCAL_ONLY.csv --cap 200 --cap-day 12 --roi
python gi35.py train --epochs 6 --out final_run
python results.py --out final_run
# Use your own authorized, cropped region of visible damage:
python gi35.py infer --out final_run --model mobile --image path/to/authorized_crop.jpg
```

The training step downloads the standard initialization weights through torchvision and produces the trained checkpoint and Random Forest locally. Do not load untrusted joblib/pickle model files. This repository does not distribute model weights. The original dataset checksum is in [VEHIDE_SHA256.txt](VEHIDE_SHA256.txt).

**Never commit the original archive, photos, source annotations, filenames, local manifests, source-image review panels, or weights.** The results script can make local-only visual checks; keep all generated private outputs in ignored directories. It is intended for an authorized local academic run, not online hosting.

## Data and attribution

VehiDE v2 (Kaggle dataset), [Kaggle dataset page](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection), [DOI: 10.34740/kaggle/ds/3685629](https://doi.org/10.34740/kaggle/ds/3685629). The dataset card describes CC BY-NC 4.0 for annotations/metadata; original third-party photos are not redistributed. Follow the dataset card's research and usage conditions; do not assume permission for commercial use. See [data and limitations](DATA_AND_LIMITATIONS.md).

The project includes academic work prepared with AI assistance for coding, experiment organization and documentation. It does not represent a production-ready inspection system.

## Türkçe özet

Bu akademik proje, önceden seçilen araç kaporta hasarı bölgelerini çizik, göçük ve görünür yırtık/delinme olarak sınıflandırır. HOG + Random Forest ve MobileNetV3-Small, çekim gününe göre ayrılmış ortak test verisinde karşılaştırılmıştır. Veri ve modeller paylaşılmaz; yalnızca kaynak kod, yeniden üretim adımları ve anonim toplu sonuçlar yer alır.
