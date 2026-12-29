# Data and evaluation limitations

Source: VehiDE v2, [dataset card](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection), [DOI](https://doi.org/10.34740/kaggle/ds/3685629). The dataset card describes CC BY-NC 4.0 for metadata/annotations; photographs remain third-party property. No raw archive, annotations, photos, individual image metadata, model weights or private review materials are redistributed.

Original source: 13,622 image records. Filtering removes classes outside the intended target, multiple target classes, filenames without usable capture-day proxies and ineligible bounding boxes. The final audit inspected 547 images, removed one perceptual near-duplicate and retained 546 unique selected images. This does not establish the quality of all 13,622 records.

| Split | Count | Capture days | Scratch | Dent | Tear/puncture |
|:--|--:|--:|--:|--:|--:|
| Train | 383 | 41 | 117 | 127 | 139 |
| Validation | 82 | 8 | 25 | 26 | 31 |
| Test | 81 | 13 | 25 | 26 | 30 |

The pilot's validation and test days are excluded from the final experiment. The largest source-annotated region of interest is expanded with 12% context, and the upper 7% band is excluded. The procedure does not localize damage on unseen uncropped images. The labels combine tear and puncture and cover only visible damage. Capture-date grouping is a proxy for identity, not guaranteed independent vehicles. Generalization to other sources, lighting conditions, viewpoints and actual repair decisions is unverified.

Probabilities are not calibrated. Test scores are academic benchmark measurements, not reliability guarantees. The original trained weights are omitted; reproduce locally after authorized data access.
