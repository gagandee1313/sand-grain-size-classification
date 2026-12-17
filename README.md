# Sand Grain Size Classification

Classifying sand grains as **Coarse, Fine, or Medium** from images using transfer learning.

## Approach
- **Dataset:** 1,500 images (500/class), split 1,200 train / 300 test
- **Features:** pretrained Vision Transformer (`google/vit-base-patch16-224-in21k`) embeddings
- **Classifier:** XGBoost on ViT features

## Results (test set, 300 images)
**Overall accuracy: 82.33%**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Coarse_sand | 0.95 | 0.74 | 0.83 | 100 |
| Fine_sand | 0.74 | 0.80 | 0.77 | 100 |
| Medium_sand | 0.82 | 0.93 | 0.87 | 100 |

Medium sand is recognized most reliably; Coarse/Fine are the main confusion pair.

## Notes
Dataset images are not included; place images in class folders (`Coarse_sand/`, `Fine_sand/`, `Medium_sand/`) and update the data path in the notebook. `vit_extractor_tf/config.json` records the ViT configuration used.

## Tech
Python, PyTorch/Transformers (ViT), XGBoost, scikit-learn, OpenCV.
