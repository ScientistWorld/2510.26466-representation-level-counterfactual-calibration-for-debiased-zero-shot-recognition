# [NeurIPS 2025] Representation-Level Counterfactual Calibration for Debiased Zero-Shot Recognition

[![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-blue.svg)](https://neurips.cc/virtual/2025/loc/san-diego/poster/115556)
[![Paper](https://img.shields.io/badge/Paper-arXiv-red.svg)](https://arxiv.org/abs/2510.26466)
[![Python](https://img.shields.io/badge/Python-3.10-yellow.svg)](https://www.python.org/)

This repository contains the official PyTorch implementation of **Representation-Level Counterfactual Calibration** [[Paper]](https://arxiv.org/abs/2510.26466). Our method improves **VLM** model performance against spurious correlations in **zero-shot image recognition** tasks by representations calibration at the counterfactual level.

![Teaser](picture/main-method.png)

## 🛠️ Setup

### Option 1: Using Conda (Recommended)

We provide an [`environment.yml`](environment.yml) file to create a dedicated Conda environment:

```bash
conda env create -f environment.yml
conda activate counterfactual_embedding
```

### Option 2: Using pip

1. Create a virtual environment:
   ```bash
   python -m venv counterfactual_embedding
   # On Windows
   venv\Scripts\activate
   # On Linux/Mac
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### 📦 Dependencies

- Python 3.10
- PyTorch 2.0.1, torchvision 0.15.2
- CUDA Toolkit 11.7 (for GPU acceleration)
- NumPy, Pandas, PIL, h5py
- matplotlib, scikit-learn, tqdm

## 📂 Project Structure

```text
counterfactual-embedding/
├── CLIP_utils/              # CLIP model utilities and wrappers
├── counterfactualCLIP/      # Core implementation of counterfactual calibration
├── data/                    # Dataset loaders and configurations
│   ├── waterbirds.py        # Waterbirds dataset loader
│   ├── COCO_GB_V1.py        # COCO_GB_V1 dataset loader
│   ├── urbancars.py         # UrbanCars dataset loader
│   └── NICO.py              # NICO dataset loader
├── others/                  # Auxiliary tools
│   └── prompt/              # Visualization and prompting tools
├── demo_visual.ipynb        # Jupyter notebook for visualization demo
├── environment.yml          # Conda environment specification
├── requirements.txt         # Pip requirements
└── README.md                # Project documentation
```

## 💾 Dataset Preparation

### 1. Waterbirds
Images of birds superimposed on land or water backgrounds.
- Download from the [official source](https://github.com/kohpangwei/group_DRO?tab=readme-ov-file).
- Extract contents and update the data path in your scripts.

### 2. COCO_GB
A variant of COCO with group annotations for bias study.
- Download images from the [COCO website](https://cocodataset.org/).
- Download group annotations from the [COCO_GB repository](https://github.com/datamllab/Mitigating_Gender_Bias_In_Captioning_System).
- Place annotations in the COCO directory and update the config.

### 3. UrbanCars
Car images in urban or country settings.
- Download from the [official source](https://github.com/facebookresearch/Whac-A-Mole).
- Organize files following the pattern: `obj-{type}_bg-{type}_co_occur_obj-{type}`.

### 4. NICO
Non-I.I.D. Image Dataset with Contexts.
- Download from the [official website](https://nico.thumedialab.com/).
- Extract to the appropriate directory structure.

### 5. Places (Auxiliary)
Used for the **External Variant** method to provide diverse scene backgrounds.
- Download **Places365-Standard high-res** from the [official website](http://places2.csail.mit.edu/download.html).
- Extract and update the data path.

## 🚀 Usage

### 1. Preprocessing: Extract CLIP Features

Before training/inference, extract attentions and MLP features to estimate counterfactual embeddings.

**Extract Attention and MLPs:**
```bash
# Example for ViT-B-32
# ViT-B-32 model
python extract_clip_info.py --model ViT-B-32 --pretrained laion2b_s34b_b79k --dataset waterbirds --batch_size 32 --cuda_id 0

# ViT-B-16 model
python extract_clip_info.py --model ViT-B-16 --pretrained laion2b_s34b_b88k --dataset waterbirds --batch_size 10 --cuda_id 0

# ViT-L-14 model
python extract_clip_info.py --model ViT-L-14 --pretrained laion2b_s32b_b82k --dataset waterbirds --batch_size 4 --cuda_id 0

# ViT-H-14 model
python extract_clip_info.py --model ViT-H-14 --pretrained laion2b_s32b_b79k --dataset waterbirds --batch_size 2 --cuda_id 0
```

**Extract Prompts Information:**
```bash
# ViT-B-32 model
python extract_clip_info.py --model ViT-B-32 --pretrained laion2b_s34b_b79k --dataset waterbirds --just_text openai

# ViT-B-16 model
python extract_clip_info.py --model ViT-B-16 --pretrained laion2b_s34b_b88k --dataset waterbirds --just_text openai

# ViT-L-14 model
python extract_clip_info.py --model ViT-L-14 --pretrained laion2b_s32b_b82k --dataset waterbirds --just_text openai

# ViT-H-14 model
python extract_clip_info.py --model ViT-H-14 --pretrained laion2b_s32b_b79k --dataset waterbirds --just_text openai
```

**For NICO Dataset:**
```bash
# Extract attention and MLPs for NICO dataset
python extract_clip_info_nico.py --model ViT-B-32 --pretrained laion2b_s34b_b79k --dataset nico --batch_size 32 --cuda_id 0
python extract_clip_info_nico.py --model ViT-B-16 --pretrained laion2b_s34b_b88k --dataset nico --batch_size 10 --cuda_id 0
python extract_clip_info_nico.py --model ViT-L-14 --pretrained laion2b_s32b_b82k --dataset nico --batch_size 4 --cuda_id 0
python extract_clip_info_nico.py --model ViT-H-14 --pretrained laion2b_s32b_b79k --dataset nico --batch_size 2 --cuda_id 0

# Extract prompt information for NICO dataset
python extract_clip_info_nico.py --model ViT-B-32 --pretrained laion2b_s34b_b79k --dataset nico --just_text openai
```
Available parameters:
- `--model`: CLIP model architecture (ViT-B-32, ViT-B-16, ViT-L-14, ViT-H-14)
- `--pretrained`: Pre-trained model weights to use (laion2b_s34b_b79k, laion2b_s34b_b88k, laion2b_s32b_b82k, laion2b_s32b_b79k)
- `--dataset`: Dataset to process (waterbirds, urbancars, nico, coco_gb)
- `--batch_size`: Batch size for processing (adjust based on GPU memory)
- `--cuda_id`: GPU ID to use
- `--just_text`: Extract only text embeddings using the specified prompt template (e.g., openai)

This preprocessing step will generate files that store the attention maps and MLP features, which will be used by the counterfactual embedding methods.


### 2. Run Counterfactual Calibration

To obtain the running results of three methods under different architectures across various datasets, please run one of the following instructions:

#### Method A: External Variant (`outer_cz`)
Uses external scene images (Places365) for background intervention.

```bash
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-32 --scene_type outer_cz --dataset waterbirds --alpha 0.4 --lam_hat 1.1 --lam 0.8 --batch_size 200 --select_scene_num 50
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-16 --scene_type outer_cz --dataset waterbirds --alpha 0.2 --lam_hat 0.4 --lam 0.6 --batch_size 100 --select_scene_num 25
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-L-14 --scene_type outer_cz --dataset waterbirds --alpha 0.8 --lam_hat 1.3 --lam 0.7 --batch_size 100 --select_scene_num 2
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-H-14 --scene_type outer_cz --dataset waterbirds --alpha 0.2 --lam_hat 0.7 --lam 0.7 --batch_size 100 --select_scene_num 2
```

#### Method B: Internal Variant (`inner_cz`)
Uses internal dataset statistics for calibration.

```bash
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-32 --scene_type inner_cz --dataset waterbirds --alpha 0.4 --lam_hat 1.1 --lam 0.8 --batch_size 200 --select_scene_num 40
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-16 --scene_type inner_cz --dataset waterbirds --alpha 0.2 --lam_hat 0.5 --lam 0.5 --batch_size 200 --select_scene_num 190
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-L-14 --scene_type inner_cz --dataset waterbirds --alpha 0.8 --lam_hat 0.8 --lam 0.7 --batch_size 200 --select_scene_num 190
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-H-14 --scene_type inner_cz --dataset waterbirds --alpha 0.2 --lam_hat 0.7 --lam 0.5 --batch_size 100 --select_scene_num 95
```

#### Method C: Virtual Variant (`virtual_cz`)
Uses synthesized virtual embeddings.

```bash
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-32 --scene_type virtual_cz --dataset waterbirds --alpha 0.7 --lam_hat 0.7 --lam 0.8 --batch_size 300 --select_scene_num 270
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-16 --scene_type virtual_cz --dataset waterbirds --alpha 0.8 --lam_hat 1.5 --lam 0.8 --batch_size 300 --select_scene_num 270
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-L-14 --scene_type virtual_cz --dataset waterbirds --alpha 0.65 --lam_hat 1.5 --lam 0.6 --batch_size 200 --select_scene_num 190
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-H-14 --scene_type virtual_cz --dataset waterbirds --alpha 0.7 --lam_hat 1.0 --lam 0.6 --batch_size 100 --select_scene_num 90
```

### 3. Key Parameters

| Parameter | Description |
| :--- | :--- |
| `--model` | CLIP architecture (`ViT-B-32`, `ViT-B-16`, `ViT-L-14`, `ViT-H-14`) |
|`--dataset`| Dataset to process (waterbirds, urbancars, coco-gb, nico)
| `--scene_type` | Calibration variant: `outer_cz` (External), `inner_cz` (Internal), `virtual_cz` (Virtual) |
| `--alpha` | Weight mixing background and target object |
| `--lam` ($\lambda$) | Weight for final counterfactual calibration prediction |
| `--lam_hat` ($\hat{\lambda}$) | Weight for TDE scores |
|`--batch_size`| Batch size for processing|
| `--select_scene_num` | Number of scenes to select for calibration |

## 🧪 Ablation Studies

To verify the effectiveness of the TDE module, sampler, and intervention module, run the following ablations:

### Effect of $\lambda$ (Calibration Weight)
Setting `lam=0` removes the calibration term.
```bash
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-32 --scene_type outer_cz --dataset waterbirds --alpha 0.4 --lam_hat 1.1 --lam 0 --batch_size 200 --select_scene_num 50
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-16 --scene_type outer_cz --dataset waterbirds --alpha 0.2 --lam_hat 0.4 --lam 0 --batch_size 100 --select_scene_num 25
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-L-14 --scene_type outer_cz --dataset waterbirds --alpha 0.8 --lam_hat 1.3 --lam 0 --batch_size 100 --select_scene_num 2
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-H-14 --scene_type outer_cz --dataset waterbirds --alpha 0.2 --lam_hat 0.7 --lam 0 --batch_size 100 --select_scene_num 2
```

### Effect of $\hat{\lambda}$ (TDE Weight)
Setting `lam_hat=0` removes the TDE scoring.
```bash
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-32 --scene_type outer_cz --dataset waterbirds --alpha 0.4 --lam_hat 0 --lam 0.8 --batch_size 200 --select_scene_num 50
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-16 --scene_type outer_cz --dataset waterbirds --alpha 0.2 --lam_hat 0 --lam 0.6 --batch_size 100 --select_scene_num 25
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-L-14 --scene_type outer_cz --dataset waterbirds --alpha 0.8 --lam_hat 0 --lam 0.7 --batch_size 100 --select_scene_num 2
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-H-14 --scene_type outer_cz --dataset waterbirds --alpha 0.2 --lam_hat 0 --lam 0.7 --batch_size 100 --select_scene_num 2
```

### Effect of Scene Selection (`select_scene_num`)
Varying the number of selected scenes to observe robustness.
```bash
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-32 --scene_type outer_cz --dataset waterbirds --alpha 0.4 --lam_hat 1.1 --lam 0.8 --batch_size 200 --select_scene_num 50
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-B-16 --scene_type outer_cz --dataset waterbirds --alpha 0.2 --lam_hat 0.4 --lam 0.6 --batch_size 100 --select_scene_num 50
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-L-14 --scene_type outer_cz --dataset waterbirds --alpha 0.8 --lam_hat 1.3 --lam 0.7 --batch_size 100 --select_scene_num 50
python counterfactualCLIP/run_counterfactualCLIP.py --model ViT-H-14 --scene_type outer_cz --dataset waterbirds --alpha 0.2 --lam_hat 0.7 --lam 0.7 --batch_size 100 --select_scene_num 50
```

## 📊 Visualization

Visualize attention maps using original CLIP (**Grad-CAM**) vs. our method (**TDE**).

```bash
python others/prompt/compute_prs_image_attention.py --model ViT-L-14 --attens_type Grad-CAM
python others/prompt/compute_prs_image_attention.py --model ViT-L-14 --attens_type TDE
```

![Visualization](picture/visual_more.png)

We also provide [`Jupyter Notebooks demos`](demo_visual.ipynb) to visualize:
- Attention mechanisms (Grad-CAM, C(x))

## 📝 Citation

If you find this work helpful, please consider citing our paper:

```bibtex
@article{peng2025representation,
  title={Representation-Level Counterfactual Calibration for Debiased Zero-Shot Recognition},
  author={Peng, Pei and Xie, MingKun and Hao, Hang and Jin, Tong and Huang, ShengJun},
  journal={arXiv preprint arXiv:2510.26466},
  year={2025}
}
```