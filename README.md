# Geo-DefakeHop: Geographic Deepfake Detection using Multi-Hop Saab Transform
> An interpretable deepfake detection framework for satellite imagery using multi-hop Saab transform and channel-wise learning.

## 📌 Overview

This project presents a novel approach for detecting **deepfake satellite imagery** using a handcrafted, interpretable feature extraction pipeline based on the **Multi-Channel Wise Saab Transform (DefakeHop)**.

Unlike conventional deep learning models, this method focuses on:

* **Explainability**
* **Frequency-domain analysis**
* **Channel-wise discriminative learning**

The pipeline combines multi-hop feature extraction with lightweight classifiers to distinguish between **real and fake satellite images**.

---

## 🚀 Key Features

* Multi-hop Saab transform for hierarchical feature extraction
* Channel-wise classification using XGBoost
* Patch-level → image-level aggregation strategy
* Built-in interpretability tools:

  * Heatmaps
  * Frequency response analysis
  * Fake vs Real difference maps
* Modular and clean project structure

---

## 🧠 Methodology

### 1. Patch Extraction

Images are divided into fixed-size patches (16×16), resulting in 256 patches per image.

### 2. Multi-Hop Feature Extraction

The model applies a hierarchical Saab transform:

* **Hop A**
* **Hop B**
* **Hop C**

Each hop captures different frequency characteristics of the image.

Implementation: 

---

### 3. Channel-wise Learning

Each channel is treated as an independent feature space.

* A classifier is trained per channel
* Channels are ranked using F1-score
* Top channels are selected

Implementation: 

---

### 4. Feature Aggregation

Patch-level predictions are aggregated into image-level features.

---

### 5. Final Classification

An XGBoost classifier is trained on the aggregated features.

Implementation: 

---

## 📂 Project Structure

```bash
Geo-DefakeHop/
│
├── src/
│   ├── models/        # Core model implementation
│   ├── analysis/      # Visualization and analysis tools
│   ├── data/          # Data preprocessing
│
├── data_files/        # Dataset (not included)
├── results/           # Output visualizations
│
├── train.py           # Training & evaluation script
├── run_gpu.sh         # SLURM job script
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

Dependencies include:

* numpy
* scikit-learn
* xgboost
* opencv
* matplotlib

(see )

---

## 🛠️ Data Preparation

If you do not already have `.npz` files, you can generate them using the provided preprocessing script.

### 📁 Expected Dataset Structure

Your dataset should follow this structure:

```bash
dataset_root/
├── real/
│   └── satellite/
│       ├── train/
│       └── test/
├── fake/
│   └── satellite/
│       ├── train/
│       └── test/
```

---

### ⚙️ Generate `.npz` Files

Run the following command:

```bash
python src/data/data.py --input_dir /path/to/dataset --output_dir data_files
```

---

### 📦 Output Format

The script will generate:

```bash
data_files/
├── train.npz
├── test.npz
```

Each file contains:

* `patches`: shape (N, 256, 16, 16, 3)
* `labels`: shape (N,)
* `image_names`: shape (N,)

---

### 🧠 What Happens Internally?

* Images are resized to **256×256**
* Each image is split into **256 patches (16×16)**
* Patches are stored along with labels and filenames

---

### ⚠️ Notes

* Make sure all images are readable (no corrupted files)
* Each image must produce exactly 256 patches
* Invalid images will be skipped automatically

---


---

## ▶️ Usage

Run training and evaluation:

```bash
python src/train.py
```

---

---

## 📈 Outputs & Interpretation

All outputs are automatically saved under the `results/` directory.

```bash
results/
├── models/          # Trained models (.pkl)
├── plots/
│   ├── patch_real_probability_map/
│   ├── patch_grids/
│   ├── frequency/
│   ├── table2/
│   ├── difference_maps/
│   └── channel_importance/
```

---

### 🔹 1. Final Predictions

For each image, the model produces:

* Predicted label: **Real / Fake**
* Probability score: `P(Real)`

Classification performance is printed in the console:

* Classification report (precision, recall, F1-score)
* Confusion matrix

---

### 🔹 2. Patch-Level Probability Heatmaps

Each image is divided into 256 patches.

* Each patch receives a probability score
* Results are visualized as heatmaps over the image

📁 Saved in:

```bash
results/plots/patch_real_probability_map/
```

👉 Interpretation:

* High values → regions likely **real**
* Low values → regions likely **fake**

---

### 🔹 3. Patch Probability Grid

A grid representation of patch probabilities:

* 16×16 grid (one value per patch)
* Useful for debugging spatial consistency

📁 Saved in:

```bash
results/plots/patch_grids/
```

---

### 🔹 4. Channel Importance (F1-based)

Each channel is evaluated independently using F1-score.

* Channels are ranked based on discriminative power
* Top channels are selected for final classification

📁 Saved in:

```bash
results/plots/
```

👉 Interpretation:

* Higher F1 → more informative frequency channel

(Generated during training in )

---

### 🔹 5. Frequency Response Analysis

For each hop (HopA, HopB, HopC):

* Average channel activation is computed
* Compared between real vs fake images

📁 Saved in:

```bash
results/plots/frequency/
```

👉 Interpretation:

* Differences reveal frequency-domain artifacts in fake images

(Implemented in )

---

### 🔹 6. Table2 Visualization (Channel Inspection)

Visual comparison of selected channels:

* Input image
* Saab feature maps
* Heatmap overlays

📁 Saved in:

```bash
results/plots/table2/
```

👉 Interpretation:

* Shows which spatial-frequency patterns are used by the model

(Implemented in )

---

### 🔹 7. Fake vs Real Difference Maps

Difference between average fake and real activations:

```text
Fake − Real
```

📁 Saved in:

```bash
results/plots/difference_maps/
```


---

### 🔹 8. Trained Models

Saved models include:

* XGBoost classifier
* DefakeHop feature extractor

📁 Saved in:

```bash
results/models/
```

---

## 🖼️ Example Outputs

### Patch-Level Heatmap

![Heatmap](images/example_heatmap.png)

### Frequency Response

![Frequency](images/frequency_response.png)

### Saab Filter Results

![Difference](images/Saab_filter.png)


## 🧪 Analysis Tools

The `src/analysis/` module provides tools for:

* Visualizing discriminative channels
* Understanding model behavior
* Interpreting frequency patterns

---

## 🖥️ GPU Execution (Optional)

For cluster environments:

```bash
sbatch run_gpu.sh
```

---

## ⚡ Quick Start

```bash
git clone <repo>
cd Geo-DefakeHop
pip install -r requirements.txt

# Prepare data
python src/data/data.py --input_dir /path/to/dataset

# Train model
python src/train.py
```

---
## 📌 Highlights

* Fully interpretable pipeline
* Lightweight alternative to deep CNNs
* Designed for research and experimentation
* Strong visualization support

---

## 👩‍💻 Author

Hilal Yildiz

---

## 📄 License

This project is for research and educational purposes.
