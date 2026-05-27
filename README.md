# Visual Question Answering (VQA) Project

This project implements a Visual Question Answering model using deep learning techniques. It supports both GRU and Transformer-based text encoders alongside a CLIP image encoder.

## Project Structure
- `configs/`: Contains YAML configuration files for models and training.
- `src/`: Source code for the models, data preprocessing, training, and evaluation.
- `notebooks/`: Jupyter notebooks for data exploration.

## Setup and Installation

1. Create a virtual environment (optional but recommended):
   ```bash
   conda create -n vqa_env python=3.10
   conda activate vqa_env
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

**Note:** All scripts should be run from the root directory of the project.

### 1. Training (Feature Extraction)
To train the GRU or Transformer model:
```bash
python src/training/train_gru.py
# or
python src/training/train_trans.py
```

### 2. Fine-Tuning
To fine-tune the pretrained models:
```bash
python src/training/fine_tune_gru.py
# or
python src/training/fine_tune_trans.py
```

### 3. Evaluation
To evaluate a trained model on the test set:
```bash
python src/evaluation/test_gru.py
# or
python src/evaluation/test_trans.py
```

## Configs
You can modify the training hyper-parameters directly in `configs/train_config.yaml`.
