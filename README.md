# Predictor for Deep Generative Design of RNA Elements for Translational Control

This repository contains code and pre-trained models for predicting the function of RNA regulatory elements involved in translational control in mammalian cells. The predictor is implemented using a transformer-based neural network architecture and leverages embeddings from a foundation model. In addition to the primary model, this repository includes implementations of several comparable machine learning approaches and alternative foundation models. The repository also provides code for fine-tuning a foundation model on the RNA sequence-to-function prediction task.

## Repository Structure

```
AI_IRES/
│
├── data/               # Datasets
├── notebooks/          # Notebooks
├── training/           # Training scripts
├── inference/          # Inference scripts
├── models/             # Model definitions
├── checkpoints/        # (Google Drive)
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/sebastianrpalacios/AI_IRES.git
cd AI_IRES
```

### Dependencies

Required:

- RNA-FM 0.2.2 (https://github.com/ml4bio/RNA-FM)
- PyTorch v2.5.1
- Numpy: 2.0.2
- Pandas: 2.2.2
- Scipy: 1.16.3
- Tqdm: 4.67.3
- Scikit-learn: 1.6.1

Optional (for comparison with other models):

- Evo2 (https://github.com/arcinstitute/evo2)
- Multimolecule 0.0.9 (https://huggingface.co/multimolecule)
- SRU++ 3.0.0.dev6 (https://github.com/asappresearch/sru)

## Usage

### Train the predictor

Use the training scripts in the `training/` directory to train the models on your dataset.

Example command  for training the transformer with RNA-FM embeddings (Huber loss):

```bash
python training/train_transformer_predictor_huber.py \
  --save_dir trained/model_run \
  --train_path data/train.csv \
  --val_path data/validation.csv \
  --test_path data/test.csv \
  --field Score \
  --multiple_models \
  --num_models 5 \
  --hidden_size 640 \
  --embed_dim_size 640 \
  --depth 2 \
  --epochs 40
```

#### Argument descriptions

- `--save_dir`: Directory where trained model checkpoints and logs will be saved.
- `--train_path`:  Path to the training dataset.
- `--val_path`: Path to the validation dataset used for model selection.
- `--test_path`: Path to the test dataset used for final evaluation.
- `--field`: Name of the target column the model should predict.
- `--multiple_models`: Enables training of multiple models with different seeds.
- `--num_models`: Number of models to train when `--multiple_models` is enabled.
- `--hidden_size`: Size of the hidden representation in the model.
- `--embed_dim_size`: Dimensionality of the input embeddings.
- `--depth`: Number of transformer layers.
- `--epochs`: Number of training epochs.

### Use a trained model for inference

Example:

```bash
python inference/inference_transformer_predictor.py \
  --checkpoint trained/model_run/model.best \
  --input_csv data/input_data.csv \
  --output_csv predictions.csv \
  --label_col Score
```
#### Argument descriptions

- `--checkpoint`: Path to the trained model checkpoint used for inference.
- `--input_csv`: Path to the input dataset containing the sequences or features to evaluate.
- `--output_csv`: Path where the prediction results will be saved.
- `--label_col`: Name of the column containing the target label (if present). This is used for evaluation or comparison with predicted values.

## Checkpoints

Pre-trained models can be downloaded from the following links.

| Model | Description | Link |
|------|-------------|------|
| Transformer Predictor (RNA-FM embeddings) | Trained on the IRES dataset provided in this repository. | [Download](https://drive.google.com/drive/folders/1xpT73JIBS0ho1zgAXWLBsEhP4QVuN7zm?usp=sharing) |



After downloading, provide the path to the checkpoint using the `--checkpoint` argument when running inference.











