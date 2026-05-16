# NER Recognizer

A compact Named Entity Recognition (NER) project demonstrating model training, evaluation, and inference using a BiLSTM-CRF model. This repository contains a runnable demo, a Jupyter notebook for experiments, and pre-trained model artifacts for quick inference.

## Contents

- `app.py` — small demo / inference launcher for the trained NER model.
- `NER.ipynb` — exploratory notebook: preprocessing, training, evaluation, and visualization.
- `data/NER dataset.csv` — example dataset used for training and evaluation.
- `final_ner_model/` — exported model artifacts ready for inference.
- `ner_model/` — training artifacts and weights (e.g. `bilstm_crf_weights.pt`).

## Features

- Train and evaluate a BiLSTM-CRF NER model
- Run inference using pre-trained weights
- Notebook-guided experiments and analysis

## Requirements

- Python 3.8+ recommended
- Typical packages: `torch`, `numpy`, `pandas`, `scikit-learn`, `seqeval`

Create and activate a virtual environment, then install dependencies. If a `requirements.txt` is not present, install the common packages shown below:

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch numpy pandas scikit-learn seqeval
```

Linux / macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy pandas scikit-learn seqeval
```

If you prefer a pinned set of dependencies, create a `requirements.txt` and install via `pip install -r requirements.txt`.

## Usage

- Notebook: open `NER.ipynb` in Jupyter or VS Code to reproduce experiments and training steps.
- Demo inference: run the demo script to load the pre-trained model and perform prediction on sample text:

```bash
python app.py
```

Adjust paths in the notebook or `app.py` if your model or data are stored in different locations.

## Training

The notebook includes the full training loop. High-level steps:

1. Prepare and tokenize the dataset (`data/NER dataset.csv`).
2. Create dataset loaders and model (`ner_model/` contains training code/artifacts).
3. Train and validate; save best weights to `ner_model/` or `final_ner_model/` for inference.

## Model files

- Pretrained weights: `ner_model/bilstm_crf_weights.pt`
- Inference-ready export: contents of `final_ner_model/`

Keep model files in the repository only if they are small. For larger artifacts, consider releasing a separate LFS or cloud download link and update this README with the link.

## Contributing

Contributions are welcome. Please open issues for bugs or feature requests, and submit pull requests for code changes.

## License

This project is provided under the MIT License. Add a `LICENSE` file to the repository to make the license explicit.

## Contact

For questions or collaboration, open an issue or contact the maintainer.
"# NER-Recognizer" 
