# NLP Model Comparison and Explainability

[![CI](https://github.com/Abhinav1299dev/NLP-Model-Comparison-and-Explainability/actions/workflows/ci.yml/badge.svg)](https://github.com/Abhinav1299dev/NLP-Model-Comparison-and-Explainability/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Status](https://img.shields.io/badge/status-in%20development-orange)

A team project that builds several independent NLP models on different text corpora, evaluates them with task-appropriate metrics, and explains their predictions behind one shared Gradio app.

This repository currently holds **my module: explainable relation extraction for classical Ayurvedic text** ([`member2-delivery/`](member2-delivery)).

## Explainable Ayurvedic relation extraction

Given an English sentence from the *Charaka Samhita*, the module finds herbs, formulations, diseases, doshas and properties, then classifies the relation between each pair (for example *Haridra* **TREATS** *Kushtha*) and explains why.

```python
from models.model2 import predict

predict("Haridra is useful in Kushta and reduces Kapha.")
# [{"head": "Haridra", "relation": "TREATS", "tail": "Kushta",
#   "confidence": ..., "evidence": "...", "explanation_cues": [...]}, ...]
```

`report.py` puts the same result on a page: the relation, how sure the model is, and how much weight each word had.

![Two relations found in one sentence, with word weights and probabilities](docs/screenshots/report.png)

This is real output from the second training run, on sentences written for the example. The first run's data turned out to have [three faults](member2-delivery/README.md#13-verification-status), so I fixed them and trained again. The model still learns from automatic labels, and it gets "aggravates" wrong because there are only six examples of it.

```bash
cd member2-delivery
python report.py "Guduchi cures Jwara and pacifies Pitta."     # the page above; needs trained weights
python extract.py --file notes.txt > relations.jsonl            # the same relations as JSON lines
```

| Stage | Approach |
|---|---|
| Corpus | Charaka Samhita (Nidana and Chikitsa Sthana), English translation with verse references and provenance |
| Entities | Typed gazetteer with longest-match, word-boundary rules (6 entity types) |
| Labels | Rule-based weak labelling, then manual review; chapter-level train/dev/test split to avoid leakage |
| Model | PubMedBERT fine-tuned with `[E1]`/`[E2]` entity markers; predictions restricted to labels valid for the entity types; confidence calibrated with temperature scaling |
| Evaluation | Per-label and macro-F1 with a bootstrap interval over chapters, against a majority-label and a rule baseline |
| Explanation | Attention rollout (Abnar & Zuidema, 2020) mapped back to words, plus the exact evidence sentence with character offsets |

Design decisions, the labelling guideline, the evaluation plan and known limitations are in the [module README](member2-delivery/README.md).

## Status

| Part | State |
|---|---|
| Corpus loader, entity finder, weak labels, splits | Done |
| Training and evaluation scripts, notebook | Done |
| Inference API with explanations, HTML report | Done |
| Reviewer agreement tool (Cohen's κ and a list of disagreements) | Done |
| Tests (83, including a 1-epoch train → save → reload → predict run on a tiny BERT) | Passing in CI |
| Training on automatic labels | Done twice, the second time on corrected data; weights not published |
| Reported F1 | Pending the hand-checked test set |
| Shared Gradio app with the other team members' models | Pending integration |

Without trained weights, `predict()` raises a clear `Model2NotAvailableError` instead of returning made-up output.

## Run the tests

```bash
cd member2-delivery
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q
ruff check .
```

## Data licence

The Charaka Samhita translation is CC BY-NC-SA 4.0. Raw text and derived datasets are not committed; the scripts download and rebuild them.
