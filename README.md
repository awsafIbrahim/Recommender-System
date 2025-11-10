# Information Retrieval — Content-Based Recommender System

A clean, modular implementation of a content-based recommender using TF-IDF and cosine similarity. 
Designed to be portfolio-ready and easy to run from the command line or a Jupyter Notebook.

## Features
- Text preprocessing (lowercasing, punctuation removal, stopwords, optional lemmatization)
- TF-IDF vectorization over a configurable text column (default: refined_title)
- Cosine similarity search with fast top-K retrieval
- Evaluation metrics: Precision@K, Recall@K, MAP@K
- Reusable Python class and CLI (python main.py --help)
- Minimal sample dataset included




## Quickstart
```bash
# 1) Create and activate a virtual environment (optional but recommended)
python -m venv .venv && . .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run a quick demo (uses data/sample.csv)
python main.py --csv data/sample.csv --text-col refined_title --id-col id --query "neural networks for images" --topk 5
```

## Evaluation
Given a list of query ids and sets of relevant ids, compute IR metrics:
```bash
python main.py --csv data/sample.csv --evaluate   --id-col id --text-col refined_title   --qrels '[{"qid":1, "relevant":[3,5]}, {"qid":2, "relevant":[1]}]'   --topk 5
```

## Notes
- For your course assignment: if your dataset column differs, pass --text-col accordingly.
- The class is reusable in other projects via from src.recommender import ContentRecommender.
- The included demo.ipynb shows interactive usage.