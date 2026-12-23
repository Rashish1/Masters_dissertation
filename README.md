# Fake News Detection with Transformers, Speaker Metadata and LIME

My MSc Artificial Intelligence dissertation project (University of East London). It classifies short political statements as fake or real, and explains its predictions.

## What it does
- Uses the [LIAR dataset](https://aclanthology.org/P17-2067/) of about 12,800 fact-checked statements
- Compares DistilBERT and RoBERTa, both as fixed feature extractors and fine-tuned on the task
- Adds sentiment, text and speaker credibility features, tested with logistic regression and XGBoost
- Measures what each part adds with an ablation study
- Explains individual predictions with LIME

## Avoiding data leakage
Speaker credibility is calculated from training labels only, with out-of-fold scores for the training rows. An earlier version of this project used labels from every split, which gave inflated results. The notebook compares both versions to show the difference.

## How to run it
1. Open `Dissertation_final.ipynb` in Google Colab
2. Choose **Runtime > Change runtime type > T4 GPU**
3. Choose **Runtime > Run all**

The data downloads automatically. Results are in section 8 of the notebook.

## Tools
Python, PyTorch, Hugging Face Transformers, Scikit-learn, XGBoost, LIME, Pandas
