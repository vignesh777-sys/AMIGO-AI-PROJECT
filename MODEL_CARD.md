# Model Card – Sentiment Classification

## Data and Splits
The sentiment classifier was trained using three datasets: `train.csv`, `dev.csv`, and `test.csv`. The training set was used to fit the model, while the development set was used to evaluate performance and adjust settings. The test set contains hidden labels and was used to generate predictions for submission.

All text was preprocessed to remove emojis, URLs, mentions, special characters, and extra spaces. This helped improve the quality of the input and made the model more reliable.

## Baseline vs Improved Approach
Initially, a simple TF-IDF vectorizer with logistic regression was used as the baseline. While it could handle straightforward texts, it struggled with noisy data, typos, repeated words, and long reviews with mixed sentiment.

The improved approach fine-tuned a RoBERTa transformer for sequence classification. Key improvements included:
- Using class weights to handle imbalanced data.
- Cleaning the text to remove typos, URLs, and emojis.
- Full fine-tuning of all model layers with gradient accumulation for stable training.

Development Set Results:
- Accuracy: 0.8958
- F1-score (Negative): 0.9020
- F1-score (Positive): 0.8889

The model achieved high recall on positive examples and balanced precision across both classes.

## Quick Error Analysis
Some mistakes observed on the development set included:
1. Repeated words like "build build build" sometimes caused incorrect negative predictions.
2. Mixed sentiment reviews confused the model when positive and negative statements appeared together.
3. Typos such as "tblet" or "pwer" occasionally led to wrong predictions.
4. Brand mentions or uncommon abbreviations occasionally caused misclassification.

These errors suggest that the model, while strong, still relies heavily on keyword patterns and can be affected by noisy text.

## Fairness and Robustness Observations
- Minor typos and repeated words were handled well thanks to preprocessing.
- Emojis and special characters were removed to reduce noise.
- Code-switching and uncommon brand names sometimes caused misclassifications.
- Class weighting helped keep predictions fair between positive and negative labels.
- Overall, the model is robust and performs consistently across most examples.

