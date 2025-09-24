import pandas as pd
import torch
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os

# -----------------------
# Paths
# -----------------------
TRAIN_PATH = r"C:\Users\vinay\Downloads\AI_PROJECT\data\sentiment\train.csv"
DEV_PATH   = r"C:\Users\vinay\Downloads\AI_PROJECT\data\sentiment\dev.csv"
TEST_PATH  = r"C:\Users\vinay\Downloads\AI_PROJECT\data\sentiment\test.csv"
SUBMISSION_PATH = r"C:\Users\vinay\Downloads\AI_PROJECT\submissions\sentiment_test_predictions.csv"

# -----------------------
# Load Data
# -----------------------
train_df = pd.read_csv(TRAIN_PATH)
dev_df   = pd.read_csv(DEV_PATH)
test_df  = pd.read_csv(TEST_PATH)

# -----------------------
# Text Cleaning
# -----------------------
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r":[a-zA-Z0-9_]+:", "", text)   # remove emojis
    text = re.sub(r"http\S+", " ", text)          # remove urls
    text = re.sub(r"@\w+", " ", text)             # remove mentions
    text = re.sub(r"[^a-z0-9\s]", " ", text)      # remove special chars
    text = re.sub(r"\s+", " ", text).strip()
    return text

train_df['text'] = train_df['text'].apply(clean_text)
dev_df['text']   = dev_df['text'].apply(clean_text)
test_df['text']  = test_df['text'].apply(clean_text)

# -----------------------
# Tokenization
# -----------------------
tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")

def tokenize(df):
    return tokenizer(df['text'].tolist(), padding=True, truncation=True, max_length=128)

train_encodings = tokenize(train_df)
dev_encodings   = tokenize(dev_df)
test_encodings  = tokenize(test_df)

# -----------------------
# Dataset Class
# -----------------------
class SentimentDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

train_dataset = SentimentDataset(train_encodings, train_df['label'].tolist())
dev_dataset   = SentimentDataset(dev_encodings, dev_df['label'].tolist())
test_dataset  = SentimentDataset(test_encodings, [0]*len(test_df))   # dummy labels

# -----------------------
# Class Weights
# -----------------------
classes = np.unique(train_df['label'])
class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_df['label'])
class_weights = torch.tensor(class_weights, dtype=torch.float)

# -----------------------
# Model
# -----------------------
model = RobertaForSequenceClassification.from_pretrained(
    "roberta-base", num_labels=2
)

# Unfreeze all layers for full fine-tuning
for param in model.parameters():
    param.requires_grad = True

# -----------------------
# Custom Trainer with Weighted Loss
# -----------------------
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights.to(logits.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


# -----------------------
# Training Arguments
# -----------------------
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=10,  # Increased epochs
    per_device_train_batch_size=8, # Increased batch size
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,  # Added gradient accumulation
    warmup_steps=100,  # Increased warmup steps
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=100,
    save_strategy="no",
    learning_rate=3e-5 # Adjusted learning rate
)

# -----------------------
# Trainer
# -----------------------
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset
)

# -----------------------
# Train
# -----------------------
trainer.train()

# -----------------------
# Evaluate on Dev Set
# -----------------------
preds_output = trainer.predict(dev_dataset)
y_pred = np.argmax(preds_output.predictions, axis=1)
y_true = dev_df['label'].values

accuracy = accuracy_score(y_true, y_pred)
print(f"\nAccuracy on dev set: {accuracy:.4f}")
print("\nClassification Report:\n", classification_report(y_true, y_pred, digits=4))

cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:\n", cm)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[0,1], yticklabels=[0,1])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix (Dev)")
plt.show()

# -----------------------
# Predict Test Set
# -----------------------
preds_output = trainer.predict(test_dataset)
y_test_pred = np.argmax(preds_output.predictions, axis=1)

submission = pd.DataFrame({
    "text": test_df['text'],
    "label": y_test_pred
})

# Ensure submission folder exists
os.makedirs(os.path.dirname(SUBMISSION_PATH), exist_ok=True)
submission.to_csv(SUBMISSION_PATH, index=False)
print(f"\nSaved predictions to {SUBMISSION_PATH}")