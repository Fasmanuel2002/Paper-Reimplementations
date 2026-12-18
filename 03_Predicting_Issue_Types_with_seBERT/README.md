# PyTorch Reimplementation of "Predicting Issue Types with seBERT" (BERT Encoder-Only, Multi-Task Fine-Tuning)
This directory contains a PyTorch reimplementation based on the paper [Predicting Issue Types with seBERT](https://arxiv.org/abs/2205.01335) (Trautsch & Herbold, 2022), presented at the NLBSE'22 tool competition.

The original paper fine-tunes **seBERT**, a BERT<sub>LARGE</sub> model pre-trained from scratch on software engineering data (Stack Overflow, Jira and GitHub), to classify GitHub issues into three classes: *bug*, *enhancement* and *question*. This project follows the same methodology described in Section 2 (preprocessing, `[CLS]`-based classification, full fine-tuning without frozen weights), but adapts it to a **multi-task** setting: a single seBERT encoder is shared by two binary classification heads that predict, for each GitHub issue:

- **`worth_automating`**: whether the issue is worth automating.
- **`enough_information`**: whether the issue contains enough information to act on it.

The resulting model has around *335 million* parameters (24 layers, hidden size 1024) and was fine-tuned on an *NVIDIA GeForce RTX 5090 GPU*.

---

## Preprocessing
Preprocessing follows Section 2.1 of the paper and is done in `seBERT_fintuning.ipynb`. The title and the body of each issue are concatenated into a single string. Line breaks are then replaced with whitespaces, and multiple subsequent whitespaces are collapsed into one (using `gensim`'s `strip_multiple_whitespaces`).

```python
def preprocess(row):
    ret = str(row['issue_title']) + " " + str(row['issue_body'])
    ret = gensim.parsing.preprocessing.strip_multiple_whitespaces(ret)
    ret = ret.replace('\r\n', ' ')
    ret = ret.replace('\n', ' ')
    return ret
```

The text is tokenized with the seBERT `BertTokenizer` (lower-cased, vocabulary of 30,522 tokens) and truncated to **128 tokens**, the maximum input length of seBERT. This means that, as in the paper, the model only reasons about the title and the beginning of the issue body. As in the paper, the data is split into 80% training and 20% validation (`model/seBERT_model.py`).

---

## seBERT Architecture
seBERT uses the BERT<sub>LARGE</sub> architecture from [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805), which is the encoder of the original Transformer from [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Unlike Google's BERT, which was trained on general-domain text, seBERT was trained from scratch on software engineering data with Masked Language Modelling (MLM) and Next Sentence Prediction (NSP), so it understands words that have a special meaning in the software context (e.g. *bug*, *commit*, *thread*).

<p align="center"><img src="../assets/seBERT_architecture_overview.png" width="500" alt="Architecture overview of seBERT for issue type prediction"></p>

**Figure 1: Architecture Overview (Taken from original paper)** The issue text is tokenized and a `[CLS]` token is prepended. seBERT produces a contextual representation for every token, and the output *C* of the `[CLS]` token is used as the representation of the whole issue, which is passed to a fully connected layer that outputs the class probabilities.

The internal forward pass of the encoder is structured as follows:
* **Token + Position + Segment Embeddings** of dimension 1024, with the `[CLS]` token at the start of the sequence
* **24 Transformer Encoder Layers**, each with 16-head **Multi-Head Self-Attention** and a **Feed-Forward Network** (1024 → 4096 → 1024) with GELU activation
* **Residual Connections** followed by **Layer Normalization** (Post-Norm, as in the original BERT)
* **`[CLS]` output** *C* ∈ ℝ¹⁰²⁴, used as the global representation of the issue

### Multi-Task Classification Heads
The main difference from the paper is the head on top of the encoder (`seBERT_MultiTask` in `model/seBERT.py`). Instead of one fully connected layer with a softmax over three classes, the `[CLS]` representation goes through dropout and then through **two independent linear heads**, one per task, each producing a single logit:

```python
cls_output = output_encoder.last_hidden_state[:, 0, :]   # [CLS] token
cls_output = self.dropout(cls_output)

logits_worth_automating   = self.head_worth_automating(cls_output).squeeze(-1)
logits_enough_information = self.head_enough_information(cls_output).squeeze(-1)
```

Both tasks are trained jointly, and the total loss is the sum of the Binary Cross-Entropy losses of each head:

  𝓛 = BCE(𝑦<sub>worth</sub>, 𝑧<sub>worth</sub>) + BCE(𝑦<sub>enough</sub>, 𝑧<sub>enough</sub>)

Since the encoder is shared, the gradients of both tasks update the same seBERT weights. At inference time, a sigmoid is applied to each logit and the prediction is positive when the probability is ≥ 0.5.

| | Original paper | This reimplementation |
|---|---|---|
| Task | Multi-class (*bug*, *enhancement*, *question*) | Multi-task, two binary labels |
| Head | 1 fully connected layer + softmax | 2 linear heads (1024 → 1) + sigmoid |
| Loss | Cross-Entropy | BCE (worth automating) + BCE (enough information) |
| Dropout on `[CLS]` | – | 0.1 |

---

## Fine-Tuning Details & Results

The model was initialized with the pre-trained seBERT weights and fully fine-tuned: no weights were frozen, so both the heads and the internal seBERT layers were updated. Training uses the HuggingFace `Trainer` wrapped in a scikit-learn-style `seBERT` estimator (`fit`, `predict`, `predict_proba`) in `model/seBERT_model.py`.

### Model Hyperparameters

| Hyperparameter | Value |
|---|---:|
| Layers | 24 |
| Hidden Dimensionality | 1024 |
| MLP Size | 4096 |
| Attention Heads | 16 |
| Max Sequence Length | 128 |
| Dropout | 0.1 |
| Parameters | ~335M |

### Training Setup
* **Optimizer:** AdamW (HuggingFace `Trainer` default, learning rate 5e-5)
* **Epochs:** 4
* **Batch Size:** 16 per device, with gradient accumulation of 4 steps (effective batch size 64)
* **Regularization:** Weight decay (0.1) and dropout (0.1)
* **Precision:** bfloat16 mixed precision
* **Loss Function:** Sum of two Binary Cross-Entropy with Logits losses
* **Validation Metrics (per epoch):** AUROC, AUPRC, F1 and macro F1 for each task (`utils/compute_metrics.py`)

Training took around **2.3 minutes** (500 optimizer steps) on the RTX 5090, reaching a final training loss of **0.326**.

### Evaluation Metrics

| Metric | Worth Automating | Enough Information |
| :--- | :---: | :---: |
| **MCC** | 0.9455 | 0.9441 |
| **Micro F1** | 0.9732 | 0.9737 |
| **Macro F1** | 0.9727 | 0.9719 |
| **Macro Precision** | 0.9720 | 0.9753 |
| **Macro Recall** | 0.9735 | 0.9688 |

> **Note:** these metrics were computed on the same annotated dataset used for fine-tuning (80% of it was seen during training), not on a separate held-out test set. They show that the model fits the data well, but they overestimate how it would perform on new issues. A proper held-out evaluation is still pending.

### Qualitative Examples

| Issue Title | Worth Automating | Enough Information |
| :--- | :---: | :---: |
| *App crashes when uploading files larger than 10MB* (with steps to reproduce) | ✅ 1 | ✅ 1 |
| *Rethink the whole UI design* | ❌ 0 | ❌ 0 |
| *Fix login button* (empty body) | ❌ 0 | ❌ 0 |

The model behaves as expected: a concrete bug report with steps to reproduce is marked as both worth automating and informative, while a vague discussion and an issue with an empty body are not.

### Results from the Original Paper

<p align="center"><img src="../assets/seBERT_paper_results_table.png" width="550" alt="seBERT vs fastText results from the original paper"></p>

**Figure 2: Performance of seBERT compared to the fastText baseline (Taken from original paper)** On the original 3-class issue type task (722,899 issues for development, 80,518 for testing), seBERT beats fastText in recall, precision and F-score for every class, reaching a micro average F1 of **85.7%** (+4.1%). The hardest class is *question*, where seBERT still misses over 50% of the issues.

---

## Conclusion
This project shows that seBERT, a BERT<sub>LARGE</sub> model pre-trained on software engineering data, can be fine-tuned with very little effort to new issue classification tasks beyond the issue types of the original paper. With the same preprocessing and training recipe, and only replacing the classification head with two task-specific binary heads, a single shared encoder learns to predict both whether an issue is worth automating and whether it contains enough information, in just 4 epochs.

As in the original paper, the main limitation is the input length of 128 tokens: only the title and the beginning of the issue body are seen by the model, so information that appears later in long issues is lost. Models that accept longer inputs, such as Big Bird (up to 4096 tokens), could improve the results. Finally, an evaluation on a held-out test set is needed to confirm how well these results generalize to unseen issues.
