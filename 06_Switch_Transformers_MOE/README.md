# PyTorch Reimplementation of "Switch Transformers"

This directory contains a from-scratch PyTorch reimplementation of
[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) (Fedus et al., 2021).

As the base model, I reimplemented a small encoder-decoder Transformer in the style of
[T5](https://arxiv.org/abs/1910.10683) (Raffel et al., 2020), and then added the Switch layer
(top-1 Mixture of Experts) on top of it. All models are pretrained with T5's span-corruption
objective on the realnewslike subset of C4 (Colossal Clean Crawled Corpus): spans of the input
are replaced by sentinel tokens (`<extra_id_0>`, `<extra_id_1>`, ...), and the model learns to
generate the missing spans

Three models were trained with the same compute per token:

| Model | Parameters |
|---|---:|
| T5-style dense baseline | 48.8M |
| Switch Transformer, 4 experts | 86.5M |
| Switch Transformer, 16 experts | 237.5M |

*It were trained with an NVIDIA A100x80GB*

## Key results

At equal compute per token, the Switch Transformer reaches a lower validation loss than the T5 dense
model, and the gain grows with the number of experts (4 vs 16 experts):

- **16 experts:** validation loss 2.363 vs 2.451 for the dense model, matching its final quality in
  1.44 times fewer steps
- **4 experts:** validation loss 2.425, 1.2 times fewer steps.
- On a single GPU, the speedup in steps does not translate into a speedup in time(Go to results)

![Negative log perplexity of the dense model and the Switch models with 4 and 16 experts](../assets/switch_dense_4e_16e_neg_log_perplexity.png)

### Span-filling demo

On held-out text from the test split (`data/test.bin`, never used for training), I hid 3 real words
in each of 300 passages and let both Switch models fill them with greedy decoding:

| Model | Hidden words recovered exactly |
|---|---:|
| Switch Transformer, 4 experts | 5.3% |
| Switch Transformer, 16 experts | **11.2%** |

The 16-expert model recovers about **2 times more** hidden words than the 4-expert model. The models
are small and trained with a limited budget, so most blanks are still filled wrong.

![Side-by-side span filling of the Switch models with 4 and 16 experts](../assets/switch_demo.gif)

*The three passages in the GIF are also from the test split, and were selected among the ones where
the 16-expert model fills every blank correctly: they show its best cases, not a typical passage. The
green panel shows the original words, which the models never see.*

## Byte Pair Encoding tokenizer

To understand BPE, I first implemented it from scratch (`tokenizer/tokenizer.py`), with encoding,
decoding and special tokens. The algorithm in four steps:

1. Start from the corpus split into words, each word a list of characters.
2. Count the frequency of every pair of adjacent symbols.
3. Pick the most frequent pair.
4. Merge that pair everywhere in the corpus, and repeat until the vocabulary reaches its target size.

My implementation was too slow for the full corpus, so the tokenizer used for training was trained
with Hugging Face `tokenizers` (the same algorithm, implemented in Rust): vocabulary of 8,192 tokens,
whitespace pre-tokenization, an end-of-word suffix, and the special tokens `[PAD]`, `[UNK]`, `[EOS]`
and 100 sentinels `<extra_id_0>` to `<extra_id_99>`.

## Span corruption

The pretraining objective follows T5, Section 3.1.4 (unsupervised objectives). In each sequence
of 512 tokens, 15% of the tokens are masked in spans with a mean length of 3. Each span is replaced
in the input by a sentinel, and the target lists the sentinels followed by the tokens they replaced:

![T5_span_corruption.png](../assets/T5_span_corruption.png)


## Model architecute 
### T5-style encoder-decoder

The base model is the encoder-decoder Transformer of
[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), with the
modifications used by [T5](https://arxiv.org/abs/1910.10683) (Raffel et al., 2020):

- **Pre-norm:** each sublayer is normalized *before* attention or the FFN, and its output is added to
  the residual stream (x + sublayer(norm(x))), with a final norm at the end of each stack.
- **RMSNorm** instead of LayerNorm, and **no bias terms** in the linear layers.
- **ReLU feed-forward network** (d_model 512 → d_ff 2048 → 512).
- **Shared token embedding** for the encoder and decoder, tied with the output layer.

One difference from T5: positions are encoded with **learned absolute positional embeddings**
instead of T5's relative position biases.

| | Value |
|---|---:|
| Layers (encoder + decoder) | 6 + 6 |
| d_model | 512 |
| d_ff | 2048 |
| Attention heads | 8 |
| Vocabulary | 8,192 |
| Sequence length | 512 |
| Parameters (dense) | 48.8M |


![transformer_architecure.png](../assets/Transformer_architecure.png)


### Switch Transformer
The Switch model is the same network, with the FFN of every other block (layers 1, 3 and 5 of the
encoder and the decoder) replaced by a Switch FFN layer: a router sends each token to one of N expert
FFNs, and the expert's output is multiplied by the router's probability (the gate)

![switch_transformer](../assets/switch_transformer.png)

## The Switch Layer
Section 2 of the Switch Transformer paper simplifies the Mixture-of-Experts (MoE) layer proposed by
[Shazeer et al. (2017)](https://arxiv.org/abs/1701.06538). In that MoE layer, a router with weights
$W_r$ computes a logit for each of the $N$ experts, $h(x) = W_r \cdot x$, and turns them into
probabilities with a softmax:

$$
p_i(x) = \frac{e^{h(x)_i}}{\sum_{j=1}^{N} e^{h(x)_j}}
$$

The token is sent to the $k$ experts with the highest probabilities (the set $\mathcal{T}$, with
$k > 1$), and the layer's output is the sum of their outputs, each weighted by its gate value:

$$
y = \sum_{i \in \mathcal{T}} p_i(x) \, E_i(x)
$$


### Top-1 routing

The Switch Transformer uses $k = 1$: each token goes to **a single expert**, the one with the highest
probability, and its output is scaled by that probability (the **gate**):

$$
y = p_i(x) \, E_i(x), \qquad i = \arg\max_j \, p_j(x)
$$

This keeps the compute per token equal to one FFN, reduces the router's cost and simplifies the
implementation 

### Expert capacity

Each expert process at most a fixed number of tokens per batch as the paper demonstrates in section 2.1 Simplifying Sparse Routing figure 3


![ExpertCapacity_SwitchTransformers.png](../assets/ExpertCapacity_SwitchTransformers.png)



The capacity is set by the **capacity factor**:

$$
\text{capacity} = \left\lceil \frac{\text{tokens per batch}}{N} \times \text{capacity factor} \right\rceil
$$


This gives every expert a fixed-size buffer, so the tensor shapes, memory and compute per expert are
the same in every batch, whatever the router decides. This reimplementation uses a capacity factor of
1.25 during training and 2.0 during evaluation. Tokens beyond an expert's capacity are **dropped**:
their Switch output is zero, so they pass to the next layer unchanged through the residual connection


### Load-balancing loss

To keep the experts evenly used, each Switch layer adds and auxilary loss:

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \cdot P_i
$$

where $f_i$ is the fraction of tokens routed to expert $i$, $P_i$ is the mean router probability for
expert $i$, and $\alpha = 0.01$.

Perfectly balanced routing gives $\mathcal{L}_{\text{aux}} = \alpha$
per layer (0.06 for the 6 Switch layers of this model). The total training loss is the cross-entropy
plus the auxiliary losses of all Switch layers

### Training stability

Following Section 2.4 of the paper:

- **Selective precision:** the router runs in float32 (its softmax is sensitive to rounding), the rest
  of the model in bfloat16 mixed precision
- **Smaller initialization:** all weights use a truncated normal with $\sigma = \sqrt{s / \text{fan-in}}$
  and $s = 0.1$, 10 times smaller than the default, for more stable training
- **Expert dropout:** 0.1 everywhere for pretraining, as in the dense model (the paper uses 0.4 in the
  experts only for fine-tuning)




## Training setup

| Setting | Value |
|---|---|
| **Data** | C4 realnewslike, span corruption (15% noise, mean span length 3) |
| **Tokenizer** | BPE, vocabulary 8,192 (HF `tokenizers`) |
| **Sequence length** | 512 |
| **d_model / d_ff** | 512 / 2048 |
| **Layers (encoder + decoder)** | 6 + 6 |
| **Attention heads** | 8 |
| **Dropout** | 0.1 (also inside the experts) |
| **Initialization scale** | 0.1 (truncated normal) |
| **Experts** | 1 (dense), 4, 16 |
| **Switch layers** | Every other FFN (layers 1, 3, 5 of encoder and decoder) |
| **Capacity factor** | 1.25 (training), 2.0 (evaluation) |
| **Load-balancing α** | 0.01 |
| **Router precision** | float32 (rest of the model in bfloat16) |
| **Optimizer** | AdamW, weight decay 0.01 |
| **Learning rate** | 3e-4, 1,000 warmup steps, cosine decay to 1e-6 |
| **Gradient clipping** | 1.0 |
| **Batch size** | 128 sequences |
| **Training steps** | 50,000 |
| **Evaluation** | Every 1,000 steps |
| **Seed** | 42 |
| **Hardware** | 1 × NVIDIA A100 80 GB (Google Colab) |

## Results

![Results](../assets/switch_results_table.png)

As it can be seen in the table, the best model was the Switch Transformer with 16 experts, with a
val loss of 2.363 and a val PPL of 10.62. It needed a lot fewer steps to beat the dense model in
quality: 34k steps instead of 49k

However, the training of the Switch Transformer with 16 experts took 9.47 hours, because the model
was trained on a single GPU and the experts are computed one by one in a loop. The paper does it with
a lot of TPUs, where the experts are split across the devices and run at the same time. Even so, the
16-expert model reached the dense model's quality in 6.43 hours, almost the same time as the t5 dense
model (6.54 hours)


## Differences from the paper

I implemented everything in [PyTorch](https://pytorch.org/), while the paper used Mesh [TensorFlow](https://www.tensorflow.org/?hl=es-419) on
TPUs, so there are many differences in the code, especially in how the experts are handled. The paper
also used much more data and much bigger models, because I did not have the same compute resources.
This is a reimplementation to understand the paper, not to reproduce its exact numbers

The main differences:

| | Paper | This reimplementation |
|---|---|---|
| Framework | Mesh TensorFlow, many TPUs | PyTorch, 1 GPU (A100 80 GB) |
| Expert dispatch | Dispatch tensors + einsum, experts run in parallel | Loop over the experts, one after another |
| Data | Full C4 | C4 realnewslike subset |
| Tokenizer | SentencePiece, 32k vocabulary | BPE, 8k vocabulary |
| Model size | T5-Base and larger (up to 1.6T parameters) | 48.8M dense, up to 237.5M with 16 experts |
| Experts | Up to 2,048 | 4 and 16 |
| Positions | Relative position biases (T5) | Learned absolute positional embeddings |
| Optimizer | Adafactor | AdamW + cosine schedule |
| Fine-tuning | SuperGLUE, question answering, etc. | Not done (pretraining only) |


## How to run

This project uses [uv](https://docs.astral.sh/uv/) to manage the Python environment.

```bash
# 1. Create the environment and install the dependencies
uv sync
# (without a pyproject.toml: uv venv && uv pip install torch tokenizers datasets numpy pyyaml tensorboard matplotlib)

# 2. Download the dataset from Hugging Face: C4, realnewslike subset (allenai/c4)
uv run python -c "from datasets import load_dataset; load_dataset('allenai/c4', 'realnewslike')"

# 3. Train the BPE tokenizer (vocabulary 8,192) -> tokenizer/tokenizer.json
uv run python -m tokenizer.train_tokenizer

# 4. Tokenize the dataset into binary files -> data/train.bin, data/val.bin, data/test.bin
uv run python -m tokenizer.tokenize_dataset

# 5. Pretrain the dense T5-style baseline
uv run python pre_train_t5.py

# 6. Pretrain the Switch Transformer (set num_experts: 4 or 16 in config/globalconfig.yaml)
uv run python pre_train_Moe.py

# 7. Follow the training in TensorBoard
uv run tensorboard --logdir runs
```

All hyperparameters are in `config/globalconfig.yaml`. Run every command from the project folder.
The dataset and the tokenized files are large (the tokenized training set alone is about 19 GB), so
make sure you have enough disk space.