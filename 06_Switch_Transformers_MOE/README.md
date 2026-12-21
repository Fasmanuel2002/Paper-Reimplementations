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