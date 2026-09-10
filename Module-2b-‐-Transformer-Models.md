# 1. The Transformer Architecture: Overview and Motivation

## 1.1 Shortcomings of Recurrent Neural Networks (RNNs)

### 1.1.1 Sequential Processing Bottleneck
In Recurrent Neural Networks (RNNs), LSTMs, and GRUs, sequence processing is inherently sequential. To compute the hidden state representation $\overrightarrow{h}_t$ at temporal step $t$, the network requires both the current input vector $\overrightarrow{x}_t$ and the preceding hidden state $\overrightarrow{h}_{t-1}$:

$$\overrightarrow{h}_t = f(\overrightarrow{x}_t, \overrightarrow{h}\_{t-1})$$

Because $\overrightarrow{h}\_t$ depends directly on $\overrightarrow{h}\_{t-1}$, computation at time step $t$ cannot commence until time step $t-1$ has fully completed.

### 1.1.2 Impediment to Parallelization and Computational Efficiency
This strict sequential dependency creates a computational bottleneck during GPU hardware acceleration. Modern accelerators (such as GPUs) achieve efficiency by executing thousands of matrix operations concurrently. However, the step-by-step nature of recurrence forces execution across time steps to be strictly serialized across sequence length $T$. Consequently, training time scales linearly with sequence length $T$, severely limiting the feasibility of training on long text sequences or massive datasets.

## 1.2 The Transformer Framework ("Attention Is All You Need")

### 1.2.1 Core Philosophy: Dispensing with Recurrence in Favor of Self-Attention
Introduced by Vaswani et al. (2017) in the seminal paper *"Attention Is All You Need"*, the Transformer architecture eliminates recurrence and convolutions entirely. Instead, it relies exclusively on **self-attention mechanisms** to compute direct representations between all pairs of positions in a sequence regardless of their temporal distance. By replacing sequential recurrence with parallelizable matrix operations, the Transformer drastically accelerates training and inference while capturing long-range dependencies effectively.

### 1.2.2 High-Level Encoder-Decoder Architecture Pipeline
The Transformer follows an **Encoder-Decoder** structure:
* **Encoder Stack:** Processes the input sequence of representations into continuous contextual embeddings.
* **Decoder Stack:** Generates the target output sequence autoregressively, consuming both the target prefix and the encoder's contextual output representations.

Below is the top-to-bottom structural workflow of the Encoder-Decoder pipeline:

```mermaid
graph TD
    subgraph Encoder ["Encoder Stack"]
        Inp["Input Tokens"] --> InpEmb["Input Embeddings"]
        InpEmb --> PosEncEnc["Add Positional Encoding"]
        PosEncEnc --> EncSA["Multi-Head Self-Attention"]
        EncSA --> EncAdd1["Add & Norm"]
        EncAdd1 --> EncFFN["Position-wise Feed-Forward Network"]
        EncFFN --> EncAdd2["Add & Norm"]
    end

    subgraph Decoder ["Decoder Stack"]
        Outp["Target Tokens (Shifted Right)"] --> OutEmb["Output Embeddings"]
        OutEmb --> PosEncDec["Add Positional Encoding"]
        PosEncDec --> DecMSA["Masked Multi-Head Self-Attention"]
        DecMSA --> DecAdd1["Add & Norm"]
        DecAdd1 --> DecCA["Multi-Head Cross-Attention"]
        DecAdd2 --> DecFFN["Position-wise Feed-Forward Network"]
        DecFFN --> DecAdd3["Add & Norm"]
    end

    EncAdd2 -- "Keys (K) & Values (V)" --> DecCA
    DecCA --> DecAdd2
    DecAdd3 --> Linear["Linear Layer"]
    Linear --> Softmax["Softmax Layer"]
    Softmax --> OutProbs["Output Probabilities"]
```


## 1.3 Key Architectural Building Blocks

### 1.3.1 Positional Encodings

#### 1.3.1.1 Mathematical Formulation and Vector Construction
Because self-attention processes tokens simultaneously as an unordered set without inherent positional awareness, positional encodings are injected directly into input token embeddings. For sequence position $pos$ and dimension index $i \in \left[0, \dfrac{d_{model}}{2} - 1\right]$, the positional values are defined using trigonometric functions:

$$\overrightarrow{PE}_{(pos, 2i)} = \sin\left(\dfrac{pos}{10000^{\dfrac{2i}{d_{model}}}}\right)$$

$$\overrightarrow{PE}_{(pos, 2i+1)} = \cos\left(\dfrac{pos}{10000^{\dfrac{2i}{d_{model}}}}\right)$$

Each individual formula evaluation yields a scalar value in the range $[-1, 1]$. By computing these scalar values across all $d_{model}$ dimensions, we assemble a full positional encoding vector $\overrightarrow{PE}\_{(pos)} \in \mathbb{R}^{d_{model}}$ for position $pos$:

$$\overrightarrow{PE}_{(pos)} = \begin{bmatrix} 
\sin\left(\dfrac{pos}{10000^{0/d_{model}}}\right) \\ 
\cos\left(\dfrac{pos}{10000^{0/d_{model}}}\right) \\ 
\sin\left(\dfrac{pos}{10000^{2/d_{model}}}\right) \\ 
\cos\left(\dfrac{pos}{10000^{2/d_{model}}}\right) \\ 
\vdots \\ 
\cos\left(\dfrac{pos}{10000^{(d_{model}-2)/d_{model}}}\right) 
\end{bmatrix}_{d_{model} \times 1}$$

#### 1.3.1.2 Element-Wise Vector Addition with Token Embeddings
Given a token embedding vector $\overrightarrow{x}\_{emb} \in \mathbb{R}^{d_{model}}$ extracted from the learned word lookup matrix, the positional encoding vector $\overrightarrow{PE}\_{(pos)} \in \mathbb{R}^{d_{model}}$ is integrated via element-wise vector addition (component-by-component summation):

$$\overrightarrow{x}_{final} = \overrightarrow{x}_{emb} + \overrightarrow{PE}_{(pos)}$$

$$\begin{bmatrix} x_{final, 1} \\
                  x_{final, 2} \\
                  \vdots \\
                  x_{final, d_{model}} 
                  \end{bmatrix} = \begin{bmatrix} x_{emb, 1} \\
                                                  x_{emb, 2} \\
                                                  \vdots \\
                                                  x_{emb, d_{model}} 
                                  \end{bmatrix} + \begin{bmatrix} PE_{(pos, 1)} \\
                                                                  PE_{(pos, 2)} \\
                                                                  \vdots \\
                                                                  PE_{(pos, d_{model})}
                                                  \end{bmatrix} = \begin{bmatrix} x_{emb, 1} + PE_{(pos, 1)} \\
                                                                                  x_{emb, 2} + PE_{(pos, 2)} \\
                                                                                  \vdots \\
                                                                                  x_{emb, d_{model}} + PE_{(pos, d_{model})} 
                                                                  \end{bmatrix}$$

This element-wise addition combines semantic word representation and absolute position into a unified $d_{model}$-dimensional vector without expanding vector dimensionality.

#### 1.3.1.3 Intuition of the Frequency Denominator ($10000^{\frac{2i}{d_{model}}}$)
The denominator $10000^{\frac{2i}{d_{model}}}$ controls the angular frequency $\omega_i$ and wavelength $\lambda_i = 2\pi \cdot 10000^{\frac{2i}{d_{model}}}$ of the sinusoidal function across feature dimensions:
* **Low Dimensions ($i \approx 0$):** The denominator is $10000^0 = 1$, resulting in a short wavelength ($\lambda \approx 2\pi \approx 6.28$ tokens). The wave oscillates rapidly from token to token, acting like a **seconds hand on a clock** to capture fine-grained, immediate local position differences.
* **High Dimensions ($i \approx \frac{d_{model}}{2}$):** The denominator approaches $10000^1 = 10000$, yielding a large wavelength ($\lambda \approx 62,831$ tokens). The wave changes extremely slowly across sequence length $pos$, acting like an **hours hand on a clock** to track broad, global positions and long-range offsets.
* **Geometric Progression for Relative Distances:** The exponential form creates a geometric series of frequencies, allowing the network to compute relative offsets $(pos_A - pos_B)$ via linear transformations (rotation matrices) during dot-product attention calculations.

### 1.3.2 Position-wise Feed-Forward Networks (FFN)
Each encoder and decoder block includes a position-wise fully connected feed-forward network, applied to each token position identically and independently. It consists of two linear transformations with a ReLU activation function in between:

$$\text{FFN}(\overrightarrow{x}) = \max\left(0, \overrightarrow{x} W_1 + \overrightarrow{b}_1\right) W_2 + \overrightarrow{b}_2$$

### 1.3.3 Intuition of Attention Mechanics
To understand how self-attention operates before examining its formal mathematical derivations, it is helpful to conceptualize its core roles and structural necessity.

#### 1.3.3.1 Intuition of Queries ($Q$), Keys ($K$), and Values ($V$)
The attention mechanism models information retrieval using a database or library catalog search analogy:
* **Query Vector ($\overrightarrow{q}$ / Matrix $Q$):** Represents the specific topic, search constraint, or feature that a given token is currently looking for.
* **Key Vector ($\overrightarrow{k}$ / Matrix $K$):** Represents the catalog indexing label, tags, or description of what information a token holds.
* **Value Vector ($\overrightarrow{v}$ / Matrix $V$):** Represents the actual contextual information payload that a token delivers if its Key matches the Query.

The compatibility (similarity score) between Query $\overrightarrow{q}$ and Key $\overrightarrow{k}$ determines how much weight (attention) is assigned to the corresponding Value $\overrightarrow{v}$.

#### 1.3.3.2 Why Multi-Head Attention Is Needed
If a network relied on a single attention mechanism (a single head), it would produce only one set of attention weights per token. This forces the model to average out competing linguistic relationships into a single representation vector:
* A single word may have multiple simultaneous relationships: syntactic dependencies (subject-verb agreement), semantic coreference ("it" pointing to "the dog"), and local positional context.
* **Multi-Head Attention** projects Queries, Keys, and Values into $h$ distinct lower-dimensional linear subspaces ($h$ "heads").
* Each head calculates attention independently in parallel, allowing head $1$ to focus on syntactic structure, head $2$ on long-range coreference, head $3$ on modifier relations, etc.
* The individual head outputs are then concatenated and linearly transformed, capturing richer, multifaceted representations without increasing total computational cost.

### 1.3.4 Residual Connections and Layer Normalization ("Add & Norm")

#### 1.3.4.1 Residual (Skip) Connections and Gradient Preservation
Every sub-layer in the Encoder and Decoder (Multi-Head Attention and FFN) is wrapped in a residual connection (skip connection). Given input vector $\overrightarrow{x}$ and sub-layer function $f(\overrightarrow{x})$, the skip connection computes:

$$\overrightarrow{y} = \overrightarrow{x} + f(\overrightarrow{x})$$

The "Add" operation bypasses the non-linear sub-layer transformation via an identity path. During backpropagation, the derivative with respect to $\overrightarrow{x}$ is:

$$\dfrac{\partial (\overrightarrow{x} + f(\overrightarrow{x}))}{\partial \overrightarrow{x}} = \mathbf{I} + \dfrac{\partial f(\overrightarrow{x})}{\partial \overrightarrow{x}}$$

The identity matrix $\mathbf{I}$ guarantees that gradient signals flow directly back through deep networks without vanishing, solving the optimization bottleneck in deep architectures.

#### 1.3.4.2 Layer Normalization Mechanics
Following residual addition, Layer Normalization ($\text{LayerNorm}$) is applied to stabilize layer activations. For a given token representation $\overrightarrow{y} \in \mathbb{R}^{d_{model}}$, mean $\mu$ and variance $\sigma^2$ are calculated across feature dimensions:

$$\mu = \dfrac{1}{d_{model}} \sum\limits_{j=1}^{d_{model}} y_j, \quad \sigma^2 = \dfrac{1}{d_{model}} \sum\limits_{j=1}^{d_{model}} (y_j - \mu)^2$$

$$\text{LayerNorm}(\overrightarrow{y}) = \dfrac{\overrightarrow{y} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \overrightarrow{\gamma} + \overrightarrow{\beta}$$

where $\epsilon$ is a small constant for numerical stability, and $\overrightarrow{\gamma}, \overrightarrow{\beta} \in \mathbb{R}^{d_{model}}$ are learnable scaling and shifting parameters. Unlike Batch Normalization (which normalizes across batch instances), Layer Normalization operates independently on each token position, making it invariant to batch size and sequence length variations.

### 1.3.5 Attention Mechanics Across the Pipeline
Multi-head attention functions in three distinct structural positions across the Transformer architecture:

#### 1.3.5.1 Encoder Self-Attention
In the encoder self-attention layer, queries ($Q$), keys ($K$), and values ($V$) all come from the output of the preceding encoder layer. Every token position in the encoder can attend to all other token positions in the input sequence.

#### 1.3.5.2 Decoder Masked Self-Attention
In the decoder self-attention layer, queries, keys, and values originate from the output of the preceding decoder layer. Masking is applied to prevent attending to future tokens (tokens to the right of the current position), ensuring autoregressive generation behavior during both training and inference.

#### 1.3.5.3 Encoder-Decoder Cross-Attention
In encoder-decoder cross-attention, queries ($Q$) come from the preceding decoder layer, while keys ($K$) and values ($V$) come from the final output of the encoder stack. This allows every target position in the decoder to attend across all input positions in the source sequence.
