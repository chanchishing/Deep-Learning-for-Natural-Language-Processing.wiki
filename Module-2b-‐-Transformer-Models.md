# 1. The Transformer Architecture: Overview and Motivation

## 1.1 Shortcomings of Recurrent Neural Networks (RNNs)

### 1.1.1 Sequential Processing Bottleneck
In Recurrent Neural Networks (RNNs), LSTMs, and GRUs, sequence processing is inherently sequential. To compute the hidden state representation $\overrightarrow{h}_t$ at temporal step $t$, the network requires both the current input vector $\overrightarrow{x}_t$ and the preceding hidden state $\overrightarrow{h}\_{t-1}$:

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

# 2. Mathematical Foundations of Multi-Head Attention

## 2.1 Conceptual Intuition of Attention Mechanics

### 2.1.1 Selective Focus Analogy (The Smart Listener)
In human communication, listening effectively does not mean processing every spoken word with equal importance. When listening to a complex sentence, a person naturally filters noise and focuses on key contextual terms relevant to their query.

For example, if asked *"What object was damaged?"* in response to the statement *"The red car crashed into the blue truck,"* a human listener assigns higher cognitive weight to *"car"* and *"truck"* while placing lower weight on descriptive modifiers like *"red"* or *"blue"*.

Standard sequence models prior to the Transformer treated all tokens through fixed-capacity recurrent representations, causing information bottlenecks. The **attention mechanism** mathematically formalizes this selective focus by calculating dynamic weights for every pair of sequence elements, allowing the model to prioritize critical token interactions dynamically.

### 2.1.2 Library Information Retrieval Analogy ($Q$, $K$, and $V$)
To understand how attention computes these dynamic weights, consider a library catalog search system:
* **Query Vector ($\overrightarrow{q}$ / Matrix $Q$):** Represents your active search request (e.g., typing *"books about space exploration"* into a search terminal). It specifies what information the current token requires.
* **Key Vector ($\overrightarrow{k}$ / Matrix $K$):** Represents the catalog tags, indexing metadata, or keywords attached to each book in the library (e.g., tags such as *"NASA"*, *"rockets"*, or *"astronomy"*). It describes what information a candidate token contains.
* **Value Vector ($\overrightarrow{v}$ / Matrix $V$):** Represents the actual underlying content, knowledge payload, or text inside the books themselves.

The attention algorithm calculates a compatibility score between Query $\overrightarrow{q}$ and every Key $\overrightarrow{k}$. These scores are normalized into attention weights, which dictate how much of each Value vector $\overrightarrow{v}$ is retrieved and combined to form the final contextual representation.

```
       Query (Q) ──[ "space exploration" ]
                        │
                        ▼  (Dot Product Compatibility)
  Keys (K)   ──[ "NASA" ]  [ "cooking" ]  [ "rockets" ]
                        │          │            │
                        ▼          ▼            ▼
  Weights (α)──[   0.45   ] [   0.05    ] [   0.50    ]  (Sum = 1.0)
                        │          │            │
                        ▼          ▼            ▼
  Values (V) ──[  Book 1  ] [  Book 2   ] [  Book 3   ]
                        │
                        ▼  (Weighted Sum)
  Output Representation ── 0.45(V₁) + 0.05(V₂) + 0.50(V₃)
```

## 2.2 Mathematical Formulation of Single-Head Scaled Dot-Product Attention

### 2.2.1 Input Representation and Parameter Weight Projections ($W^Q, W^K, W^V$)
Let $T$ denote the sequence length and $d_{model}$ represent the embedding feature dimension. The input sequence is represented as an embedding matrix $X \in \mathbb{R}^{T \times d_{model}}$, where each row corresponds to a token embedding vector $\overrightarrow{x}_i^\top \in \mathbb{R}^{1 \times d\_{model}}$:

(**Remark**: Please distinguish the typeface difference of, $^\top$, the transpose operator and $T$, the sequence length)

$$X = \begin{bmatrix} \overrightarrow{x}_1^\top \\
                      \overrightarrow{x}_2^\top \\
                      \vdots \\
                      \overrightarrow{x}_T^\top
       \end{bmatrix}_{T \times d_{model}}$$

To project the shared embedding space into specialized search subspaces, the model learns three separate projection weight matrices for each attention head:
* Query Weight Matrix: $W^Q \in \mathbb{R}^{d_{model} \times d_k}$
* Key Weight Matrix: $W^K \in \mathbb{R}^{d_{model} \times d_k}$
* Value Weight Matrix: $W^V \in \mathbb{R}^{d_{model} \times d_v}$

where $d_k$ and $d_v$ represent the feature dimensions of the projected queries, keys, and values, respectively.

### 2.2.2 Query ($Q$), Key ($K$), and Value ($V$) Matrix Formulations
The linear projections are computed via matrix multiplication:

$$Q = X W^Q \in \mathbb{R}^{T \times d_k}$$

$$K = X W^K \in \mathbb{R}^{T \times d_k}$$

$$V = X W^V \in \mathbb{R}^{T \times d_v}$$

For individual row vectors corresponding to token position $i$:
* Query vector: $\overrightarrow{q}_i = \overrightarrow{x}_i W^Q \in \mathbb{R}^{1 \times d_k}$
* Key vector: $\overrightarrow{k}_i = \overrightarrow{x}_i W^K \in \mathbb{R}^{1 \times d_k}$
* Value vector: $\overrightarrow{v}_i = \overrightarrow{x}_i W^V \in \mathbb{R}^{1 \times d_v}$

### 2.2.3 Scaled Dot-Product Scoring and Row-wise Softmax Normalization
The core attention operation computes compatibility scores between all pair combinations of queries and keys using matrix multiplication $Q K^\top \in \mathbb{R}^{T \times T}$.

The raw dot product score between query position $i$ and key position $j$ is given by:

$$s_{i,j} = \overrightarrow{q}_i \cdot \overrightarrow{k}_j^\top$$

#### Scaling Factor ($\sqrt{d_k}$)
For large projection dimensions $d_k$, dot products grow large in magnitude. Large inputs drive the Softmax function into regions with extremely small gradients (gradient vanishing), hampering backpropagation during training. Dividing by the scaling factor $\sqrt{d_k}$ maintains a variance of approximately $1$ across dot products, preserving stable gradient flow.

#### Row-Wise Softmax
The scaled scores are passed through a row-wise Softmax operation to compute normalized attention weights $\alpha_{i,j}$:

$$\alpha_{i,j} = \dfrac{\exp\left(\dfrac{\overrightarrow{q}_i \cdot \overrightarrow{k}_j^\top}{\sqrt{d_k}}\right)}{\sum\limits_{l=1}^{T} \exp\left(\dfrac{\overrightarrow{q}_i \cdot \overrightarrow{k}_l^\top}{\sqrt{d_k}}\right)}$$

In compact matrix notation, the complete **Scaled Dot-Product Attention** formula is expressed as:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\dfrac{Q K^\top}{\sqrt{d_k}}\right) V$$

where the $\text{softmax}$ operation is applied independently to each row of the matrix $\dfrac{Q K^\top}{\sqrt{d_k}}$.

### 2.2.4 Step-by-Step Algebraic & Numerical Derivation ("You found me" Example)
To solidify the algebraic operations, consider a 3-token input sequence ($T = 3$): *"You found me"*.

Let the model dimension be $d_{model} = 4$ and projection dimensions be $d_k = d_v = 2$ for a Head of Multi-Head attention.

#### Step 1: Input Matrix Definition ($X$)
Let the input embeddings for *"You"* (row 1), *"found"* (row 2), and *"me"* (row 3) be:

$$X = \begin{bmatrix} 0.1 & 0.2 & 0.3 & 0.4 \\
                      0.5 & 0.6 & 0.7 & 0.8 \\
                      0.9 & 1.0 & 1.1 & 1.2 
      \end{bmatrix}_{3 \times 4}$$

#### Step 2: Weight Projection Matrices ($W^Q_1, W^K_1, W^V_1$)
Define the projection weight matrices for one of the Heads, **Head 1** (Note the $W^Q, W^K, W^V$ matrices are subscripted with $1$) as:

$$W^Q_1 = \begin{bmatrix} 0.1 & 0.2 \\
                          0.0 & 0.1 \\
                         -0.1 & 0.0 \\
                          0.2 & 0.1 
          \end{bmatrix}_{4 \times 2}, \quad W^K_1 = \begin{bmatrix} 0.0 & 0.1 \\
                                                                    0.1 & 0.0 \\
                                                                    0.2 & 0.1 \\
                                                                   -0.1 & 0.1 
                                                    \end{bmatrix}_{4 \times 2}, \quad W^V_1 = \begin{bmatrix} 0.2 & 0.0 \\
                                                                                                              0.0 & 0.2 \\
                                                                                                             -0.1 & 0.1 \\
                                                                                                              0.1 & -0.1 
                                                                                              \end{bmatrix}_{4 \times 2}$$

#### Step 3: Computing $Q_1, K_1, V_1$ Projections
Evaluating $Q_1 = X W^Q_1$:

$$\begin{alignat*}{4}
&& Q_1 &= \begin{bmatrix} 0.1 & 0.2 & 0.3 & 0.4 \\
                          0.5 & 0.6 & 0.7 & 0.8 \\
                          0.9 & 1.0 & 1.1 & 1.2 
          \end{bmatrix} \begin{bmatrix} 0.1 & 0.2 \\
                                        0.0 & 0.1 \\
                                       -0.1 & 0.0 \\
                                        0.2 & 0.1
                        \end{bmatrix} && \text{Matrix multiplication } (3 \times 4) \times (4 \times 2) \\
&& &= \begin{bmatrix} 0.06 & 0.08 \\
                      0.14 & 0.24 \\
                      0.22 & 0.40
      \end{bmatrix}_{3 \times 2} && \text{Row 1: } (0.1)(0.1)+(0.2)(0)+(0.3)(-0.1)+(0.4)(0.2) = 0.06
\end{alignat*}$$

Evaluating $K_1 = X W^K_1$:

$$\begin{alignat*}{4}
&& K_1 &= \begin{bmatrix} 0.1 & 0.2 & 0.3 & 0.4 \\
                          0.5 & 0.6 & 0.7 & 0.8 \\
                          0.9 & 1.0 & 1.1 & 1.2 
          \end{bmatrix} \begin{bmatrix} 0.0 & 0.1 \\
                                        0.1 & 0.0 \\
                                        0.2 & 0.1 \\
                                       -0.1 & 0.1 
                        \end{bmatrix} && \text{Matrix multiplication } (3 \times 4) \times (4 \times 2) \\
&& &= \begin{bmatrix} 0.04 & 0.08 \\
                      0.12 & 0.20 \\
                      0.20 & 0.32 
      \end{bmatrix}_{3 \times 2} && \text{Projected Key representations}
\end{alignat*}$$

Evaluating $V_1 = X W^V_1$:

$$\begin{alignat*}{4}
&& V_1 &= \begin{bmatrix} 0.1 & 0.2 & 0.3 & 0.4 \\
                          0.5 & 0.6 & 0.7 & 0.8 \\
                          0.9 & 1.0 & 1.1 & 1.2 
          \end{bmatrix} \begin{bmatrix} 0.2 & 0.0 \\
                                        0.0 & 0.2 \\
                                       -0.1 & 0.1 \\
                                       0.1 & -0.1 
                        \end{bmatrix} && \text{Matrix multiplication } (3 \times 4) \times (4 \times 2) \\
&& &= \begin{bmatrix} 0.03 & 0.03 \\
                      0.11 & 0.11 \\
                      0.19 & 0.19 
      \end{bmatrix}_{3 \times 2} && \text{Projected Value representations}
\end{alignat*}$$

#### Step 4: Dot-Product Matrix $Q_1 K_1^\top$ and Scaling
Compute raw dot products $Q_1 K_1^\top$:

$$Q_1 K_1^\top = \begin{bmatrix} 0.06 & 0.08 \\
                                 0.14 & 0.24 \\
                                 0.22 & 0.40 
                 \end{bmatrix} \begin{bmatrix} 0.04 & 0.12 & 0.20 \\
                                               0.08 & 0.20 & 0.32 
                               \end{bmatrix} = \begin{bmatrix} 0.0088 & 0.0232 & 0.0376 \\
                                                               0.0248 & 0.0648 & 0.1048 \\
                                                               0.0408 & 0.1064 & 0.1720 
                                               \end{bmatrix}_{3 \times 3}$$

Divide each entry by scaling factor $\sqrt{d_k} = \sqrt{2} \approx 1.4142$:

$$\dfrac{Q_1 K_1^\top}{\sqrt{2}} = \begin{bmatrix} 0.00622 & 0.01640 & 0.02659 \\
                                                   0.01754 & 0.04582 & 0.07410 \\
                                                   0.02885 & 0.07524 & 0.12162
                                   \end{bmatrix}_{3 \times 3}$$

#### Step 5: Row-Wise Softmax Normalization
Applying row-wise Softmax yields attention weights $\alpha_{i,j}$:

$$\text{softmax}\left(\dfrac{Q_1 K_1^\top}{\sqrt{2}}\right) = \begin{bmatrix} 0.3299 & 0.3333 & 0.3368 \\
                                                                              0.3240 & 0.3332 & 0.3428 \\
                                                                              0.3180 & 0.3331 & 0.3489 
                                                               \end{bmatrix}_{3 \times 3}$$

Notice that each row sums to $1.0$:
$$\sum\limits_{j=1}^{3} \alpha_{1,j} = 0.3299 + 0.3333 + 0.3368 = 1.0000$$

#### Step 6: Multiplying by $V_1$ to Produce $\text{head}_1$
The output representation matrix $\text{head}_1 \in \mathbb{R}^{3 \times 2}$ is computed by multiplying attention weights by $V_1$:

$$\text{head}_1 = \begin{bmatrix} 0.3299 & 0.3333 & 0.3368 \\
                                  0.3240 & 0.3332 & 0.3428 \\
                                  0.3180 & 0.3331 & 0.3489 
                  \end{bmatrix} \begin{bmatrix} 0.03 & 0.03 \\
                                                0.11 & 0.11 \\
                                                0.19 & 0.19 
                                \end{bmatrix} = \begin{bmatrix} 0.1105 & 0.1105 \\
                                                                0.1115 & 0.1115 \\
                                                                0.1125 & 0.1125
                                                \end{bmatrix}_{3 \times 2}$$

Each row of $\text{head}_1$ represents the context-enriched vector for tokens *"You"*, *"found"*, and *"me"* respectively.




## 2.3 Extension to Multi-Head Attention Architecture

### 2.3.1 Parallel Attention Head Computation
Rather than calculating a single attention distribution with $d_k = d_{model}$, Multi-Head Attention uses $h$ parallel attention heads. 

For each head $i \in \{1, 2, \dots, h\}$, independent parameter matrices $W_i^Q \in \mathbb{R}^{d_{model} \times d_k}$, $W_i^K \in \mathbb{R}^{d_{model} \times d_k}$, and $W_i^V \in \mathbb{R}^{d_{model} \times d_v}$ project the inputs into distinct subspaces. Standard practice sets $d_k = d_v = \dfrac{d_{model}}{h}$.

Each head computes scaled dot-product attention independently in parallel:

$$\text{head}_i = \text{Attention}\left(X W_i^Q, X W_i^K, X W_i^V\right) \in \mathbb{R}^{T \times d_v}$$

### 2.3.2 Feature Concatenation and Output Projection Matrix ($W^O$)
The output vectors from all $h$ heads are concatenated horizontally along the feature dimension to form a matrix of dimension $T \times (h \cdot d_v)$:

$$\text{Concat}(\text{head}_1, \text{head}_2, \dots, \text{head}_h) \in \mathbb{R}^{T \times (h \cdot d_v)}$$

Since $h \cdot d_v = h \cdot \left(\dfrac{d_{model}}{h}\right) = d_{model}$, the concatenated representation matches the original model dimension $d_{model}$.

Finally, a parameter projection matrix $W^O \in \mathbb{R}^{(h \cdot d_v) \times d_{model}}$ linearly transforms the concatenated outputs back into the unified embedding space:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \text{head}_2, \dots, \text{head}_h) W^O$$

```
    Input Embedding X (T × d_model)
                 │
   ┌─────────────┼─────────────┐
   ▼             ▼             ▼
[W₁^Q, W₁^K, W₁^V] [W₂^Q, W₂^K, W₂^V] ... [W_h^Q, W_h^K, W_h^V]
   │             │             │
   ▼             ▼             ▼
 Head 1        Head 2        Head h   (Parallel Scaled Dot-Product)
 (T × d_v)     (T × d_v)     (T × d_v)
   │             │             │
   └─────────────┼─────────────┘
                 ▼
      Concat(head₁, ..., head_h)  (T × h·d_v)
                 │
                 ▼
            × W^O                 ((h·d_v) × d_model)
                 │
                 ▼
       Final Output Matrix        (T × d_model)
```

## 2.4 End-to-End Model Training and Parameter Updates

### 2.4.1 Cross-Entropy Loss and Backpropagation Gradient Flow
The complete parameter set of the Multi-Head Attention layer consists of:

$$\Theta_{MHA} = \left\\{ W_1^Q, W_1^K, W_1^V, \dots, W_h^Q, W_h^K, W_h^V, W^O \right\\\}$$

During supervised model training (such as sequence translation or autoregressive language modeling), target predictions are evaluated using standard **Cross-Entropy Loss** $\mathcal{L}$:

$$\mathcal{L} = -\sum\limits_{t=1}^{T} \sum\limits_{c=1}^{C} y_{t,c} \log~\hat{y}_{t,c}$$

where $y_{t,c}$ is the one-hot target class indicator for token $t$, $\hat{y}_{t,c}$ is the model's predicted probability for vocabulary class $c$, and $C$ is the total vocabulary size.

#### Gradient Backpropagation Path
During backpropagation, gradients $\dfrac{\partial \mathcal{L}}{\partial \Theta}$ flow backwards through:
1. Output Linear and Softmax layers.
2. Output projection matrix $W^O$.
3. Concatenation operation, splitting gradients directly into individual heads $\text{head}_i$.
4. Softmax normalization and scaled dot-product matrix multiplications $\left(\dfrac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i$.
5. Projection weight matrices $W_i^Q, W_i^K, W_i^V$ and token embedding matrix $X$.

Because all operations in Scaled Dot-Product Attention (matrix products, scaling, Softmax) are differentiable, parameters are updated end-to-end via gradient descent algorithms (such as AdamW optimizer) without requiring reinforcement learning or non-differentiable approximations.

# 3. Applications and Performance Benchmarks of Transformer Models

## 3.1 Architectural Adaptations: Encoder-Decoder, Encoder-Only, and Decoder-Only

Although originally designed as a unified sequence-to-sequence Encoder-Decoder architecture for machine translation (Vaswani et al., 2017), the Transformer is modular. Its core sub-components—the **Encoder Stack** and the **Decoder Stack**—can be decoupled and repurposed independently to solve a broad spectrum of Natural Language Processing (NLP) tasks.

Prior to the Transformer, Recurrent Neural Networks (RNNs, LSTMs, and GRUs) dominated sequence modeling. By replacing recurrence with self-attention, the Transformer enabled massive parallelization, faster training, and superior context representation. Depending on the task requirements, the architecture adapts into three primary paradigms:

* **Encoder-Decoder Architecture:** Retains both stacks. The Encoder processes the source sequence into continuous contextual representations, and the Decoder generates the target sequence autoregressively using Masked Self-Attention and Cross-Attention. 
  * *Primary Applications:* Sequence-to-Sequence tasks such as Machine Translation, Text Summarization, and Speech Recognition.
* **Encoder-Only Architecture:** Discards the Decoder stack entirely. The input sequence passes through bidirectional self-attention layers where every token can attend to all other tokens simultaneously.
  * *Primary Applications:* Natural Language Understanding (NLU), Structural Analysis, Feature Extraction, Classification, and Constituency Parsing (e.g., BERT, Kitaev & Klein 2018).
* **Decoder-Only Architecture:** Discards the Encoder stack. The network consists solely of stacked masked self-attention layers, forcing left-to-right token processing where token position $t$ can only attend to preceding positions $\le t$.
  * *Primary Applications:* Autoregressive Generative Language Modeling, Causal Text Generation, and Unsupervised Pre-Training (e.g., GPT series, Radford et al. 2018).

## 3.2 Machine Translation (WMT 2014 English-German & English-French)

Machine Translation was the original benchmark task introduced in Vaswani et al. (2017) (*"Attention Is All You Need"*) to demonstrate the superiority of the Transformer over recurrent and convolutional architectures.

### 3.2.1 Translation Quality Benchmarks (BLEU Evaluation)

The Transformer was evaluated on two widely recognized machine translation benchmarks: the **WMT 2014 English-to-German (En-De)** task and the **WMT 2014 English-to-French (En-Fr)** task. Performance was measured using the standard **BLEU** (Bilingual Evaluation Understudy) metric, where higher scores indicate superior translation quality relative to human reference translations.

Two primary Transformer model configurations were benchmarked:
1. **Transformer-Base:** $N = 6$ layers, model dimension $d_{model} = 512$, feed-forward dimension $d_{ff} = 2048$, $h = 8$ attention heads ($d_k = d_v = 64$).
2. **Transformer-Big:** $N = 6$ layers, model dimension $d_{model} = 1024$, feed-forward dimension $d_{ff} = 4096$, $h = 16$ attention heads ($d_k = d_v = 64$).

#### Benchmark Results Comparison

* **WMT 2014 English-to-German (En-De):**
  * **Previous State-of-the-Art (SOTA):** The best existing model (including complex RNN and convolutional ensembles) achieved a BLEU score of **26.36**.
  * **Transformer-Base:** Achieved a BLEU score of **27.30**, outperforming the previous state-of-the-art by **+0.94 BLEU** points.
  * **Transformer-Big:** Achieved a BLEU score of **28.40**, establishing a new state-of-the-art and improving over the previous best result by over **+2.04 BLEU** points.

* **WMT 2014 English-to-French (En-Fr):**
  * **Previous State-of-the-Art (SOTA):** The best existing model reached a BLEU score of **41.29**.
  * **Transformer-Big:** Achieved a single-model state-of-the-art BLEU score of **41.00** (and up to 41.8 in ensemble variations), outperforming all previous single models and complex ensemble architectures.

### 3.2.2 Computational Efficiency and Training Overhead (FLOPs Analysis)

In addition to translation quality, the Transformer demonstrated unprecedented computational efficiency during training, quantified in Floating-Point Operations (FLOPs) and total GPU training time.

#### Training Costs and Acceleration

Because Recurrent Neural Networks enforce sequential step-by-step state dependencies $\overrightarrow{h}_t = f(\overrightarrow{x}_t, \overrightarrow{h}\_{t-1})$, training an RNN on sequence length $T$ requires $O(T)$ sequential operations. In contrast, the Transformer computes self-attention across all tokens concurrently via parallel matrix multiplications, reducing the sequential operation depth to $O(1)$.

* **Hardware and Training Duration:**
  * **Transformer-Base:** Trained for 12 hours (100,000 steps) on 8 NVIDIA P100 GPUs.
  * **Transformer-Big:** Trained for 3.5 days (300,000 steps) on 8 NVIDIA P100 GPUs.

* **Comparative Training Overhead:**
  The total FLOPs required to train Transformer-Big were a **small fraction** of the training cost consumed by previous state-of-the-art models (such as GNMT or ConvS2S ensembles). The Transformer achieved higher BLEU scores at a significantly lower computational budget due to full GPU hardware utilization.

## 3.3 Structural, Syntactic, and Character-Level Tasks

To prove that the Transformer was not merely a specialized translation engine, researchers rapidly adapted the architecture to non-translation tasks requiring deep structural parsing and fine-grained character-level processing.

### 3.3.1 Constituency Parsing (Kitaev & Klein, 2018)

Constituency parsing is the task of decomposing a natural language sentence into its hierarchical syntactic constituent tree structure (identifying Noun Phrases, Verb Phrases, Prepositional Phrases, etc.).

#### Model Architecture Adaptation
Kitaev & Klein (2018) adapted the Transformer by coupling a **Transformer Encoder** with a task-specific chart parser decoder:
* **Inputs:** Input words combined with Part-of-Speech (POS) tags.
* **Mechanism:** The Transformer Encoder processes the sequence, allowing attention heads to attend across structural and syntactic dependencies simultaneously.

#### Performance Benchmarks (Wall Street Journal - WSJ Dataset)
Performance was evaluated using the syntactic $F_1$ score metric on the Wall Street Journal (WSJ) benchmark:

1. **WSJ-Only Single-Model Setting (No external training data):**
   * **Previous Best Model:** Achieved an $F_1$ score of **92.56%**.
   * **Transformer-Based Model:** Achieved an $F_1$ score of **93.55%**, outperforming previous methods by nearly a full percentage point.

2. **External / Multimodal Setting (Leveraging external data/embeddings):**
   * **Previous Best Model:** Achieved an $F_1$ score of **94.66%**.
   * **Transformer-Based Model:** Established a new benchmark $F_1$ score of **95.13%**.

### 3.3.2 Character-Level Sequence-to-Sequence (Morphological Inflection)

Morphological inflection is a character-level sequence-to-sequence task. Given a base lemma (word form) and a set of target morphological feature tags, the model must generate the correctly inflected output word form.
* *Example:* Base lemma *"smear"* + Target features `[POS=V, TENSE=PAST]` $\rightarrow$ Target output *"smeared"*.

#### Model Setup
The Transformer was configured to operate at the **character token level**:
* **Inputs:** Target morphological feature tags concatenated with individual character tokens of the lemma.
* **Output:** Character sequence of the inflected word form.

#### Benchmark Results and Ensemble Comparison
On standard morphological inflection benchmarks:
* **Previous State-of-the-Art:** Achieved an accuracy of **95.32%** using complex **ensemble models** (combinations of multiple trained neural networks).
* **Transformer Models:** Achieved accuracies of **95.59%** and **95.56%** (evaluated across different dropout regularization rates).

#### Significance
All competing top-performing baseline models were **multi-model ensembles**. A **single Transformer model** surpassed the performance of multi-model ensembles, highlighting the expressive power of self-attention at character resolution without requiring specialized recurrent mechanics.

## 3.4 Autoregressive Language Modeling and Pre-Training Foundations

The adaptability of the Transformer decoder laid the ground for modern Generative AI and Foundation Large Language Models (LLMs).

### 3.4.1 Decoder-Only Architecture for Generative Modeling (GPT-1)

Radford et al. (2018) at OpenAI introduced **GPT-1** (*Generative Pre-trained Transformer*), demonstrating that a standalone **Decoder-Only Transformer** could act as a universal language generator.

* **Structural Design:** GPT-1 removes the Encoder stack and Cross-Attention layers entirely. It consists of stacked Masked Multi-Head Self-Attention layers and Position-wise Feed-Forward Networks.
* **Causal Masking Constraint:** To model natural language generation, the self-attention matrix applies a strict upper-triangular mask of $-\infty$ values before Softmax normalization. This ensures that position $t$ can only attend to current and previous token positions ($1, 2, \dots, t$), preventing information leakage from future tokens.

### 3.4.2 Pre-Training Paradigm and Downstream Task Transfer

GPT-1 established the modern two-stage **Pre-training $\rightarrow$ Fine-tuning** paradigm:

#### 1. Unsupervised Generative Pre-training
The model is pre-trained on a massive unlabeled text corpus (e.g., BookCorpus) by optimizing the standard autoregressive **Next-Token Prediction** causal language modeling objective:

$$\mathcal{L}_{LM}(\mathcal{U}) = -\sum\limits_{t=1}^{T} \log P\left(x_t \mid x_{1}, x_{2}, \dots, x_{t-1}; \Theta \right)$$

where $\mathcal{U} = \{x_1, x_2, \dots, x_T\}$ represents the sequence of tokens and $\Theta$ represents the trainable model parameters.

#### 2. Supervised Fine-Tuning for Downstream Transfer
After pre-training learns rich general linguistic representations, the model is fine-tuned on specific downstream supervised tasks (such as Natural Language Inference, Question Answering, Semantic Similarity, and Text Classification).

The objective function combines the task-specific supervised loss $\mathcal{L}\_{task}(\mathcal{C})$ with an auxiliary language modeling loss $\mathcal{L}_{LM}(\mathcal{C})$ to improve generalization and accelerate convergence:

$$\mathcal{L}_{final}(\mathcal{C}) = \mathcal{L}_{task}(\mathcal{C}) + \lambda \mathcal{L}_{LM}(\mathcal{C})$$

where $\lambda$ is a hyperparameter weighting the auxiliary pre-training loss. This transfer learning approach demonstrated that Transformer models pre-trained on general language modeling could easily adapt to diverse downstream NLP tasks with minimal task-specific architectural modifications.

# 4. Variants and Categorization of Attention Mechanisms

## 4.1 Attention as a Generalized Weighting Paradigm
Rather than representing a single fixed model architecture, the term **attention mechanism** defines a generalized conceptual paradigm for dynamically weighting input information based on its task-specific relevance.

Formally, an attention function maps a query vector $\overrightarrow{q}$ and a set of key-value vector pairs $(\overrightarrow{k}_j, \overrightarrow{v}_j)$ to a contextual output vector $\overrightarrow{o}$. The output is constructed as a weighted sum of the value vectors, where the weight assigned to each value vector is determined by a compatibility scoring function comparing query $\overrightarrow{q}$ against corresponding key $\overrightarrow{k}_j$:

$$\overrightarrow{o} = \sum\limits_{j=1}^{T} \alpha_j \overrightarrow{v}_j$$

$$\alpha_j = \dfrac{\exp\left(score(\overrightarrow{q}, \overrightarrow{k}_j)\right)}{\sum\limits_{l=1}^{T} \exp\left(score(\overrightarrow{q}, \overrightarrow{k}_l)\right)}$$

This framework enables neural network models to dynamically route, select, and filter information across sequence processing tasks.

## 4.2 Taxonomies of Attention Mechanisms

### 4.2.1 Soft Attention vs. Hard Attention (Differentiability & Training Optimization)
Attention mechanisms are broadly classified according to how weights are assigned across sequence inputs:

* **Soft Attention:**
  * **Mechanism:** Assigns continuous, probabilistic attention weights $\alpha_j \in [0, 1]$ across all candidate inputs, applying a smooth, soft mask over the entire sequence.
  * **Differentiability:** Fully differentiable with respect to model parameters.
  * **Optimization:** Allows end-to-end model optimization using standard backpropagation and gradient descent algorithms (e.g., Bahdanau et al., 2015; Vaswani et al., 2017).
* **Hard Attention:**
  * **Mechanism:** Makes discrete, categorical selections, picking specific input elements to attend to (weight $= 1$) while completely ignoring others (weight $= 0$).
  * **Differentiability:** Non-differentiable due to discrete selection boundaries.
  * **Optimization:** Cannot be trained directly via standard backpropagation; requires stochastic gradient estimation techniques, sampling methods, or reinforcement learning policies (e.g., REINFORCE algorithm).

### 4.2.2 Global (Entire Input) vs. Local (Partial Input) Coverage
Attention mechanisms also vary in the contextual scope of candidate token positions evaluated during decoding:

* **Global Attention:**
  * **Mechanism:** Computes compatibility scores across all input positions in the source sequence ($T$ tokens).
  * **Trade-offs:** Provides complete contextual accuracy and long-range dependency modeling, but incurs higher computational complexity ($O(T^2)$ for sequence-wide self-attention).
* **Local Attention:**
  * **Mechanism:** Restricts compatibility scoring to a localized, bounded window of input tokens centered around a target focal position.
  * **Trade-offs:** Significantly reduces computational overhead, but risks missing critical long-range dependencies that fall outside the local window.

### 4.2.3 Integration of Internal Context vs. External Information/Memory
Attention functions can be categorized by the underlying source of key-value information:

* **Internal Context Attention:** Operates directly on hidden representations generated within the sequence processing pipeline (e.g., encoder self-attention, decoder masked self-attention, and cross-attention).
* **External Information/Memory Attention:** Extends the attention paradigm to query external knowledge repositories, memory banks, or secondary databases. The model generates queries to evaluate keys indexing an external memory structure, retrieving relevant external value payloads to augment current token representations.

## 4.3 Comparative Evolution of Attention Scoring Functions
The core mathematical distinction between different attention implementations lies in the design of the scoring function $score(\overrightarrow{q}, \overrightarrow{k})$, which measures the compatibility between query vector $\overrightarrow{q} \in \mathbb{R}^{d_q}$ and key vector $\overrightarrow{k} \in \mathbb{R}^{d_k}$.

### 4.3.1 Additive Attention (Bahdanau et al., 2015)
Introduced by Bahdanau et al. (2015) for neural machine translation, additive attention computes alignment scores using a single-hidden-layer feed-forward network with a non-linear $\tanh$ activation function:

$$score_{\text{additive}}(\overrightarrow{q}, \overrightarrow{k}) = \overrightarrow{v}_a^\top \tanh\left(W_q \overrightarrow{q} + W_k \overrightarrow{k}\right)$$

where $W_q \in \mathbb{R}^{d_a \times d_q}$ and $W_k \in \mathbb{R}^{d_a \times d_k}$ are learnable projection matrices, and $\overrightarrow{v}_a \in \mathbb{R}^{d_a}$ is a learnable weight vector. While highly expressive, additive attention requires feed-forward parameter evaluations for every pair interaction, making it computationally expensive for long sequences.

### 4.3.2 General Attention (Luong et al., 2015)
Proposed by Luong et al. (2015), general attention simplifies compatibility computation by introducing a bilinear weight matrix $W_a \in \mathbb{R}^{d_q \times d_k}$:

$$score_{\text{general}}(\overrightarrow{q}, \overrightarrow{k}) = \overrightarrow{q}^\top W_a \overrightarrow{k}$$

The weight matrix $W_a$ transforms key representations to match the dimension of query vectors, allowing parameter-driven bilinear interaction without requiring intermediate $\tanh$ activations.

### 4.3.3 Dot-Product Attention (Luong et al., 2015)
Also proposed by Luong et al. (2015), dot-product attention eliminates the intermediate parameter matrix $W_a$, computing compatibility directly via vector dot products:

$$score_{\text{dot}}(\overrightarrow{q}, \overrightarrow{k}) = \overrightarrow{q}^\top \overrightarrow{k}$$

* **Prerequisite:** Requires queries and keys to share identical vector dimensions ($d_q = d_k$).
* **Efficiency:** Extremely fast and memory-efficient because it relies entirely on optimized matrix multiplication algorithms without requiring additional parameter projections.

### 4.3.4 Scaled Dot-Product Attention (Vaswani et al., 2017)
Introduced by Vaswani et al. (2017) in the Transformer architecture, scaled dot-product attention modifies standard dot-product attention by incorporating a scaling factor $\dfrac{1}{\sqrt{d_k}}$:

$$score_{\text{scaled}}(\overrightarrow{q}, \overrightarrow{k}) = \dfrac{\overrightarrow{q}^\top \overrightarrow{k}}{\sqrt{d_k}}$$

* **Motivation:** For large projection dimensions $d_k$, raw dot products $\overrightarrow{q}^\top \overrightarrow{k}$ grow large in magnitude. Passing large values through Softmax pushes the function into regions with extremely small gradients, leading to vanishing gradients during backpropagation.
* **Impact:** Dividing by $\sqrt{d_k}$ scales the dot products to maintain a stable unit variance, preserving healthy gradient flow during end-to-end model training.
