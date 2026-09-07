# Module 1b: Recurrent Neural Networks

## Section 1: Sentence Embeddings with Recurrent Neural Networks

### 1.1. Limitations of Word Embedding Summation
In early Natural Language Processing models (as discussed in Module 1a), a common baseline method for creating a sentence-level representation was to sum or average the individual word embeddings of all tokens in the sentence. While this approach is computationally cheap and often out-performs other simple baselines (like weighted sums), it has a critical structural flaw: it completely ignores **word order**. 

From an algebraic perspective, addition is commutative:

$$\begin{alignat*}{4}
&&\overrightarrow{v}_{\text{word A}} + \overrightarrow{v}_{\text{word B}} &= \overrightarrow{v}_{\text{word B}} + \overrightarrow{v}_{\text{word A}} && \text{Commutative Property}
\end{alignat*}$$

This commutativity leads directly to the **Word-Order Blindness Problem**. For example, consider the following two sentences:
1. *"The cat chases the mouse."*
2. *"The mouse chases the cat."*

These two sentences express completely opposite semantic relationships. However, because they consist of the exact same set of words, summing their word vectors results in **identical sentence embeddings**. The network is therefore unable to distinguish between the subject (the active agent) and the object (the recipient of the action). To capture the syntactic structure and meaning of language, we need a model that processes tokens sequentially.

### 1.2. Core Architecture of Vanilla RNNs
Recurrent Neural Networks (RNNs) solve the word-order blindness problem by processing sentences step-by-step (sequentially). Unlike standard Feedforward Neural Networks that accept all inputs simultaneously, an RNN processes one input element $\overrightarrow{x}_t$ at a time.

#### 1.2.1. The Recurrence Relation & Hidden States
At each time step $t$, the RNN maintains a hidden state vector $\overrightarrow{h}_t$. This hidden state acts as a **running memory** or history buffer, summarizing all the input tokens seen from the start of the sequence up to step $t$. 

The transition from the previous hidden state $\overrightarrow{h}_{t-1}$ to the new hidden state $\overrightarrow{h}_t$ is governed by a recurrence relation:
- **Input**: The word embedding at the current step, $\overrightarrow{x}_t$.
- **Previous State**: The summary of the historical sequence context, $\overrightarrow{h}_{t-1}$.
- **Output (New State)**: The updated history representation, $\overrightarrow{h}_t$.

#### 1.2.2. Parameter Sharing across Arbitrary Sequence Lengths
A powerful feature of the RNN architecture is **parameter sharing**. The weight matrices used to calculate the hidden state transition are *identical* at every single time step $t$. 
- **Intuition**: Think of this as a `for`-loop in programming, where the same update function is applied to each element of a list sequentially:
  ```python
  hidden_state = h0
  for x in sequence:
      hidden_state = update_function(x, hidden_state, weights)
  ```
Because the weight matrices are shared across time steps, **the number of trainable parameters in an RNN is independent of the input sequence length**. This allows the model to process arbitrarily long sentences without scaling the parameter size, resolving the fixed-input limitation of standard feedforward networks.

### 1.3. Mathematical Formulations
Let $\overrightarrow{x}_t \in \mathbb{R}^{d}$ represent the $d$-dimensional input word embedding at time step $t$, and let $\overrightarrow{h}_t \in \mathbb{R}^{d_h}$ represent the $d_h$-dimensional hidden state vector. 

The standard hidden state update formula is defined as:

$$\overrightarrow{h}_t = g(W_h \overrightarrow{h}_{t-1} + W_x \overrightarrow{x}_t)$$

Where:
- $W_x \in \mathbb{R}^{d_h \times d}$ is the weight matrix transforming the input embedding $\overrightarrow{x}_t$.
- $W_h \in \mathbb{R}^{d_h \times d_h}$ is the recurrent weight matrix transforming the previous hidden state $\overrightarrow{h}_{t-1}$.
- $g$ is a non-linear activation function, typically $\text{ReLU}$ or $\tanh$.
- $\overrightarrow{h}_0 \in \mathbb{R}^{d_h}$ is the **initial hidden state**. Since there is no prior token at step $t=1$, this vector must be provided to bootstrap the recurrence. It can be initialized as a vector of zeros, randomly generated, or learned from auxiliary data sources.

**(Note: Bias terms $\overrightarrow{b}$ are omitted in these mathematical formulas for clarity, but in practice, bias vectors are added to the linear transformations).**

#### 1.3.1. Generating the Sentence Embedding
For a sentence of length $T$ (containing tokens $\overrightarrow{x}_1, \overrightarrow{x}_2, \dots, \overrightarrow{x}_T$), the final hidden state $\overrightarrow{h}_T$ acts as the summary representation of the entire sequence, representing our **sentence embedding**. 

This single vector $\overrightarrow{h}_T$ can then be passed to downstream classification layers (e.g., a Feedforward Neural Network followed by a Softmax layer) to perform tasks such as sentiment analysis:
$$\overrightarrow{y} = \text{Softmax}(W_y \overrightarrow{h}_T + \overrightarrow{b}_y)$$

### 1.4. Step-by-Step Manual Trace (Toy Example)
To understand the precise arithmetic running inside an RNN, we trace the calculations for a one-word sentence: `"hello"`. 
Following common NLP preprocessing, we wrap the sentence with start-of-sequence ($\langle s \rangle$) and end-of-sequence ($\langle /s \rangle$) tokens to mark sequence boundaries. This results in three sequential inputs:

$$\overrightarrow{x}_1 = \text{emb}(\langle s \rangle), \quad \overrightarrow{x}_2 = \text{emb}(\text{"hello"}), \quad \overrightarrow{x}_3 = \text{emb}(\langle /s \rangle)$$

#### 1.4.1. Network Parameters & Setup
We define a toy RNN with an input dimension $d = 3$ and a hidden dimension $d_h = 1$. There are no bias terms. The activation function $g$ is the Rectified Linear Unit ($\text{ReLU}$), defined as $\text{ReLU}(z) = \max(0, z)$.

The given parameters and embeddings are:
- **Input Embeddings**:

$$\text{emb}(\text{"hello"}) = \begin{bmatrix} 1 \\
                                               1 \\
                                               3
                               \end{bmatrix}, \quad \text{emb}(\langle s \rangle) = \begin{bmatrix} 3 \\
                                                                                                    2 \\
                                                                                                    1 
                                                                                    \end{bmatrix}, \quad \text{emb}(\langle /s \rangle) = \begin{bmatrix} 
2 \\
1 \\
1 \end{bmatrix}$$

- **Initial Hidden State**:

$$\overrightarrow{h}_0 = \begin{bmatrix} 1 \end{bmatrix}$$

- **Weight Matrices**:

$$W_x = \begin{bmatrix} 1 & 5 & 3 
        \end{bmatrix}, \quad W_h = \begin{bmatrix} 7 \end{bmatrix}$$

#### 1.4.2. Sequential Trace Calculations

##### Step 1: Processing the Start-of-Sequence Token ($\langle s \rangle$)
We compute the first hidden state $\overrightarrow{h}_1$ using the input $\overrightarrow{x}_1 = \text{emb}(\langle s \rangle)$ and the initial state $\overrightarrow{h}_0$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_1 &= \text{ReLU}\left(W_h \overrightarrow{h}_0 + W_x \text{emb}(\langle s \rangle)\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 1 \end{bmatrix} + \begin{bmatrix} 1 & 5 & 3 \end{bmatrix} \begin{bmatrix} 3 \\
                2 \\
                1 \end{bmatrix} \right) && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} + \begin{bmatrix} 1 \cdot 3 + 5 \cdot 2 + 3 \cdot 1 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} + \begin{bmatrix} 3 + 10 + 3 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} + \begin{bmatrix} 16 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 23 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 23 \end{bmatrix} && \because 23 > 0 \implies \text{ReLU}(23) = 23
\end{alignat*}$$

##### Step 2: Processing the Word Token (`"hello"`)
Next, we feed the calculated hidden state $\overrightarrow{h}_1 =$ and the current token embedding $\overrightarrow{x}_2 = \text{emb}(\text{"hello"})$ into the recurrence formula to obtain $\overrightarrow{h}_2$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_2 &= \text{ReLU}\left(W_h \overrightarrow{h}_1 + W_x \text{emb}(\text{"hello"})\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 23 \end{bmatrix} + \begin{bmatrix} 1 & 5 & 3 \end{bmatrix} \begin{bmatrix} 1 \\
                1 \\
                3 \end{bmatrix} \right) && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 161 \end{bmatrix} + \begin{bmatrix} 1 \cdot 1 + 5 \cdot 1 + 3 \cdot 3 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 161 \end{bmatrix} + \begin{bmatrix} 1 + 5 + 9 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 161 \end{bmatrix} + \begin{bmatrix} 15 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 176 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 176 \end{bmatrix} && \because 176 > 0 \implies \text{ReLU}(176) = 176
\end{alignat*}$$

##### Step 3: Processing the End-of-Sequence Token ($\langle /s \rangle$)
Finally, we compute the final hidden state $\overrightarrow{h}_3$ using the previous hidden state $\overrightarrow{h}_2 =$ and the end-of-sequence token embedding $\overrightarrow{x}_3 = \text{emb}(\langle /s \rangle)$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_3 &= \text{ReLU}\left(W_h \overrightarrow{h}_2 + W_x \text{emb}(\langle /s \rangle)\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 176 \end{bmatrix} + \begin{bmatrix} 1 & 5 & 3 \end{bmatrix} \begin{bmatrix} 2 \\
                1 \\
                1 \end{bmatrix} \right) && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 1232 \end{bmatrix} + \begin{bmatrix} 1 \cdot 2 + 5 \cdot 1 + 3 \cdot 1 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 1232 \end{bmatrix} + \begin{bmatrix} 2 + 5 + 3 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 1232 \end{bmatrix} + \begin{bmatrix} 10 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 1242 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 1242 \end{bmatrix} && \because 1242 > 0 \implies \text{ReLU}(1242) = 1242
\end{alignat*}$$

