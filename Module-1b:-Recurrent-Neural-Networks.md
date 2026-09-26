# Module 1b: Recurrent Neural Networks

## 1: Sentence Embeddings with Recurrent Neural Networks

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

## 2: Sequence Labelling with Recurrent Neural Networks

### 2.1. Introduction to NLP Sequence Labelling
While some Natural Language Processing (NLP) tasks (like sentiment analysis or document classification) require compressing an entire sentence into a single summary vector, many other fundamental tasks require making predictions at the level of individual words. This is known as **sequence labelling**. 

#### 2.1.1. Definition and Representative Tasks
In a sequence labelling task, given an input sequence of tokens, the objective is to assign a specific category or class label to **every single token** in that sequence. The length of the output sequence of labels is exactly equal to the length of the input sequence of tokens.

A classic and representative example of sequence labelling is **Part-of-Speech (POS) Tagging**. The goal is to determine the grammatical category (noun, verb, adjective, etc.) of each word in a sentence based on both its definition and its context. For example, consider the following sentence:

$$\text{"the cat sat on the mat"}$$

Running POS tagging on this sentence maps each token to a corresponding grammatical category:
- **the** $\rightarrow$ Determiner ($\text{DET}$)
- **cat** $\rightarrow$ Noun ($\text{NOUN}$)
- **sat** $\rightarrow$ Verb ($\text{VERB}$)
- **on** $\rightarrow$ Preposition ($\text{ADP}$)
- **the** $\rightarrow$ Determiner ($\text{DET}$)
- **mat** $\rightarrow$ Noun ($\text{NOUN}$)

Other sequence labelling tasks in NLP include Named Entity Recognition (NER), where the system identifies proper names, locations, and organizations, and chunking (shallow parsing).

### 2.2. Structural Paradigm: Classification vs. Labelling
When adapting a Recurrent Neural Network (RNN) from a sequence classification paradigm to a sequence labelling paradigm, we shift from using only the final hidden state to utilizing the entire sequence of hidden states.

#### 2.2.1. Utilizing All Intermediate Hidden States
- **Sequence Classification**: We run the RNN over all input tokens, let the historical memory accumulate, and utilize *only* the final hidden state $\overrightarrow{h}_T$ (which represents the sentence embedding) to feed into a classifier.
- **Sequence Labelling**: We utilize **every intermediate hidden state** $\overrightarrow{h}_t$ (for $t = 1, 2, \dots, T$) generated during the recurrence. Each individual hidden state $\overrightarrow{h}_t$ serves as the contextual representation of the token at step $t$ and is fed directly into a token-level classification layer to produce a label prediction $\overrightarrow{y}_t$.

$$\begin{alignat*}{4}
&&\text{Input Token Sequence: } \quad && \overrightarrow{x}_1, \quad \overrightarrow{x}_2, \quad \dots, \quad \overrightarrow{x}_T && \\
&&\text{Recurrent Hidden States: } \quad && \overrightarrow{h}_1, \quad \overrightarrow{h}_2, \quad \dots, \quad \overrightarrow{h}_T && \\
&&\text{Token-Level Predictions: } \quad && \overrightarrow{y}_1, \quad \overrightarrow{y}_2, \quad \dots, \quad \overrightarrow{y}_T &&
\end{alignat*}$$

- **The Initial Hidden State Exception**: The initial hidden state $\overrightarrow{h}_0$ is a crucial exception. Because $\overrightarrow{h}_0$ is provided *before* the first token is processed to bootstrap the recurrence, it does not correspond to any actual input element. Therefore, **we do not classify $\overrightarrow{h}_0$ and do not generate a prediction for it**.

### 2.3. Mathematical Representation of Output Layers
To perform classification on each hidden state, we project the hidden state vector $\overrightarrow{h}_t$ to the label space and apply an activation function.

#### 2.3.1. Linear Projection & Activation Functions
At each time step $t$, the hidden state vector $\overrightarrow{h}_t \in \mathbb{R}^{d_h}$ is mapped to a prediction vector $\overrightarrow{y}_t$ using a shared weight matrix $W_y$ and bias vector $\overrightarrow{b}_y$.

For a **binary classification** task (where we want to predict a probability between 0 and 1 for each token), we use the **Sigmoid** activation function ($\sigma$):

$$\overrightarrow{y}_t = \sigma(W_y \overrightarrow{h}_t + \overrightarrow{b}_y) = \dfrac{1}{1 + e^{-(W_y \overrightarrow{h}_t + \overrightarrow{b}_y)}}$$

For a **multi-class classification** task (such as predicting one of many POS tags), we project the hidden state to a vector of size equal to the number of classes, representing raw logits, and normalize them using the **Softmax** activation function:

$$\overrightarrow{y}_t = \text{Softmax}(W_y \overrightarrow{h}_t + \overrightarrow{b}_y)$$

The $i$-th element of the output distribution is computed as:

$$\left(\overrightarrow{y}_t\right)_i = \dfrac{e^{\left(W_y \overrightarrow{h}_t + \overrightarrow{b}_y\right)_i}}{\sum\limits_{j=1}^{C} e^{\left(W_y \overrightarrow{h}_t + \overrightarrow{b}_y\right)_j}}$$

Where $C$ is the total number of target classes. Because $W_y$ and $\overrightarrow{b}_y$ are identical across all steps $t$, we share the output projection parameters across the entire sequence.

### 2.4. Step-by-Step Sequence Labelling Trace
We trace the exact computational steps of an RNN performing sequence labelling on a two-word sentence: `"good morning"`.

#### 2.4.1. Setup and Toy Parameters
- **Vocabulary and Input Embeddings**:

$$\text{emb}(\text{"good"}) = \begin{bmatrix} 2 \\
                                              5 \\
                                              1 \end{bmatrix}, \quad \text{emb}(\text{"morning"}) = \begin{bmatrix} 2 \\
                                                                                                                    1 \\
                                                                                                                    1 \end{bmatrix}$$

- **Sequence Preprocessing**: In this sequence labelling example, we do *not* append start-of-sequence or end-of-sequence tokens. Thus, the sequence contains exactly two inputs:

$$\overrightarrow{x}_1 = \text{emb}(\text{"good"}), \quad \overrightarrow{x}_2 = \text{emb}(\text{"morning"})$$

- **Initial Hidden State**:

$$\overrightarrow{h}_0 = \begin{bmatrix} 2 \end{bmatrix}$$

- **Network Weights (without bias terms)**:

$$W_x = \begin{bmatrix} 3 & 1 & 3 \end{bmatrix}, \quad W_h = \begin{bmatrix} 5 \end{bmatrix}, \quad W_y = \begin{bmatrix} 7 \end{bmatrix}$$

- **Activation Functions**: We use the Rectified Linear Unit ($\text{ReLU}$) for the hidden state recurrence and the $\text{Sigmoid}$ function ($\sigma$) for the output classification layer.

#### 2.4.2. Recurrence and Prediction Calculations

##### Step 1: Processing the word "good" ($t = 1$)
First, we compute the hidden state $\overrightarrow{h}_1$ using the input embedding $\overrightarrow{x}_1 = \text{emb}(\text{"good"})$ and the initial state $\overrightarrow{h}_0$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_1 &= \text{ReLU}\left(W_h \overrightarrow{h}_0 + W_x \overrightarrow{x}_1\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 5 \end{bmatrix} \begin{bmatrix} 2 \end{bmatrix} + \begin{bmatrix} 3 & 1 & 3 \end{bmatrix} \begin{bmatrix} 2 \\
                5 \\
                1 \end{bmatrix} \right) \quad && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 10 \end{bmatrix} + \begin{bmatrix} 3 \cdot 2 + 1 \cdot 5 + 3 \cdot 1 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 10 \end{bmatrix} + \begin{bmatrix} 6 + 5 + 3 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 10 \end{bmatrix} + \begin{bmatrix} 14 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 24 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 24 \end{bmatrix} && \because 24 > 0 \implies \text{ReLU}(24) = 24
\end{alignat*}$$

Now, we compute the output prediction $y_1$ by projecting the hidden state $\overrightarrow{h}_1$ using our classification weights $W_y$:

$$\begin{alignat*}{4}
&&\text{y}_1 &= \sigma\left(W_y \overrightarrow{h}_1\right) && \text{Sigmoid classification formula} \\
&&&= \sigma\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 24 \end{bmatrix} \right) && \text{Substitute parameters} \\
&&&= \sigma(168) && \text{Multiply scalar projections} \\
&&&= \dfrac{1}{1 + e^{-168}} && \text{Definition of Sigmoid} \\
&&&\approx 1.00 && \text{Calculate numerical value}
\end{alignat*}$$

Since the probability $y_1 \approx 1.00$ is greater than the decision threshold of $0.5$, we assign the class label **$1$** to the token `"good"`.

##### Step 2: Processing the word "morning" ($t = 2$)
Next, we feed the calculated hidden state $\overrightarrow{h}_1 =$ and the input embedding $\overrightarrow{x}_2 = \text{emb}(\text{"morning"})$ into the recurrence formula to obtain the second hidden state $\overrightarrow{h}_2$:

$$\begin{alignat*}{4}
&&\overrightarrow{h}_2 &= \text{ReLU}\left(W_h \overrightarrow{h}_1 + W_x \overrightarrow{x}_2\right) && \text{Recurrence update equation} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 5 \end{bmatrix} \begin{bmatrix} 24 \end{bmatrix} + \begin{bmatrix} 3 & 1 & 3 \end{bmatrix} \begin{bmatrix} 2 \\
                1 \\
                1 \end{bmatrix} \right) \quad && \text{Substitute parameter values} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 120 \end{bmatrix} + \begin{bmatrix} 3 \cdot 2 + 1 \cdot 1 + 3 \cdot 1 \end{bmatrix} \right) && \text{Perform matrix multiplication} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 120 \end{bmatrix} + \begin{bmatrix} 6 + 1 + 3 \end{bmatrix} \right) && \text{Sum vector products} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 120 \end{bmatrix} + \begin{bmatrix} 10 \end{bmatrix} \right) && \text{Simplify terms} \\
&&&= \text{ReLU}\left( \begin{bmatrix} 130 \end{bmatrix} \right) && \text{Sum weight transitions} \\
&&&= \begin{bmatrix} 130 \end{bmatrix} && \because 130 > 0 \implies \text{ReLU}(130) = 130
\end{alignat*}$$

Now, we compute the output prediction $y_2$ by projecting the hidden state $\overrightarrow{h}_2$ using our classification weights $W_y$:

$$\begin{alignat*}{4}
&&\text{y}_2 &= \sigma\left(W_y \overrightarrow{h}_2\right) && \text{Sigmoid classification formula} \\
&&&= \sigma\left( \begin{bmatrix} 7 \end{bmatrix} \begin{bmatrix} 130 \end{bmatrix} \right) && \text{Substitute parameters} \\
&&&= \sigma(910) && \text{Multiply scalar projections} \\
&&&= \dfrac{1}{1 + e^{-910}} && \text{Definition of Sigmoid} \\
&&&\approx 1.00 && \text{Calculate numerical value}
\end{alignat*}$$

Since the probability $y_2 \approx 1.00$ is greater than the decision threshold of $0.5$, we assign the class label **$1$** to the token `"morning"`.

This completes the manual trace of our sequence labelling network. The final sequence of predicted labels is $[1, 1]$.

## Section 3: Mathematical Foundations & Hands-on Math Verification

### 3.1. Formal Vector-Matrix Recurrence Notation
To transition from the basic scalar-like formulations to a mathematically robust framework, we formalize the recurrent update of a Recurrent Neural Network (RNN) using rigorous vector-matrix notation. This formalization represents how neural network layers process arbitrary inputs and maintain temporal context over time steps.

Let:
- $\overrightarrow{x}_t \in \mathbb{R}^{d}$ be the $d$-dimensional input column vector at time step $t$.
- $\overrightarrow{h}_t \in \mathbb{R}^{d_h}$ be the $d_h$-dimensional hidden state column vector at time step $t$.
- $\overrightarrow{b}_h \in \mathbb{R}^{d_h}$ be the $d_h$-dimensional hidden state bias column vector.
- $W_x \in \mathbb{R}^{d_h \times d}$ be the weight matrix transforming the current input vector $\overrightarrow{x}_t$.
- $W_h \in \mathbb{R}^{d_h \times d_h}$ be the recurrent weight matrix transforming the previous hidden state vector $\overrightarrow{h}_{t-1}$.

The complete, formal vector-matrix recurrence relation is defined as:

$$\overrightarrow{h}_t = g\left(W_h \overrightarrow{h}_{t-1} + W_x \overrightarrow{x}_t + \overrightarrow{b}_h\right)$$

Where $g: \mathbb{R}^{d_h} \to \mathbb{R}^{d_h}$ is a non-linear activation function (such as $\text{ReLU}$ or $\tanh$) applied element-wise to the pre-activation vector.

#### 3.1.1. Dimensional Compatibility Verification (The "Shape Check")
For the addition inside the non-linear activation function to be mathematically valid, every term must resolve to the identical dimension of $\mathbb{R}^{d_h \times 1}$. We verify this compatibility below:
- **Recurrent Transition Term ($W_h \overrightarrow{h}_{t-1}$)**:
  $$\text{Dimension of } W_h \overrightarrow{h}_{t-1} = (d_h \times d_h) \times (d_h \times 1) = (d_h \times 1)$$
- **Input Projection Term ($W_x \overrightarrow{x}_t$)**:
  $$\text{Dimension of } W_x \overrightarrow{x}_t = (d_h \times d) \times (d \times 1) = (d_h \times 1)$$
- **Bias Term ($\overrightarrow{b}_h$)**:
  $$\text{Dimension of } \overrightarrow{b}_h = (d_h \times 1)$$

Since all three terms have dimensions of $(d_h \times 1)$, we can sum them linearly. The element-wise activation function $g$ preserves these dimensions, producing a new hidden state $\overrightarrow{h}_t$ of size $(d_h \times 1)$.

#### 3.1.2. Underlying Mathematical Intuitions
As a computer scientist, you can think of the linear terms in this recurrence relation as performing two complementary operations:
1. **The Input Projection ($W_x \overrightarrow{x}_t$)**: This acts as an encoding step. It takes the raw, $d$-dimensional embedding of the current word and maps (projects) it into the $d_h$-dimensional hidden state space. It aligns the features of the new word with the features of the history.
2. **The Recurrent History Preservation ($W_h \overrightarrow{h}_{t-1}$)**: This acts as a transformation of memory. It takes the summary of everything the network has seen so far (stored in $\overrightarrow{h}_{t-1}$) and rotates/scales it in the hidden state space to prepare it for integration with the new token.

The vector addition $\left(W_h \overrightarrow{h}_{t-1} + W_x \overrightarrow{x}_t\right)$ is a **linear superposition** of the past and the present. The non-linear activation function $g$ is crucial; without it, the network would collapse into a single giant linear transformation over time, destroying its ability to represent complex hierarchical structures like natural language syntax.

## 4: Long Short-Term Memory (LSTM) & Gated Recurrent Units (GRU)

### 4.1. Structural Shortcomings of Vanilla RNNs
Although Vanilla Recurrent Neural Networks (discussed in Section 1 and 2) are theoretically capable of processing arbitrary-length sequences, they suffer from severe mathematical and practical limitations when trained on real-world natural language. 

#### 4.1.1. The Vanishing and Exploding Gradient Problem
The primary mathematical obstacle in training Vanilla RNNs is the **Vanishing and Exploding Gradient Problem**. During training, weights are updated using **Backpropagation Through Time (BPTT)**, which requires backpropagating error gradients across sequential time steps. 

To calculate the gradient of the loss at time step $T$ with respect to the recurrent weight matrix $W_h$ at an early time step $t$, the chain rule dictates that we repeatedly multiply the transposed recurrent weight matrix $W_h^T$ interleaved with diagonal activation derivative matrices:


$$\dfrac{\partial \overrightarrow{h}_T}{\partial \overrightarrow{h}_t} = \prod\limits_{k=t+1}^{T} \left( \text{diag}\left(g'(W_h \overrightarrow{h}_{k-1} + W_x \overrightarrow{x}_k)\right) \cdot W_h^T \right)$$

This repeated matrix multiplication over long sequences has a drastic effect on the magnitude of the gradient:
- **Vanishing Gradients ($||W_h|| < 1$)**: If the eigenvalues of the weight matrix are smaller than $1$, the gradient values shrink exponentially toward zero as they flow backward through time. When gradients vanish, parameters at early time steps receive virtually zero updates, meaning the network fails to learn dependencies from the beginning of the sequence.
- **Exploding Gradients ($||W_h|| > 1$)**: If the eigenvalues of the weight matrix are larger than $1$, the gradients grow exponentially, causing parameter values to fluctuate wildly (overflow) and destabilizing the training process.

#### 4.1.2. The Long-Term Dependency Bottleneck
Because the hidden state $\overrightarrow{h}_t$ must be updated at every single time step using a non-linear squeeze activation function (like $\tanh$ or $\text{ReLU}$), early historical information is rapidly overwritten or diluted. This creates a **Long-Term Dependency Bottleneck**. At application time, the RNN's active "memory" decays exponentially, preventing the model from utilizing context seen at earlier stages of the input.

Consider the language modeling task of predicting the next verb in the following sentence:
> *"The flights that the airline was cancelling were full."*

To output the plural verb *"were"*, a model must maintain a long-term grammatical dependency with the plural subject *"flights"*. 
- For the singular subject-verb pair *"the airline was"*, the tokens are adjacent, making this dependency trivial for a Vanilla RNN to capture.
- However, for *"The flights [subject] ... were [verb]"*, the clause *"that the airline was cancelling"* is nested in between. A Vanilla RNN's hidden state becomes dominated by the local context of the adjacent word *"cancelling"* (singular), leading it to get confused and predict the incorrect singular verb *"was"* instead of *"were"*.

### 4.2. Mitigation Strategies
To address these gradient and memory limitations, two key strategies are employed in Deep Learning for NLP:

#### 4.2.1. Gradient Clipping (L2 Norm Normalization)
To prevent **exploding gradients** from destabilizing optimization, we can apply a heuristic known as **Gradient Clipping**. If the L2 norm of the parameter gradient vector $\overrightarrow{g}$ exceeds a user-defined threshold $\tau$, we scale it back to have a norm of exactly $\tau$:

$$\begin{alignat*}{4}
&&\text{if } \lVert \overrightarrow{g}\rVert_2 \ge \tau \implies \overrightarrow{g} &\leftarrow \tau \dfrac{\overrightarrow{g}}{\lVert\overrightarrow{g}\rVert_2} && \text{L2 Norm Rescaling}
\end{alignat*}$$

This keeps the step size bounded, preventing catastrophic divergence, but it does **not** solve the vanishing gradient problem or help the model learn longer context.

#### 4.2.2. Gated Architectures
The complete solution to both vanishing gradients and memory decay is the introduction of **Gated Architectures**. Rather than applying a simple, forced non-linear activation at every step, gated models introduce specialized vectors called **gates** that dynamically control the flow of information. 

The two most prominent gated architectures in NLP are:
1. **Long Short-Term Memory (LSTM)**, proposed by Hochreiter & Schmidhuber in 1997.
2. **Gated Recurrent Unit (GRU)**, proposed by Cho et al. in 2014.

### 4.3. Long Short-Term Memory (LSTM)
The LSTM solves the vanishing gradient problem by splitting the recurrence representation into two separate vectors: an external hidden state $\overrightarrow{h}_t \in \mathbb{R}^{d_h}$ and an internal **Memory Cell** $\overrightarrow{c}_t \in \mathbb{R}^{d_h}$.

#### 4.3.1. The Cell State ($\overrightarrow{c}_t$) as an Information Highway
- **Intuition**: Think of the memory cell $\overrightarrow{c}_t$ as a **conveyor belt** or linear data bus running straight down the input sequence. Information can travel along this belt virtually unaltered. 
- Instead of forcing a non-linear overwrite at every step, the LSTM uses **gates** (which act like binary-like arrays of filters using the Sigmoid activation $\sigma(z) \in (0, 1)$ ) to decide how much data to erase from, or append to, this conveyor belt.

```
                  +-----------------------------------+
                  |      Cell State Highway (c_t)     |
                  +-----------------------------------+
                    ^                               ^
             (Forget Gate f_t)               (Input Gate i_t)
             Decides what to                 Decides what to
             erase from history              add from input
```

#### 4.3.2. Gate Mechanics & Mathematical Equations
At each time step $t$, given the input embedding $\overrightarrow{x}_t \in \mathbb{R}^{d}$ and the previous hidden state 

$\overrightarrow{h}_{t-1} \in \mathbb{R}^{d_h}$, the LSTM calculates four separate vectors:

```mermaid
graph TD
    classDef state fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef cellstate fill:#fce4ec,stroke:#c2185b,stroke-width:2px;
    classDef input fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef gate fill:#fff9c4,stroke:#fbc02d,stroke-width:2px;
    classDef op fill:#ffffff,stroke:#757575,stroke-dasharray: 5 5;

    %% Input Nodes
    x_t["Current Input Vector <br> (x_t)"]:::input
    h_prev["Previous Hidden State <br> (h_{t-1})"]:::state
    c_prev["Previous Cell State <br> (c_{t-1}) <br> 'The Conveyor Belt'"]:::cellstate

    %% Input Routing to Gates
    x_t --> f_gate
    x_t --> i_gate
    x_t --> c_cand
    x_t --> o_gate

    h_prev --> f_gate
    h_prev --> i_gate
    h_prev --> c_cand
    h_prev --> o_gate

    %% Gate Subgraph
    subgraph LSTM_Gates ["Gating Mechanisms (8 Weight Matrices)"]
        f_gate["Forget Gate (f_t) <br> σ(W_f x_t + U_f h_{t-1} + b_f)"]:::gate
        i_gate["Input Gate (i_t) <br> σ(W_i x_t + U_i h_{t-1} + b_i)"]:::gate
        c_cand["Candidate Cell State (c̃_t) <br> tanh(W_c x_t + U_c h_{t-1} + b_c)"]:::gate
        o_gate["Output Gate (o_t) <br> σ(W_o x_t + U_o h_{t-1} + b_o)"]:::gate
    end

    %% Element-wise Operations along the Conveyor Belt
    c_prev --> forget_mult["Element-wise <br> Multiplication (⊙)"]:::op
    f_gate --> forget_mult

    i_gate --> input_mult["Element-wise <br> Multiplication (⊙)"]:::op
    c_cand --> input_mult

    forget_mult --> cell_add["Element-wise <br> Addition (+) <br> 'The Magic Addition Step'"]:::op
    input_mult --> cell_add

    %% Output State Calculations
    cell_add --> c_curr["Updated Cell State <br> (c_t)"]:::cellstate

    c_curr --> tanh_op["tanh(c_t)"]:::op
    o_gate --> output_mult["Element-wise <br> Multiplication (⊙)"]:::op
    tanh_op --> output_mult

    %% Final Output Nodes
    output_mult --> h_curr["Updated Hidden State <br> (h_t)"]:::state
```


##### 1. The Forget Gate ($\overrightarrow{f}_t$)
Decides what percentage of the historical information stored in the cell state $\overrightarrow{c}_{t-1}$ should be discarded.

$$\overrightarrow{f}_t = \sigma(W_f \overrightarrow{x}_t + U_f \overrightarrow{h}_{t-1} + \overrightarrow{b}_f)$$

##### 2. The Input Gate ($\overrightarrow{i}_t$)
Decides which dimensions of the new candidate state are worth writing into the cell state conveyor belt.

$$\overrightarrow{i}_t = \sigma(W_i \overrightarrow{x}_t + U_i \overrightarrow{h}_{t-1} + \overrightarrow{b}_i)$$

##### 3. The Candidate Cell State ($\overrightarrow{\tilde{c}}_t$)
Calculates the raw, proposed new concepts to write into the cell state, using a $\tanh$ activation to scale values between $-1$ and $1$.

$$\overrightarrow{\tilde{c}}_t = \tanh(W_c \overrightarrow{x}_t + U_c \overrightarrow{h}_{t-1} + \overrightarrow{b}_c)$$

##### 4. Cell State Update ($\overrightarrow{c}_t$)
We update the cell state conveyor belt using a **linear superposition** of the masked history and masked input:

$$\overrightarrow{c}_t = \overrightarrow{f}_t \odot \overrightarrow{c}_{t-1} + \overrightarrow{i}_t \odot \overrightarrow{\tilde{c}}_t$$

**(where $\odot$ represents the Hadamard element-wise product).**

- **Why this solves the Vanishing Gradient problem**: Because the transition from $\overrightarrow{c}_{t-1}$ to $\overrightarrow{c}_t$ is governed by an **additive linear operation** rather than a multiplicative non-linear one, the gradient of the error can propagate backward along the conveyor belt essentially unimpeded, preventing exponential decay.

##### 5. The Output Gate ($\overrightarrow{o}_t$)
Decides what filtered representation of the cell state should be outputted as the active hidden state $\overrightarrow{h}_t$ for downstream layers.

$$\overrightarrow{o}_t = \sigma(W_o \overrightarrow{x}_t + U_o \overrightarrow{h}_{t-1} + \overrightarrow{b}_o)$$

##### 6. The Final Hidden State ($\overrightarrow{h}_t$)
We pass the updated cell state through a $\tanh$ activation and scale it element-wise by the output gate:

$$\overrightarrow{h}_t = \overrightarrow{o}_t \odot \tanh(\overrightarrow{c}_t)$$

#### 4.3.3. Dimensional Verification (Shape Check)
Let input dimension be $d$ and hidden dimension be $d_h$. We verify the dimension of the gates and states:
- $W_f, W_i, W_c, W_o \in \mathbb{R}^{d_h \times d}$
- $U_f, U_i, U_c, U_o \in \mathbb{R}^{d_h \times d_h}$
- $\overrightarrow{b}_f, \overrightarrow{b}_i, \overrightarrow{b}_c, \overrightarrow{b}_o \in \mathbb{R}^{d_h \times 1}$

Each pre-activation term inside the gates yields:

$$\text{Shape}(W_f \overrightarrow{x}_t) = (d_h \times d) \times (d \times 1) = (d_h \times 1)$$

$$\text{Shape}(U_f \overrightarrow{h}_{t-1}) = (d_h \times d_h) \times (d_h \times 1) = (d_h \times 1)$$

Since all terms resolve to $(d_h \times 1)$, vector addition is mathematically valid. The final states $\overrightarrow{c}_t$ and $\overrightarrow{h}_t$ are both $(d_h \times 1)$ vectors.

### 4.4. Gated Recurrent Unit (GRU)
The Gated Recurrent Unit (GRU) is a streamlined alternative to the LSTM, designed to simplify calculations and reduce parameter size while maintaining comparable modeling power.

#### 4.4.1. Streamlined Gated Design without Cell State
The primary structural difference between an LSTM and a GRU is that **the GRU has no separate memory cell state ($\overrightarrow{c}_t$)**. 
- Instead, the GRU stores history and active outputs in a single hidden state vector $\overrightarrow{h}_t$.
- To control information flow without a cell state, the GRU compresses the gating logic, employing **only two gates** instead of the LSTM's three.

#### 4.4.2. Gate Mechanics & Mathematical Equations
At each time step $t$, given the input embedding $\overrightarrow{x}\_t \in \mathbb{R}^{d}$ and the previous hidden state $\overrightarrow{h}_{t-1} \in \mathbb{R}^{d_h}$, the GRU performs the following operations:

```mermaid
graph TD
    classDef state fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef input fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef gate fill:#fff9c4,stroke:#fbc02d,stroke-width:2px;
    classDef op fill:#ffffff,stroke:#757575,stroke-dasharray: 5 5;

    %% Input Nodes
    x_t["Current Input Vector <br> (x_t)"]:::input
    h_prev["Previous Hidden State <br> (h_{t-1})"]:::state

    %% Input Routing to Gates and Operations
    x_t --> r_gate
    x_t --> z_gate
    x_t --> h_cand

    h_prev --> r_gate
    h_prev --> z_gate
    h_prev --> reset_mult
    h_prev --> complement_mult

    %% Gating Subgraph
    subgraph GRU_Gates ["Gating Mechanisms (6 Weight Matrices)"]
        r_gate["Reset Gate (r_t) <br> σ(W_r x_t + U_r h_{t-1} + b_r)"]:::gate
        z_gate["Update Gate (z_t) <br> σ(W_z x_t + U_z h_{t-1} + b_z)"]:::gate
    end

    %% Reset gating operation
    r_gate --> reset_mult["Element-wise <br> Multiplication (⊙)"]:::op
    reset_mult --> h_cand["Candidate Hidden State (h̃_t) <br> tanh(W_h x_t + U_h (r_t ⊙ h_{t-1}) + b_h)"]:::gate

    %% Interpolation calculations
    z_gate --> complement_op["Complement <br> (1 - z_t)"]:::op
    complement_op --> complement_mult["Element-wise <br> Multiplication (⊙)"]:::op
    
    z_gate --> cand_mult["Element-wise <br> Multiplication (⊙)"]:::op
    h_cand --> cand_mult

    complement_mult --> state_add["Element-wise <br> Addition (+) <br> 'Linear Interpolation'"]:::op
    cand_mult --> state_add

    %% Final Output Nodes
    state_add --> h_curr["Updated Hidden State <br> (h_t)"]:::state
```

##### 1. The Reset Gate ($\overrightarrow{r}_t$)
Determines how much of the past hidden state $\overrightarrow{h}_{t-1}$ is relevant to calculating the immediate new candidate state.

$$\overrightarrow{r}_t = \sigma(W_r \overrightarrow{x}_t + U_r \overrightarrow{h}_{t-1} + \overrightarrow{b}_r)$$

##### 2. The Update Gate ($\overrightarrow{z}_t$)
Acts as a master interpolation slider, deciding how much of the old state $\overrightarrow{h}_{t-1}$ to **keep** versus how much of the proposed new candidate to **overwrite**.

$$\overrightarrow{z}_t = \sigma(W_z \overrightarrow{x}_t + U_z \overrightarrow{h}_{t-1} + \overrightarrow{b}_z)$$

##### 3. The Candidate Hidden State ($\overrightarrow{\tilde{h}}_t$)
Computes the proposed new content. Unlike standard RNNs, we use the reset gate $\overrightarrow{r}_t$ to dynamically mask (or "reset") the historical memory before performing the transformation:

$$\overrightarrow{\tilde{h}}_t = \tanh(W_{\tilde{h}} \overrightarrow{x}_t + U_{\tilde{h}} (\overrightarrow{r}_t \odot \overrightarrow{h}_{t-1}) + \overrightarrow{b}_h)$$

##### 4. The Final Hidden State ($\overrightarrow{h}_t$)
Instead of using separate gates to add/remove elements independently, the GRU performs a **linear interpolation** (weighted swap) directly between the past state and the candidate state using the update gate $\overrightarrow{z}_t$:

$$\overrightarrow{h}_t = (1 - \overrightarrow{z}_t) \odot \overrightarrow{h}_{t-1} + \overrightarrow{z}_t \odot \overrightarrow{\tilde{h}}_t$$

- **Intuition**: Think of this as a complementary filter:
  - If $\overrightarrow{z}_t \approx \overrightarrow{0}$ (close to 0), then $(1 - \overrightarrow{z}_t) \approx \overrightarrow{1}$ and the update term becomes zero. The formula collapses to:

    $$\overrightarrow{h}_t \approx \overrightarrow{h}\_{t-1}$$

    The network **perfectly preserves** its memory, bypassing any non-linear transformations. This copy-paste behavior lets early contexts flow safely across hundreds of tokens!
  - If $\overrightarrow{z}_t \approx \overrightarrow{1}$ (close to 1), the formula collapses to:
    $$\overrightarrow{h}_t \approx \overrightarrow{\tilde{h}}_t$$
    The network **completely overwrites** its memory with the new input candidate, forgetting outdated context instantly.

### 4.5. Empirical Evaluation & Comparative Trade-offs
When choosing which architecture to deploy for an NLP task, we analyze their empirical performance and parameter trade-offs.

#### 4.5.1. Performance Benchmarks (Vanilla RNN vs. LSTM vs. GRU)
In empirical evaluations conducted by the authors of the GRU paper (evaluating speech and music sequence modeling), models were tuned so that they all shared approximately the same total number of parameters:

| Model | Music Datasets (Average Negative Log Prob $\downarrow$) | Speech Datasets (Average Negative Log Prob $\downarrow$) |
| :--- | :---: | :---: |
| **Vanilla RNN ($\tanh$)** | Higher (Poorer Performance) | Significantly Higher (Poorer Performance) |
| **Gated Recurrent Unit (GRU)** | **Lowest (Best Performance)** | **Lowest / Comparable** |
| **Long Short-Term Memory (LSTM)** | Comparable to GRU | **Lowest / Comparable** |

*(Note: Lower negative log probability indicates a better, more accurate model).*

#### 4.5.2. Core Takeaways
1. **Gated Models Outperform Vanilla RNNs**: In all sequence tasks, the gated structures (GRU and LSTM) vastly outperform Vanilla RNNs because they successfully solve vanishing gradient issues and retain long-term patterns.
2. **Comparable Performance**: There is **no clear universal winner** between the LSTM and GRU. Their performance benchmarks are extremely close on most NLP datasets.
3. **Parameter Efficiency**: Because the GRU only uses two gates (and lacks a cell state), it requires **fewer parameter matrices** compared to the LSTM. For hidden dimension $d_h$ and input dimension $d$, a GRU has approximately $3 \times (d_h^2 + d_h \cdot d)$ weights, whereas an LSTM has $4 \times (d_h^2 + d_h \cdot d)$ weights. This makes the GRU computationally faster to train and less prone to overfitting on smaller datasets.

## 5: Bidirectional Recurrent Neural Networks (BiRNNs)

### 5.1. Limitations of Unidirectional Processing
Standard Recurrent Neural Networks (including LSTMs and GRUs) discussed in previous sections are **unidirectional**—they process text sequentially from left to right. While effective, this unidirectional flow imposes two critical limitations when applied to complex Natural Language Processing tasks.

#### 5.1.1. Information Decay and Recency Bias
In a unidirectional RNN, the final sentence embedding is represented by the hidden state vector at the very last time step $T$ ($\overrightarrow{h}_T$), which corresponds to processing the final token (or the end-of-sequence token $\langle /s \rangle$). This structural design introduces a severe **recency bias**. 

Because information must be propagated through a chain of recurrent transitions, details from the beginning of the sequence are subjected to continuous transformations and exponential decay. By the time the network reaches the final hidden state $\overrightarrow{h}_T$, the influence of the initial tokens has significantly diminished. This is true even for gated architectures like LSTMs and GRUs; although they contain memory cells and gates to mitigate vanishing gradients, they still suffer from information loss over very long sequences.

Consider this sentence from Barack Obama's Wikipedia page:
> *"As president, Obama's first term actions addressed the 2007 to 2008 financial crisis, and included a major stimulus package to guide the economy in recovering from the Great Recession, a partial extension of George W. Bush's tax cuts, legislation to reform healthcare, a major financial regulation reform bill, and the end of a major US military presence in Iraq."*

In this long sequence, the opening words like *"As president"* are processed at $t=1, 2$. By the time the unidirectional RNN reaches the final period at $t=T$, those crucial starting tokens were processed dozens of steps prior. Consequently, their semantic contribution to the final sentence embedding $\overrightarrow{h}_T$ is heavily diluted.

#### 5.1.2. The Lack of Future Context (Look-Ahead Barrier)
For **sequence labelling** tasks (such as Part-of-Speech tagging or Named Entity Recognition), deciding the correct label for a token at step $t$ often requires understanding both what came before *and* what comes after. 

In a unidirectional RNN, the hidden state at step $t$ ($\overrightarrow{h}_t$ ) is computed strictly as a function of the history up to that point ($x_1, \dots, x_t$). The network has **zero access to future context** ($x_{t+1}, \dots, x_T$). This ignoring of downstream information is highly suboptimal for accurate token classification.

For example, consider the word *"left"* in these two contexts:
1. *"He left the room."* (Verb)
2. *"Turn left at the next light."* (Adverb/Noun)

To correctly tag *"left"* at step $t$, a unidirectional model must rely solely on preceding tokens. However, the true disambiguating context lies in the future tokens (*"the room"* vs. *"at the next"*). A unidirectional network is mathematically blind to these upcoming words at the moment it processes *"left"*.

### 5.2. Architecture of Bidirectional RNNs
Bidirectional Recurrent Neural Networks (BiRNNs) solve both limitations by processing the input sequence in **both directions simultaneously** using two separate, independent hidden recurrent layers:
1. **The Forward RNN ($\overrightarrow{\text{RNN}}$)**: Processes the sequence from left to right (from $t = 1$ to $t = T$).
2. **The Backward RNN ($\overleftarrow{\text{RNN}}$)**: Processes the sequence from right to left (from $t = T$ to $t = 1$).

#### 5.2.1. Mathematical Formulations of Dual Passes
Let $\overrightarrow{x}_1, \overrightarrow{x}_2, \dots, \overrightarrow{x}_T$ represent the sequence of input word embeddings. At each time step $t$, the forward and backward hidden states are computed independently:

**Forward Pass (Left-to-Right)**:

$$\overrightarrow{h}\_{t^{\rightarrow}} = g\left(W_h^{\rightarrow} \overrightarrow{h}\_{{t-1}^{\rightarrow}} + W_x^{\rightarrow} \overrightarrow{x}_t + \overrightarrow{b}\_{h^{\rightarrow}}\right)$$

**Backward Pass (Right-to-Left)**:

$$\overleftarrow{h}\_{t^{\leftarrow}} = g\left(W_h^{\leftarrow} \overleftarrow{h}\_{{t+1}^{\leftarrow}} + W_x^{\leftarrow} \overrightarrow{x}_t + \overrightarrow{b}_{h^{\leftarrow}}\right)$$

Where:
- $W_x^{\rightarrow}, W_x^{\leftarrow}$ are the input projection matrices for the forward and backward passes, respectively.
- $W_h^{\rightarrow}, W_h^{\leftarrow}$ are the recurrent transition matrices.
- $\overrightarrow{b}\_{h^{\rightarrow}}, \overrightarrow{b}\_{h^{\leftarrow}}$ are the bias vectors.
- $\overrightarrow{h}\_{0^{\rightarrow}}$ is the initial forward hidden state, and $\overleftarrow{h}\_{{T+1}^{\leftarrow}}$ is the initial backward hidden state (typically initialized to zero vectors).

- **Math Intuition (The Backward Recurrence)**: Notice the indexing of the recurrent term in the backward pass: $\overleftarrow{h}\_{{t+1}^{\leftarrow}}$. Because the backward RNN starts at the end of the sequence ($t=T$) and moves backward, its "previous state" relative to step $t$ is the future state at step $t+1$. In code, this corresponds to reversing the sequence array before running a standard forward recurrence, and then reversing the output states back to their original order:

  ```python
  # Backward Pass Execution
  backward_sequence = sequence[::-1]
  backward_states = []
  h_backward = h_initial
  for x in backward_sequence:
      h_backward = update_function(x, h_backward, weights_backward)
      backward_states.append(h_backward)
  # Restore original chronological order (t=1 to t=T)
  backward_states = backward_states[::-1]
  ```

### 5.3. Representation Merging via Concatenation
To perform downstream NLP tasks, we must combine the forward context and backward context at each step. We achieve this by **concatenating** the forward and backward hidden vectors. 

Let the concatenation of two vectors $\overrightarrow{u} \in \mathbb{R}^{A}$ and $\overrightarrow{v} \in \mathbb{R}^{B}$ be represented as $\left[ \overrightarrow{u} ; \overrightarrow{v} \right] \in \mathbb{R}^{A+B}$.

#### 5.3.1. Concatenation for Sequence Classification (Sentence Embedding)
To generate a single, comprehensive representation of the entire sentence (sentence embedding) that is balanced and free of recency bias, we concatenate the final states of both passes:
- The final state of the forward RNN is $\overrightarrow{h}\_{T^{\rightarrow}}$, which summarizes the entire sentence from left to right.
- The final state of the backward RNN is $\overleftarrow{h}\_{1^{\leftarrow}}$, which summarizes the entire sentence from right to left.

We concatenate these two vectors to form our final sentence embedding $\overrightarrow{h}_{\text{sentence}}$:

$$\overrightarrow{h}\_{\text{sentence}} = \left[ \overrightarrow{h}\_{T^{\rightarrow}} ; \overleftarrow{h}\_{1^{\leftarrow}} \right]$$

- **Dimensional Verification**: If $\overrightarrow{h}\_{t^{\rightarrow}} \in \mathbb{R}^{d_h}$ and $\overleftarrow{h}\_{t^{\leftarrow}} \in \mathbb{R}^{d_h}$, the sentence embedding has the combined dimension:

  $$\text{Shape}\left(\overrightarrow{h}_{\text{sentence}}\right) = 2d_h \times 1$$

This combined vector $\overrightarrow{h}_{\text{sentence}}$ is then passed to a standard classification layer to compute the sequence label prediction:

$$\overrightarrow{y} = \text{Softmax}\left(W_y \overrightarrow{h}_{\text{sentence}} + \overrightarrow{b}_y\right)$$

#### 5.3.2. Concatenation for Sequence Labelling
For sequence labelling tasks, we compute a merged representation $\overrightarrow{h}_t^{\text{merged}}$ at *every single time step* $t$:

$$\overrightarrow{h}_\{t^{\text{merged}}} = \left[ \overrightarrow{h}\_{t^{\rightarrow}} ; \overleftarrow{h}\_{t^{\leftarrow}} \right]$$

- **Why this solves the Future Context problem**: At step $t$, the merged vector $\overrightarrow{h}\_{t^{\text{merged}}}$ contains:
  1. $\overrightarrow{h}\_{t^{\rightarrow}}$: A representation of all historical tokens from $1$ to $t$.
  2. $\overleftarrow{h}\_{t^{\leftarrow}}$: A representation of all future tokens from $t$ to $T$.

By concatenating these two representations, the network possesses full, symmetrical, global context surrounding the target token at step $t$. This merged vector is then passed to the step's classification layer:

$$\overrightarrow{y}_t = \text{Softmax}\left(W_y \overrightarrow{h}\_{t^{\text{merged}}} + \overrightarrow{b}_y\right)$$

- **Dimensional Verification**: If our forward and backward hidden states are $d_h$-dimensional, the output weight matrix $W_y$ must scale its input dimension accordingly:

  $$\text{Dimension of } W_y = C \times 2d_h$$

  **(where $C$ is the number of target classes, such as the number of Part-of-Speech tags).**

## 6: Hierarchical Recurrent Neural Networks

### 6.1. Motivation for Sub-Word & Character-level Representations
In standard Recurrent Neural Network models (as discussed in Sections 1, 2, and 5), the input at each sequential time step is typically a fixed **word embedding**. This word-level paradigm assumes that each word in our vocabulary is an independent, atomic unit with its own distinct representation in high-dimensional space. 

However, this assumption introduces severe limitations in capturing structural, grammatical, and semantic relationships embedded *within* the spelling of the words themselves. By treating words as atomic units, the model completely discards fine-grained character information.

#### 6.1.1. Morphological Cues and Sub-Word Semantics
In natural language, words frequently share morphological roots, prefixes, and suffixes that convey shared meaning. Capturing these sub-word structures is essential for robust language understanding:

##### 1. Word Prefix Similarities
Consider the words *bidirectional* and *bilingual*. Semantically, their overall dictionary meanings are not close. Consequently, standard word-level models train their corresponding word embeddings to be distant in vector space. 
- **The Sub-Word Link**: Both words share the prefix **"bi-"**, indicating something related to the number *two* (e.g., a bidirectional network processes in two directions; a bilingual person speaks two languages). 
- Other examples include *bipartite* and *bipolarization*. 
- *(Note: There are exceptional cases where prefixes do not match semantics, such as "bison," which stems from Latin meaning "wild ox" rather than representing "two". However, capturing prefixes allows the network to learn strong semantic prior systems).*

##### 2. Suffixes as Part-of-Speech Signals
Sub-word patterns are highly indicative of grammatical roles. In tasks like **Part-of-Speech (POS) Tagging**, analyzing suffixes provides a direct signal for classifying words, especially out-of-vocabulary or rare words:
- **Noun Suffixes**: Words ending in the suffix **"-er"** (e.g., *employer*, *runner*, *worker*) or the suffix **"-ness"** (e.g., *happiness*, *sadness*, *richness*) are highly likely to be classified as nouns.
- **Adjective Suffixes**: Words ending in the suffix **"-ful"** (e.g., *helpful*, *joyful*, *cheerful*) are strongly flagged as adjectives.

To leverage this rich morphological structure and prevent the model from ignoring valuable internal orthographic clues, we need an architecture that integrates character-level patterns with word-level semantics.

### 6.2. Hierarchical RNN Architecture
A **Hierarchical Recurrent Neural Network** resolves these challenges by processing text at two distinct levels of granularity using a nested, dual-layer design: a low-level **Character RNN** nested beneath a high-level **Word RNN**.

This architectural framework was famously detailed in the 2016 paper, *"Multilingual Part-of-Speech Tagging with Bidirectional Long Short-Term Memory Models and Auxiliary Loss"* by Plank et al..

```
                  +-----------------------------------+
                  |      Word-level Sequence RNN       |  <-- Computes context-aware sentence-level outputs
                  +-----------------------------------+
                                    ^
                                    | [Word Representations]
                                    |
                    +-------------------------------+
                    |  Concatenation of Vectors (⊕)  |
                    +-------------------------------+
                                 ^     ^
                    +------------+     +------------+
                    |                               |
          [Word Embeddings]               [Character RNN Output]
                  |                                 |
         +-----------------+              +-------------------+
         | Word Vocabulary |              | Character-level   |  <-- Processes spelling of individual words
         +-----------------+              | Bidirectional RNN |
                                          +-------------------+
```

#### 6.2.1. The Character-Level Bidirectional RNN Layer
For each word in the input sequence, the hierarchical model first processes its constituent characters step-by-step. Let a word $W$ consist of characters $c_1, c_2, \dots, c_M$. To model the spelling context completely, we apply a **Bidirectional Character RNN**:

##### 1. Forward Character Pass
Processes the characters sequentially from left to right, starting with a special start-of-word token ($\langle w \rangle$) and ending with an end-of-word token ($\langle /w \rangle$):

$$\overrightarrow{h}\_{{m}^{\text{char}}} = g\left(W\_{h^{\text{char}}} \overrightarrow{h}\_{{m-1}^{\text{char}}} + W\_{c^{\text{char}}} \overrightarrow{e}(c_m)\right)$$

Where $\overrightarrow{e}(c_m)$ represents the character embedding of character $c_m$. The final hidden state of this pass, $\overrightarrow{h}\_{{M}^{\text{char}}}$, summarizes the word's prefix and sequential spelling from the beginning.

##### 2. Backward Character Pass
Simultaneously processes the characters in the opposite direction, from the end-of-word to the start-of-word:

$$\overleftarrow{h}\_{{m}^{\text{char}}} = g\left(U\_{h^{\text{char}}} \overleftarrow{h}\_{{m+1}^{\text{char}}} + U\_{c^{\text{char}}} \overrightarrow{e}(c_m)\right)$$

The final hidden state of this backward pass, $\overleftarrow{h}\_{{1}^{\text{char}}}$, captures spelling features from the end of the word, which is especially powerful for capturing suffixes like *"-ness"*, *"-er"*, or *"-ful"*.

### 6.3. Information Fusion Paradigm
Once both character-level passes are complete, the character hidden states are fused with the traditional word embedding to construct a hybrid, multi-layered representation of the word.

#### 6.3.1. Vector Concatenation Formula
Let $\overrightarrow{w} \in \mathbb{R}^{d_{\text{word}}}$ represent the standard word embedding looked up from the token vocabulary. The complete representation of the word, $\overrightarrow{x}^{\text{hybrid}} \in \mathbb{R}^{d_{\text{word}} + 2d_{\text{char}}}$, is computed by concatenating the word embedding with the final hidden states of both character-level RNN passes:

$$\overrightarrow{x}^{\text{hybrid}} = \overrightarrow{w} \oplus \overrightarrow{h}\_{{M}^{\text{char}}} \oplus \overleftarrow{h}\_{{1}^{\text{char}}}$$

Where:
- $\oplus$ represents the vector concatenation operator.
- $\overrightarrow{h}\_{{M}^{\text{char}}}$ is the final hidden state of the forward character pass (located at the end of the word).
- $\overleftarrow{h}\_{{1}^{\text{char}}}$ is the final hidden state of the backward character pass (located at the beginning of the word).

#### 6.3.2. Processing at the Word-Level Sequence Layer
This hybrid vector $\overrightarrow{x}^{\text{hybrid}}$ is subsequently fed as the input at time step $t$ into the high-level **Word-level RNN** (which is typically a bidirectional LSTM). 

This high-level network processes the sequential words of the sentence (e.g., *"the cat sat on the mat"*). The outputs are then mapped directly to a classification layer (such as a Softmax classifier) to yield the final probability distribution over Part-of-Speech tags:

$$\overrightarrow{y}_t = \text{Softmax}\left(W_y \overrightarrow{h}_t^{\text{word}} + \overrightarrow{b}_y\right)$$

Through this hierarchical combination, the final classification layer makes its POS-tag prediction using both broad sequential word context and local sub-word spelling features, resulting in a significantly more robust and accurate NLP tagger.

## 7: Recurrent Neural Networks in Python (PyTorch Implementation)

### 7.1. PyTorch RNN Class (`torch.nn.RNN`) Deep Dive
To transition from mathematical formulations and hand-written calculations to active code, we utilize the **PyTorch library**, specifically the `torch.nn.RNN` module. PyTorch abstracts the complex loop and parameter-sharing architecture of RNNs, allowing us to build and train sequential models efficiently.

#### 7.1.1. Under-the-Hood Mathematical Formulation
When PyTorch processes an input sequence, the under-the-hood equation evaluated for each element at time step $t$ is defined as:

$$\overrightarrow{h}_t = \tanh\left(\overrightarrow{x}_t W_{ih}^T + \overrightarrow{b}\_{ih} + \overrightarrow{h}\_{t-1} W_{hh}^T + \overrightarrow{b}\_{hh}\right)$$

Where:
- $\overrightarrow{x}_t$ is the input vector at time step $t$.
- $\overrightarrow{h}_{t-1}$ is the hidden state vector from the previous time step $t-1$.
- $\overrightarrow{h}_t$ is the updated hidden state vector at the current step $t$.
- $W_{ih}$ and $W_{hh}$ are the input-to-hidden and hidden-to-hidden weight matrices, respectively.
- $\overrightarrow{b}\_{ih}$ and $\overrightarrow{b}\_{hh}$ are their corresponding bias vectors.

**(Note: PyTorch uses transposed weight matrices $W_{ih}^T$ and $W_{hh}^T$ because it operates on inputs represented as row vectors rather than column vectors. Additionally, you can specify `nonlinearity='relu'` to substitute the $\tanh$ activation with the $\text{ReLU}$ function, which matches our toy calculations).**

#### 7.1.2. Key Parameters of the `torch.nn.RNN` Module
To instantiate an RNN layer in PyTorch, we must specify key dimensions and architectural settings:
1. **`input_size`**: The number of expected features in the input vector $\overrightarrow{x}_t$ (e.g., the dimensionality of our word embedding, $d$).
2. **`hidden_size`**: The number of features in the hidden state vector $\overrightarrow{h}_t$ (the representation space, $d_h$).
3. **`num_layers`**: The number of recurrent layers stacked on top of each other (defaults to $1$).
4. **`nonlinearity`**: The activation function $g$ to apply, which can be set to either `'tanh'` (default) or `'relu'`.
5. **`bias`**: A boolean flag (`True` or `False`) to determine whether bias vectors $\overrightarrow{b}\_{ih}$ and $\overrightarrow{b}\_{hh}$ should be added.

### 7.2. Implementing the Sentence Embedding Example
To solidify our understanding of PyTorch state management, we implement the sequential `"hello"` trace we solved manually in Section 1.4.

#### 7.2.1. Defining Helper Functions
We define two utility functions to inspect our neural network's parameter footprint and weight configurations:

1. **Parameter Counting (`count_parameters`)**:
This function calculates the total number of trainable (active gradient) parameters in our model by summing the element count of each tensor:
```python
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
```

2. **Parameter Printing (`print_parameters`)**:
This function loops over our model's named parameter tensors and prints their labels, active data values, and associated gradients:
```python
def print_parameters(model):
    for name, param in model.named_parameters():
        print(f"Name: {name}")
        print(f"Data: {param.data}")
        print(f"Grad: {param.grad}")
```

#### 7.2.2. Instantiating the Toy RNN
Using the parameters from our standard toy example ($d = 3$ and $d_h = 1$), we instantiate the model without bias vectors and with a ReLU activation function:
```python
import torch
import torch.nn as nn

# Initialize our toy model
rnn = nn.RNN(input_size=3, hidden_size=1, nonlinearity='relu', bias=False, num_layers=1)
```

If we count the parameters of this model using `count_parameters(rnn)`, PyTorch returns **$4$**.

##### Intuition for the Parameter Count
Since `bias=False`, the only trainable parameters in our model are the two weight matrices:
1. **`weight_ih_l0` (Input-to-Hidden)**: Projects the 3D input vector $\overrightarrow{x}_t \in \mathbb{R}^{3 \times 1}$ to a 1D hidden space. It has shape $(1, 3)$, contributing **$3$ parameters**.
2. **`weight_hh_l0` (Hidden-to-Hidden)**: Transitions the 1D hidden state $\overrightarrow{h}_{t-1} \in \mathbb{R}^{1 \times 1}$ to the next 1D hidden state. It has shape $(1, 1)$, contributing **$1$ parameter**.

$$\text{Total Parameters} = 3 + 1 = \mathbf{4}$$

#### 7.2.3. Loading Our Manual Weights
To mirror our analytical calculations, we manually copy the values of $W_x$ and $W_h$ into our PyTorch model:
```python
# Set weight matrices to match our manual trace
with torch.no_grad():
    rnn.weight_ih_l0.copy_(torch.tensor([[1.0, 5.0, 3.0]]))
    rnn.weight_hh_l0.copy_(torch.tensor([[7.0]]))
```

#### 7.2.4. Sequential Input Feed & Verification
Following NLP conventions, we structure our input sequence tensors to account for batch size and sequence length. In PyTorch, the standard input shape for RNNs is:
$$\text{Shape} = (\text{Sequence Length}, \text{Batch Size}, \text{Input Size})$$

Since we are processing a single sequence (batch size = $1$), we define our token embedding vectors as follows:
```python
# Embedding vectors for start token, word, and end token
x1 = torch.tensor([[[3.0, 2.0, 1.0]]])  # emb(<s>)
x2 = torch.tensor([[[1.0, 1.0, 3.0]]])  # emb("hello")
x3 = torch.tensor([[[2.0, 1.0, 1.0]]])  # emb(</s>)

# Initial hidden state h0
h0 = torch.tensor([[[1.0]]])
```

We now feed these inputs into the RNN step-by-step, passing the resulting hidden state forward to verify our hand-written derivations:

```python
# Step 1: Process start-of-sequence token <s>
out1, h1 = rnn(x1, h0)
print(f"h1 Output: {h1.item()}")  # Expected: 23.0

# Step 2: Process word token "hello"
out2, h2 = rnn(x2, h1)
print(f"h2 Output: {h2.item()}")  # Expected: 176.0

# Step 3: Process end-of-sequence token </s>
out3, h3 = rnn(x3, h2)
print(f"h3 Output: {h3.item()}")  # Expected: 1242.0
```

The calculated hidden states perfectly match our sequential trace:
- $\overrightarrow{h}_1 = [23.0]$
- $\overrightarrow{h}_2 = [176.0]$
- $\overrightarrow{h}_3 = [1242.0]$

This confirms that PyTorch's forward pass implements the exact recurrent linear algebra we calculated analytically!

### 7.3. PyTorch LSTM Class (`torch.nn.LSTM`) Deep Dive
To implement a Long Short-Term Memory network, PyTorch provides the `torch.nn.LSTM` class. While the constructor arguments (such as `input_size` and `hidden_size`) are identical to those of the vanilla RNN, the underlying LSTM cell scales differently in complexity and parameter count due to its gating architecture.

#### 7.3.1. Instantiating and Comparing Parameter Footprints
We initialize an LSTM model with the same dimensions as our toy RNN to compare their parameter sizes directly:
```python
# Initialize an LSTM with matching dimensions
lstm = nn.LSTM(input_size=3, hidden_size=1, bias=False, num_layers=1)
```

Running `count_parameters(lstm)` returns **$16$** parameters, whereas the vanilla RNN only had **$4$**.

##### Why is the LSTM Parameter Count 4x Larger?
As we discussed in Section 4, the LSTM has **four gating pathways** (Forget, Input, Candidate, Output). Each path requires its own set of input projection and recurrent transition weight matrices:

$$
\begin{alignat*}{4}
&&\text{Parameters per Gate} &= (\text{Input Weight Matrix}) + (\text{Recurrent Weight Matrix}) && \\
&&&= (d_h \times d) + (d_h \times d_h) && \\
&&&= (1 \times 3) + (1 \times 1) && \\
&&&= 3 + 1 = 4 && \\
&&\text{Total Parameters} &= 4 \text{ Gates} \times 4 \text{ Parameters/Gate} = \mathbf{16} && \text{LSTM parameters}
\end{alignat*}
$$

This direct comparison highlights that the LSTM's superior performance and long-term memory capacity come at the cost of a **four-times larger memory and parameter footprint**!

### 7.4. Understanding PyTorch's NN Building Paradigm
For a computer scientist entering Deep Learning, structuring a neural network in PyTorch follows a clean, object-oriented design pattern. To build a custom sequential classifier, you construct a class inheriting from `torch.nn.Module`.

#### 7.4.1. The Standard Class Template
A complete neural network class is structured with two essential methods:

1. **`__init__(self, ...)` (The Layer Constructor)**:
   In this block, you define the network's layers, modules, and parameters (e.g., embedding tables, RNN layers, and linear projection weights). This allocates the trainable weight tensors and initializes their configurations.
2. **`forward(self, x, ...)` (The Data Flow Block)**:
   In this block, you define the sequence of calculations that convert an incoming batch of inputs `x` into output predictions. PyTorch automatically keeps track of these operations on its **autograd graph**, enabling seamless derivative calculation during backpropagation.

```python
class CustomRNNClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super(CustomRNNClassifier, self).__init__()
        # 1. Embedding Layer: Map word indices to dense vectors
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # 2. Recurrent Layer: Process word vector sequences
        self.rnn = nn.RNN(input_size=embedding_dim, hidden_size=hidden_dim, num_layers=1, bias=True)
        
        # 3. Output Layer: Project final hidden state to label classes
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, text, h0=None):
        # text shape: (seq_len, batch_size)
        embedded = self.embedding(text)  # Shape: (seq_len, batch_size, embedding_dim)
        
        # Process the sequence through our RNN
        output, hn = self.rnn(embedded, h0)
        # hn shape: (1, batch_size, hidden_dim) - the final sentence embedding
        
        # Project final step's hidden state to classification labels
        predictions = self.fc(hn.squeeze(0))  # Shape: (batch_size, output_dim)
        return predictions
```

Through this elegant paradigm, PyTorch manages the underlying linear algebra and backpropagation routines under-the-hood, letting you focus on the logical flow of natural language features!
