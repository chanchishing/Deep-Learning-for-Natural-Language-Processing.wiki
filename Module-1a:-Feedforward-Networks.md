# Module 1a: Feedforward Networks

## 1. The Perceptron

### 1.1 Biological Inspiration vs. Artificial Realities

#### 1.1.1 Biological Terminology
In discussions about artificial neural networks, analogies are frequently drawn to the **human brain**, which functions as the biological inspiration for these models. In biological systems, the nervous system contains on average **86 billion neurons**. To understand the origins of neural network terminology, several key biological components are defined:
* **Neurons**: Biological information messengers that transmit data using **electrical and chemical signals** between various regions of the brain, the spinal cord, and the rest of the body.
* **Synapses (Synaptic Connections)**: Specialized junctions through which neurons communicate. A single biological neuron can possess anywhere from a **few connections to hundreds of thousands of synaptic connections**.
* **Electrical Signals**: The action potentials sent out by neurons to propagate messages through the nervous system.
* **Axons**: Thin, specialized fibers that extend from a neuron and act as cables, connecting neurons together to make communication possible.

#### 1.1.2 The Artificial Departure
Despite using biological terminology, it is critical to emphasize that **artificial neural networks (ANNs)** do not look or function like their biological counterparts. Artificial neurons are **mathematical abstractions**. They lack the chemical complexity, metabolic constraints, and temporal-spiking dynamics of biological cells. They are simplified, deterministic computational units designed to learn mathematical mapping functions rather than replicate organic intelligence.

### 1.2 Introduction to Neural Networks in Deep Learning

#### 1.2.1 Core Tasks
In the context of modern machine learning and deep learning, neural networks are flexible frameworks applied to two fundamental categories of tasks:
* **Classification**: Predicting discrete, categorical class labels for multidimensional data points.
* **Regression**: Predicting continuous numerical values.

#### 1.2.2 The Feature Engineering Advantage
Traditional machine learning algorithms—such as **Naive Bayes** or **Logistic Regression**—rely heavily on human-designed representations. They require **manual feature engineering**, meaning practitioners must spend significant time and domain expertise determining which specific attributes, n-grams, or properties of the raw data are important for a task.

In contrast, **deep learning neural networks eliminate the need for manual feature engineering**. During the iterative process of **training**, the network automatically learns which parts and features of the raw input data are important for making accurate predictions. By extracting representation layers autonomously, neural networks save significant engineering time and often discover complex, highly predictive features that a human expert might overlook.

#### 1.2.3 Applications of Deep Learning in NLP
Neural networks play a vital and dominant role in almost all contemporary **Natural Language Processing (NLP)** pipelines. These applications can be organized into three structural tasks:

##### 1.2.3.1 Sequence-Level Tasks
These tasks require processing an entire text sequence to assign a single global label:
* **Sentiment Analysis**: Determining whether a text segment (e.g., a review or tweet) expresses a positive, negative, or neutral sentiment.
* **Natural Language Inference (NLI)**: Determining the logical relationship (entailment, contradiction, or neutral) between a premise sentence and a hypothesis sentence.

##### 1.2.3.2 Sequence Labeling Tasks
These tasks require assigning a classification label to every individual token within a sequence:
* **Part-of-Speech (POS) Tagging**: Labeling each word with its corresponding grammatical category (noun, verb, adjective, etc.).
* **Named Entity Recognition (NER)**: Identifying and classifying key entities (such as people, organizations, and locations) within text.

##### 1.2.3.3 Sequence Generation Tasks
These tasks involve generating a sequence of text based on an input:
* **Machine Translation**: Translating a sequence of text from a source language to a target language.
* **Language Modeling**: Predicting the next word in a sequence given its history. This has become the standard foundational **pre-training task** for modern large language models.

##### 1.2.3.4 Low-Resource NLP Exception
While deep learning models are incredibly powerful, there is a key exception where non-neural methods remain highly competitive: **low-resource languages**. In scenarios where there are very small amounts of training data, training deep neural networks can be highly unstable and prone to severe overfitting. For these low-resource languages, traditional statistical machine learning techniques remain valuable and robust alternatives.

### 1.3 The Perceptron Model and Mathematical Formulation

#### 1.3.1 Definition
The **perceptron** is the absolute fundamental building block of artificial neural networks, representing a **single artificial neuron**. Mathematically, it operates as a **linear classifier with a binary output**. Structurally, it is highly similar to a linear regression model but incorporates a step activation function to map inputs to binary categories.

#### 1.3.2 The Pre-Activation Equation
To compute the perceptron's output, we assume our input is an $n$-dimensional vector $\overrightarrow{x}$ consisting of $n$ individual real numbers:

$$\overrightarrow{x} = \begin{bmatrix} x_1 \\
                                       x_2 \\
                                       \dots \\
                                       x_n 
                        \end{bmatrix}$$

Each input dimension $x_i$ is connected to the neuron by an individual weight $w_i$, representing the strength of that connection. Collectively, these weights form a weight vector $\overrightarrow{w}$ of dimension $n$. The neuron also possesses a scalar **bias term** $b$, which shifts the decision boundary away from the origin. 

The **pre-activation value** $Z$ represents the weighted sum of the inputs plus the bias term. It is formulated mathematically as:

$$Z = b + \sum\limits_{i=1}^{n} w_i x_i$$

Using linear algebra, this can be written compactly as the dot product between the weight vector and the input vector, plus the bias:

$$Z = \overrightarrow{w} \cdot \overrightarrow{x} + b$$

* **Geometric Intuition**: Geometrically, the equation $Z = \overrightarrow{w} \cdot \overrightarrow{x} + b = 0$ defines an $(n-1)$-dimensional **hyperplane** (a flat decision boundary, such as a straight line in 2D or a plane in 3D) that splits the input space into two halves. The weight vector $\overrightarrow{w}$ is perpendicular to this hyperplane, determining its orientation, while the bias $b$ determines the perpendicular distance of the hyperplane from the origin.

#### 1.3.3 Step Activation Function
To produce a binary output, the real-valued pre-activation $Z$ is passed through a **step activation function** (threshold gating mechanism). The final binary prediction $Y \in \{0, 1\}$ is defined as:

$$
Y = \begin{cases} 1 & \text{if } Z > 0 \\
                  \\
                  0 & \text{if } Z \le 0 
\end{cases}
$$

The perceptron predicts class $1$ if the input vector lies on one side of the hyperplane ($Z > 0$) and class $0$ if it lies on the other side or directly on the boundary ($Z \le 0$).

### 1.4 Hands-on Pre-activation Calculation

#### 1.4.1 Step-by-Step Worked Numerical Example
Let us trace the computational flow of a 5-dimensional perceptron.

**Given Model Parameters**:

* Weight Vector: 

$$\overrightarrow{w} = \begin{bmatrix} 
                      0.1 \\
                      0.5 \\
                      1.4 \\
                      0.3 \\
                     -0.2 
                      \end{bmatrix}
$$ 

* Scalar Bias: $b = 1.0$

**Given Input Vector**:

* 

$$\overrightarrow{x} = \begin{bmatrix} 0.1 \\
                                       -0.1 \\
                                        0.2 \\
                                        1.5 \\
                                        1.0 
                        \end{bmatrix}
$$ 

To find the final binary output $Y$, we calculate the pre-activation $Z$ using the standard multi-line LaTeX alignment format:

$$\begin{alignat*}{4}
&& Z &= b + \sum\limits_{i=1}^{5} w_i x_i && \text{Definition of Perceptron pre-activation} \\
&& &= 1.0 + \left( w_1 x_1 + w_2 x_2 + w_3 x_3 + w_4 x_4 + w_5 x_5 \right) && \text{Expand summation over 5 dimensions} \\
&& &= 1.0 + \left( 0.1 \cdot 0.1 + 0.5 \cdot (-0.1) + 1.4 \cdot 0.2 + 0.3 \cdot 1.5 + (-0.2) \cdot 1.0 \right) && \text{Substitute given parameter and input values} \\
&& &= 1.0 + \left( 0.01 - 0.05 + 0.28 + 0.45 - 0.20 \right) && \text{Compute scalar products for each dimension} \\
&& &= 1.0 + 0.49 && \text{Sum the computed product terms} \\
&& &= 1.49 && \text{Add bias term to obtain the pre-activation value}
\end{alignat*}$$

Now, we apply the threshold step activation function to determine the binary classification:

$$\begin{alignat*}{4}
&& Y &= \begin{cases} 1 & \text{if } Z > 0 \\
                      \\
                      0 & \text{if } Z \le 0 
        \end{cases} && \text{Apply step activation function gating} \\
&& &= 1 && \because Z = 1.49 > 0
\end{alignat*}$$

Since the pre-activation value $Z = 1.49$ is strictly greater than zero, the perceptron classifies this 5-dimensional input vector into **class 1**.

## 2. The XOR Problem and Linear Non-Separability

### 2.1 Boolean Logical Functions as Perceptrons

#### 2.1.1 The AND Operator

##### 2.1.1.1 Mathematical Formulation
To implement the boolean **AND** operator as a perceptron, we assume two binary inputs $x_1, x_2 \in \{0, 1\}$. The AND function outputs $Y = 1$ if and only if both inputs are $1$, and $Y = 0$ otherwise. Using the step activation function of the perceptron ($Y = 1$ if $Z > 0$ and $Y = 0$ if $Z \le 0$), we can formulate a system of four linear inequalities based on the truth table:
* For $(x_1=0, x_2=0)$: The desired output is $Y=0 \implies Z = w_1(0) + w_2(0) + b \le 0 \implies b \le 0$.
* For $(x_1=1, x_2=0)$: The desired output is $Y=0 \implies Z = w_1(1) + w_2(0) + b \le 0 \implies w_1 + b \le 0$.
* For $(x_1=0, x_2=1)$: The desired output is $Y=0 \implies Z = w_1(0) + w_2(1) + b \le 0 \implies w_2 + b \le 0$.
* For $(x_1=1, x_2=1)$: The desired output is $Y=1 \implies Z = w_1(1) + w_2(1) + b > 0 \implies w_1 + w_2 + b > 0$.

##### 2.1.1.2 Geometric Parameter Solution
The system of four inequalities has multiple possible parameter solutions. One valid combination of weights and bias is:
$$w_1 = 1, \quad w_2 = 1, \quad b = -1.0$$

We can verify this solution mathematically:
* For $(0,0)$: $Z = (1)(0) + (1)(0) - 1.0 = -1.0 \le 0 \implies Y = 0$ (Correct)
* For $(1,0)$: $Z = (1)(1) + (1)(0) - 1.0 = 0.0 \le 0 \implies Y = 0$ (Correct)
* For $(0,1)$: $Z = (1)(0) + (1)(1) - 1.0 = 0.0 \le 0 \implies Y = 0$ (Correct)
* For $(1,1)$: $Z = (1)(1) + (1)(1) - 1.0 = 1.0 > 0 \implies Y = 1$ (Correct)

Another valid solution is $w_1 = 1, w_2 = 1, b = -1.5$, which results in $Z = -1.5 \le 0$ for $(0,0)$, $Z = -0.5 \le 0$ for $(1,0)$ and $(0,1)$, and $Z = 0.5 > 0$ for $(1,1)$. Because there are infinite valid boundaries that can separate these classes, there are infinitely many perceptrons that implement the AND function.

#### 2.1.2 The OR Operator

##### 2.1.2.1 Mathematical Formulation
To implement the boolean **OR** operator, we use the same two binary inputs $x_1, x_2 \in \{0, 1\}$. The OR function outputs $Y = 1$ if at least one input is $1$, and $Y = 0$ only if both inputs are $0$. This results in the following system of linear inequalities:
* For $(x_1=0, x_2=0)$: The desired output is $Y=0 \implies Z = b \le 0$.
* For $(x_1=1, x_2=0)$: The desired output is $Y=1 \implies Z = w_1 + b > 0$.
* For $(x_1=0, x_2=1)$: The desired output is $Y=1 \implies Z = w_2 + b > 0$.
* For $(x_1=1, x_2=1)$: The desired output is $Y=1 \implies Z = w_1 + w_2 + b > 0$.

##### 2.1.2.2 Geometric Parameter Solution
A valid parameter solution for logical OR is:
$$w_1 = 1, \quad w_2 = 1, \quad b = 0$$

Verifying this solution:
* For $(0,0)$: $Z = (1)(0) + (1)(0) + 0 = 0 \le 0 \implies Y = 0$ (Correct)
* For $(1,0)$: $Z = (1)(1) + (1)(0) + 0 = 1 > 0 \implies Y = 1$ (Correct)
* For $(0,1)$: $Z = (1)(0) + (1)(1) + 0 = 1 > 0 \implies Y = 1$ (Correct)
* For $(1,1)$: $Z = (1)(1) + (1)(1) + 0 = 2 > 0 \implies Y = 1$ (Correct)

Just like the AND operator, there are infinitely many valid perceptron solutions for the OR operator.

### 2.2 The XOR (Exclusive OR) Problem

#### 2.2.1 XOR Truth Table
The **XOR (Exclusive OR)** logical operator is a binary boolean function with two inputs $x_1, x_2 \in \{0, 1\}$. Unlike AND and OR, the XOR function outputs $1$ if and only if exactly one of the inputs is $1$, and outputs $0$ if both inputs are identical (either both $0$ or both $1$). 

Its truth table is formulated as:
| Input $x_1$ | Input $x_2$ | XOR Output $Y$ |
| :---: | :---: | :---: |
| 0 | 0 | 0 |
| 1 | 0 | 1 |
| 0 | 1 | 1 |
| 1 | 1 | 0 |

#### 2.2.2 The Concept of Linear Separability

##### 2.2.2.1 Geometric Visualization
To understand why a perceptron can easily solve AND and OR but fails on XOR, we visualize their inputs as coordinates on a 2D Cartesian plane. The inputs $(0,0), (1,0), (0,1), (1,1)$ form the four vertices of a unit square:
* **AND Boundary**: On this grid, only the point $(1,1)$ is a positive class. The other three points are negative classes. It is geometrically trivial to draw a straight line (a 1D hyperplane in 2D space) that isolates $(1,1)$ on one side and leaves $(0,0), (1,0), (0,1)$ on the other.
* **OR Boundary**: On this grid, $(0,0)$ is the only negative class while $(1,0), (0,1), (1,1)$ are positive classes. Again, we can easily draw a straight line that isolates $(0,0)$ from the other three points.
* **XOR Boundary**: For XOR, the diagonal vertices $(0,0)$ and $(1,1)$ belong to the negative class, while the opposite diagonal vertices $(1,0)$ and $(0,1)$ belong to the positive class. If you attempt to draw a single straight line to divide the positive and negative coordinates, you will find it is **physically impossible**. Any single straight line will group at least one mismatched pair together. This demonstrates that the XOR function is **not linearly separable**.

##### 2.2.2.2 Proof of Linear Non-Separability for XOR
To prove this mathematically, we set up the system of four inequalities for XOR and demonstrate that no real parameters can satisfy them simultaneously. 

Let us assume there exists some perceptron with weight vector 

$$\overrightarrow{w} = \begin{bmatrix} w_1 \\
                                       w_2 
                       \end{bmatrix}$$ 

and bias $b$ that correctly represents XOR:

1. For $(0,0) \rightarrow Y=0 \implies b \le 0$
2. For $(1,0) \rightarrow Y=1 \implies w_1 + b > 0$
3. For $(0,1) \rightarrow Y=1 \implies w_2 + b > 0$
4. For $(1,1) \rightarrow Y=0 \implies w_1 + w_2 + b \le 0$

Now, we prove this contradiction using a multi-line mathematical derivation:

$$\begin{alignat*}{4}
&& (w_1 + b) + (w_2 + b) &> 0 + 0 && \text{Sum the second and third inequalities (both are strictly positive)} \\
&& w_1 + w_2 + 2b &> 0 && \text{Simplify the left-hand side by grouping terms} \\
&& w_1 + w_2 + b + b &> 0 && \text{Decompose } 2b \text{ into } b + b \\
&& (w_1 + w_2 + b) + b &> 0 && \text{Regroup to isolate the left-hand side of inequality 4} \\
&& \text{However, we know that: } w_1 + w_2 + b &\le 0 && \text{By the fourth inequality (XOR output of 0 for input (1,1))} \\
&& \text{And we know that: } b &\le 0 && \text{By the first inequality (XOR output of 0 for input (0,0))} \\
&& (w_1 + w_2 + b) + b &\le 0 + 0 && \text{Sum the two non-positive inequalities} \\
&& (w_1 + w_2 + b) + b &\le 0 && \text{Simplify to yield a non-positive upper bound}
\end{alignat*}$$

The derivation yields a direct algebraic contradiction:
$$(w_1 + w_2 + b) + b > 0 \quad \text{and} \quad (w_1 + w_2 + b) + b \le 0$$

Since a quantity cannot be both strictly positive and non-positive at the same time, our assumption is false. Therefore, **no valid parameters exist**, and a single perceptron is mathematically incapable of representing the XOR function.

### 2.3 Practical Significance in NLP and Deep Learning

#### 2.3.1 The Structural Solution
The linear limitation of the single-layer perceptron was a historic roadblock that slowed down artificial intelligence research for years. The elegant structural solution is to **transition from a single neuron to multi-layered networks** (Feedforward Networks or Multilayer Perceptrons). By stacking layers and passing outputs through **non-linear activation functions**, we can warp and project the input space into higher dimensions where non-separable problems like XOR become linearly separable. 

#### 2.3.2 Debugging Insight
In modern NLP and deep learning development, understanding the XOR problem is not just of historical interest; it is a critical **debugging insight**. When designing and implementing custom neural network layers or sequence models, you may accidentally write sub-optimal architectures—such as stripping away activation functions or using a single linear projection without hidden dimensions. In doing so, you collapse your deep model back into a simple linear classifier, rendering it incapable of learning basic XOR-like logical sub-tasks embedded in human language (e.g., handling double negatives, contrasting concessive clauses, or combining conflicting sentiment cues). Recognizing this limitation ensures you design architectures with sufficient depth and non-linearity.

## 3. Feedforward Networks and Non-linear Activation Functions

### 3.1 Feedforward Neural Networks Architecture

#### 3.1.1 Multi-Layer Perceptrons (MLPs)
To overcome the structural limitations of single-layer perceptrons, multiple artificial neurons are organized and stacked into sequential layers to form a **feedforward neural network**, also commonly referred to as a **Multi-Layer Perceptron (MLP)**. In this architecture, information flows strictly in one direction—forward—from the input layer, through one or more intermediate layers (known as hidden layers), to the final output layer. There are no feedback loops or cycles in a feedforward network.

#### 3.1.2 Layer Counting Conventions
When describing the size or depth of a feedforward neural network, there is a common ambiguity in structural nomenclature across literature and practitioners:
* **Convention A (Counting Hidden Layers Only)**: Some practitioners define the network's depth solely by counting the number of hidden layers. Under this convention, a network with one hidden layer and one output layer is referred to as a **one-layer network**.
* **Convention B (Including the Output Layer)**: Other practitioners count both the hidden layers and the final output layer. Under this convention, the same network is referred to as a **two-layer network**. 

To avoid confusion, it is best to explicitly specify the number of hidden layers and output layers rather than relying on a single depth integer. Note that the **input layer** is never counted toward the network's layer depth, as it merely represents the raw input features and contains no trainable parameters or computations.

#### 3.1.3 Overcoming XOR
A single-layer perceptron can only define linear decision boundaries (straight lines in 2D space, planes in 3D, and hyperplanes in higher dimensions). As demonstrated in Section 2, this makes a single neuron incapable of solving non-linearly separable problems like the XOR function. 

Multi-Layer Perceptrons overcome this limitation by introducing intermediate layers of computation. Stacking layers allows the network to perform successive mathematical transformations on the input space. By applying non-linear activation functions to the outputs of these hidden layers, the network is capable of warping and bending the input space into a new coordinate system where the classes become linearly separable. This allows MLPs to represent highly complex, non-linear decision boundaries, including the XOR function.

### 3.2 Non-linear Activation Functions

To enable a multi-layer network to learn non-linear relationships, we must apply a **non-linear activation function** (often denoted as $f$ or $a$) to the pre-activation outputs of each hidden layer. Without these non-linearities, a multi-layer network collapses mathematically into a single-layer linear model. 

* **The Mathematical Intuition of Non-Linear Collapsing**: If we stack multiple linear layers without non-linear activations, the output of the first layer is $\overrightarrow{h_1} = W_1 \overrightarrow{x} + \overrightarrow{b_1}$, and the output of the second layer is $\overrightarrow{y} = W_2 \overrightarrow{h_1} + \overrightarrow{b_2}$. Substituting the first equation into the second yields:
  
$$\begin{alignat*}{4}
  &&\overrightarrow{y} &= W_2 \left( W_1 \overrightarrow{x} + \overrightarrow{b_1} \right) + \overrightarrow{b_2} && \text{Substitute } \overrightarrow{h_1} \text{ into the output equation} \\
  && &= \left( W_2 W_1 \right) \overrightarrow{x} + \left( W_2 \overrightarrow{b_1} + \overrightarrow{b_2} \right) && \text{Distribute weight matrix } W_2 \\
  && &= W_{\text{collapsed}} \overrightarrow{x} + \overrightarrow{b}_{\text{collapsed}} && \text{Define new collapsed parameters } W_{\text{collapsed}} = W_2 W_1 \text{ and } \overrightarrow{b}_{\text{collapsed}} = W_2 \overrightarrow{b_1} + \overrightarrow{b_2}
\end{alignat*}$$
  
  Since the product of two matrices is simply another matrix ($W_{\text{collapsed}}$), this multi-layer network is mathematically equivalent to a single linear layer. Non-linear activation functions prevent this collapsing, allowing each layer to build increasingly abstract and complex representations of the data.

#### 3.2.1 The Sigmoid Function

##### 3.2.1.1 Mathematical Formula
The **Sigmoid function** (specifically, the logistic sigmoid) maps any real-valued input $z$ to a smooth, S-shaped curve restricted to the range $(0, 1)$:

$$\text{sigmoid}(z) = \dfrac{1}{1 + e^{-z}}$$

* **Geometric Intuition**: As $z$ becomes highly positive ($z \to \infty$), the term $e^{-z}$ approaches $0$, causing the denominator to approach $1$, which squashes the output toward $1$. Conversely, as $z$ becomes highly negative ($z \to -\infty$), $e^{-z}$ grows exponentially large, driving the fraction toward $0$. When $z = 0$, the output is exactly $\dfrac{1}{1+1} = 0.5$. Because its output is bounded between $0$ and $1$, the sigmoid function is highly intuitive for representing probabilities.

##### 3.2.1.2 Placement
Due to its probability-friendly mapping, the sigmoid function is widely used in the **output layer** for **binary classification tasks**, where the network needs to output a single probability $P(Y=1 | \overrightarrow{x})$. However, the sigmoid function is rarely used in hidden layers. This is because of the **vanishing gradient problem**: when the pre-activation $z$ is very large or very small, the curve becomes extremely flat (saturates), making its derivative (gradient) approach zero. During backpropagation, this near-zero gradient halts weight updates and severely slows down or stops training.

#### 3.2.2 The Hyperbolic Tangent ($\tanh$) Function

##### 3.2.2.1 Mathematical Formula
The **Hyperbolic Tangent ($\tanh$) function** is a mathematically shifted and scaled version of the sigmoid function that maps real numbers to the range $(-1, 1)$:

$$\tanh(z) = \dfrac{e^z - e^{-z}}{e^z + e^{-z}}$$

* **Geometric Intuition**: Unlike the sigmoid function, which is centered at $0.5$, the $\tanh$ function is **zero-centered** (meaning $\tanh(0) = 0$). For negative inputs, it maps to negative values; for positive inputs, it maps to positive values. This zero-centered property is beneficial for optimization because it keeps the active outputs of the neurons centered around zero on average, which helps stabilize and speed up gradient updates.

##### 3.2.2.2 Placement
In practice, the $\tanh$ function generally yields **superior training performance** compared to the sigmoid function when used as an activation function in **hidden layers**. However, the $\tanh$ function **cannot be used in output layers** where the target represents a probability. Because probabilities must strictly reside in the range $[0, 1]$, the negative outputs of $\tanh$ (spanning down to $-1$) would violate the fundamental mathematical axioms of probability.

#### 3.2.3 The Rectified Linear Unit (ReLU) Function

##### 3.2.3.1 Mathematical Formula
The **Rectified Linear Unit (ReLU)** is a piecewise linear activation function that outputs the input directly if it is positive; otherwise, it outputs zero:

$$\text{ReLU}(z) = \max(0, z)$$

* **Geometric Intuition**: Geometrically, the ReLU function acts as an ON/OFF threshold gate. If the pre-activation $z$ is positive, ReLU behaves as the identity function ($f(z) = z$), letting the signal pass through completely unchanged with a constant slope of $1$. If $z$ is negative or zero, the signal is completely blocked and mapped to a flat $0$ with a slope of $0$. 

##### 3.2.3.2 Optimization Advantages
ReLU has become the standard default activation function for **hidden layers** in modern deep learning due to several profound advantages:
* **Fast Derivative Computation**: Unlike sigmoid and $\tanh$ which require expensive exponential calculations ($e^z$), the derivative of ReLU is trivial to compute: it is $1$ for positive values and $0$ for negative values. This drastically reduces the computational cost of backpropagation.
* **Alleviation of Vanishing Gradients**: Because the slope of ReLU is a constant $1$ for all positive inputs, it does not saturate in the positive direction. This keeps gradients flowing back through deep networks during training, preventing the vanishing gradient training slow-downs that plague sigmoid and $\tanh$.
* **Output Limitations**: Similar to $\tanh$, ReLU **cannot be used in output layers** designed to predict probabilities. Because the output of ReLU is unbounded in the positive direction ($z \to \infty$ yields $\max(0, z) \to \infty$), its values can easily exceed $1$, making them invalid as probability metrics.

### 3.3 Multi-Class Classification and Probability Distributions

#### 3.3.1 Sigmoids vs. Softmax
When building neural networks for classification, the design of the output layer depends on the relationship between classes:
* **Multi-Label Classification (Multiple Sigmoids)**: If multiple target classes can be active simultaneously (e.g., detecting both a dog and a cat in the same image, or tagging a document with multiple topics), we treat each class as an independent binary classification task. In this case, we place a **separate sigmoid function on each output neuron**. Each neuron output independently represents the probability of that specific class being present, with no constraint that the sum of these probabilities must equal $1$.
* **Single-Label Multi-Class Classification (Softmax)**: If the target classes are mutually exclusive (e.g., classifying a hand-written digit as exactly one number from $0$ to $9$, or predicting the single next word in a sentence), the output must represent a single, valid joint probability distribution over all classes. In this setup, we must use the **Softmax function**.

#### 3.3.2 The Softmax Function

##### 3.3.2.1 Mathematical Formula
The **Softmax function** takes a multi-dimensional vector of raw, unnormalized network outputs $\overrightarrow{z}$ (often called **logits**) and transforms it into a vector of probability values $\overrightarrow{p}$. For a network with $C$ mutually exclusive classes, the probability of the $c$-th class is defined as:

$$P(Y = c \mid \overrightarrow{z}) = \dfrac{e^{z_c}}{\sum\limits_{j=1}^{C} e^{z_j}}$$

##### 3.3.2.2 Key Properties
* **Probability Normalization Constraint**: By dividing each exponentiated logit by the sum of all exponentiated logits, the individual output probabilities are mathematically guaranteed to lie strictly in the range $(0, 1)$ and **sum to exactly 1**:
  
  $$\sum\limits_{c=1}^{C} P(Y = c \mid \overrightarrow{z}) = 1$$
  
* **Exponential Scale Preservation (Contrast Amplification)**: The use of the exponential function ($e^{z_c}$) ensures that larger logits are mapped to exponentially larger probabilities, amplifying the contrast between the model's top predictions and minor predictions. It also handles negative logits gracefully, as $e^{z_c}$ is strictly positive for any real number $z_c$.

##### 3.3.2.3 Worked Numerical Example
Let us trace the calculation of the Softmax function for a 3-class classification problem.

**Given Logit Vector (Raw Network Outputs)**:

$$\overrightarrow{z} = \begin{bmatrix} -0.2 \\
                                        0.1 \\
                                        1.2 
\end{bmatrix}$$

To find the probability distribution, we compute the exponentiated logits for each class and their collective sum:

$$\begin{alignat*}{4}
&&\text{Denominator } D &= \sum\limits_{j=1}^{3} e^{z_j} && \text{Define the normalization denominator} \\
&& &= e^{z_1} + e^{z_2} + e^{z_3} && \text{Expand summation over 3 classes} \\
&& &= e^{-0.2} + e^{0.1} + e^{1.2} && \text{Substitute given logit values} \\
&& &\approx 0.8187 + 1.1052 + 3.3201 && \text{Evaluate exponential terms to 4 decimal places} \\
&& &\approx 5.2440 && \text{Sum the evaluated terms to find the denominator}
\end{alignat*}$$

Now, we calculate the normalized probability for each class:

$$\begin{alignat*}{4}
&&P(Y = 1 \mid \overrightarrow{z}) &= \dfrac{e^{z_1}}{D} && \text{Formula for Class 1 probability} \\
&& &= \dfrac{e^{-0.2}}{5.2440} \approx \dfrac{0.8187}{5.2440} \approx 0.1561 && \text{Calculate probability for Class 1} \\
\\
&&P(Y = 2 \mid \overrightarrow{z}) &= \dfrac{e^{z_2}}{D} && \text{Formula for Class 2 probability} \\
&& &= \dfrac{e^{0.1}}{5.2440} \approx \dfrac{1.1052}{5.2440} \approx 0.2107 && \text{Calculate probability for Class 2} \\
\\
&&P(Y = 3 \mid \overrightarrow{z}) &= \dfrac{e^{z_3}}{D} && \text{Formula for Class 3 probability} \\
&& &= \dfrac{e^{1.2}}{5.2440} \approx \dfrac{3.3201}{5.2440} \approx 0.6331 && \text{Calculate probability for Class 3}
\end{alignat*}$$

**Verification of Probability Constraints**:
* Every individual probability is strictly within the range $(0, 1)$.
* The sum of the probabilities is:
  
  $$0.1561 + 0.2107 + 0.6331 = 1.0000$$

Thus, the raw network output 

$$\overrightarrow{z} = \begin{bmatrix} -0.2 \\
                                        0.1 \\
                                        1.2 
                        \end{bmatrix}$$

is successfully standardized into a valid probability distribution: 

$$\overrightarrow{p} \approx \begin{bmatrix} 0.1561 \\
                                             0.2107 \\
                                             0.6331 
                             \end{bmatrix}$$

The network predicts **Class 3** as the most likely outcome, with a probability of $63.31\\%$.

### 3.4 Layer Forward Pass Calculations

#### 3.4.1 Architectural Example
Let us analyze a concrete, simple feedforward neural network structure designed for a binary classification problem:
* **Input Layer**: 5-dimensional input vector $\overrightarrow{x}$.
* **Hidden Layer**: 1-dimensional hidden layer. The scalar pre-activation value $h_{\text{pre}}$ is computed as:
  
  $$h_{\text{pre}} = b_1 + \sum\limits_{i=1}^{5} w_i x_i$$
  
  The activation value $h$ is obtained by passing $h_{\text{pre}}$ through the **ReLU function**:
  
  $$h = \text{ReLU}(h_{\text{pre}}) = \max(0, h_{\text{pre}})$$
  
* **Output Layer**: 1-dimensional output layer. The scalar pre-activation output $y_{\text{pre}}$ is computed as:
  
  $$y_{\text{pre}} = w_{\text{out}} h + b_2$$
  
  The final predicted class probability $y$ is obtained by passing $y_{\text{pre}}$ through the **Sigmoid function**:
  
  $$y = \text{sigmoid}(y_{\text{pre}}) = \dfrac{1}{1 + e^{-y_{\text{pre}}}}$$

#### 3.4.2 Step-by-Step Forward Pass Hand Calculation
To make calculations highly digestible, we walk through a concrete numerical forward pass on a network with a **3-dimensional input layer**, a **1-dimensional hidden layer** (with ReLU activation), and a **1-dimensional output layer** (with Sigmoid activation).

**Given Network Parameters**:
* Hidden Layer Weights: 

$$\overrightarrow{w}_1 = \begin{bmatrix} 
                         0.2 \\
                         0.4 \\
                         0.8 \end{bmatrix}$$

* Hidden Layer Bias: $b_1 = 0.2$
* Output Layer Weight: $w_2 = 1.3$ (scalar weight connecting the single hidden neuron to the single output neuron)
* Output Layer Bias: $b_2 = 0.2$

**Given Input Vector**:

$$\overrightarrow{x} = \begin{bmatrix} 
                       0.1 \\
                       0.5 \\
                      -0.1 \end{bmatrix}$$

##### Step 1: Hidden Layer Calculations
We calculate the pre-activation $h_{\text{pre}}$ using the standard multi-line alignment format:

$$\begin{alignat*}{4}
&& h_{\text{pre}} &= b_1 + \sum\limits_{i=1}^{3} w_{1,i} x_i && \text{Definition of hidden pre-activation} \\
&& &= 0.2 + \left( w_{1,1} x_1 + w_{1,2} x_2 + w_{1,3} x_3 \right) && \text{Expand summation over 3 input dimensions} \\
&& &= 0.2 + \left( 0.2 \cdot 0.1 + 0.4 \cdot 0.5 + 0.8 \cdot (-0.1) \right) && \text{Substitute given parameter and input values} \\
&& &= 0.2 + \left( 0.02 + 0.20 - 0.08 \right) && \text{Compute scalar products for each dimension} \\
&& &= 0.2 + 0.14 && \text{Sum the computed product terms} \\
&& &= 0.34 && \text{Add bias term to obtain the hidden pre-activation value}
\end{alignat*}$$

Now, we apply the ReLU non-linear activation function to get the hidden activation value $h$:

$$\begin{alignat*}{4}
&& h &= \text{ReLU}(h_{\text{pre}}) && \text{Apply non-linear ReLU activation} \\
&& &= \max(0, 0.34) && \text{Substitute computed pre-activation value} \\
&& &= 0.34 && \because 0.34 > 0 \text{ (ReLU acts as identity for positive values)}
\end{alignat*}$$

##### Step 2: Output Layer Calculations
Next, we calculate the output layer's pre-activation value $y_{\text{pre}}$ using the activation of the hidden layer ($h = 0.34$):

$$\begin{alignat*}{4}
&& y_{\text{pre}} &= w_2 h + b_2 && \text{Definition of output pre-activation} \\
&& &= 1.3 \cdot 0.34 + 0.2 && \text{Substitute weights, biases, and activation value} \\
&& &= 0.442 + 0.2 && \text{Compute weight-activation product} \\
&& &= 0.642 && \text{Add bias term to obtain output pre-activation}
\end{alignat*}$$

Finally, we apply the Sigmoid activation function to get the final predicted class probability $y$:

$$\begin{alignat*}{4}
&& y &= \text{sigmoid}(y_{\text{pre}}) && \text{Apply output Sigmoid activation} \\
&& &= \dfrac{1}{1 + e^{-0.642}} && \text{Substitute output pre-activation value} \\
&& &\approx \dfrac{1}{1 + 0.52624} && \text{Evaluate exponential term } e^{-0.642} \\
&& &\approx \dfrac{1}{1.52624} && \text{Sum terms in the denominator} \\
&& &\approx 0.6552 && \text{Perform final division to obtain predicted probability}
\end{alignat*}$$

##### Step 3: Class Prediction Gating
Assuming standard threshold gating for binary classification, we predict the output class label:

$$\begin{alignat*}{4}
&& \text{Prediction} &= \begin{cases} 1 & \text{if } y > 0.5 \\
                                      \\
                                      0 & \text{if } y \le 0.5 
                        \end{cases} && \text{Apply standard binary classification threshold} \\
&& &= 1 && \because y \approx 0.6552 > 0.5
\end{alignat*}$$

Because the predicted probability $y \approx 0.6552$ is strictly greater than the threshold of $0.5$, this network predicts **Class 1** for the given input vector.

### 3.5 PyTorch Programming Paradigm for Feedforward Layers

To transition from hand calculations and manual numpy operations to modern deep learning implementations, we introduce the **PyTorch programming paradigm**. In PyTorch, neural networks are constructed as computational graphs where layers, activations, and losses are modular objects.

#### 3.5.1 Layer and Activation Definitions
* **Linear Layers (`nn.Linear`)**: In PyTorch, a fully connected weight matrix and bias vector are encapsulated in the `torch.nn.Linear` module. When you define `nn.Linear(in_features=3, out_features=2)`, PyTorch automatically instantiates a weight matrix of shape $(2, 3)$ and a bias vector of shape $(2, 1)$ with randomized values ready for training. It automatically handles the matrix multiplication $W \overrightarrow{x} + \overrightarrow{b}$ during a forward pass.
* **Activation Layers**: Activations can be represented in two ways:
  * **As Modules (`nn.ReLU()`, `nn.Sigmoid()`, `nn.Tanh()`)**: Instantiate them as layers within the network class structure.
  * **As Functional Calls (`torch.relu()`, `torch.sigmoid()`, `torch.tanh()`)**: Apply them directly as stateless functions during the forward pass.

#### 3.5.2 Complete Model Definition
To define a network in PyTorch, you write a Python class that inherits from `nn.Module` and implement two essential methods:
1. `__init__(self)`: Instantiates the structural layers and components of your network.
2. `forward(self, x)`: Defines the computational flow (the forward pass) that maps inputs to outputs.

Here is the PyTorch implementation of the 3D-input, 1D-hidden, 1D-output network we calculated by hand in Section 3.4.2:

```python
import torch
import torch.nn as nn

class SimpleMLP(nn.Module):
    def __init__(self):
        super(SimpleMLP, self).__init__()
        # Hidden layer: maps 3 input dimensions to 1 hidden unit
        self.hidden_layer = nn.Linear(in_features=3, out_features=1)
        # Output layer: maps 1 hidden unit to 1 output dimension
        self.output_layer = nn.Linear(in_features=1, out_features=1)
        
        # Activations
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 1. Forward pass through hidden layer
        h_pre = self.hidden_layer(x)
        h = self.relu(h_pre)
        
        # 2. Forward pass through output layer
        y_pre = self.output_layer(h)
        y = self.sigmoid(y_pre)
        
        return y

# Instantiate the model
model = SimpleMLP()

# Set model parameters to match the hand-calculated parameters in Section 3.4.2
with torch.no_grad():
    model.hidden_layer.weight.copy_(torch.tensor([[0.2, 0.4, 0.8]]))
    model.hidden_layer.bias.copy_(torch.tensor([0.2]))
    model.output_layer.weight.copy_(torch.tensor([[1.3]]))
    model.output_layer.bias.copy_(torch.tensor([0.2]))

# Define the input vector as a PyTorch tensor (shape: representing batch_size=1, features=3)
input_tensor = torch.tensor([[0.1, 0.5, -0.1]])

# Run the forward pass
output_tensor = model(input_tensor)
print(f"PyTorch Calculated Output Probability: {output_tensor.item():.4f}")
# Expected stdout: PyTorch Calculated Output Probability: 0.6552
```

#### 3.5.3 Training and Evaluation Pipeline
Once a model's forward pass is defined, PyTorch coordinates training through three central constructs:
1. **Loss Function (Criterion)**: Quantifies the discrepancy between model predictions and target labels.
   * For binary classification, we use **Binary Cross Entropy Loss** (`nn.BCELoss` or `nn.BCEWithLogitsLoss`).
   * For multi-class classification, we use **Cross Entropy Loss** (`nn.CrossEntropyLoss`).
2. **Optimizer**: Algorithms (like SGD or Adam) that adjust network weights based on computed gradients to minimize the loss.
3. **The Backward Pass (Autograd)**: When `loss.backward()` is called, PyTorch automatically computes the gradients of the loss with respect to all trainable parameters using the mathematical chain rule (backpropagation).

A standard epoch of a training loop follows this strict sequential code paradigm:

```python
# 1. Define Loss Function and Optimizer
criterion = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# Mock training data (input tensor and expected binary target)
inputs = torch.tensor([[0.1, 0.5, -0.1]])
targets = torch.tensor([[1.0]])  # Expected target is Class 1

# Standard Training Loop Step
model.train()               # Set the model to training mode

optimizer.zero_grad()       # Clear any gradients from the previous step
outputs = model(inputs)     # Run forward pass to get predictions
loss = criterion(outputs, targets) # Compute loss metric

loss.backward()             # Run backward pass to compute gradients of parameters
optimizer.step()            # Update model parameters using the computed gradients
```

# Module 1a: Feedforward Networks — Study Notes

## 4. Feedforward Networks in NLP

### 4.1 Historical Context and Baseline Applications

#### 4.1.1 Pre-Transformer Deep Learning Paradigm
Before the development of self-attention mechanisms and Transformer models, **Multi-Layer Perceptrons (MLPs)** or Feedforward Neural Networks were the workhorses of the early deep learning era in NLP. Following the surge of deep learning, they provided a general-purpose, non-linear classification framework that could map linguistic inputs to target outputs without the need for manual feature templates. While feedforward networks do not model temporal sequences natively, they served as the foundational building blocks for representing words and sentences in continuous spaces.

#### 4.1.2 Core Tasks
Historically, feedforward layers were successfully applied to several core NLP tasks:
* **Word Sense Disambiguation (WSD)**: Determining the correct meaning of a polysemous word based on its local context.
* **Sentiment Classification**: Categorizing sentences or documents as positive, negative, or neutral.
* **Language Modeling**: Modeling word probability distributions over local, fixed-length histories.

### 4.2 Language Modeling with Feedforward Networks

#### 4.2.1 The History Constraint
In language modeling, the goal is to predict the probability of the next token $w_t$ given its historical context $w_{1}, w_{2}, \dots, w_{t-1}$:

$$P(w_t \\mid w_{1}, w_{2}, \\dots, w_{t-1})$$

In natural language, the length of this context is **variable** and theoretically unbounded. For instance, a user's prompt in a chat system can range from a single word to several paragraphs. Because feedforward neural networks require a **rigid, fixed-size input layer** ($d_{in}$ must be defined in advance), they cannot natively ingest variable-length histories.

#### 4.2.2 The Sliding Window Solution
To circumvent this architectural limitation, we impose a **Markov assumption** and use a **sliding window of a fixed length** $N$ (typically $N \\in \\{2, 3, 5\\}$) to truncate the historical context. Under this formulation, the model only considers the $N-1$ preceding words to predict the next word:

$$P(w_t \\mid w_{1}, w_{2}, \\dots, w_{t-1}) \\approx P(w_t \\mid w_{t-N+1}, \\dots, w_{t-1})$$

By restricting the context to a fixed window of size $N-1$, we can map the inputs to a set of $N-1$ input layers of constant dimension, allowing feedforward networks to process textual history.

### 4.3 Input Representation Techniques

#### 4.3.1 One-Hot Vectors
The simplest way to represent words mathematically is via **one-hot encoding**. Given a vocabulary $V$, each word is represented as a sparse binary vector $\overrightarrow{x} \in \{0, 1\}^{|V|}$ where all dimensions are $0$ except for a single coordinate corresponding to the word's unique index in the vocabulary:

$$\overrightarrow{x}_{one-hot} = \begin{bmatrix} 0 \\
                                                 \dots \\
                                                 1 \\
                                                 \dots \\
                                                 0 \end{bmatrix}$$

* **Limitations**:
  1. **High-Dimensional Memory Inefficiency**: If the vocabulary contains $|V| = 50,000$ words, each word requires a 50,000-dimensional vector. Processing a window of $N$ words leads to massive, sparse input layers.
  2. **Orthogonality & Lack of Similarity**: The dot product between any two distinct one-hot vectors is always $0$. Mathematically:

     $$\overrightarrow{x}\_{cat} \cdot \overrightarrow{x}\_{dog} = 0$$

     This treats all words as completely independent and equidistant, failing to capture semantic similarities (e.g., that "cat" and "dog" are both pets).

#### 4.3.2 Dense Word Embeddings
To resolve these issues, we map each word to a low-dimensional, continuous vector space, creating **dense word embeddings** $\overrightarrow{e} \in \mathbb{R}^d$ where the embedding dimension $d \ll |V|$ (typically $50 \\le d \\le 300$). 
* **The Embedding Layer Lookup**: Let $E \in \mathbb{R}^{d \times |V|}$ be the trainable embedding weight matrix, where each column $j$ represents the dense vector for vocabulary word $j$. The retrieval of a word vector is mathematically equivalent to multiplying the embedding matrix by the word's one-hot vector $\overrightarrow{x}\_{one-hot}$:

  $$\overrightarrow{e} = E \overrightarrow{x}_{one-hot}$$

* **Advantages**:
  1. **Low Parameter Footprint**: Compressing inputs into lower dimensions drastically reduces the weights required in subsequent feedforward layers.
  2. **Pre-trained Semantic Features**: Embeddings can be pre-trained on massive corpora (using algorithms like Word2Vec or GloVe) to capture geometric relationships. Words with similar semantic meanings or syntactic roles end up close to each other in vector space, meaning their cosine similarity is high:

     $$\cos(\theta) = \dfrac{\overrightarrow{e}\_{cat} \cdot \overrightarrow{e}\_{dog}}{\|\overrightarrow{e}\_{cat}\| \|\overrightarrow{e}\_{dog}\|} \approx 0.85$$

### 4.4 Output Layer Design and Scale Bottlenecks

#### 4.4.1 Vocabulary Scaling Issues
In language modeling, the output layer must predict the probability distribution over the entire vocabulary $V$. The network computes a raw pre-activation logit vector $\\overrightarrow{z}_{out} \\in \\mathbb{R}^{|V|}$, which is normalized using the **Softmax** activation function:

$$P(w_t = v_j \\mid \\text{context}) = \\dfrac{e^{z_{j}}}{\\sum\\limits_{k=1}^{|V|} e^{z_{k}}}$$

* **The Computational Bottleneck**: Because $|V|$ can be extremely large (often $10,000$ to $100,000+$ words), calculating the denominator sum $\\sum\\limits_{k=1}^{|V|} e^{z_{k}}$ is incredibly expensive. It requires computing exponential powers for tens of thousands of dimensions for every single forward and backward pass, which severely slows down training and inference.

#### 4.4.2 Mitigation Strategies
To maintain computational efficiency, two primary strategies are used in feedforward models:
1. **Vocabulary Clipping**: Truncating the vocabulary size $|V|$ to include only the most frequent words (e.g., top $10,000$ words) and mapping all other rarer words to a special out-of-vocabulary symbol `_UNK_`.
2. **Candidate Vocabulary Selection**: Limiting the softmax calculation during inference to a small, pre-filtered subset of candidate words that are likely to appear in the current context, rather than evaluating the entire vocabulary.

### 4.5 Parameter Counting in Feedforward Architectures

#### 4.5.1 Structural Accounting Rules
To compute the parameter complexity of a neural network, we must calculate the exact size of all trainable weight matrices and bias vectors. Note that we do not count the number of variables (e.g., $W$ and $\\overrightarrow{b}$), but rather the **total number of individual scalar values** contained within those tensors:
1. **Weights ($W$)**: For a linear layer mapping from input dimension $d_{in}$ to output dimension $d_{out}$, the weight matrix $W$ has dimensions $d_{out} \\times d_{in}$. Thus, it contains $d_{out} \\cdot d_{in}$ individual parameters.
2. **Biases ($\\overrightarrow{b}$)**: Each destination neuron in the layer has an individual scalar bias. For an output dimension $d_{out}$, the bias vector $\\overrightarrow{b}$ contains $d_{out}$ parameters.

#### 4.5.2 Complete Worked Example
Let us compute the total parameters of a small network containing exactly 1 hidden layer and 1 output layer with the following architecture:
* **Input Layer**: $d_{in} = 5$
* **Hidden Layer**: $d_{hid} = 3$, each taking input from all the 5 sources in Input Layer
* **Output Layer**: $d_{out} = 1$

Using the standard alignment environment, we calculate the parameter breakdown step-by-step:

$$\begin{alignat*}{4}
&& P_1 &= (d_{hid} \cdot d_{in}) + d_{hid} && \text{Total parameters in Layer 1 (Input to Hidden)} \\\\
&& &= (3 \cdot 5) + 3 && \text{Substitute } d_{in} = 5, d_{hid} = 3 \\\\
&& &= 15 + 3 && \text{15 weight connections plus 3 neuron bias parameters} \\\\
&& &= 18 && \text{Total parameters for Layer 1} \\\\
&& P_2 &= (d_{out} \cdot d_{hid}) + d_{out} && \text{Total parameters in Layer 2 (Hidden to Output)} \\\\
&& &= (1 \cdot 3) + 1 && \text{Substitute } d_{hid} = 3, d_{out} = 1 \\\\
&& &= 3 + 1 && \text{3 weight connections plus 1 scalar bias parameter} \\\\
&& &= 4 && \text{Total parameters for Layer 2} \\\\
&& P_{total} &= P_1 + P_2 && \text{Add parameters across all layers in the network} \\\\
&& &= 18 + 4 && \text{Substitute Layer 1 and Layer 2 parameter counts} \\\\
&& &= 22 && \text{Total parameters of the entire MLP network}
\end{alignat*}$$

This confirms that the toy model contains exactly **22 parameters** in total.

### 4.6 Designing a Concrete Bigram Language Model

#### 4.6.1 Vocabulary Specification
To see how a language model is constructed from scratch, let us specify an extremely small toy vocabulary $V$ containing $|V| = 6$ word types:

$$V = \\{ \text{Sam}, \text{likes}, \text{egg}, \text{cheese}, \text{$<$bos$>$}, \text{$<$eos$>$} \\}$$

Where `<bos>` represents the "beginning of sentence" token, and `<eos>` represents the "end of sentence" token.

#### 4.6.2 Dense Word Representation
To represent these words numerically, we construct 4-dimensional **dense word embeddings**. In this continuous space, each vocabulary word is mapped to a vector containing exactly **4 real numbers** ($d = 4$), which is smaller than our vocabulary size $|V| = 6$:
* The **vocabulary size** ($|V| = 6$) determines the number of classes we are choosing from at the final output.
* The **embedding dimension** ($d = 4$) represents the compressed feature space we use to encode semantic meaning.

#### 4.6.3 Layer Architecture
We design a **Bigram Language Model** using our 4D embeddings. A bigram model uses a history window of exactly $1$ previous word to predict the next word.

* **Input Layer**: Since our history consists of only $1$ previous word, and our embedding dimension is $4$, the input layer has exactly **4 dimensions**. It acts as a receiver for the 4-dimensional embedding vector of the historical token.
* **Hidden Layer**: We can choose any arbitrary number of hidden layers and dimensions to process the representations. A higher hidden dimension increases the capacity of our network to represent complex linguistic interactions.
* **Output Layer**: Because we want to output a probability distribution over our entire vocabulary of $|V| = 6$ words to predict the next word, the output layer must have exactly **6 neurons**. 

The raw output logits $\overrightarrow{z}_{out} \in \mathbb{R}^6$ are passed through a Softmax activation function to yield the final valid probability vector $\overrightarrow{y} \in \mathbb{R}^6$:

$$\overrightarrow{y} = \text{softmax}(\overrightarrow{z}_{out})$$

#### 4.6.4 PyTorch Implementation Example of Input Embeddings and Lookup Mechanics 
For a software engineer, understanding how embeddings are handled in a deep learning library is critical. In PyTorch, dense word embeddings are implemented via the `nn.Embedding` class, which serves as a highly optimized lookup table.

```python
import torch
import torch.nn as nn

# 1. Define Vocabulary and Dimensions
vocab = {"Sam": 0, "likes": 1, "egg": 2, "cheese": 3, "<bos>": 4, "<eos>": 5}
vocab_size = len(vocab)  # 6
embedding_dim = 4        # 4-dimensional dense embeddings (d = 4)

# 2. Instantiate PyTorch Embedding Layer
# This internally creates a trainable weight matrix of shape [6, 4] (vocab_size x embedding_dim)
embedding_layer = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)

# 3. Perform a Lookup Pass
# Suppose our historical word is "likes" (index 1)
input_index = torch.tensor([1], dtype=torch.long)
word_vector = embedding_layer(input_index)

print("Dense vector for 'likes':\n", word_vector.detach().numpy())
# Output shape is [1, 4] (Batch size of 1, 4-dimensional embedding)
```

Under the hood, feeding the index $1$ to `nn.Embedding` is mathematically identical to performing a matrix-vector multiplication with a one-hot vector $\overrightarrow{x}_{one-hot} = [0, 1, 0, 0, 0, 0]^T$ and a $6 \times 4$ embedding weight matrix $E^T$. However, PyTorch skips this sparse matrix multiplication entirely, performing a direct, highly-efficient array lookup to save memory and CPU cycles during the forward pass.

## 5. Mathematical Foundations of Feedforward Networks

This section provides a rigorous, step-by-step mathematical walkthrough of the forward pass of a Feedforward Neural Network. Hand-calculating these linear algebra operations builds a deep, concrete intuition of how raw inputs are systematically mapped to activation states and, ultimately, to a final probability prediction.

### 5.1 Architecture and Parameterization of a Multi-Layer Network

To illustrate the mathematical flow, we define a small feedforward neural network with a 3-dimensional input layer, a 2-dimensional hidden layer, and a 1-dimensional output layer.

```text
  [Input Layer]             [Hidden Layer]            [Output Layer]
    (Layer 0)                 (Layer 1)                 (Layer 2)
  3 Raw Inputs    =====>      2 Neurons     =====>      1 Neuron
                            (ReLU Activation)        (Sigmoid Activation)
```

#### 5.1.1 Visual and Algebraic Layout
Our network consists of three sequential layers:
1. **Input Layer (Layer 0)**: Composed of 3 input units representing our raw feature vector.
2. **Hidden Layer (Layer 1)**: Composed of 2 hidden neurons that use the **Rectified Linear Unit (ReLU)** activation function to learn non-linear representations.
3. **Output Layer (Layer 2)**: Composed of 1 output neuron that uses the **Sigmoid** activation function to output a valid binary classification probability.

#### 5.1.2 Formal Algebraic Definitions
Before performing computations, we represent all inputs and parameters as formal algebraic matrices and vectors.

##### 5.1.2.1 Input Vector
The raw input consists of a 3-dimensional vector, which we define as $\overrightarrow{x}$:

$$\overrightarrow{x} = \begin{bmatrix} 1 \\
                                       2 \\
                                       3 \end{bmatrix}$$

##### 5.1.2.2 Layer 1 (Hidden Layer) Parameters
The parameters for the first layer consist of the weights and biases connecting the input layer to the hidden layer.
* **Weight Matrix ($W_1$)**: This matrix connects the 3 inputs to the 2 hidden neurons. Because it maps from 3 dimensions to 2 dimensions, its dimensions are $2 \times 3$:

$$W_1 = \begin{bmatrix} 0.1 & 0.3 & 0.5 \\
                        0.2 & 0.4 & 0.6 \end{bmatrix}$$

* **Bias Vector ($\overrightarrow{b_1}$)**: Each of the 2 hidden neurons possesses an individual bias. The bias vector $\overrightarrow{b_1}$ has dimensions $2 \times 1$:

$$\overrightarrow{b_1} = \begin{bmatrix} 0.1 \\
                                         0.1 \end{bmatrix}$$

##### 5.1.2.3 Layer 2 (Output Layer) Parameters
The parameters for the second layer consist of the weights and biases connecting the hidden layer to the output layer.
* **Weight Matrix ($W_2$)**: This matrix connects the 2 hidden activations to the 1 output neuron. Because it maps from 2 dimensions to 1 dimension, its dimensions are $1 \times 2$:

$$W_2 = \begin{bmatrix} 0.7 & 0.8 
        \end{bmatrix}$$

* **Scalar Bias ($b_2$)**: Since the output layer contains only 1 neuron, its bias is a scalar value rather than a vector:

$$b_2 = 0.2$$

### 5.2 Complete Step-by-Step Linear Algebra Derivation

With our parameter matrices and input vectors formally specified, we perform the step-by-step linear algebra forward pass.

#### 5.2.1 Hidden Layer Mathematical Forward Pass

The hidden layer processes the input vector $\overrightarrow{x}$ by performing a linear projection followed by a non-linear activation gating.

##### 5.2.1.1 Hidden Pre-activation Calculation
We first compute the pre-activation vector $\overrightarrow{z_1} \in \mathbb{R}^2$ by multiplying the input vector $\overrightarrow{x}$ by the weight matrix $W_1$ and adding the bias vector $\overrightarrow{b_1}$:

$$\overrightarrow{z_1} = W_1 \overrightarrow{x} + \overrightarrow{b_1}$$

Using the standard alignment environment, we calculate this matrix-vector operations step-by-step:

$$\begin{alignat*}{4}
&& \overrightarrow{z_1} &= W_1 \overrightarrow{x} + \overrightarrow{b_1} && \text{Define the linear projection for Layer 1} \\
&& &= \begin{bmatrix} 0.1 & 0.3 & 0.5 \\
                      0.2 & 0.4 & 0.6 \end{bmatrix} \begin{bmatrix} 1 \\
                                                                    2 \\
                                                                    3 \end{bmatrix} + \begin{bmatrix} 0.1 \\
                                                                                                      0.1 \end{bmatrix} && \text{Substitute given matrices and vectors} \\
&& &= \begin{bmatrix} 0.1 \cdot 1 + 0.3 \cdot 2 + 0.5 \cdot 3 \\
                      0.2 \cdot 1 + 0.4 \cdot 2 + 0.6 \cdot 3 \end{bmatrix} + \begin{bmatrix} 0.1 \\
                                                                                              0.1 \end{bmatrix} && \text{Compute dot products for each hidden neuron} \\
&& &= \begin{bmatrix} 0.1 + 0.6 + 1.5 \\
                      0.2 + 0.8 + 1.8 \end{bmatrix} + \begin{bmatrix} 0.1 \\
                                                                      0.1 \end{bmatrix} && \text{Simplify scalar product terms} \\
&& &= \begin{bmatrix} 2.2 \\
                      2.8 \end{bmatrix} + \begin{bmatrix} 0.1 \\
                                                          0.1 \end{bmatrix} && \text{Sum the product terms inside the projection vector} \\
&& &= \begin{bmatrix} 2.3 \\
                      2.9 \end{bmatrix} && \text{Add the bias vector to complete pre-activation}
\end{alignat*}$$

##### 5.2.1.2 Hidden Activation Gating
Next, we apply the non-linear **ReLU** activation function to our pre-activation vector $\overrightarrow{z_1}$ to obtain the hidden activation vector $\overrightarrow{h} \in \mathbb{R}^2$:

$$\overrightarrow{h} = \text{ReLU}(\overrightarrow{z_1})$$

Because ReLU is defined as $\text{ReLU}(z) = \max(0, z)$, it operates component-wise on our vector:

$$\begin{alignat*}{4}
&& \overrightarrow{h} &= \text{ReLU}(\overrightarrow{z_1}) && \text{Apply activation function component-wise} \\
&& &= \begin{bmatrix} \max(0, 2.3) \\
                      \max(0, 2.9) \end{bmatrix} && \text{Substitute computed pre-activation coordinates} \\
&& &= \begin{bmatrix} 2.3 \\
                      2.9 \end{bmatrix} && \because 2.3 > 0 \text{ and } 2.9 > 0 \text{ (identity function applies)}
\end{alignat*}$$

#### 5.2.2 Output Layer Mathematical Forward Pass

The output layer takes the hidden activation vector $\overrightarrow{h}$ and processes it to produce the final network prediction.

##### 5.2.2.1 Output Pre-activation Calculation
We compute the scalar pre-activation $z_2 \in \mathbb{R}$ by taking the dot product of the weight vector $W_2$ and the hidden activation vector $\overrightarrow{h}$, and adding the scalar bias $b_2$:

$$z_2 = W_2 \overrightarrow{h} + b_2$$

Using the standard alignment environment, we calculate this step-by-step:

$$\begin{alignat*}{4}
&& z_2 &= W_2 \overrightarrow{h} + b_2 && \text{Define the linear projection for Layer 2} \\
&& &= \begin{bmatrix} 0.7 & 0.8 
       \end{bmatrix} 
       \begin{bmatrix} 2.3 \\
                       2.9 \end{bmatrix} + 0.2 && \text{Substitute given matrix, vector, and scalar} \\
&& &= \left( 0.7 \cdot 2.3 + 0.8 \cdot 2.9 \right) + 0.2 && \text{Compute the vector dot product} \\
&& &= \left( 1.61 + 2.32 \right) + 0.2 && \text{Simplify scalar product terms} \\
&& &= 3.93 + 0.2 && \text{Sum the product terms} \\
&& &= 4.13 && \text{Add the scalar bias to obtain the output pre-activation}
\end{alignat*}$$

##### 5.2.2.2 Probability Output Squash
Finally, we apply the non-linear **Sigmoid** activation function to our scalar pre-activation $z_2$ to squash the value into a valid probability $y \in (0, 1)$:

$$y = \text{sigmoid}(z_2)$$

We calculate the final squashed prediction step-by-step:

$$\begin{alignat*}{4}
&& y &= \text{sigmoid}(z_2) && \text{Apply sigmoid activation function to pre-activation} \\
&& &= \dfrac{1}{1 + e^{-z_2}} && \text{Substitute definition of the logistic sigmoid function} \\
&& &= \dfrac{1}{1 + e^{-4.13}} && \text{Substitute calculated pre-activation value } z_2 = 4.13 \\
&& &\approx \dfrac{1}{1 + 0.016083} && \text{Compute exponential power } e^{-4.13} \approx 0.016083 \\
&& &\approx \dfrac{1}{1 + 0.016083} && \text{Sum terms in the denominator} \\
&& &\approx 0.98417 && \text{Divide numerator by denominator to compute scalar probability} \\
&& &\approx 0.984 && \text{Round output value to three decimal places}
\end{alignat*}$$

#### 5.2.3 Analytical Verification and Summary

By performing a step-by-step linear algebra forward pass, we have mapped a 3-dimensional input vector to a single, continuous binary classification probability:
* **Input**:
 
$$\overrightarrow{x} = \begin{bmatrix} 1 & 2 & 3
                       \end{bmatrix}^T$$

* **Output**: 

$$y \approx 0.984$$

Assuming a standard decision boundary of $0.5$ for binary classification, our feedforward neural network classifies this input vector as belonging to **class 1** (the positive class), since the predicted probability $y \approx 0.984 > 0.5$. 

This manual mathematical process represents the exact computational pipeline executed by deep learning frameworks millions of times during modern neural network training and inference.

## 6. Sentence Embeddings with Feedforward Networks

### 6.1 Introduction to Sentence Representations

#### 6.1.1 Word Embeddings vs. Sentence Embeddings
In previous chapters, we focused on **word embeddings**, which represent individual words as dense, continuous vector coordinates in a high-dimensional vector space. However, in many natural language processing applications, our objective shifts from classifying single words to classifying whole sequences of words, such as sentences, paragraphs, or entire documents. 

To process sequence-level data, we introduce **sentence embeddings**. Just as a word embedding is a dense mathematical vector representing the semantic meaning of a single word, a sentence embedding is a dense vector of a fixed size that represents the collective semantic meaning of an entire sentence.

#### 6.1.2 The Core Problem: Concatenation and Variable Lengths
Before exploring sentence composition methods, it is critical to understand why we cannot simply reuse the word representation techniques we used for local historical windows (like bigram or trigram models). 

In a local sliding window model, we look at a fixed number of preceding words. Because the history window length is constant, we can easily represent the history by **concatenating** the individual word vectors together into a larger input vector. For example, in a trigram model using 100-dimensional embeddings, we always look back at exactly 2 words. Concatenating these 2 vectors yields a constant input layer of exactly $200$ dimensions:

$$d_{in} = 2 \cdot 100 = 200 \text{ dimensions}$$

However, when our task involves processing an entire sentence (such as classifying a user's product review or a search query), the length of the input sequence is **variable and unpredictable**. Because feedforward neural networks require a **rigid, pre-defined input layer size** ($d_{in}$ must be constant), feeding raw concatenated word vectors of varying lengths directly into an MLP is structurally impossible.

### 6.2 The Variable-Length Input Challenge

#### 6.2.1 Real-World Sentiment Classification Examples
To illustrate the variable-length problem in real-world NLP applications, let us look at three product reviews of varying lengths that we wish to classify as expressing positive or negative sentiment:

1. **Review 1**: `"Very strong odor. Ended up returning these shoes."`
2. **Review 2**: `"I love the design of this journal. Great style. I'll definitely buy from this brand again."`
3. **Review 3**: `"arrived broken, can't use it, we'll send it back."`

#### 6.2.2 Why Concatenation Fails with Feedforward Layers
Suppose we attempt to represent these sentences for a feedforward network by concatenating their 100-dimensional word embeddings ($d = 100$):

* **Review 1** contains approximately **8 words** (depending on how punctuation is tokenized). Concatenating these vectors results in an input dimension of:
  $$d_{in} = 8 \cdot 100 = 800 \text{ dimensions}$$
* **Review 3** contains approximately **9 words** (counting contractions and punctuation as separate tokens). Concatenating these vectors results in an input dimension of:
  $$d_{in} = 9 \cdot 100 = 900 \text{ dimensions}$$
* **Review 2** is even longer, containing over **15 words**, which would require an input layer of over $1,500$ dimensions.

Because a feedforward network must have a **single, constant input layer dimension** chosen in advance, we cannot train a single MLP that directly takes an 800-dimensional vector for Review 1, a 900-dimensional vector for Review 3, and a 1,500-dimensional vector for Review 2. We must find a way to map any sequence of arbitrary length to a representation of a constant size.

---

### 6.3 Overcoming Variable-Length Contexts

To resolve the input dimensionality mismatch, NLP engineers have developed two primary strategies:

#### 6.3.1 Technique A: Padding
**Padding** is a technique where we select a maximum sentence length $T_{max}$ in advance. 
* Any input sentence that is longer than $T_{max}$ is truncated to fit the limit.
* Any input sentence that is shorter than $T_{max}$ has its concatenated vector extended by appending **zero vectors** (vectors where all $d$ dimensions are $0.0$) to the end until its length is exactly $T_{max}$.

* **Limitations of Padding**:
  1. **Rigidity**: We must still choose an arbitrary maximum sequence length $T_{max}$ in advance, which is not completely flexible for exceptionally long inputs.
  2. **Computational Waste**: For short sentences, a large portion of the input vector consists of padded zeros. The network is forced to perform a massive amount of unnecessary matrix multiplications with zero values, wasting memory bandwidth and slowing down both training and inference.

#### 6.3.2 Technique B: Sentence Composition (Sentence Embeddings)
The more elegant and widely used solution is to construct a **sentence embedding**. Instead of concatenating the word vectors side-by-side, we combine them mathematically to produce a single, dense vector representation of the entire sentence that matches the size of a single word embedding ($d$).

Because the resulting sentence embedding always has exactly $d$ dimensions regardless of whether the sentence contains 3 words or 300 words, we can feed it directly into a standard feedforward network with a constant input layer size of $d_{in} = d$.

### 6.4 Sentence Composition Heuristics (Pooling)

A very simple, computationally cheap, yet surprisingly effective way to construct a sentence embedding is to use **component-wise pooling heuristics** over the individual word vectors. 

Let a sentence $S$ contain $T$ words: $w_1, w_2, \dots, w_T$.
Each word $w_t$ is represented by a dense embedding vector $\overrightarrow{x}_t \in \mathbb{R}^d$.
The pooled sentence embedding is denoted as $\overrightarrow{s} \in \mathbb{R}^d$.

#### 6.4.1 Component-wise Sum Pooling
In **sum pooling**, the sentence embedding is computed by taking the algebraic vector sum of all individual word vectors in the sequence:

$$\overrightarrow{s}_{sum} = \sum\limits_{t=1}^{T} \overrightarrow{x}_t$$

Despite its mathematical simplicity, sum pooling is a surprisingly robust baseline in NLP, as it aggregates the semantic features of all words in a sentence into a single cumulative vector.

#### 6.4.2 Component-wise Average Pooling
In **average pooling**, we compute the mean of the individual word vectors. This is equivalent to dividing the sum-pooled vector by the total number of tokens $T$ in the sentence:

$$\overrightarrow{s}_{avg} = \dfrac{1}{T} \sum\limits_{t=1}^{T} \overrightarrow{x}_t$$

Average pooling is highly effective because it prevents the magnitude of the sentence embedding from scaling with the length of the sentence, keeping the values in a consistent range.

#### 6.4.3 Component-wise Max and Min Pooling
Alternatively, we can perform component-wise extremum pooling. 

In **max pooling**, each coordinate $i$ in the sentence embedding is chosen by finding the maximum value in that specific coordinate across all word vectors in the sequence:

$$s_i = \max\limits_{t \in \{1, 2, \dots, T\}} x_{t, i} \quad \text{for each dimension } i \in \{1, 2, \dots, d\}$$

In **min pooling**, each coordinate $i$ is chosen by finding the minimum value in that specific coordinate across all word vectors in the sequence:

$$s_i = \min\limits_{t \in \{1, 2, \dots, T\}} x_{t, i} \quad \text{for each dimension } i \in \{1, 2, \dots, d\}$$

These extremum heuristics are useful for capturing the most salient or prominent features present in any word in the sentence, regardless of where that word appeared.

---

### 6.5 Hands-on Sentence Embedding Calculation

#### 6.5.1 Step-by-Step Sum Pooling Worked Example
To see how a sentence embedding is computed manually, let us trace a concrete worked example using **sum pooling**.

**Given Target Sentence**: `"a great product"` ($T = 3$)

Suppose we are working in a 3-dimensional vector space ($d = 3$), where the dense word embeddings for our three vocabulary words are defined as:

$$\overrightarrow{x}\_{\text{a}} = \begin{bmatrix} 1 \\
                                                   2 \\
                                                   0 \end{bmatrix}, \quad \overrightarrow{x}\_{\text{great}} = \begin{bmatrix} 3 \\
                                                                                                                               1 \\
                                                                                                                               2 \end{bmatrix}, \quad \overrightarrow{x}\_{\text{product}} = \begin{bmatrix} 2 \\
                                                                            1 \\
                                                                            3 \end{bmatrix}$$

We calculate the sum-pooled sentence embedding vector $\overrightarrow{s}$ step-by-step:

$$\begin{alignat*}{4}
&& \overrightarrow{s} &= \sum\limits_{t=1}^{3} \overrightarrow{x}_t && \text{Definition of sum pooling composition} \\
&& &= \overrightarrow{x}_{\text{a}} + \overrightarrow{x}_{\text{great}} + \overrightarrow{x}_{\text{product}} && \text{Expand summation over the sentence sequence} \\
&& &= \begin{bmatrix} 1 \\
                      2 \\
                      0 \end{bmatrix} + \begin{bmatrix} 3 \\
                                                        1 \\
                                                        2 \end{bmatrix} + \begin{bmatrix} 2 \\
                                                                                          1 \\
                                                                                          3 \end{bmatrix} && \text{Substitute given 3D word embedding values} \\
&& &= \begin{bmatrix} 1 + 3 + 2 \\
                      2 + 1 + 1 \\
                      0 + 2 + 3 \end{bmatrix} && \text{Perform component-wise addition for each dimension} \\
&& &= \begin{bmatrix} 6 \\
                      4 \\
                      5 \end{bmatrix} && \text{Arrive at final 3D sentence embedding vector}
\end{alignat*}$$

### 6.6 Network Architecture with Sentence Embeddings

#### 6.6.1 Structural Block Diagram Representation
Once the individual word vectors are aggregated into a fixed-size sentence embedding, it is fed as the input layer into a feedforward neural network. Let us trace the computational flow of a complete sentiment classification network:

```text
       [Output Layer]        ===> Predictions: [Positive, Neutral, Negative]
             ^
             | (Weights W2, Bias b2)
             |
       [Hidden Layer]        ===> Coordinates of non-linear activations
             ^
             | (Weights W1, Bias b1)
             |
    [Sentence Embedding]     ===> s = [6, 4, 5]^T (Fixed size)
             ^
             | (Summation composition / pooling)
             |
  [Word Embeddings Layer]    ===> e_a, e_great, e_product
             ^
             | (Embedding Lookup Matrix)
             |
    [Input Words (Tokens)]   ===> "a", "great", "product"
```

#### 6.6.2 Hidden Layer Gating and Capacity Scaling
We pass the pooled sentence embedding $\overrightarrow{s}$ through the subsequent feedforward layers.

1. **The First Hidden Layer**:
   The input sentence vector $\overrightarrow{s}$ is projected to the hidden layer using a weight matrix $W_1$ and a bias vector $\overrightarrow{b}_1$. In this architecture, a **hyperbolic tangent ($\tanh$)** activation function is applied to the pre-activation outputs:

   $$\overrightarrow{h} = \tanh\left( W_1 \overrightarrow{s} + \overrightarrow{b}_1 \right)$$
   
2. **The Output Layer**:
   The hidden representations $\overrightarrow{h}$ are projected to the output layer using a second weight matrix $W_2$ and bias vector $\overrightarrow{b}_2$ to calculate raw logits $\overrightarrow{z}\_{out}$. Since we are classifying sentences into three mutually exclusive categories (positive, neutral, negative), we apply the **Softmax** activation function to obtain our final probability distribution $\overrightarrow{y}$:

   $$\overrightarrow{y} = \text{softmax}\left( W_2 \overrightarrow{h} + \overrightarrow{b}_2 \right)$$

* **Capacity and Scaling Note**: 
  When using sentence embeddings with MLPs, the number of hidden layers and their dimensions represent the capacity of your network. Adding more hidden layers or increasing the hidden dimensions allows the model to learn more complex, non-linear interactions between the semantic features captured by the sentence embedding, though it requires more parameters to train. For extremely complex sentence semantics, modern models leverage massive pre-trained transformer-based networks to create highly context-sensitive sentence embeddings, but simple component-wise pooling remains a highly effective baseline for standard classifiers.
