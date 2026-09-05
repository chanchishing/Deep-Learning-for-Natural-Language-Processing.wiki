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

$$\overrightarrow{x} = \begin{bmatrix} x_1 \\ x_2 \\ \dots \\ x_n \end{bmatrix}$$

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
