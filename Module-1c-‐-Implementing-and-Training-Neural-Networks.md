## 1. Loss Functions in Deep Learning

### 1.1. Conceptual Role of Training and Loss Functions

#### 1.1.1. Parameter Acquisition and the Goal of Training
In our previous studies, we explored different neural network architectures. However, we did not deeply discuss where the final model parameters come from. A neural network obtains its parameters through an optimization process called **training**. 

The primary goal of model training is to discover optimal parameters—specifically, the weight vectors (denoted as $\overrightarrow{w}$) and the bias terms (denoted as $b$). To systematically learn these parameters, we need a mathematical metric to evaluate how well or how poorly our model is performing with its current set of parameters. We call this metric a **loss function**. 

The loss function maps the model's predictions against the ground-truth labels to produce a single scalar value. **The lower the loss, the better our model's current parameters are performing**. Conversely, a high loss indicates poor predictions. Therefore, training a model is mathematically formulated as an optimization problem where our goal is to **minimize the loss function**. We achieve this by starting with an initial set of parameters (often randomized or initialized via more advanced strategies) and iteratively updating them to slide down the "loss landscape" towards a minimum.

#### 1.1.2. Why Classification Accuracy is Insufficient as a Loss
A common question for beginners is: *If our ultimate goal is to get as many correct predictions as possible, why don't we just use classification accuracy as our loss function?*

**Classification accuracy** is defined simply as the ratio of correct predictions to total examples:
$$\text{Accuracy} = \dfrac{\text{Number of Correct Predictions}}{\text{Total Predictions}}$$

While accuracy is an excellent **evaluation metric** for humans to understand model performance, it is highly unsuitable as a **loss function** for training deep neural networks due to its mathematical properties:
1. **Discontinuity and Step-like Nature**: Accuracy is a step function. If you make a microscopic change to a weight parameter, the model's raw output (logits) might change slightly, but unless that change is large enough to push a prediction across the classification threshold (e.g., from $0.49$ to $0.51$), the overall accuracy remains exactly the same. 
2. **Zero Gradients**: Because accuracy is flat almost everywhere and jumps discontinuously only at decision boundaries, its derivative (gradient) with respect to the weights is **zero** almost everywhere:
$$\dfrac{\partial \text{Accuracy}}{\partial \overrightarrow{w}} = \overrightarrow{0}$$
Since gradient-based optimization algorithms (like gradient descent) rely on the gradient to tell us *which direction* and *how much* to nudge our parameters, a gradient of zero means the model cannot learn. It has no signal showing whether a parameter change made its predictions slightly better or worse.

To overcome this, we use a differentiable **distance or similarity measure** that quantifies how close the model's predicted probability is to the correct target. This provides a smooth, continuous loss landscape where every tiny adjustment to the parameters results in a corresponding change in the loss, yielding a non-zero gradient that guides optimization.

### 1.2. The Cross-Entropy (CE) Loss Function

#### 1.2.1. Probability of the Correct Class in Binary Classification
In Natural Language Processing and classification tasks, **Cross-Entropy Loss** is the standard loss function. Let's first build an intuition using the binary classification case, where the model must classify inputs into one of two categories (e.g., sentiment analysis: positive vs. negative).

Let the input vector be $\overrightarrow{x}$ and the true target label be $y \in \{0, 1\}$. The model produces a single predicted scalar value $\hat{y} \in (0, 1)$ (typically by passing a linear combination through a sigmoid activation function). This output $\hat{y}$ is interpreted as the model's predicted probability that the input belongs to the positive class (class 1).
$$\hat{y} = p(y = 1 | \overrightarrow{x})$$

The probability of the opposite class (class 0) is then naturally:
$$1 - \hat{y} = p(y = 0 | \overrightarrow{x})$$

To evaluate the model, we want to measure the **probability that the model assigns to the correct ground-truth class $y$**. We can express this conditional probability, denoted as $p(y | \overrightarrow{x})$, in a single elegant formula:
$$p(y | \overrightarrow{x}) = \hat{y}^{y} \cdot (1 - \hat{y})^{1 - y}$$

While this formula might look complex at first glance, it is conceptually very simple and acts as a mathematical switch:
* **Case 1: True label $y = 1$**
  Substituting $y = 1$ into the formula:
  $$p(y = 1 | \overrightarrow{x}) = \hat{y}^{1} \cdot (1 - \hat{y})^{1 - 1} = \hat{y}^{1} \cdot (1 - \hat{y})^{0} = \hat{y}$$
  Thus, the probability of the correct class is simply the model's prediction $\hat{y}$.
* **Case 2: True label $y = 0$**
  Substituting $y = 0$ into the formula:
  $$p(y = 0 | \overrightarrow{x}) = \hat{y}^{0} \cdot (1 - \hat{y})^{1 - 0} = 1 \cdot (1 - \hat{y})^{1} = 1 - \hat{y}$$
  Thus, the probability of the correct class is $1 - \hat{y}$.

**Concrete Numerical Examples**:
* **Example A**: Let the correct label be $y = 1$, and the model outputs $\hat{y} = 0.7$.
  $$p(y = 1 | \overrightarrow{x}) = 0.7^{1} \cdot (1 - 0.7)^{0} = 0.7$$
  The model correctly assigns a $70\%$ probability to the true class.
* **Example B**: Let the correct label be $y = 0$, and the model outputs $\hat{y} = 0.8$.
  $$p(y = 0 | \overrightarrow{x}) = 0.8^{0} \cdot (1 - 0.8)^{1} = 0.2$$
  Why is this $0.2$? Because the model assigned $80\%$ probability to class 1, meaning it only assigned a $1 - 0.8 = 0.2$ ($20\%$) probability to the correct class 0.

Our goal is to make the probability of the correct class as close to $1$ (maximum confidence in the true label) as possible.

#### 1.2.2. Derivation of the Negative Log-Likelihood Loss
Although we want to maximize the probability of the correct class $p(y | \overrightarrow{x})$, we cannot use it directly as our loss function because we want a loss function to have **high values for poor performance** and **low values for good performance**. 

We can achieve this by taking the **negative log-probability of the correct answer** as our loss. This is known as the **Negative Log-Likelihood (NLL)** loss, or more commonly in the binary case, the **Binary Cross-Entropy (BCE) Loss**.

Let's look at the behavior of the negative logarithm function $-\log(p)$ where $p \in (0, 1]$:
* If $p = 1$ (perfect prediction), $-\log(1) = 0$ (the loss is zero).
* As $p \to 0$ (extremely poor prediction), $-\log(p) \to \infty$ (the loss penalizes the model exponentially).

We can now derive the full mathematical formula for the Binary Cross-Entropy loss $L$ for a single training example by applying fundamental logarithm rules:
1. **Product Rule**: $\log(A \cdot B) = \log(A) + \log(B)$
2. **Power Rule**: $\log(A^{B}) = B \cdot \log(A)$

Using the standard LaTeX alignment environment, the step-by-step algebraic derivation is as follows:

$$\begin{alignat*}{4}
&& L &= -\log p(y | \overrightarrow{x}) && \text{Definition of Negative Log-Likelihood Loss} \\
&&   &= -\log \left( \hat{y}^{y} \cdot (1 - \hat{y})^{1 - y} \right) && \text{Substitute the probability formulation} \\
&&   &= -\left( \log(\hat{y}^{y}) + \log((1 - \hat{y})^{1 - y}) \right) && \text{Apply logarithmic product rule: } \log(A \cdot B) = \log(A) + \log(B) \\
&&   &= -\left( y \cdot \log(\hat{y}) + (1 - y) \cdot \log(1 - \hat{y}) \right) && \text{Apply logarithmic power rule: } \log(A^{B}) = B \cdot \log(A) \\
&&   &= -y \cdot \log(\hat{y}) - (1 - y) \cdot \log(1 - \hat{y}) && \text{Distribute the negative sign to yield final BCE Loss}
\end{alignat*}$$

This final expression is our **Binary Cross-Entropy Loss** formula for a single example. When training over an entire dataset of $M$ examples, we take the average loss:

$$L_{\text{dataset}} = -\dfrac{1}{M} \sum\limits_{i=1}^{M} \left[ y^{(i)} \log(\hat{y}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)}) \right]$$

#### 1.2.3. Multi-Class Generalization and Alternative Loss Functions
While the formulation above applies to binary classification, the cross-entropy loss generalizes seamlessly to multi-class classification where the number of classes $C > 2$. In multi-class cross-entropy, the model predicts a probability distribution over all classes (usually via a Softmax activation), and the loss is the negative log-probability of the single true class:

$$L_{\text{multi-class}} = -\sum\limits_{c=1}^{C} y_{c} \log(\hat{y}_{c})$$

where $y_{c}$ is a one-hot encoded vector ($1$ for the correct class, $0$ otherwise) and $\hat{y}_{c}$ is the model's predicted probability for class $c$.

While Cross-Entropy is the standard for classification, other loss functions exist to suit different task paradigms:
* **Mean Squared Error (MSE)**: Primarily used for **regression** tasks (predicting continuous numerical values rather than discrete classes). It quantifies the average squared difference between predictions and targets:

$$\text{MSE} = \dfrac{1}{M} \sum\limits_{i=1}^{M} (y^{(i)} - \hat{y}^{(i)})^{2}$$

* **Kullback-Leibler (KL) Divergence**: Measures the statistical distance or divergence between two probability distributions. In deep learning, it is frequently used in tasks like **model distillation** (forcing a small "student" model to match the probability distribution of a large "teacher" model).
