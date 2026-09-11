# 1. Regularization Techniques for Neural Networks

Training deep neural networks for Natural Language Processing (NLP) involves optimizing millions—or billions—of parameters. In practice, standard optimization can easily lead to a state where the network memorizes the training data rather than learning underlying linguistic patterns. Regularization encompasses a set of techniques designed to prevent this behavior, ensuring that trained models generalize effectively to unseen evaluation and test data.

## 1.1 Overfitting: Definition, Diagnostics, and Root Causes

### 1.1.1 Definition and Generalization Gap
Overfitting is an undesirable learning behavior wherein a neural network achieves high predictive performance on the training dataset but performs poorly on new, unobserved data (such as the development or test sets). 

From a statistical perspective, the goal of machine learning is to minimize expected risk over the true underlying data distribution. Since the true distribution is inaccessible, we minimize empirical risk over a finite training set. The difference between empirical loss on the training set and expected loss on validation data is defined as the **generalization gap**:

$$\text{Generalization Gap} = \mathcal{L}_{\text{dev}}(\overrightarrow{\theta}) - \mathcal{L}_{\text{train}}(\overrightarrow{\theta})$$

where $\overrightarrow{\theta}$ represents the vectorized parameters of the network, $\mathcal{L}\_{\text{train}}(\overrightarrow{\theta})$ denotes the empirical training loss, and $\mathcal{L}\_{\text{dev}}(\overrightarrow{\theta})$ denotes the validation/development loss. A small generalization gap indicates robust generalization, whereas a rapidly expanding generalization gap signals severe overfitting.

### 1.1.2 Diagnostic Curves: Training Loss vs. Development Loss Behavior
Overfitting is diagnosed empirically by tracking loss curves over training epochs:

* **Initial Phase**: During early epochs, both training loss $\mathcal{L}\_{\text{train}}(\overrightarrow{\theta})$ and development loss $\mathcal{L}\_{\text{dev}}(\overrightarrow{\theta})$ decrease concurrently as the model captures general structural features of the data.
* **Inflection Point**: Beyond a specific training threshold (e.g., around epoch 30 in typical baseline runs), the trajectories diverge.
* **Overfitting Phase**: Training loss continues a monotonic decline toward zero as the network fits fine-grained noise and dataset-specific artifacts. Simultaneously, development loss begins to increase monotonically.

### 1.1.3 Primary Causes: Model Capacity vs. Dataset Size
Overfitting fundamentally stems from an imbalance between model expressive power and available supervision signal:

1. **Excessive Model Capacity**: A model with too little capacity (too few parameters or shallow architecture) suffers from underfitting and cannot capture complex linguistic relationships. Conversely, a model with excessive capacity has sufficient degrees of freedom to memorize noise and exact training instances.
2. **Insufficient Training Data Size**: When the dataset size $N$ is small relative to model parameter dimension $|\overrightarrow{\theta}|$, the empirical data sample does not adequately cover the true distribution, encouraging memorization over general feature extraction.

## 1.2 Overview of Mitigation Strategies

### 1.2.1 Model Capacity Reduction
The most direct approach to prevent memorization is constraining network expressive power by reducing the number of layers or hidden units per layer. By limiting $|\overrightarrow{\theta}|$, the network is structurally forced to learn compact, high-utility representations rather than memorizing individual training instances.

### 1.2.2 Dataset Expansion (Data Augmentation & Multitask Learning)
Increasing the volume and diversity of training signals expands empirical coverage of the data distribution:
* **Data Augmentation**: Generating synthetic training examples through domain-specific transformations (e.g., back-translation, token substitution, or noise injection).
* **Multitask Training**: Jointly training the network across multiple related NLP tasks simultaneously. Shared representations must satisfy requirements for diverse objectives, preventing the model from fitting task-specific noise.

### 1.2.3 Weight Penalties (L1/L2 Weight Regularization and Weight Constraints)
Weight penalties discourage large parameter magnitudes by incorporating an explicit penalty term into the objective function:

$$\mathcal{L}_{\text{regularized}}(\overrightarrow{\theta}) = \mathcal{L}_{\text{data}}(\overrightarrow{\theta}) + \lambda R(\overrightarrow{\theta})$$

where $\lambda > 0$ is a scalar regularization hyperparameter.

* **L2 Regularization (Ridge / Weight Decay)**: Penalizes the squared L2-norm of the parameters:
  
  $$R_{L2}(\overrightarrow{\theta}) = \dfrac{1}{2} \sum\limits_{i=1}^{K} w_i^2$$

* **L1 Regularization (Lasso)**: Penalizes the absolute values of parameters, inducing sparsity:

  $$R_{L1}(\overrightarrow{\theta}) = \sum\limits_{i=1}^{K} |w_i|$$

* **Weight Constraints**: Explicitly clip or project parameter vectors $\overrightarrow{w}$ onto a bounded sphere such that $\|\overrightarrow{w}\|_2 \le c$, preventing parameter growth.

## 1.3 Dropout Regularization

### 1.3.1 Core Mechanism: Random Unit and Connection Dropping
Introduced by Srivastava et al. (2014), dropout is a computationally efficient regularization technique that temporarily deactivates a randomly selected subset of hidden units (and their associated incoming and outgoing connections) during each forward training pass.

For a layer with activation vector $\overrightarrow{h}$, dropout applies a randomized element-wise binary mask vector $\overrightarrow{m}$:

$$\begin{alignat*}{4}
&& m_i &\sim \text{Bernoulli}(1 - p) && \text{for each unit } i \\
&& \widetilde{\overrightarrow{h}} &= \overrightarrow{m} \odot \overrightarrow{h} && \text{where } \odot \text{ denotes element-wise Hadamard product}
\end{alignat*}$$

where $p \in (0, 1)$ represents the dropout probability (the probability of dropping a unit). The selection of deactivated units is re-sampled independently for each training example or mini-batch.

### 1.3.2 Theoretical View: Ensemble Approximation of Thin Networks
Dropout prevents unit co-adaptation—a condition where specific neurons rely on the presence of other specific neurons to fix errors. 

Mathematically, applying dropout to a network with $N$ units effectively samples from an ensemble of $2^N$ distinct "thin" sub-networks with shared parameters. Training with dropout simulates training this exponential collection of sub-networks simultaneously. At inference time, rather than explicitly averaging predictions across $2^N$ models, the full unthinned network is executed with scaled weights (or scaled activations during training via *Inverted Dropout*), providing an efficient deterministic approximation of ensemble model averaging.

### 1.3.3 Dropout Probability ($p$) Hyperparameter Tuning
The dropout rate $p$ is a critical hyperparameter tuned on the validation set:
* Typical values range from $p = 0.1$ (light regularization for large datasets or shallow layers) up to $p = 0.5$ or $p = 0.7$ (strong regularization for dense, high-capacity layers).
* Setting $p$ too high induces underfitting by starving the network of information capacity, whereas setting $p$ too low renders regularization ineffective against overfitting.

### 1.3.4 PyTorch Paradigm: Training Mode (`model.train()`) vs. Evaluation Mode (`model.eval()`)
In PyTorch, dropout is implemented via the `nn.Dropout(p)` module. Because dropout alters network behavior between training and testing, explicit mode switching is required:

* **Training Mode (`model.train()`)**: Activates random mask sampling $\overrightarrow{m} \sim \text{Bernoulli}(1 - p)$ and scales active activations by $\dfrac{1}{1-p}$ (Inverted Dropout) to preserve expected activation magnitude.
* **Evaluation Mode (`model.eval()`)**: Deactivates stochastic masking entirely, allowing activations to pass deterministically without dropping units.

```python
import torch
import torch.nn as nn

# Define a simple module with Dropout
class TextClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, dropout_rate=0.3):
        super(TextClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.fc1(x))
        out = self.dropout(out)  # Behavior depends on model.train() vs model.eval()
        out = self.fc2(out)
        return out

# Execution Paradigm
model = TextClassifier(input_dim=100, hidden_dim=50, num_classes=2, dropout_rate=0.3)

# 1. Training Phase
model.train()  # Activates nn.Dropout
# Forward pass, loss computation, backward pass, optimizer step...

# 2. Evaluation Phase
model.eval()   # Deactivates nn.Dropout for deterministic inference
with torch.no_grad():
    # Forward pass on development/test set...
    pass
```

## 1.4 Early Stopping

### 1.4.1 Mechanics and the Patience Hyperparameter
Early stopping is an algorithmic regularization strategy that monitors model performance on a held-out validation/development dataset throughout training and halts the training process once evaluation metrics stop improving.

The core mechanism relies on a hyperparameter called **patience** ($\tau$):
1. Evaluate validation performance (e.g., validation loss or accuracy) at the end of each training epoch or checkpoint interval.
2. Track the historical best validation performance $\mathcal{L}\_{\text{best}}$ and preserve the corresponding model parameter weights $\overrightarrow{\theta}\_{\text{best}}$.
3. Maintain a step counter $k$ tracking consecutive evaluation steps without metric improvement.
4. If an evaluation step yields no improvement over $\mathcal{L}\_{\text{best}}$, increment $k \leftarrow k + 1$. If performance improves, reset $k \leftarrow 0$ and update $\overrightarrow{\theta}\_{\text{best}}$.
5. Terminate training when $k = \tau$ (patience limit reached), and restore parameter weights $\overrightarrow{\theta}\_{\text{best}}$ as the final model.

### 1.4.2 Dual Benefits: Preventing Overfitting and Saving Compute Time
Early stopping provides two distinct operational advantages:
1. **Regularization**: Halts parameter updates before the network enters the severe overfitting regime, preserving optimal generalization capacity.
2. **Compute Efficiency**: Significantly reduces GPU time and energy expenditure by eliminating redundant epochs after model convergence.

### 1.4.3 Comparison: Patience-Based Stopping vs. Fixed Max-Epoch Checkpointing
An alternative paradigm is training for a fixed total duration (e.g., maximum limit of $M = 500$ epochs) and selecting the checkpoint corresponding to the lowest development loss.

* **Patience-Based Early Stopping**: Dynamically terminates execution as soon as degradation is sustained for $\tau$ steps. Achieves regularization and saves computational runtime.
* **Fixed Max-Epoch Checkpointing**: Executes all $M$ epochs regardless of validation loss behavior, selecting $\overrightarrow{\theta}_{\text{best}}$ post-hoc. While it achieves equivalent model regularization, it forfeits computational efficiency by running unneeded epochs past convergence.

# 2. Optimization Algorithms

## 2.1 Limitations of Vanilla Stochastic Gradient Descent (SGD)

### 2.1.1 Standard SGD Update Mechanics
In standard neural network training, parameters are updated iteratively using Stochastic Gradient Descent (SGD). Given a vector of trainable parameters $\overrightarrow{w} \in \mathbb{R}^d$ and an objective loss function $L(\overrightarrow{w})$, the gradient vector at step $t$ is defined as:

$$\overrightarrow{g}_t = \nabla_{\overrightarrow{w}} L(\overrightarrow{w}_t)$$

The standard SGD parameter update equation modifies model parameters by stepping in the direction opposite to the current gradient vector:

$$\overrightarrow{w}_{t+1} = \overrightarrow{w}_t - \eta \overrightarrow{g}_t$$

where $\eta > 0$ represents the global scalar learning rate.

### 2.1.2 Hyperparameter Sensitivity of Global Learning Rate ($\,\eta\,$)
Vanilla SGD relies entirely on a single global learning rate $\eta$ applied uniformly across all parameter dimensions and throughout the entirety of training:
* **Setting $\eta$ Too Small**: Leads to extremely sluggish convergence rates, causing the optimizer to get stuck in local plateaus or consume excessive compute budget.
* **Setting $\eta$ Too Large**: Causes parameter updates to overshoot local minima, inducing severe loss oscillations or catastrophic divergence where loss explodes to infinity.

### 2.1.3 Uniform Parameter Scaling Limitations
Vanilla SGD applies identical learning rate scaling $\eta$ to every single weight in the network regardless of individual gradient magnitudes:
* **Frequent / Dense Features**: Receive frequent large gradient updates, which can destabilize learning unless $\eta$ is small.
* **Infrequent / Sparse Features**: Receive small or zero gradient updates on most steps, causing their learning to stall if $\eta$ is tuned conservatively for dense features.

### 2.1.4 Pathology of Oscillations in Ill-Conditioned Ravines
In complex loss landscapes featuring steep ravines (where surface curvature is significantly steeper along one coordinate direction than another), vanilla SGD suffers from severe oscillatory behavior:
* Gradients across the steep ravine walls are very large in magnitude and frequently flip signs from step to step.
* Gradients along the gentle ravine floor toward the minimum are small in magnitude.
* Vanilla SGD spends most of its step capacity oscillating back and forth across the steep walls rather than moving along the floor toward the optimum.

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Vanilla SGD in PyTorch
model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Single Optimization Step
optimizer.zero_grad()
outputs = model(torch.randn(5, 10))
loss = outputs.sum()
loss.backward()
optimizer.step()
```

---

## 2.2 SGD with Momentum

### 2.2.1 Exponentially Weighted Averages of Historical Gradients
To overcome the oscillatory behavior of vanilla SGD, SGD with momentum incorporates historical gradient trajectory into parameter updates. The algorithm maintains an exponentially weighted moving average of past gradient vectors, termed the velocity vector $\overrightarrow{v}_t$.

The update equations at iteration step $t$ are given by:

$$\overrightarrow{v}_t = \gamma \overrightarrow{v}_{t-1} + \eta \overrightarrow{g}_t$$

$$\overrightarrow{w}_{t+1} = \overrightarrow{w}_t - \overrightarrow{v}_t$$

where $\gamma \in [0, 1)$ represents the momentum decay coefficient (typically set to $0.9$).

### 2.2.2 Physical Intuition: Heavy Ball Rolling Down a Hilly Surface
The mathematical intuition behind momentum mirrors a heavy ball rolling down a physical loss surface:
* **Oscillation Dampening**: Across steep ravine walls where gradients frequently flip signs (e.g., $+g$ then $-g$), historical terms in $\overrightarrow{v}_t$ cancel each other out, smoothing lateral oscillations.
* **Accumulated Acceleration**: Along persistent directions where gradients consistently point toward the minimum, momentum terms accumulate, accelerating velocity down the floor toward the optimum.

### 2.2.3 Velocity Vector ($\overrightarrow{v}_t$) as 1st Moment of Gradients
From a statistical perspective, the velocity vector $\overrightarrow{v}_t$ in SGD with momentum acts as an un-normalized estimate of the first moment (the mean) of historical gradients $\mathbb{E}[\overrightarrow{g}_t]$. It tracks the primary directional vector of past steps.

### 2.2.4 Momentum Hyperparameter ($\gamma$) and Memory Horizon Unrolling
The momentum coefficient $\gamma$ dictates the effective memory horizon of past steps. Expanding $\overrightarrow{v}_t$ recursively reveals the exponentially decaying weights applied to past gradients:

$$\overrightarrow{v}_t = \eta \sum_{k=0}^{t} \gamma^{t-k} \overrightarrow{g}_k$$

The effective horizon of historical steps is approximately $\frac{1}{1 - \gamma}$ steps (e.g., for $\gamma = 0.9$, the optimizer effectively averages over the past $10$ steps).

```python
# SGD with Momentum in PyTorch
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
```

---

## 2.3 Adaptive Learning Rate Optimizers (AdaDelta & Adam)

### 2.3.1 AdaDelta: Dynamic Parameter-Specific Learning Rate Rescaling
Rather than using a single global learning rate $\eta$ for all parameters, adaptive optimizers adjust step sizes dynamically per parameter based on historical gradient statistics:
* **AdaDelta** (Zeiler, 2012) dynamically rescales learning rates per parameter using an exponentially decaying average of squared gradients.
* Parameters with large historical gradients are scaled down to ensure numerical stability.
* Parameters with small or sparse historical gradients are scaled up to maintain steady learning progress.

### 2.3.2 Adam Architecture: 1st Moment ($\overrightarrow{m}_t$) and 2nd Uncentered Moment ($\overrightarrow{v}_t$)
**Adam** (Adaptive Moment Estimation; Kingma & Ba, 2014) combines Momentum (tracking 1st moment) and RMSprop/AdaDelta (tracking 2nd uncentered moment).

For a gradient vector $\overrightarrow{g}_t$, Adam computes two exponential moving averages:

$$\overrightarrow{m}_t = \beta_1 \overrightarrow{m}_{t-1} + (1 - \beta_1) \overrightarrow{g}_t \quad \text{(1st Moment: Mean)}$$

$$\overrightarrow{v}_t = \beta_2 \overrightarrow{v}_{t-1} + (1 - \beta_2) \overrightarrow{g}_t^2 \quad \text{(2nd Uncentered Moment: Variance)}$$

where $\overrightarrow{g}_t^2$ denotes element-wise squaring.

### 2.3.3 Notation Disambiguation: Physics Notation ($\overrightarrow{v}_t$ in SGD) vs. Statistical Notation ($\overrightarrow{v}_t$ in Adam)
A common point of confusion stems from variable naming in original research papers:
* **In SGD with Momentum (Physics Notation)**: $\overrightarrow{v}_t$ stands for **Velocity**, tracking the 1st moment (gradient direction).
* **In Adam (Statistical Notation)**: $\overrightarrow{v}_t$ stands for **Variance** (2nd moment $\mathbb{E}[\overrightarrow{g}_t^2]$), tracking squared gradient magnitude.

### 2.3.4 Structural Equivalence: Momentum Velocity ($\,\overrightarrow{v}_t\,$) $\equiv$ Adam 1st Moment ($\,\overrightarrow{m}_t\,$)
To align the mathematical concepts across optimizers:
* SGD with Momentum's velocity vector $\overrightarrow{v}_t$ corresponds structurally to Adam's first moment estimate $\overrightarrow{m}_t$.
* SGD with Momentum does **not** track a 2nd moment, whereas Adam tracks both the 1st moment ($\overrightarrow{m}_t$) and 2nd moment ($\overrightarrow{v}_t$).

### 2.3.5 Adam Hyperparameters: $\beta_1$, $\beta_2$, and PyTorch `betas` Tuple
Adam introduces two exponential decay hyperparameters:
* **$\beta_1$ (1st Moment Decay)**: PyTroch Default $0.9$. Controls momentum memory horizon.
* **$\beta_2$ (2nd Moment Decay)**: PyTroch Default $0.999$ Controls second-moment variance memory horizon.

In PyTorch, these are passed via the `betas` tuple:

```python
import torch.optim as optim

optimizer = optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
```

### 2.3.6 Zero-Initialization Bias Problem ($\overrightarrow{m}_0 = \overrightarrow{0}, \overrightarrow{v}_0 = \overrightarrow{0} $)
Because $\overrightarrow{m}_0$ and $\overrightarrow{v}_0$ are initialized to zero vectors at step $t=0$, raw moving averages $\overrightarrow{m}_t$ and $\overrightarrow{v}_t$ are heavily biased toward zero during initial training steps (e.g., at $t=1$, $\overrightarrow{m}_1 = (1 - \beta_1)\overrightarrow{g}_1 = 0.1\overrightarrow{g}_1$).

### 2.3.7 Bias Correction Derivations ($\,\hat{\overrightarrow{m}}_t\,$ and $\,\hat{\overrightarrow{v}}_t\,$) and Convergence Behavior ($t \to \infty$)
To eliminate initial zero-bias, Adam computes bias-corrected estimates by dividing by $(1 - \beta^t)$:

$$\hat{\overrightarrow{m}}_t = \dfrac{\overrightarrow{m}_t}{1 - \beta_1^t}$$

$$\hat{\overrightarrow{v}}_t = \dfrac{\overrightarrow{v}_t}{1 - \beta_2^t}$$

* At $t = 1$: $1 - \beta_1^1 = 0.1$, so $\hat{\overrightarrow{m}}_1 = \frac{0.1\overrightarrow{g}_1}{0.1} = \overrightarrow{g}_1$, providing an unbiased estimate immediately.
* As $t \to \infty$: $\beta_1^t \to 0$ and $\beta_2^t \to 0$, causing $1 - \beta^t \to 1$. Consequently, $\hat{\overrightarrow{m}}_t \to \overrightarrow{m}_t$ and $\hat{\overrightarrow{v}}_t \to \overrightarrow{v}_t$.

The weight update rule combines both bias-corrected terms:

$$\overrightarrow{w}_{t+1} = \overrightarrow{w}_t - \dfrac{\eta}{\sqrt{\hat{\overrightarrow{v}}_t} + \epsilon} \odot \hat{\overrightarrow{m}}_t$$

### 2.3.8 Coordinate-wise (Element-wise) Rescaling vs. Vector $L_2$ Normalization
Adam rescales step sizes per parameter coordinate:
* **Vector $L_2$ Normalization** ($\frac{\overrightarrow{g}}{\|\overrightarrow{g}\|_2}$): Scales the entire vector by a single scalar length, preserving directional angles.
* **Adam Coordinate-wise Rescaling**: Divides each component by $\sqrt{\hat{\overrightarrow{v}}_t} + \epsilon$ (its historical RMS value), adjusting step sizes per dimension independently.

### 2.3.9 Mathematical Scale Invariance Property of Adam
If the loss function or gradients are multiplied by a constant scalar multiplier $c > 0$, Adam's effective update step remains unchanged:

$$\dfrac{c \cdot \hat{\overrightarrow{m}}_t}{\sqrt{c^2 \cdot \hat{\overrightarrow{v}}_t} + \epsilon} \approx \dfrac{\hat{\overrightarrow{m}}_t}{\sqrt{\hat{\overrightarrow{v}}_t}}$$

The scalar $c$ cancels out, making Adam step sizes invariant to overall gradient magnitude scaling.

### 2.3.10 Bounded Step Size Behavior Governed by Global Learning Rate ($\,\eta\,$)
Because $\hat{\overrightarrow{m}}_t$ and $\sqrt{\hat{\overrightarrow{v}}_t}$ share comparable magnitude scales, the term $\frac{\hat{\overrightarrow{m}}_t}{\sqrt{\hat{\overrightarrow{v}}_t}}$ is bounded roughly in $[-1, 1]$. Thus, the maximum step size along any coordinate is bounded by the global learning rate $\eta$.

### 2.3.11 Performance Limitations of Standard Adam relative to SGD with Momentum
Despite fast initial convergence, standard Adam paired with traditional $L_2$ regularization sometimes converges to worse generalization solutions than SGD with momentum on complex vision and NLP tasks.

---

## 2.4 Weight Decay, $L_2$ Regularization, and AdamW

### 2.4.1 Distinction and Independence of Weight Decay and $L_2$ Regularization
While often used interchangeably, **Weight Decay** and **$L_2$ Regularization** are distinct concepts:
* **$L_2$ Regularization**: Adds a quadratic penalty term $\frac{1}{2}\lambda \|\overrightarrow{w}\|^2$ to the loss function $\mathcal{L}(\overrightarrow{w})$, producing a modified gradient $\overrightarrow{g}_t + \lambda \overrightarrow{w}_t$.
* **Weight Decay**: Subtracts a proportion $\eta \lambda \overrightarrow{w}_t$ directly from parameters during update: $\overrightarrow{w}\_{t+1} = (1 - \eta \lambda)\overrightarrow{w}_t - \dots$

### 2.4.2 Mathematical Equivalence of $L_2$ Regularization and Weight Decay in Vanilla SGD
In standard SGD, adding an $L_2$ regularization penalty $\dfrac{\lambda}{2} \|\overrightarrow{w}\|^2$ to the loss function $L(\overrightarrow{w})$ is mathematically identical to applying explicit weight decay:

$$\begin{alignat*}{4}
&& \nabla_{\overrightarrow{w}} \left( L(\overrightarrow{w}) + \dfrac{\lambda}{2} \|\overrightarrow{w}\|^2 \right) &= \nabla_{\overrightarrow{w}} L(\overrightarrow{w}) + \lambda \overrightarrow{w} && \text{Compute gradient of regularized loss} \\
&& \overrightarrow{w}_{t+1} &= \overrightarrow{w}_t - \eta \left( \overrightarrow{g}_t + \lambda \overrightarrow{w}_t \right) && \text{Substitute into SGD update step} \\
&& &= (1 - \eta \lambda) \overrightarrow{w}_t - \eta \overrightarrow{g}_t && \text{Rearrange terms to isolate weight decay}
\end{alignat*}$$



Here, $L_2$ regularization is **mathematically identical** to direct weight decay.


### 2.4.3 Breakdown of Equivalence in Adaptive Optimizers (Loshchilov & Hutter, 2017)
Loshchilov & Hutter (2017) demonstrated that in adaptive algorithms like Adam, $L_2$ regularization and Weight Decay are **NOT equivalent**.

The mechanism behind why the modified gradient enters both moment estimates:
1. **$L_2$ Regularization Modifies the Loss First**: It adds a weight penalty directly to the loss function ($\mathcal{L}_{\text{total}} = \mathcal{L} + \frac{1}{2}\lambda \|\overrightarrow{w}\|^2$).
2. **Backpropagation Outputs a Single Combined Gradient**: Autograd computes the gradient of $\mathcal{L}_{\text{total}}$, producing the modified gradient $\overrightarrow{g}'_t = \overrightarrow{g}_t + \lambda \overrightarrow{w}_t$.
3. **Adam Blindly Processes $\overrightarrow{g}'_t$**: Adam does not separate the loss gradient from the weight penalty—it feeds $\overrightarrow{g}'_t$ directly into both moving average estimates:
   * **1st Moment ($\overrightarrow{m}_t$)**: tracks $\overrightarrow{g}'_t = \overrightarrow{g}_t + \lambda \overrightarrow{w}_t$
   * **2nd Moment ($\overrightarrow{v}_t$)**: tracks $(\overrightarrow{g}'_t)^2 = (\overrightarrow{g}_t + \lambda \overrightarrow{w}_t)^2$

As a result, when $L_2$ regularization is applied to Adam, the weight update equation becomes:

$$\overrightarrow{w}_{t+1} = \overrightarrow{w}_t - \dfrac{\eta}{\sqrt{\hat{\overrightarrow{v}}_t} + \epsilon} \odot \left( \hat{\overrightarrow{m}}_t + \lambda \overrightarrow{w}_t \right)$$

### 2.4.4 Rescaling Distortion of $L_2$ Penalty by Adaptive Variance ($\,\sqrt{\hat{\overrightarrow{v}}_t}\, $) in Adam
Because the $L_2$ penalty term $\lambda \overrightarrow{w}_t$ is divided by $\sqrt{\hat{\overrightarrow{v}}_t} + \epsilon$:
* Parameters with **large historical gradients** (large $\sqrt{\hat{\overrightarrow{v}}_t}$) have their regularization penalty suppressed / scaled down **instead of receiving full regularization**.
* Parameters with **small historical gradients** (small $\sqrt{\hat{\overrightarrow{v}}_t}$) have their regularization penalty amplified / scaled up **instead of being regularized at a constant rate**.

This distorts regularization, penalizing small-gradient weights disproportionately and failing to regularize large-gradient weights.

### 2.4.5 Why Adam + $L_2$ Regularization Underperforms Standard Adam
Because of this adaptive distortion, combining standard Adam with traditional $L_2$ regularization leads to sub-optimal weight shrinkage and inferior test-set generalization compared to SGD with momentum.

### 2.4.6 AdamW Architecture: Decoupling Weight Decay directly from Gradient Computation
**AdamW** resolves this issue by **decoupling weight decay** from gradient moment estimations. Weight decay is applied directly to the parameters *after* computing the adaptive step:

$$\overrightarrow{w}_{t+1} = (1 - \eta \lambda) \overrightarrow{w}_t - \dfrac{\eta}{\sqrt{\hat{\overrightarrow{v}}_t} + \epsilon} \odot \hat{\overrightarrow{m}}_t$$

```python
# AdamW in PyTorch
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
```

### 2.4.7 Generalization Advantages of AdamW over SGD, Standard Adam, and Adam + $L_2$
By restoring proper weight decay scaling independent of gradient magnitudes, AdamW yields significantly improved generalization performance, becoming the standard optimizer for modern Transformer models (e.g., BERT, GPT, LLaMA).

## 2.5 Practical Optimizer Selection Criteria

Selecting the optimal optimization algorithm requires empirical evaluation on the validation dataset:

1. **No Single Universal Winner**: AdamW is generally preferred for Transformer architectures, while SGD with Momentum often remains highly competitive for standard convolutional vision models.  **However, No single optimization algorithm guarantees superior performance across all neural network architectures and datasets**.
2. **Empirical Benchmarking Protocol**:
   * Begin with **AdamW** as a robust default for Transformer models and deep NLP architectures due to fast convergence and proper weight decay behavior.
   * Evaluate **SGD with Momentum** with careful learning rate scheduling when seeking peak generalization performance on computer vision or standard feedforward/recurrent tasks.
   * **Hyperparameter Tuning**: Tune key hyperparameters ($\eta$, $\lambda$, $\beta_1$, $\beta_2$) systematically for each optimizer rather than relying solely on default settings.
   * Compare multiple optimizers on the development set (`val_loss` / validation metrics) to select the final training configuration.

PyTorch provides ready-to-use implementations of these algorithms in `torch.optim`:

```python
# Standard Optimizer Choices in PyTorch
sgd_optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
adadelta_optimizer = optim.Adadelta(model.parameters(), lr=1.0)
adam_optimizer = optim.Adam(model.parameters(), lr=0.001)
adamw_optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
```

# 3. Efficient Model Training with Mixed Precision

## 3.1 Exponential Growth of NLP Model Parameters
In recent years, Natural Language Processing (NLP) architectures have experienced exponential growth in parameter scale. As model capacity increases, performance across complex language understanding and generation tasks improves significantly.

The historical trajectory of parameter scaling in modern Large Language Models (LLMs) highlights this growth:
* **GPT-1 (2018)**: Approximately $117 	\text{ million}$ ($1.17 	\times 10^8$) parameters.
* **GPT-2 (2019)**: Approximately $1.5 	\text{ billion}$ ($1.5 	\times 10^9$) parameters.
* **GPT-3 (2020)**: Approximately $175 	\text{ billion}$ ($1.75 	\times 10^{11}$) parameters.
* **GPT-3.5 (2022)**: Approximately $200 	\text{ billion}$ ($2.0 	\times 10^{11}$) parameters.
* **GPT-4 (2024)**: Approximately $1.5 	\text{ trillion}$ ($1.5 	\times 10^{12}$) parameters.

While scaling parameter count enhances model capacity and generalization, it imposes severe computational and hardware bottlenecks:
1. **Memory Capacity Constraints**: Storing trillions of high-precision parameters, activation maps, optimizer states, and gradient vectors rapidly exhausts available High Bandwidth Memory (HBM) on modern Graphics Processing Units (GPUs).
2. **Compute and Bandwidth Throughput**: Executing high-precision floating-point operations (FLOPs) across billions of parameters increases training latency and energy consumption.

To mitigate these challenges without sacrificing convergence or final model accuracy, Micikevicius et al. (2018) introduced **Mixed Precision Training**.

## 3.2 Fundamentals of Reduced Precision Numerical Representations

### 3.2.1 Floating-Point Formats: FP32 vs. FP16 vs. BF16
Standard deep learning frameworks traditionally conduct all computations in single-precision floating-point format (**Float32** or **FP32**). Mixed precision training substitutes single-precision arithmetic with half-precision formats (**Float16 / FP16** or **BFloat16 / BF16**) where appropriate.

The bit allocation for these floating-point representations according to IEEE 754 standards is structured as follows:

| Format | Total Bits | Sign Bit | Exponent Bits | Mantissa (Fraction) Bits | Dynamic Range | Relative Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Float32 (FP32)** | $32$ | $1$ | $8$ | $23$ | $\approx 10^{-38} 	\text{ to } 10^{38}$ | High ($\approx 7$ decimal digits) |
| **Float16 (FP16)** | $16$ | $1$ | $5$ | $10$ | $\approx 6.1 	\times 10^{-5} 	\text{ to } 65504$ | Moderate ($\approx 3	\text{--}4$ decimal digits) |
| **BFloat16 (BF16)**| $16$ | $1$ | $8$ | $7$ | $\approx 10^{-38} 	\text{ to } 10^{38}$ | Lower ($\approx 2	\text{--}3$ decimal digits) |

### 3.2.2 Efficiency Gains of Reduced Precision
Transitioning from $32$-bit to $16$-bit representations yields three primary hardware efficiency advantages:
1. **Memory Storage Reduction**: Storing weights, activations, and gradients in $16$-bit format cuts peak GPU VRAM memory footprint by $50\%$.
2. **Memory Bandwidth Optimization**: Halving data representation size doubles data transfer rates across GPU memory buses, reducing memory-bound bottlenecking during matrix multiplications.
3. **Compute Throughput Acceleration**: Modern GPU architectures (such as NVIDIA Tensor Cores) feature dedicated hardware units capable of executing $16$-bit matrix math operations at up to $2	\times	\text{--}8	\times$ higher theoretical TFLOPS compared to $32$-bit single-precision operations.

These efficiency gains allow researchers to train significantly larger architectures and expand batch sizes on existing hardware infrastructure.

## 3.3 Numerical Challenges in Half-Precision Training

Despite hardware throughput gains, naive substitution of FP32 with FP16 leads to severe training instability or complete model divergence due to two numerical pathologies:

### 3.3.1 Gradient Underflow (Vanishing Small Gradients)
Due to FP16's narrow $5$-bit exponent range, the smallest positive normalized representable number is $2^{-14} \approx 6.1 	\times 10^{-5}$ (and absolute minimum subnormal is $\approx 5.9 	\times 10^{-8}$). 

During backpropagation in deep networks, many gradient values $\overrightarrow{g}$ are extremely small (e.g., $10^{-6}$ or smaller). In pure FP16, any gradient magnitude $|\overrightarrow{g}| < 6.1 	\times 10^{-5}$ falls below the representable floor and **underflows to absolute zero** ($0.0$). Consequently, parameters receiving these small gradients cease learning entirely.

### 3.3.2 Truncation and Precision Loss in Weight Updates
When updating parameters via gradient descent:

$$\overrightarrow{w}_{t+1} = \overrightarrow{w}_t - \eta \overrightarrow{g}_t$$

If weight parameter $w \in \mathbb{R}$ has a relatively large magnitude (e.g., $1.0$) while the step magnitude $\eta g$ is small (e.g., $10^{-4}$), adding them together in FP16 causes precision truncation. Because FP16's mantissa contains only $10$ bits, shifting binary points to align exponents drops the lower bits of the small step size, resulting in $w_{t+1} = w_t$ and making the weight update ineffective.

## 3.4 Key Techniques to Maintain FP32 Accuracy

To eliminate numerical pathologies and achieve exact accuracy parity with FP32 networks, Micikevicius et al. (2018) established three complementary techniques.

### 3.4.1 Technique 1: Master Copy of Weights in Float32
To prevent precision loss during parameter updates, the optimizer maintains a high-precision FP32 master copy of all trainable model weights $\overrightarrow{w}\_{	\text{master}}$.

The operational workflow proceeds as follows:
1. **Forward Pass**: The FP32 master weights $\overrightarrow{w}_{	\text{master}}$ are cast down to FP16 weights $\overrightarrow{w}\_{	\text{FP16}}$. Activations and output logits are computed in FP16.
2. **Backward Pass**: Gradients $\overrightarrow{g}\_{	\text{FP16}}$ are computed and accumulated in FP16.
3. **Optimizer Update Step**: The FP16 gradients are converted to FP32 ($\overrightarrow{g}\_{	\text{FP32}}$) and applied directly to update the FP32 master weights:

$$\overrightarrow{w}\_{	\text{master}}^{(t+1)} = \overrightarrow{w}\_{	\text{master}}^{(t)} - \eta \cdot \text{OptimizerStep}\left(\overrightarrow{g}\_{	\text{FP32}}^{(t)} \right)$$

4. The updated FP32 master weights are then cast back to FP16 for the subsequent forward iteration.

Maintaining this master copy ensures that tiny incremental parameter updates accumulate correctly over thousands of steps without truncation errors. Empirical benchmarks confirm that training without the FP32 master copy leads to significantly higher training loss and poor validation performance.

### 3.4.2 Technique 2: Loss Scaling
To prevent gradient underflow during backpropagation under FP16, **Loss Scaling** shifts small gradient values into FP16's representable dynamic range.

The mathematical derivation of loss scaling relies on the linearity of differentiation:

$$\begin{aligned}
\mathcal{L}_{\text{scaled}} &= S \cdot \mathcal{L} && \text{Multiply scalar loss by scale factor } S > 1 \\
\overrightarrow{g}_{\text{scaled}} &= \nabla_{\overrightarrow{w}} \mathcal{L}_{\text{scaled}} && \text{Compute backpropagation} \\
&= \nabla_{\overrightarrow{w}} \left( S \cdot \mathcal{L} \right) \\
&= S \cdot \nabla_{\overrightarrow{w}} \mathcal{L} && \text{Because linearity of gradient operator } \nabla \\
&= S \cdot \overrightarrow{g} && \text{All gradients scaled by factor } S
\end{aligned}$$

By choosing an appropriate scale factor $S$ (e.g., $S = 1024 = 2^{10}$ or dynamic scaling), gradient values that would otherwise underflow below $6.1 \times 10^{-5}$ are shifted upward into representable FP16 range.

Before the optimizer updates parameters, the scaled gradients are unscaled by dividing by $S$:

$$\overrightarrow{g} = \dfrac{\overrightarrow{g}_{\text{scaled}}}{S}$$

#### Dynamic Loss Scaling Algorithm
In modern frameworks, scale factor $S$ is adjusted dynamically:
1. Initialize $S$ to a large value (e.g., $2^{16} = 65536$).
2. Check unscaled gradients for overflow (`Inf` or `NaN` values).
3. If `Inf` or `NaN` is detected: skip parameter update step, discard current batch, and reduce scale factor (e.g., $S \leftarrow \dfrac{S}{2}$).
4. If no overflow occurs for $N$ consecutive steps (e.g., $N = 2000$): execute parameter update and increase scale factor (e.g., $S \leftarrow 2S$).

### 3.4.3 Technique 3: Mixed Precision Arithmetic and Accumulation Rules
Neural network operations are categorized into three operational classes to determine exact floating-point precision casting rules:

1. **Vector Dot Products (Matrix Multiplications / Linear Layers)**:
   * Multiplications are executed in FP16 to utilize high-speed GPU Tensor Cores.
   * Partial multiplication products are accumulated in FP32 to preserve precision before casting back to FP16 for storage:

$$\text{DotProduct}(\overrightarrow{a}, \overrightarrow{b}) = \text{Cast}_{\text{FP16}}\left( \sum_{i=1}^{N}\limits \text{Cast}_{\text{FP32}}\left(a_i^{(\text{FP16})} \cdot b_i^{(\text{FP16})}\right) \right)$$

2. **Reductions (Softmax, Layer Normalization, Batch Normalization, Loss Sums)**:
   * Operations involving sum reductions over large dimension tensors are executed entirely in FP32. Computing sums or variances in FP16 leads to catastrophic cancellation or numerical overflow.
3. **Pointwise Operations (Activations like ReLU/GELU, Element-wise Addition)**:
   * Memory bandwidth-bound element-wise operations can be executed safely in either FP16 or FP32 without impacting stability.

## 3.5 PyTorch Implementation Paradigm (`torch.cuda.amp`)

PyTorch provides automatic mixed precision support through the `torch.cuda.amp` module via two core components:
1. **`torch.cuda.amp.autocast()`**: A context manager that automatically selects optimal precision (FP16/FP32) for each layer operation during the forward pass.
2. **`torch.cuda.amp.GradScaler()`**: An object that manages dynamic loss scaling, overflow detection, gradient unscaling, and optimizer stepping.

### 3.5.1 Complete PyTorch Mixed Precision Training Loop

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

# 1. Model, Optimizer, and Loss Function Setup
model = nn.Sequential(
    nn.Linear(1024, 2048),
    nn.GELU(),
    nn.Linear(2048, 10)
).cuda()

optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
criterion = nn.CrossEntropyLoss()

# 2. Initialize Automatic GradScaler
scaler = GradScaler()

# 3. Training Loop Step
for inputs, targets in dataloader:
    inputs, targets = inputs.cuda(), targets.cuda()
    optimizer.zero_grad()

    # Forward pass under automatic precision casting
    with autocast():
        outputs = model(inputs)
        loss = criterion(outputs, targets)

    # Backward pass with scaled loss
    scaler.scale(loss).backward()

    # Unscale gradients, check for Inf/NaN, step optimizer, and update scale factor
    scaler.step(optimizer)
    scaler.update()
```

## 3.6 Summary of Mixed Precision Benefits
Mixed precision training requires no architectural changes or hyperparameter adjustments:
* **Memory Savings**: Reduces GPU VRAM consumption by up to $50\%$.
* **Speedup**: Delivers $2\times\text{--}4\times$ faster training throughput on modern GPU hardware equipped with Tensor Cores.
* **Accuracy Parity**: Maintains mathematical convergence and model accuracy identical to pure FP32 single-precision training across vision, speech, and transformer-based NLP tasks.
