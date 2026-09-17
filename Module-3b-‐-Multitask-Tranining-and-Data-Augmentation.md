## 1. Overview and Foundations of Multitask Training (MTL)

### 1.1 Definition and Core Motivation
Multitask Training (MTL) is a learning paradigm in Natural Language Processing (NLP) where a neural network is trained to optimize multiple objective functions simultaneously across two or more tasks. Emerging as a popular methodology around 2017 prior to the widespread dominance of single-task fine-tuning pipelines, MTL serves as a primary tool for enabling deep learning models to perform effectively in low-resource settings.

#### 1.1.1 Main Tasks vs. Auxiliary Tasks in Low-Resource Settings
In practical NLP scenarios, developers frequently encounter target applications characterized by a severe shortage of annotated data—referred to as the **main task** (or target task). Training a high-capacity deep neural network exclusively on a tiny dataset for the main task often leads to severe overfitting and poor generalization.

To mitigate data scarcity, MTL leverages one or more **auxiliary tasks** (or helping tasks) for which richer, higher-volume annotated datasets exist. By optimizing a joint loss function over both main and auxiliary objectives, the network transfers general linguistic knowledge and representations from the data-rich auxiliary tasks to boost performance on the main target task.

#### 1.1.2 Multitask Training (Simultaneous) vs. Pre-training & Fine-tuning (Sequential)
While both Multitask Training and Pre-training/Fine-tuning frameworks aim to improve low-resource target task performance using transfer learning, they differ fundamentally in their temporal execution:

* **Multitask Training (Simultaneous Transfer)**: The model sees and updates its parameters on the main task and all auxiliary tasks at the exact same time during a single training process. The total loss is computed as a weighted sum of individual task losses:

$$L_{\text{total}} = \sum\limits_{i=1}^{T} \alpha_i \cdot L_i$$

where $T$ denotes the total number of tasks, $L_i$ represents the task-specific loss, and $\alpha_i$ represents the scalar weight coefficient assigned to task $i$.

The total gradient with respect to the shared encoder parameters $\theta$ is derived as follows:

$$\begin{alignat*}{4}
&& \nabla_{\theta} L_{\text{total}} &= \nabla_{\theta} \left( \sum\limits_{i=1}^{T} \alpha_i \cdot L_i(\theta, \phi_i) \right) && \text{Definition of joint multitask loss} \\
&& &= \sum\limits_{i=1}^{T} \alpha_i \cdot \nabla_{\theta} L_i(\theta, \phi_i) && \text{Linearity of the gradient operator } \nabla_{\theta} \\
\end{alignat*}$$

* **Pre-training & Fine-tuning (Sequential Transfer)**: The model first observes a data-rich source task (e.g., Masked Language Modeling) during pre-training to learn general language representations, and subsequently adapts its parameters on the target task during a second, sequential fine-tuning phase.

| Trait | Multitask Training (MTL) | Pre-training & Fine-tuning |
| :--- | :--- | :--- |
| **Exposure Timing** | Main and auxiliary tasks are trained **simultaneously**. | Source task and target task are trained **sequentially**. |
| **Objective Function** | Single joint multi-objective loss function. | Separate loss functions for pre-training and fine-tuning stages. |
| **Primary Goal** | Joint feature learning, overfitting prevention, parameter sharing. | General linguistic representation learning followed by task adaptation. |

### 1.2 Data Characteristics and Model Setup

#### 1.2.1 Non-Overlapping Datasets and Disjoint Annotations
A common misconception regarding multitask training is that every input example must possess annotations for all target tasks (e.g., a single sentence labeled for both Part-of-Speech tagging and Sentiment Analysis).

In standard NLP multitask training, datasets across different tasks can be **completely disjoint**. An input instance belonging to dataset $D_A$ for Task A does not need any corresponding annotation for Task B, and vice versa:

$$D_{\text{total}} = D_1 \cup D_2 \cup \dots \cup D_T, \quad \text{where } D_i \cap D_j = \emptyset \text{ for } i \neq j$$

#### 1.2.2 Multi-Head Architecture Overview
To process disjoint datasets, standard MTL architectures utilize a **shared representation encoder** (backbone) combined with **task-specific output layers** (often termed output heads).

Given an input feature vector $\overrightarrow{x}$, the shared encoder $f_{\theta}$ projects the input into a shared latent representation vector $\overrightarrow{h}$:

$$\overrightarrow{h} = f_{\theta}(\overrightarrow{x})$$

The task-specific output layer $g_{\phi_k}$ corresponding to task $k$ then maps the shared representation vector $\overrightarrow{h}$ to the final prediction vector $\overrightarrow{y}_k$:

$$\overrightarrow{y}_k = g_{\phi_k}(\overrightarrow{h}) = g_{\phi_k}\left(f_{\theta}(\overrightarrow{x})\right)$$

During mini-batch gradient updates, the system tracks which task the current input batch belongs to, selecting the corresponding output head $g_{\phi_k}$ for computing loss and executing backpropagation.

### 1.3 Hypotheses on Why Multitask Training Works

#### 1.3.1 Implicit Data Augmentation and Feature Selection
Several theoretical hypotheses explain the empirical success of multitask training in NLP:

* **Implicit Data Augmentation**: If a main task contains only $N\_{\text{main}} = 100$ examples while an auxiliary task contains $N_{\text{aux}} = 1,000,000$ examples, the shared encoder parameters $\theta$ are updated over $1,000,100$ total instances. This effectively expands the sample space from which shared representations are extracted.
* **Focusing Attention / Feature Selection**: Training across multiple tasks forces the shared encoder to learn which features are universally informative (such as stop-word patterns or syntactic dependencies) and which features represent task-specific noise.

#### 1.3.2 Regularization and Overfitting Mitigation
When a high-capacity model is trained solely on a small main task dataset, it rapidly memorizes specific sample details, resulting in high variance and overfitting.

Multitask learning functions as an effective **implicit regularization technique**. Because the shared weights $\theta$ must simultaneously satisfy objectives $L_1, L_2, \dots, L_T$, the parameter space is constrained to regions that represent generalizable linguistic structures, reducing the likelihood of fitting task-specific noise.

### 1.4 Benefits and Practical Integration

#### 1.4.1 Sample Efficiency and Parameter Compression for Mobile/Edge Deployment
MTL provides two major operational advantages in deployment:

1. **High Sample Efficiency**: By utilizing auxiliary task data, the main task achieves target accuracy thresholds with significantly fewer labeled target training examples.
2. **Parameter Compression**: Rather than hosting $T$ distinct, individual models for $T$ downstream tasks—which scales total parameter memory footprint linearly as $O\left(T \cdot |\theta|\right)$—a multitask model retains a single shared backbone, scaling memory footprint as $O\left(|\theta| + \sum\limits_{i=1}^T |\phi_i|\right)$. This massive parameter compression is crucial for deploying NLP systems on resource-constrained mobile and edge devices.

#### 1.4.2 Combining Pre-training, Fine-tuning, and Multitask Workflows
Pre-training, fine-tuning, and multitask learning are highly complementary and can be combined seamlessly:

* **Multitask Pre-training**: Pre-training a backbone model on multiple self-supervised or supervised objectives simultaneously. For instance, BERT undergoes multitask pre-training using two objectives: Masked Language Modeling (MLM) and Next Sentence Prediction (NSP).
* **Multitask Fine-tuning**: Fine-tuning a pre-trained backbone model on multiple target downstream tasks at the same time. This prevents the pre-trained weights from catastrophically forgetting general knowledge or overfitting when fine-tuning on a small single downstream task dataset.

## 2. Parameter Sharing Architectures for Multitask Training

When designing a Multitask Training (MTL) system in NLP, the primary architectural decision is determining how model parameters are shared across tasks. Shared parameters learn representations from all constituent tasks, whereas task-specific parameters learn strictly from their respective datasets. Selecting an appropriate parameter sharing strategy determines how effectively knowledge is transferred across tasks while mitigating task interference.

### 2.1 Hard Parameter Sharing
Hard parameter sharing is the most widely used approach in multitask deep learning. In this setup, a fixed set of hidden layers is shared directly across all tasks, while task-specific parameters are restricted to higher output layers or dedicated heads.

Hard parameter sharing acts as a strong regularizer: because the shared parameters must process training instances from multiple tasks, the effective volume and diversity of training data observed by these parameters increase, significantly reducing the risk of overfitting on any single task.

#### 2.1.1 Shared Backbones with Task-Specific Output Heads
The standard implementation of hard parameter sharing consists of a shared encoder backbone followed by independent task-specific output heads:

* **Shared Backbone Layers**: Lower and middle layers (such as Transformer encoder blocks or BiLSTM layers) process input features $\overrightarrow{x}$ to generate a unified shared representation vector $\overrightarrow{h}$:

$$\overrightarrow{h} = f_{\theta}(\overrightarrow{x})$$

where $\theta$ represents the set of shared backbone parameters trained on data from all tasks.

* **Task-Specific Heads**: Dedicated linear projection layers or shallow feedforward networks map the shared representation $\overrightarrow{h}$ to task-specific prediction vectors:

$$\overrightarrow{y}_A = g_{\phi_A}(\overrightarrow{h}), \quad \overrightarrow{y}_B = g_{\phi_B}(\overrightarrow{h}), \quad \overrightarrow{y}_C = g_{\phi_C}(\overrightarrow{h})$$

where $\phi_A, \phi_B, \phi_C$ denote parameter sets updated exclusively by gradients backpropagated from Task A, Task B, and Task C respectively.

#### 2.1.2 Fully Shared Parameter Models with Task Indicator Tokens
An alternative form of hard parameter sharing shares 100% of the model parameters across all tasks, eliminating distinct task-specific output heads altogether:

* **Architecture**: A single unified network processes inputs and generates outputs using identical parameter weights regardless of the task.
* **Task Indicator Tokens**: Because the model architecture lacks separate output heads to differentiate between tasks, a special task indicator token (such as `<Task_A>`, `<Task_B>`, or `<Translate_EN_DE>`) is prepended to the input sequence:

$$\overrightarrow{x}\_{\text{input}} = [\text{Task ID}, x_1, x_2, \dots, x_N]$$

The task indicator token conditions the self-attention mechanisms and hidden states, signaling to the network which task transformation or prediction format to execute for the given input sequence.

### 2.2 Soft Parameter Sharing
In soft parameter sharing, every task maintains its own distinct neural network with its own complete set of parameters. Rather than forcing hard parameter equality across tasks, parameters across task-specific models are encouraged to be close to one another via distance regularization constraints added to the joint loss function.

#### 2.2.1 Task-Specific Models with Distance Regularization
For a two-task system with model parameter vectors $\overrightarrow{\theta}_A$ and $\overrightarrow{\theta}_B$ for Task A and Task B respectively, soft parameter sharing minimizes task losses while simultaneously penalizing the distance between $\overrightarrow{\theta}_A$ and $\overrightarrow{\theta}_B$:

$$L_{\text{total}}(\overrightarrow{\theta}_A, \overrightarrow{\theta}_B) = L_A(\overrightarrow{\theta}_A) + L_B(\overrightarrow{\theta}_B) + \lambda \cdot \Omega(\overrightarrow{\theta}_A, \overrightarrow{\theta}_B)$$

where $\Omega(\overrightarrow{\theta}_A, \overrightarrow{\theta}_B)$ represents a parameter distance penalty function, and $\lambda$ is a regularization hyperparameter.

Common choices for the distance penalty function $\Omega$ include:
* **$L_2$ Distance Penalty**:

$$\Omega(\overrightarrow{\theta}_A, \overrightarrow{\theta}_B) = \|\overrightarrow{\theta}_A - \overrightarrow{\theta}_B\|_2^2 = \sum\limits_{i} \left(\theta_{A,i} - \theta_{B,i}\right)^2$$

* **Trace Norm / Matrix Norm Penalties**: Penalizing differences in weight matrix representations to allow partial subspace alignment.

#### 2.2.2 Combining Hard and Soft Parameter Sharing
Hard and soft parameter sharing strategies are not mutually exclusive and can be combined within a hybrid architecture. For instance, lower encoder layers processing low-level syntactic structures can utilize hard parameter sharing, while upper semantic layers maintain separate task models joined by soft distance constraints.

### 2.3 Automated Parameter Sharing and Architecture Learning
Manually designing which layers to share and which layers to keep task-specific requires extensive trial-and-error. Automated parameter sharing approaches learn optimal task interactions and sharing topologies dynamically during training.

#### 2.3.1 Fully Adaptive Feature Sharing (Lu et al., 2016)
Fully Adaptive Feature Sharing (Lu et al., 2016) dynamically builds a branched multitask network topology starting from a narrow architecture:

* **Dynamic Branching**: At each layer, the algorithm evaluates task relationships and dynamically decides whether tasks should share feature representations or branch into separate task-specific channels.
* **Task Grouping & Complexity Control**: Unrelated tasks that exhibit negative transfer are assigned to independent branches to prevent mutual interference, while a complexity regularization term penalizes unnecessary model growth.


#### 2.3.2 Cross-Stitch Networks (Misra et al., 2016)
Cross-Stitch Networks (Misra et al., 2016) connect separate task networks using learnable linear combination units ("cross-stitch units") at each layer:

Given hidden representation vectors $\overrightarrow{h}_A^{(l)}$ and $\overrightarrow{h}_B^{(l)}$ from layer $l$ of Task A and Task B networks, the cross-stitch unit computes blended feature inputs $\overrightarrow{\tilde{h}}_A^{(l)}$ and $\overrightarrow{\tilde{h}}_B^{(l)}$ for layer $l+1$:

$$
\begin{alignat*}{4}
&& \overrightarrow{\tilde{h}}_A^{(l)} &= \alpha_{AA} \cdot \overrightarrow{h}_A^{(l)} + \alpha_{BA} \cdot \overrightarrow{h}_B^{(l)} && \text{Linear feature blending for Task A} \\
&& \overrightarrow{\tilde{h}}_B^{(l)} &= \alpha_{AB} \cdot \overrightarrow{h}_A^{(l)} + \alpha_{BB} \cdot \overrightarrow{h}_B^{(l)} && \text{Linear feature blending for Task B} \\
\end{alignat*}
$$

The combination weights $\alpha_{ij}$ are parameters learned end-to-end via backpropagation:
* **Task Decoupling**: If $\alpha_{BA} \to 0$ and $\alpha_{AB} \to 0$, cross-task information flow is severed and the model automatically decouples into two independent single-task networks.
* **Hard Parameter Sharing Equivalent**: If $\alpha_{BA} \approx \alpha_{AA}$ and $\alpha_{AB} \approx \alpha_{BB}$, both tasks receive identical combined feature representations ($\overrightarrow{\tilde{h}}_A^{(l)} = \overrightarrow{\tilde{h}}_B^{(l)}$), operating equivalent to a shared backbone with hard parameter sharing.

#### 2.3.3 Sluice Networks (Ruder et al., 2017)
Sluice Networks (Ruder et al., 2017) generalize cross-stitch networks by extending automated learning to multiple architectural dimensions:

* **Subspace and Layer Sharing**: The network learns which specific layers, feature subspaces, and representations should be shared across tasks.
* **Optimal Representation Depth**: Sluice networks explicitly identify at which network depth the best input sequence representations are learned for each downstream task, providing a flexible framework for multi-task architecture learning in NLP.
