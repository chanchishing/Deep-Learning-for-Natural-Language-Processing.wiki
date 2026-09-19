# 1. What Is Crosslingual Transfer

## 1.1 Definition and Core Motivation

Crosslingual transfer is a specialized transfer learning strategy in Natural Language Processing (NLP) designed to address the data scarcity challenge in low-resource languages. In a standard NLP setup, building high-performing supervised models requires large volumes of task-specific labeled data. However, the vast majority of the world's languages lack such resources. 

Crosslingual transfer bridges this gap by leveraging annotated data, pretrained representations, or linguistic patterns from one or more resource-rich **source languages** ($L_{src}$) to improve task performance on a resource-scarce **target language** ($L_{tgt}$). Rather than training a model from scratch on target language data alone, crosslingual transfer enables the model to reuse knowledge acquired from the source language.

## 1.2 Mechanics of Crosslingual Transfer

The fundamental mechanism behind crosslingual transfer lies in identifying and sharing underlying linguistic features, invariant representations, or structural similarities between languages.

### 1.2.1 Learning Shared Features Across Languages (e.g., Morphological Inflection)

When two languages share lexical items, syntactic structures, or morphological paradigms, a machine learning model trained on the source language can directly transfer learned feature mappings to the target language. 

A canonical example is the task of **morphological inflection**, where the objective is to generate inflected word forms given a base lemma. Consider the verb lemma *lavad* (meaning "to wash") in Spanish and Portuguese:
* Many inflected forms across partial paradigms of *lavad* are identical or nearly identical between Spanish ($L_{src}$) and Portuguese ($L_{tgt}$).
* A neural model trained on Spanish morphological inflection data—or on a combined mixture of Spanish and Portuguese examples—automatically learns inflections that apply directly to Portuguese forms.
* Consequently, shared surface forms and paradigmatic regularity allow the model to execute predictions on the target language without requiring exhaustive target-specific annotations.

### 1.2.2 Mitigation of Overfitting via Multilingual Data

In low-resource settings, training a high-capacity model (such as a deep neural network) on a tiny target language dataset creates a severe risk of **overfitting**—where the model memorizes spurious patterns or noise in the limited training samples rather than learning generalizable linguistic rules.

Incorporating data from a second (source) language acts as an effective form of regularization:
* Exposure to diverse linguistic contexts prevents the model from fitting tightly to single-language artifacts.
* The model is incentivized to learn broader, language-agnostic representations that generalize better across both source and target inputs.

## 1.3 Target vs. Source Language Setup in Low-Resource Scenarios

In a crosslingual transfer framework, the experimental and operational setup is formally categorized into two language roles:

1. **Source Language ($L_{src}$):** The high-resource language possessing abundant task-specific annotated data (e.g., English or Spanish).
2. **Target Language ($L_{tgt}$):** The low-resource language of interest where task-specific data is minimal or entirely absent.

The fundamental objective of crosslingual transfer is to optimize model performance on $L_{tgt}$ by transferring knowledge from $L_{tgt}$'s relationship with $L_{src}$. Selecting an appropriate source language depends on various dimensions of language similarity (lexical, syntactic, genetic, and geographic) as well as practical resource availability.
