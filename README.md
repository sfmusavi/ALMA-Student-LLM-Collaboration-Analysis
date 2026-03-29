# ALMA-Student-LLM-Collaboration-Analysis
This script extracts interpretable indicators from student–LLM interaction logs
and final essays. It focuses on engagement, interaction behavior, dependency,
prompt evolution, task alignment, semantic similarity, and interaction profiles
to characterize collaboration quality.

The analysis combines simple feature engineering with two light machine-learning
elements:
1. Sentence embeddings, to measure semantic similarity between LLM responses and essays.
2. KMeans clustering, to group students into broader interaction-style patterns.
