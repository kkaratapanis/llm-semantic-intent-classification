# Published benchmark context

Checked December 12, 2026. These are reported BANKING77 top-1 accuracies, not independent reruns. Where shot counts match, sample selection, validation, model scale, external data, supervision and compute can still differ. Do not rank these as controlled comparisons or claim state-of-the-art performance.

| Method / reference | 5-shot (%) | 10-shot (%) |
|---|---:|---:|
| SBERT 1-NN [1] | 78.41 | 85.39 |
| SetFit [1] | 79.89 | 84.51 |
| DeBERTa (Pfeiffer adapters) [1] | 81.47 | 88.41 |
| Our frozen joint embeddings | 82.29 | 86.74 |
| Our frozen log fusion | 82.02 | 87.09 |
| Dynamic label refinement, Qwen2.5-7B [2] | — | 87.30 |
| Dynamic label refinement, Llama3-8B [2] | — | 87.95 |
| Preference-aligned synthesis, Qwen3-8B [3] | 84.92 | 90.39 |
| Retrieval + Llama 2 70B (4K) [1] | 88.96 | 92.11 |

## Interpretation

The joint model exceeds some historical embedding and contrastive-learning scores, but stronger modern alternatives report higher accuracy. The important controlled comparison is within this project: the identical MiniLM encoder, same train IDs and same model-selection budget with and without per-example LLM descriptions. Unlike label refinement, our method transforms the input rather than dynamically rewriting the candidate labels. Unlike training-data synthesis, it generates a second representation of each input rather than new labeled training examples. We do not claim this general idea is novel. Our cost numbers are for our own hardware and are not directly comparable to literature timings.

## References

1. Aristides Milios, Siva Reddy, Dzmitry Bahdanau (2023). [In-Context Learning for Text Classification with Many Labels](https://aclanthology.org/2023.genbench-1.14/). GenBench, pp. 173–184, Table 1 (p. 176). Retrieval+ICL and supervised baselines under 5/10 labeled examples per class.
2. Gyutae Park, Ingeol Baek, Byeongjeong Kim, Joongbo Shin, Hwanhee Lee (2025). [Dynamic Label Name Refinement for Few-Shot Dialogue Intent Classification](https://aclanthology.org/2025.acl-short.3/). ACL short papers, pp. 41–52, Table 1 (p. 43). Standard 10-shot DialogGLUE evaluation with retrieval and label rewriting.
3. Sitong Shen, Xiaotong Zhang (2026). [Preference-Aligned Data Synthesis for Fine-Grained Intent Detection](https://aclanthology.org/2026.emnlp-main.163/). EMNLP, pp. 3742–3758, Table 2 (p. 3748). Generator preference alignment and synthetic-data supervision; different training and compute budgets.
4. Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson, Ivan Vulić (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). Original BANKING77 benchmark.
