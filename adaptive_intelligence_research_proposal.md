# Research Project Proposal

## Robust Adaptive Test-Time Compute Allocation for Reasoning Language Models Under Distribution Shift

**Project type:** Machine learning / deep learning / LLM inference research  
**Current status:** Initial research proposal; novelty and final method must be confirmed through a more complete literature review and baseline experiments.  
**Primary task domain:** Mathematical reasoning  
**Core idea:** Train a lightweight controller to decide how much inference-time computation a language model should spend on each question, then investigate whether those decisions remain effective when the test data differs from the controller's training data.

---

## 1. Project overview

Large language models (LLMs) can often improve their answers when they are allowed to spend additional computation during inference. For example, a model can generate several candidate solutions to a mathematics problem and use a voting strategy to select the most consistent answer. It may also use additional reasoning or verification steps.

However, applying the same amount of computation to every question is inefficient. A simple question may be answered correctly with one generation, while a more challenging question may benefit from several independent attempts. At the same time, some extremely difficult or unsuitable questions may not become reliably solvable merely by generating many more answers.

This project investigates an **adaptive test-time compute allocation system**. Rather than giving every question a fixed inference budget, the system uses a small learned controller to select an appropriate budget for each question.

The main research focus is not only whether adaptive allocation saves computation. It is whether the learned controller continues to make useful decisions when the evaluation data differs from the data on which it was trained. Such differences may include a change in problem difficulty, a different mathematics dataset, or a change in question wording and presentation.

We will begin with a manageable mathematical-reasoning setup using an open-weight language model and multiple sampled responses. More complex approaches—such as reinforcement learning, process reward models, or training a reasoning model from scratch—are outside the initial scope.

## 2. Background and key concepts

### 2.1 Inference-time compute

Inference is the stage at which a trained model receives an input and produces an output. **Inference-time compute** is the computational work used during this stage.

For a language model, examples include:

- Generating one response or multiple independent responses.
- Generating a longer reasoning trace.
- Trying alternative solution paths.
- Running an answer-verification step.
- Selecting or combining candidate answers.

More computation can improve answer quality, but it also increases resource use. Depending on the method, that cost may appear as more generated tokens, more model calls, higher latency, or greater GPU time.

### 2.2 Test-time scaling

Test-time scaling means allocating additional computation to a model while it is solving a particular input, rather than changing the model's parameters through additional training.

A simple example is **Best-of-N / self-consistency sampling**:

1. Give a question to the language model.
2. Generate multiple independent candidate answers.
3. Extract each candidate's final answer.
4. Select the answer that occurs most frequently.

This is useful for mathematical reasoning because final answers can often be checked against known answers. It is not guaranteed to help every question, and its benefit depends on the model, task, sampling strategy, and question.

### 2.3 Adaptive compute allocation

An adaptive system changes its inference budget according to the input or information observed while solving it.

For example, the system may choose among the following actions:

| Action | Total candidate responses | Intended use |
|---|---:|---|
| Low budget | 1 | Questions likely to need little additional computation |
| Medium budget | 2 or 4 | Questions that may benefit from additional candidates |
| High budget | 8 | Questions for which extra sampling is likely to be worthwhile |

These are initial experimental choices, not fixed requirements. The final action set will depend on the selected model and measured compute cost.

An important distinction is that **more difficult does not always mean more computation is useful**. A question may be difficult but remain unsolved after repeated attempts. The controller should ideally allocate computation where the expected improvement in answer quality justifies its cost.

### 2.4 Distribution shift

A model or controller is commonly trained and validated using data drawn from a particular distribution. In practice, later inputs may differ from that data. This is called **distribution shift**.

For this project, we will investigate three manageable forms:

1. **Difficulty shift:** The proportion of easy, medium, and difficult questions changes.
2. **Dataset shift:** The controller is trained using one mathematics dataset and evaluated on a different dataset.
3. **Prompt-format shift:** The same or comparable problems are presented using different wording, formatting, or instruction templates.

These shifts can change the relationship between the controller's input features and the amount of computation that is useful.

## 3. Problem statement

Many inference-time reasoning strategies use a fixed number of generations or a fixed reasoning budget for every input. A fixed budget is simple to implement, but it does not account for the fact that different questions benefit from different amounts of computation.

A learned adaptive controller can potentially improve the trade-off between reasoning accuracy and computational cost by assigning more computation to questions that are likely to benefit from it and less computation to questions that can be answered cheaply.

However, a controller trained on one dataset or one distribution of question difficulties may make poor allocation decisions when evaluated on different data. It may allocate too little computation to questions that need more, waste computation on questions that do not benefit from it, or fail to respect a target average compute budget.

**The problem addressed by this project is to investigate how a lightweight learned controller can allocate test-time computation to mathematical-reasoning questions under a fixed average compute budget, how well that controller generalizes under controlled distribution shifts, and whether a lightweight recalibration strategy can improve its reliability when the evaluation distribution changes.**

The project will compare adaptive allocation with fixed-budget and heuristic approaches using matched computational budgets. The goal is to determine whether the adaptive approach provides a better accuracy–cost trade-off and whether that advantage is preserved under distribution shift.

## 4. Research aim

To design and evaluate a lightweight, budget-aware compute-allocation controller for mathematical reasoning language models, with particular attention to its generalization and reliability under distribution shift.

## 5. Research objectives

The project will pursue the following objectives:

1. **Understand and establish a test-time scaling baseline.** Implement multiple-response sampling and self-consistency using an open-weight language model, and measure how accuracy and computational cost change as the number of samples increases.
2. **Build a training and evaluation dataset.** Collect questions, model responses, final-answer correctness, token counts, and timing information for several compute budgets. Keep training, validation, and test splits separate.
3. **Train a lightweight allocation controller.** Develop a small supervised ML model that uses inexpensive input and/or first-response features to select an inference budget from a predefined set of choices.
4. **Formulate allocation under a compute constraint.** Tune the controller so that its average inference cost stays within a target budget, rather than optimizing accuracy without regard to resource use.
5. **Evaluate distribution-shift robustness.** Measure how the controller performs when question difficulty, dataset, or prompt format differs from the training setup.
6. **Investigate a lightweight recalibration method.** Test whether a small, clearly separated calibration set from the target distribution can improve budget allocation without retraining the language model.
7. **Compare against meaningful baselines.** Evaluate fixed-budget methods, simple heuristics, the learned controller, and an offline oracle upper bound under comparable compute budgets.
8. **Analyse failures and trade-offs.** Identify which questions receive too much or too little computation, quantify the cost of controller decisions, and report limitations honestly.

## 6. Research questions

The study will be guided by these questions:

- **RQ1 — Efficiency:** At the same average inference-compute budget, can a learned adaptive controller achieve higher mathematical-reasoning accuracy than fixed-budget strategies?
- **RQ2 — Generalization:** How much does controller performance degrade when the test distribution differs from the training distribution in difficulty, dataset, or prompt format?
- **RQ3 — Recalibration:** Can a small target-domain calibration set improve the controller's accuracy–cost trade-off under distribution shift?
- **RQ4 — Decision signals:** Which inexpensive features provide the most useful information for selecting a compute budget?
- **RQ5 — Practical overhead:** Does the controller's own inference and feature-extraction overhead reduce or erase the computational savings it creates?

## 7. Research hypotheses

These are hypotheses to test, not results already established:

- **H1:** Under an appropriate matched average compute budget, a learned controller can outperform at least some fixed-budget baselines on the selected mathematical-reasoning evaluation.
- **H2:** Allocation quality will deteriorate under at least some forms of distribution shift compared with in-distribution evaluation.
- **H3:** A small recalibration set may recover part of the lost allocation performance without updating the language model itself.
- **H4:** Features derived from a low-cost initial response may improve allocation decisions, but their value must be measured against the additional cost of producing that response.

A negative result is still useful if the experiments are well controlled. For example, the study may find that a simple controller does not generalize well enough to justify its overhead.

## 8. Proposed system

The first version will have five main components.

```text
                  Input question
                        |
                        v
             Lightweight feature extraction
                        |
                        v
               Learned budget controller
                        |
               Selects compute budget
                 /      |       \
                /       |        \
             Low     Medium     High
              |        |          |
              v        v          v
          1 sample  2/4 samples  8 samples
                \       |        /
                 \      |       /
                  v     v      v
              Answer aggregation
              (e.g. majority vote)
                        |
                        v
                  Final answer
                        |
                        v
             Correctness and cost metrics
```

### Component A: Base language model

Use a locally runnable open-weight instruction model capable of producing multiple sampled responses. The initial model should be small enough to fit within the actual GPU-memory allocation and should support repeatable inference experiments.

The exact model and version will be selected after checking the DGX environment, available memory, inference framework, and model licence. We should not select a very large model simply because the hardware is powerful.

### Component B: Candidate generation

For each question, generate up to a maximum number of independent candidate responses. The initial experiment may use a maximum of eight candidates, with smaller budgets constructed from subsets of those candidates.

Keep the prompt template, decoding parameters, and answer-extraction rules fixed within each experiment. Use multiple random seeds or repeated candidate groups where resources permit, because a single sampling run can give a noisy estimate of a question's benefit from additional compute.

### Component C: Feature extraction

The controller must use features that are available at inference time and do not require knowing the correct answer. Candidate features include:

- Question token length.
- Simple structural features, such as the presence of equations or multiple quantities.
- Length of the first generated response.
- Whether the first response contains a parsable final answer.
- First-response token confidence or log-probability statistics, if reliably exposed by the inference framework.
- Agreement between a small number of initial candidates, if the cost of generating them is included.

We will begin with inexpensive features and add more expensive signals only if experiments show that they are worthwhile. The true answer and correctness label must never be used as controller inputs at test time.

### Component D: Allocation controller

Train a small model to choose among the available compute budgets. Suitable starting approaches include:

- Logistic regression or a decision tree as simple baselines.
- Random forest or gradient-boosted trees as strong tabular baselines.
- A small multi-layer perceptron (MLP) implemented in PyTorch as the neural controller.

The project should not assume that a neural network is automatically better. We will compare the MLP with simpler methods and select based on held-out performance and computational overhead.

One possible training approach is to estimate, from repeated offline sampling, how likely each budget is to produce a correct aggregated answer for each training question. The controller can then learn to predict the useful budget or expected benefit of each budget. The offline labels may use answer correctness; live controller features may not.

### Component E: Aggregation and evaluation

For mathematical questions, parse the final answer from each candidate and apply a documented normalization and exact-match evaluator. Use majority vote as the initial aggregation method. Record parsing failures rather than silently dropping them.

The evaluation pipeline must record answer correctness and resource usage for every question and every method.

## 9. Formal problem formulation

Let:

- \(x\) be an input question.
- \(M\) be the fixed base language model.
- \(a\) be a compute-allocation action, such as generating 1, 2, 4, or 8 candidate responses.
- \(\pi(a\mid x)\) be the allocation controller's policy.
- \(A(M,x,a)\) be the correctness of the final aggregated answer.
- \(C(M,x,a)\) be the measured inference cost.
- \(B\) be the permitted average compute budget.

The main objective is:

\[
\max_{\pi}\; \mathbb{E}_{x\sim\mathcal{D}}\left[A(M,x,\pi(x))\right]
\]

subject to:

\[
\mathbb{E}_{x\sim\mathcal{D}}\left[C(M,x,\pi(x))\right]\leq B.
\]

In the first implementation, the cost function will be measured empirically. Generated-token count will be a primary resource metric; wall-clock latency and GPU time will also be reported. Number of generations alone is not a sufficient cost measure because candidate response lengths can vary.

The distribution-shift evaluation considers a training distribution \(\mathcal{D}_{train}\) and one or more test distributions \(\mathcal{D}_{test}\) that differ in a controlled way. The controller is trained using the former and evaluated on the latter without using test labels to make its original predictions.

## 10. Dataset and evaluation plan

### 10.1 Initial task domain

Start with mathematical reasoning because many benchmark questions have known answers, making automatic evaluation more reliable than open-ended text evaluation.

Potential datasets:

| Dataset | Role in the project | Notes |
|---|---|---|
| GSM8K | Initial training and in-distribution evaluation | Grade-school mathematical word problems |
| SVAMP | Cross-dataset evaluation | Arithmetic word problems with varied structures |
| MATH-500 or an appropriate MATH split | More challenging mathematical evaluation | Competition-style mathematics; check model and benchmark difficulty |
| ASDiv | Optional additional evaluation | Arithmetic word-problem dataset |

Dataset use, licensing, split definitions, and any contamination concerns must be checked before experiments. Do not mix benchmark test questions into controller training or calibration unless the experiment explicitly defines a permitted calibration protocol.

### 10.2 Distribution-shift experiments

The initial study should isolate different shifts rather than changing everything at once.

**Experiment A — In-distribution baseline**

Train and test the controller on disjoint splits from the same dataset. This establishes the best-case setting for controller generalization.

**Experiment B — Difficulty-prevalence shift**

Evaluate on test subsets or mixtures with different proportions of easy, medium, and hard questions. Difficulty categories should be defined using a documented method, such as base-model success rates measured on separate repeated samples. Do not use test correctness as an input to the controller.

**Experiment C — Cross-dataset shift**

Train on one dataset, such as GSM8K, and evaluate without controller retraining on a different dataset, such as SVAMP. Report the differences in task structure and difficulty rather than treating every cross-dataset result as a pure measure of domain shift.

**Experiment D — Prompt-format shift**

Evaluate the same underlying questions using controlled alternative prompt templates or wording. Keep the semantic problem unchanged where possible so that the experiment measures sensitivity to presentation rather than a change in the mathematical answer.

### 10.3 Calibration experiment

After measuring the zero-calibration result, reserve a small labelled calibration subset from the target distribution. Use it only for a clearly defined recalibration procedure—for example, adjusting action-selection thresholds or the compute-price parameter to meet the target average budget.

Compare:

1. No adaptation.
2. Threshold or budget recalibration using a small calibration subset.
3. Full controller retraining, only as an upper-reference experiment if resources permit.

The calibration subset must not overlap with the final evaluation questions. Report its size and whether labels are required. This is a research condition, not a claim that labelled target data will always be available in deployment.

## 11. Baselines and comparisons

A convincing paper needs comparisons against reasonable alternatives.

| Method | Description | Why it is needed |
|---|---|---|
| Fixed-1 | Always generate one candidate | Minimum-compute baseline |
| Fixed-4 | Always generate four candidates | Medium fixed-budget baseline |
| Fixed-8 | Always generate eight candidates | High-compute reference |
| Prompt-length heuristic | Select a budget from question length | Simple, interpretable heuristic |
| Confidence/agreement heuristic | Use available confidence or early candidate agreement | Tests whether a simple signal is enough |
| Learned controller | Select a budget using the trained ML model | Main method |
| Offline oracle | Select the best observed action using answer outcomes and measured cost | Non-deployable upper reference; never presented as a practical method |

Comparisons should be made at matched average compute budgets. If one method uses twice as many tokens as another, a raw accuracy comparison is not a fair efficiency comparison.

The offline oracle uses information unavailable at normal inference time. It is included only to estimate how much room remains for a learned policy; it is not a deployable baseline.

## 12. Evaluation metrics

### Answer quality

- Exact-match accuracy.
- Accuracy by dataset and difficulty group.
- Accuracy under each distribution shift.
- Answer extraction and parsing failure rate.

### Computational efficiency

- Average generated tokens per question.
- Total generated tokens.
- Average and percentile inference latency.
- Number of model calls / candidate generations.
- GPU time, where measurement is reliable.
- Controller feature-extraction and inference overhead.

### Accuracy–cost trade-off

- Accuracy at matched average token budgets.
- Cost required to reach a target accuracy.
- Accuracy-versus-compute Pareto curve.
- Accuracy per 1,000 generated tokens, as a supplementary metric.

### Robustness

- Change in accuracy and compute cost from in-distribution to shifted evaluation.
- Allocation error or regret relative to the offline oracle, with its limitations clearly stated.
- Performance before and after recalibration.

Report variation across random seeds or repeated sampling runs where feasible. Include uncertainty intervals when the sample size supports them.

## 13. What could count as a research contribution?

Adaptive test-time compute allocation is already an active research topic. Prior work has studied compute-optimal scaling, budget-aware allocation, bandit-based allocation, reinforcement-learning-based adaptive reasoning, and learned allocation policies. Therefore, simply building a controller that selects one, two, four, or eight generations would not be a sufficient novelty claim.

The potential contribution of this project is a carefully controlled investigation of **how lightweight compute-allocation controllers behave under specified distribution shifts**, together with a tested low-cost recalibration method.

Potential contributions, subject to literature review and experimental results:

1. A reproducible evaluation protocol comparing learned and heuristic compute-allocation policies across controlled difficulty, dataset, and prompt-format shifts at matched average compute budgets.
2. A lightweight controller trained from inexpensive features, with a measured account of its own overhead.
3. An empirical analysis of when allocation policies fail to transfer and which types of shift cause the greatest degradation.
4. A small-data recalibration method that improves the accuracy–cost trade-off under selected shifts, if the experiments support it.
5. An openly documented experimental pipeline, configuration files, evaluation scripts, and—where dataset licences permit—derived metadata or result tables.

These are candidate contributions, not guaranteed outcomes. Before making a novelty claim in a paper, we must read the closest related work in full and compare its methods, datasets, shift settings, and evaluations with ours.

## 14. Scope: what we will and will not build initially

### Included in the first version

- One open-weight base language model.
- Mathematical reasoning only.
- Multiple sampled responses and majority-vote aggregation.
- A small supervised controller.
- Fixed-budget and heuristic baselines.
- Matched-budget accuracy and cost evaluation.
- Controlled difficulty, dataset, and prompt-format shifts.
- One simple recalibration experiment.

### Deferred until the baseline is working

- Reinforcement learning such as GRPO or PPO.
- Training or fine-tuning a large reasoning model.
- Process reward models and step-by-step verifiers.
- Tree search and complex agent frameworks.
- Multiple model families and large-scale benchmark suites.
- Broad claims about general reasoning beyond the mathematical tasks studied.

The project should expand only when the baseline is reproducible and the next experiment addresses a clearly identified research question.

## 15. Implementation stages

### Stage 1 — Learn the foundations

Study the concepts required to understand the project:

- Supervised learning and classification.
- Train, validation, and test splits.
- Overfitting, generalization, and data leakage.
- Neural networks, loss functions, gradients, and optimization.
- Tokenization, decoding, sampling temperature, and log probabilities.
- Self-consistency and test-time compute.
- Distribution shift and calibration.
- Experimental design, repeated trials, and statistical uncertainty.

### Stage 2 — Build a simple inference baseline

Load one suitable open-weight model, run it on a small set of mathematical questions, generate multiple responses, extract final answers, and evaluate correctness. Record generated tokens and latency. Verify that repeated runs are reproducible enough for comparison.

### Stage 3 — Measure the value of additional compute

For each question, evaluate several candidate budgets. Determine how much additional sampling helps on average and which types of questions benefit. This analysis is necessary before training a controller.

### Stage 4 — Build the controller dataset

Create features that are available at inference time and associate them with outcomes from offline sampling. Separate the data by question before fitting models. Ensure that no question or near-duplicate leaks across training and final test sets.

### Stage 5 — Train and compare controllers

Start with simple baselines, then train a small PyTorch MLP. Tune the allocation policy on validation data to meet a target average compute budget. Keep the final test set untouched until the design is fixed.

### Stage 6 — Run distribution-shift experiments

Evaluate the trained controller on the controlled shifts described above. Report matched-budget accuracy, resource use, and failure cases.

### Stage 7 — Test recalibration

Use a small, separate calibration set to adjust the controller's allocation thresholds or cost parameter. Compare against no adaptation and report the extra data and compute needed.

### Stage 8 — Analyse and write

Repeat important experiments, perform ablations, inspect errors, document limitations, and prepare the paper only after the evidence supports the claims.

## 16. Expected learning outcomes

By completing this project, the student should gain practical experience with:

- Training and evaluating ML models rather than only calling pretrained models.
- Using PyTorch to build a small neural controller.
- Running open-weight language models locally.
- Designing reproducible inference experiments.
- Understanding sampling, self-consistency, and inference-time compute.
- Measuring accuracy, token usage, latency, and GPU cost.
- Studying generalization and distribution shift.
- Comparing baselines and conducting ablation studies.
- Reading research papers and translating research questions into experiments.
- Writing a scientific paper based on evidence rather than assumptions.

## 17. Compute and resource strategy

The NVIDIA DGX B200 provides substantial compute capacity, but this project does not require pretraining a large language model. Most of the initial GPU work is inference with an open-weight model and generation of experiment outputs. The controller itself is small and can be trained with modest resources.

Earlier, a personal allocation of approximately 16 GB and a 100 GB storage quota were mentioned. If those limits still apply, choose the base model and batch size according to the actual allocation available to the job, not the full hardware specification of the DGX system.

Recommended practices:

- Start with a small model and a small pilot dataset.
- Measure peak GPU memory before scaling up.
- Store only the response data and metadata needed for analysis.
- Cache model outputs so that controller experiments do not repeatedly invoke the language model unnecessarily.
- Use deterministic dataset splits and save all decoding configurations and random seeds.
- Monitor generated-token volume; it is likely to be a major part of the experiment cost.
- Check model and dataset licences before redistribution.

## 18. Main risks and mitigation

| Risk | Why it matters | Mitigation |
|---|---|---|
| Insufficient novelty | Adaptive allocation has already been studied extensively | Conduct a focused related-work review; make the shift setting and recalibration contribution precise |
| Sampling noise | One set of generations may not represent a question's true benefit from more compute | Use repeated candidate groups or seeds for training labels and uncertainty estimates |
| Poor answer extraction | Incorrect parsing can look like model failure | Validate answer extraction manually on a sample and report parse failures |
| Data leakage | Similar questions or labels may leak across splits | Split by source question before generating responses; keep final tests isolated |
| Unequal compute budgets | More expensive methods may appear better simply because they use more tokens | Compare methods at matched average measured cost |
| Controller overhead | The controller may consume the savings it creates | Measure feature extraction and controller latency as part of total cost |
| Weak cross-dataset performance | A controller may not transfer to another dataset | Treat this as a result to understand; test recalibration rather than hiding degradation |
| Base-model limitations | If the base model cannot solve many questions, extra sampling may not help | Pilot several model/dataset combinations and measure the value of additional samples first |

## 19. Proposed paper structure

1. **Abstract** — Problem, proposed approach, experimental setting, main measured results, and contribution.
2. **Introduction** — Motivation for adaptive inference compute and the importance of robustness under distribution shift.
3. **Related Work** — Test-time scaling, adaptive allocation, learned controllers, reasoning efficiency, and distribution-shift evaluation.
4. **Problem Formulation** — Allocation actions, compute budget, correctness objective, and shifted evaluation distributions.
5. **Methodology** — Base model, candidate generation, controller features, controller training, and recalibration method.
6. **Experimental Setup** — Datasets, splits, model configuration, baselines, compute measurement, and evaluation protocol.
7. **Results** — In-distribution, cross-dataset, difficulty-shift, prompt-shift, and calibration results.
8. **Ablation and Error Analysis** — Feature value, controller complexity, sampling variance, and failure cases.
9. **Limitations and Discussion** — Generalization limits, model dependence, compute constraints, and external validity.
10. **Conclusion** — Findings and the next research questions.

## 20. Initial reading list

These papers are starting points for the literature review. They demonstrate that adaptive inference-time compute is an active area; reading them is necessary before finalizing the claimed research gap.

1. Snell, C., Lee, J., Xu, K., & Kumar, A. (2025). **Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Parameters for Reasoning.** International Conference on Learning Representations (ICLR 2025).  
   https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html

2. Wang, X. et al. (2025). **Every Rollout Counts: Optimal Resource Allocation for Efficient Test-Time Scaling.** Advances in Neural Information Processing Systems (NeurIPS 2025).  
   https://proceedings.neurips.cc/paper_files/paper/2025/hash/940b66bcdb34fb9ae47d85de838c372d-Abstract-Conference.html

3. Zuo, B., & Zhu, Y. (2025). **Strategic Scaling of Test-Time Compute: A Bandit Learning Approach.** arXiv:2506.12721.  
   https://arxiv.org/abs/2506.12721

4. Alomrani, M. A. et al. (2025). **Reasoning on a Budget: A Survey of Adaptive and Controllable Test-Time Compute in LLMs.** arXiv:2507.02076.  
   https://arxiv.org/abs/2507.02076

5. Wu, S., Xie, J., Zhang, Y., & Xiao, Y. (2026). **CODA: Difficulty-Aware Compute Allocation for Adaptive Reasoning.** arXiv:2603.08659.  
   https://arxiv.org/abs/2603.08659

6. Zhai, Z. et al. (2026). **Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained Policy Optimization.** arXiv:2604.14853.  
   https://arxiv.org/abs/2604.14853

7. Kassenaar, G., Yang, Z., & François-Lavet, V. (2026). **Learning When to Think: Adaptive Reasoning for Test-Time Compute Allocation.** arXiv:2608.20256.  
   https://arxiv.org/abs/2608.20256

**Reading priority:** Start with the ICLR 2025 paper and the 2025 survey for foundational understanding. Then study the 2026 constrained-allocation and adaptive-reasoning papers carefully, because they are particularly close to the proposed controller. Read the NeurIPS and bandit papers to understand alternative resource-allocation formulations.

---

## 21. What success looks like

The project will be considered technically successful if it produces:

- A reproducible baseline that measures the effect of different inference budgets.
- A trained allocation controller that can be compared fairly with fixed and heuristic policies.
- A controlled evaluation of at least two forms of distribution shift.
- A cost-aware analysis that includes tokens and latency, not accuracy alone.
- A clear account of when the controller succeeds, when it fails, and whether recalibration helps.
- A complete experimental record sufficient for another researcher to reproduce the main results.

A paper submission becomes appropriate only if the completed work provides a sufficiently clear contribution relative to the closest published research. Publication is not guaranteed, and a negative or mixed result should not be presented as a positive result.

## 22. Immediate next step

Before implementation, complete a focused reading of the papers in Section 20 and write a one-page comparison of their:

- Allocation decisions and optimization objectives.
- Whether they use an external controller, an internal learned policy, or a search procedure.
- Training and inference requirements.
- Datasets and base models.
- How they evaluate generalization or distribution shift.
- Limitations that our student-sized project can test meaningfully.

Then run a small pilot with one base model and a few hundred questions. The pilot should answer a crucial feasibility question: **does increasing the number of sampled responses produce enough variation in per-question benefit to make adaptive allocation worthwhile for this model and these datasets?** If not, we should change the base model, task difficulty, or allocation method before investing in controller training.
