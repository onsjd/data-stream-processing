# ReasoningBank: Paper Reproduction and Memory Extensions

Course project, track 1 (paper reproduction and extension).

An AI agent normally starts every task from zero. [ReasoningBank](https://arxiv.org/abs/2509.25140) gives it a memory: after each task, the agent judges its own attempt, writes a few short lessons, and reuses the most similar lesson on the next task.

This repository asks three questions:

1. **Reproduction (notebook 1).** Does this memory help on real software issues, as the paper reports?
2. **Extension (notebook 2).** Can the agent learn when to use a memory and when to ignore it?
3. **Extension 02 — Exact Memory Deduplication.** Can memory storage be reduced without degrading
   ReasoningBank performance?

## Main results

**SWE-Bench Verified, issues resolved** (Gemini 3.5 Flash-Lite). Memory brought no measurable gain.

| Run | No memory | ReasoningBank |
|---|---:|---:|
| Paper, 500 tasks, Gemini 2.5 Flash | 34.2% | 38.8% |
| Ours, 19 pytest tasks, 3 trials | 22/57 (38.6%) | 21/57 (36.8%) |
| Ours, 17 tasks from other projects | 5/17 (29.4%) | 5/17 (29.4%) |

**Mind2Web, steps predicted correctly** (Qwen 2.5 7B, 12 held-out tasks, 34 steps). Memory helped in this small sample. A fixed similarity threshold did better than our learned filter.

| Method | Step success, mean per task | Correct steps |
|---|---:|---:|
| No memory | 9.7% | 3/34 |
| ReasoningBank, always uses the closest memory | 18.1% | 6/34 |
| Fixed similarity threshold (0.16) | **19.4%** | 6/34 |
| Learned filter, similarity only | 13.9% | 5/34 |
| Learned filter, similarity, age and source verdict | 13.9% | 5/34 |

These samples are small. They neither confirm nor contradict the paper. The last section lists the differences from the original setup.
### Extension 02 — Exact Memory Deduplication

This extension addresses redundant memory accumulation in
ReasoningBank through exact, lossless memory deduplication.

The proposed method stores identical memory payloads only
once while preserving experience provenance, memory
references, and independent retrieval histories.

#### Memory storage optimization

Experiments were conducted on five reconstructed Mind2Web
memory banks using recorded responses from Qwen 2.5 7B
Instruct.

| Metric | Original | Exact Deduplication | Reduction |
|---|---:|---:|---:|
| Stored memory payloads | 74 | 46 | 37.84% |
| Available memory occurrences | 74 | 74 | 0% |
| Stored experiences | 64 | 64 | 0% |
| Payload size | 37.98 KiB | 23.23 KiB | 38.84% |
| Total storage size | 50.23 KiB | 37.46 KiB | 25.42% |

#### Performance preservation

| Metric | ReasoningBank | + Exact Deduplication |
|---|---:|---:|
| Element Accuracy | 18.06% | 18.06% |
| Action F1 | 34.72% | 34.72% |
| Step Success Rate | 18.06% | 18.06% |
| Task Success Rate | 0.00% | 0.00% |

All 410 recorded model request signatures were verified.
Aggregate and individual task-level performance scores
remained unchanged during deterministic replay.

The results demonstrate a 25.42% reduction in total
serialized memory storage without observed performance
degradation under the evaluated configuration.

#### Limitations

- Evaluation uses deterministic replay rather than
  independent model inference.
- The storage reduction is observed across five independent
  memory banks sharing physical payload storage.
- No exact duplicates were detected within individual banks.
- Reference metadata may increase storage requirements when
  redundancy is low or absent.


## Repository structure

```
notebooks/
  01_ReasoningBank_Paper_Reproduction.ipynb   paper results, SWE-Bench runs, comparison
  02_ReasoningBank_Extension.ipynb            Mind2Web data, memory code, learned filter (test A)
  02_01_ReasoningBank_Exact_Deduplication_Notebook1.ipynb      Exact deduplication, storage analysis and performance replay
scripts/
  reproduce_results.py       rebuilds the tables and figures from the saved runs
  analysis.py                confidence intervals and detailed figures
  export_predictions.py      prepares the saved patches for the official SWE-Bench harness
  download_mind2web.py       downloads and checks the Mind2Web test set
results/
  swebench/                  generated patches and scores per task
  mind2web/                  test A results, learning examples and raw model answers
    mind2web_reasoningbank.json    Original individual memory bank
    mind2web_all_banks.json       Five reconstructed memory banks
  webarena_public_rerun/     public WebArena logs by a third party, not our runs
figures/                     figures made by the two scripts below
requirements.txt
```

Long raw outputs were removed from the notebooks. The same data is in `results/`.

## Installation

Python 3.11 or later. Docker is needed only to score the SWE-Bench patches again.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The notebooks are made for [Google Colab](https://colab.research.google.com). Open them with **File > Upload notebook**. They install what they need.

## Reproduce the main results

### 1. Tables and figures, a few seconds

No GPU, Docker or API key needed. This uses the saved runs.

```bash
python scripts/reproduce_results.py          # result tables and two bar charts
python scripts/analysis.py results figures   # confidence intervals and detailed figures
```

### 2. Score the SWE-Bench patches again

This needs Docker on an x86-64 machine, with about 60 GB of free disk space for the official images.

```bash
python scripts/export_predictions.py

for trial in 1 2 3; do
  for method in No_Memory ReasoningBank; do
    python -m swebench.harness.run_evaluation \
      --dataset_name SWE-bench/SWE-bench_Verified \
      --predictions_path predictions/trial${trial}_${method}.jsonl \
      --run_id trial${trial}_${method} --max_workers 4 --report_dir reports
  done
done
```

On 1 January 2027, these commands gave the same result as our saved scores for all 114 patches of the three trials.

For the 17 other tasks, use `predictions/other_projects_No_Memory.jsonl` and `predictions/other_projects_ReasoningBank.jsonl` in the same command.

### 3. Run test A again, about 50 minutes

1. Open notebook 2 in Colab and choose **Runtime > Change runtime type > T4 GPU**.
2. In section 8, set `RB_USE_LOCAL_MODEL = True` in the model cell and `RB_START_MIND2WEB_RUNS = True` in the launch cell.
3. Click the model cell and choose **Runtime > Run before**. Then run the two cells.

No API key is needed for this test.

### 4. Generate new SWE-Bench patches

Add a `GEMINI_API_KEY` secret in Colab. In section 6.1 of notebook 1, run the pilot cell, which defines the functions. Then set `SWE_RUN_TRIALS = True` or `SWE_RUN_WIDE = True` in the next cells and run them. Gemini's answers can change between runs, so new patches can give slightly different scores.

### 5. Evaluate Extension 02 — Exact Memory Deduplication

1. Open
   [the exact deduplication notebook](notebooks/02_01_ReasoningBank_Exact_Deduplication_Notebook1.ipynb)
   in Google Colab.
2. Run the cells in order to load the recorded memory banks
   and evaluate storage reduction.
3. Run the performance preservation section to reconstruct
   the original Mind2Web task stream and replay the recorded
   Qwen model responses.

The experiment requires no new LLM requests, API key,
or GPU. Parsing the original Mind2Web dataset may take
several minutes.


## Datasets

| Dataset | Content | Used here | Source |
|---|---|---|---|
| SWE-Bench Verified | 500 real GitHub issues with tests | 36 tasks: 19 from pytest, 17 drawn at random from other projects | [Hugging Face](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified) |
| Mind2Web test set | 1,341 tasks and 9,378 steps on recorded web pages | Test A: 16 tasks to learn from, 12 to test | [Hugging Face](https://huggingface.co/datasets/osunlp/Mind2Web), revision `17ece8e` |
| WebArena Shopping | Task results published by a third party | 187 tasks, recomputed in notebook 1 | [GitHub issue](https://github.com/google-research/reasoning-bank/issues/6) |

Notebook 2 downloads Mind2Web by itself. To download it outside Colab:

```bash
python scripts/download_mind2web.py data/mind2web
```

## Random seeds

| Where | Seed |
|---|---:|
| Mind2Web task order and held-out tasks | 42 |
| Mind2Web learning tasks | 17 |
| Qwen generation | 0 |
| Random choice of SWE-Bench tasks outside pytest | 2027 |

Gemini has no fixed seed in our runs. The repeated trials measure this variation.

## Limits and differences from the paper

- **Models.** The paper's Gemini 2.5 Flash is no longer available on Vertex AI. We used Gemini 3.5 Flash-Lite and Qwen 2.5 7B Instruct (4-bit).
- **SWE-Bench method.** Our agent makes one source edit with one retry. The paper uses an agent that explores the code over many steps.
- **Memory search.** We compare words. The paper uses embeddings.
- **Sample size.** 36 SWE-Bench tasks instead of 500. The wider run planned 60 tasks and stopped at 17 because of the API quota. `requests-2931` counts as unsolved for both methods, because the reference fix also fails in the test environment.
- **Test A.** One run per method, on short tasks. The methods differ by 1 to 3 steps out of 34. A first run was excluded because a format error dropped most of the memories.
- **Not run.** The full test A, tests B and C (memory size and task order), and our own WebArena evaluation.

## Team

To complete: group number, names, and what each member did.

## References

- Ouyang et al., *ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory*, 2025. [arXiv 2509.25140](https://arxiv.org/abs/2509.25140), [code](https://github.com/google-research/reasoning-bank)
- Deng et al., *Mind2Web: Towards a Generalist Agent for the Web*, 2023. [arXiv 2306.06070](https://arxiv.org/abs/2306.06070)
- Jimenez et al., *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?*, 2023. [arXiv 2310.06770](https://arxiv.org/abs/2310.06770)
- Zhou et al., *WebArena: A Realistic Web Environment for Building Autonomous Agents*, 2023. [arXiv 2307.13854](https://arxiv.org/abs/2307.13854)
