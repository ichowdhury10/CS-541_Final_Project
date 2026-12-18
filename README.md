# Self-Improving Conversational RAG

CS541A Artificial Intelligence, Fall 2026, Stevens Institute of Technology
Shriya Soni, Mahek Sorathiya, Injam Chowdhury

Repository: https://github.com/ichowdhury10/CS-541_Final_Project

A conversational retrieval system that learns from its own verified mistakes to search
better on follow-up questions (IBM Doc2Dial). One failure type (context loss on follow-up
turns), one fix (adaptive query rewriting with the chat history), one metric (follow-up
Recall@5). The project evaluates retrieval only, not answer generation.

## Run it

Open `Self_Improving_RAG.ipynb` in Google Colab and choose `Runtime > Run all`
(a T4 GPU makes the embedding step faster). It clones this repository, installs
`requirements.txt`, downloads Doc2Dial, runs the four-round loop on train/dev, then runs
the test split once and draws the charts. About 10 to 15 minutes.

From a terminal instead:

```bash
pip install -r requirements.txt
python run_experiment.py --dense st --out results/st                # loop on train/dev
python run_experiment.py --dense st --out results/st --final_test   # test split, once
```

`--dense lsa` runs without downloading the embedding model. `--features deployable` drops
the gold dialogue-act and domain features.

## Files

| File | What it does |
|---|---|
| `Self_Improving_RAG.ipynb` | Runs everything and shows the results |
| `run_experiment.py` | The loop (Answer, Watch, Learn, Ship), ablations, final test |
| `srag/data.py` | Loads Doc2Dial: sections as passages, gold labels, splits |
| `srag/retrieval.py` | BM25, dense embeddings, hybrid fusion |
| `srag/rewrite.py` | The 8 rewrite strategies and the learned selector |
| `srag/metrics.py` | Recall@k, MRR, conversation-level bootstrap CIs |
| `srag/gate.py` | The validation gate (2 points, CI above 0, no type drops over 1 point) |
| `requirements.txt` | Python packages |

## Results (test split, BM25 + all-MiniLM-L6-v2)

| System | Follow-up Recall@5 |
|---|---:|
| A: basic retrieval | 23.2% |
| B: static rewriting | 39.9% |
| C: self-improving | 48.2% |

C vs. B: +8.3 points (95% CI 6.6 to 10.0). The gate shipped round 1 and blocked rounds 2 to 4.

Data: IBM Doc2Dial v1.0.1 (Feng et al., 2020), CC BY 3.0, downloaded automatically.

## AI Disclosure

We used AI tools, specifically Claude Code (Anthropic) and ChatGPT (OpenAI), to assist with this project. Their use included:

- Formatting and debugging the code in this repository
- refining parts of the code
- Generating some of the charts used in the report
- Assisting with parts of the analysis and evaluation of the experimental results
- Formatting and proof reading the report
