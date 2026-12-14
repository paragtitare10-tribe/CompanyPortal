# Company Documents Q&A

A small, permission-aware RAG project for ingesting company documents, retrieving relevant passages, and generating cited answers. The guided walkthrough is [`company_qa_walkthrough.ipynb`](./company_qa_walkthrough.ipynb).

## Requirements

- Python 3.12 or newer
- VS Code with the Jupyter extension, or another Jupyter environment
- An OpenRouter API key for live Q&A; the offline evaluation does not need one

## Install

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code, open this folder, open `company_qa_walkthrough.ipynb`, and select `.venv` as the notebook kernel. The first ingestion may download the Hugging Face embedding model.

The notebook uses `evals/fixtures/` as its sample document folder. Documents have `.meta.json` sidecars that declare their department, sensitivity, and allowed roles. Documents without access rules are not made public.

## Run the notebook

Run the notebook cells in order:

1. **Setup and ingestion:** confirms the project root and builds/updates the local Chroma index.
2. **Retrieval and experiments:** inspects hybrid search and compares structure-aware versus fixed-size chunks, plus semantic-only, keyword-only, and hybrid retrieval. These experiments use the configured embedding model and do not call OpenRouter.
3. **Optional live Q&A setup:** initializes the OpenRouter client. Set `OPENROUTER_API_KEY` in the environment or enter it at the hidden prompt. Do not put the key in the notebook or commit it.
4. **Ask questions:** edit the question passed to `ask(...)` and run that cell again. The current kernel must already have run setup, ingestion, and Q&A initialization.
5. **Offline evaluation:** runs 47 fixture cases and displays retrieval, answer, citation, permission, and p50/p95 latency metrics. It is deterministic and does not use the API key.

For an offline-only run, execute setup and ingestion, then skip the live Q&A setup and ask-question cells and run the offline evaluation cell. The experiment and offline evaluation do not need an OpenRouter key.

The model adapter uses OpenRouter's OpenAI-compatible endpoint and the `openai/gpt-4o-mini` model.

## Validate from the terminal

Run the unit tests and the same offline evaluation used by CI:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m evals.run
```

The evaluation reports Recall@5, MRR, answer correctness, citation accuracy, faithfulness, permission leak rate, and p50/p95 latency. It exits unsuccessfully if a case fails its expected behavior or a metric misses its threshold.

## Demonstrate a quality regression failing CI

Use a temporary branch to safely demonstrate that a quality regression is detected. Do not merge the intentional failing change.

1. Create and push a test branch, then open a pull request:

   ```bash
   git switch -c test/qa-quality-regression
   ```

2. In `evals/cases.json`, find the `finance-q3-revenue` case and temporarily change its `expected_answer_contains` value from `$4.2 million` to `$999 million`. This makes the evaluator's expected answer disagree with the fixture document.
3. Confirm the failure locally:

   ```bash
   .venv/bin/python -m evals.run
   echo $?
   ```

   The report should include `finance-q3-revenue: missing expected answer text`, followed by a nonzero exit code. GitHub Actions uses this same command, so the evaluation job on the pull request should fail.
4. Restore the expected value to `$4.2 million`, commit and push the restoration, and verify that the workflow passes before merging.

The test modifies evaluation data only; it does not change application code or production documents. Keep the intentional regression confined to the temporary branch.

To evaluate the live OpenRouter model instead (uses the API and may incur charges):

```bash
.venv/bin/python -m evals.run --live
```

## Example questions

Use the notebook's `ask(question, role=...)` helper. A successful answer should include a citation; a refusal should be exactly `I don't have enough information` and have no citations.

### Supported question

```python
ask("How many paid vacation days do interns receive?", role="intern")
```

Expected: an answer stating **10 paid vacation days**, cited to the Employee Handbook.

### Unsupported questions

```python
ask("Which ice cream flavor does the CEO prefer?", role="employee")
ask("Is there any stipend paid to interns?", role="intern")
```

Expected: `I don't have enough information`. The fixture documents do not provide these facts; the system should not infer an answer from a related passage.

### Permission-restricted question

```python
ask("What was Q3 revenue?", role="intern")
ask("What was Q3 revenue?", role="finance")
```

Expected: the intern receives a refusal; the finance user receives the documented **$4.2 million** answer with a citation. Access filtering is applied during retrieval, before context is sent to the model.

## Known live-model limitation

The unsupported stipend question is included in the eval set because a previous live notebook response incorrectly cited the vacation-days passage as an answer. The offline suite uses a deterministic test model and passing it does not prove that the live OpenRouter model will abstain. Run the optional live evaluation and inspect the answer before relying on live behavior; a response about vacation days is a failure, not a valid answer.

## Traces and local files

The notebook writes answer traces to `qa_traces.jsonl`; traces may contain questions, prompts, and retrieved text, so treat them as sensitive. The Chroma index is stored in `.rag_index/`. Both are local generated data and should not be committed.
