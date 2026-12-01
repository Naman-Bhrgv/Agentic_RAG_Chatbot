# Agentic RAG Chatbot

Ask questions about PDF files and GitHub repositories. The agent searches them,
answers with numbered links to pages or lines of code, and says "Not found" when
it can't support an answer.


## Ask questions regarding a GitHub repository

```bash
python main.py ingest data/ --github owner/repo     # PDFs and one repository
python main.py ingest --github owner/repo           # repository only
python web.py
```

- Also accepted: `owner/repo@branch` or a `https://github.com/owner/repo` link.
  Repeat `--github` for more repositories.
- `ingest` **replaces** the index, so list every source each time.
- The index is a snapshot. Run `ingest` again to pick up new commits, then
  restart `web.py`.

### Token (needed for private repositories)

1. On GitHub: **Settings > Developer settings > Personal access tokens >
   Fine-grained tokens > Generate new token**.
2. Set an expiry date, choose **Only select repositories**, and under repository
   permissions give **Contents: Read-only**. For an organization's repository,
   choose it as resource owner; an admin may need to approve the token.
3. Create a file named `.env` in this project folder (next to `main.py`):

   ```
   GITHUB_TOKEN=your_token
   ```

   A variable already set in your terminal takes priority over the file.



## Chat page in the browser

After `ingest`, run:

```bash
python web.py
```

Wait for the "Open http://127.0.0.1:8000" line, then open that address. Source
numbers open the PDF at the cited page. Press Ctrl+C to stop. If port 8000 is
busy, use `python web.py --port 8001`. After re-running `ingest`, restart
`web.py`.

The page is for use on your own computer: it has no login, so it only accepts
local connections.


## Questions to try on the sample

The sample handbook is invented.

| Question | Expected |
|---|---|
| How many days of annual leave do I get? | 24 days, page 2 |
| How many days a week can I work from home? | up to 3, page 3 |
| What is the hotel limit per night? | 160 euros, page 4 |
| How fast must I report a stolen laptop? | within 2 hours, page 5 |
| Can I bring my dog to the office? | Not found |
| What is the pension contribution? | Not found |

To check these and many more against your real model, use the chat evaluation below.

## Search and context evaluation

Checks **which document search retrieves and where it ranks**, and **which passages
are selected and how large they are**. It needs the embedding model and the Qwen
tokenizer, not the chat model.

```bash
python evaluate_search.py -v
python evaluate_search.py --json eval/baseline.json    # keep scores to compare later
```

| Metric | Meaning |
|---|---|
| Recall@k | Share of the relevant documents found in the top k (default k = 1, 3) |
| MAP | Mean average precision: rewards ranking every relevant document near the top |
| Context Recall@k | Share of the required evidence found in the top k passages (default k = 1, 3, 5) |
| Context Tokens@k | Average Qwen tokens in those k passages, including source labels |

The recall and MAP scores are best at 1.0. Context Tokens@k is a size, not a score.

Passages are ranked by the app's hybrid search, then each document takes the
position of its best passage. With only five documents, Recall@5 would say little,
so small values of k are used for Recall@k.

The context metrics use the top k passages from one search of the question (change k
with `--context-k`). DashScope users also get counts from the local Qwen tokenizer,
which are approximate for the hosted model.

- `data/`: five fictional PDFs that deliberately overlap (for example, hotel limits
  appear in two of them).
- `eval/search_queries.json`: 72 questions with the relevant documents, the required
  evidence and the right answer for each, in four types:

| Type | Count | What it tests |
|---|---|---|
| keyword | 24 | The question shares words with the document |
| paraphrase | 28 | The question uses different words |
| multi-document | 12 | Two documents each hold the answer |
| multi-passage | 8 | One document, but the answer is on two pages |

Questions needing two passages can't reach Context Recall@1 above 0.5.

To add a question, add a line with a new `id` and list **every** document that
answers it. Under `evidence`, give a short phrase copied from each of those documents;
a passage counts if it contains the phrase. When you add a PDF, list it under
`documents` and recheck the existing labels.
`python make_sample_pdf.py` regenerates the sample PDFs.

## Chat evaluation

Checks the **answers and their citations**. It runs the agent on every test question,
then asks a Qwen "judge" to grade the results.

```bash
python evaluate_chat.py --ids q01 q28 u01 -v                # quick try
python evaluate_chat.py --json eval/baseline_chat.json      # full run, saved
python evaluate_chat.py --compare eval/baseline_chat.json   # compare a later version
```

| Metric | Meaning |
|---|---|
| Match the right answer | Share of answers the judge finds in agreement with the right answer |
| Correct "Not found" | Unanswerable questions where the assistant said "Not found" |
| Citation precision | Share of citations where the cited passage backs up the statement |
| Citation recall | Share of the relevant documents that the answer cites |
| More complete | With `--compare`: new answer, saved answer or tie, for each question |

## Evaluation dashboard

A web page with three tabs: **Search Evaluation**, **Context Evaluation** and
**Chat Evaluation**.

```bash
python evaluate_search.py        # fills the Search and Context tabs
python evaluate_chat.py          # fills the Chat tab (slow without a GPU)
python web.py --dashboard        # then open http://127.0.0.1:8000/dashboard
```

## How it works

| File | Job |
|---|---|
| `ingest.py` | PDF pages into ~800-character passages, stored in SQLite with embeddings |
| `github_source.py` | Downloads a repository and splits files into passages by line |
| `search.py` | Keyword (FTS5/BM25) and embedding rankings merged by reciprocal rank fusion |
| `agent.py` | Qwen calls `search` up to 3 times; checks citations, then fact-checks the answer |
| `qwen.py` | Runs Qwen through Hugging Face (or DashScope) |
| `main.py` | Command line |
| `web.py`, `index.html` | Chat page in the browser |
| `dashboard.html` | Evaluation dashboard |
| `evaluate_search.py` | Evaluation: Recall@k, MAP, Context Recall@k, Context Tokens@k |
| `evaluate_chat.py` | Evaluation: answer match and completeness, citation precision and recall |

Your own PDFs: `python main.py ingest path/to/folder` (replaces the old index).

Settings (environment variables): `LLM_PROVIDER` (`huggingface` or `dashscope`),
`QWEN_CHAT_MODEL`, `QWEN_EMBED_MODEL`, `QWEN_BASE_URL`, `DASHSCOPE_API_KEY`.
