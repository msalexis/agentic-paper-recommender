# Multi-source paper recommender — two-agent prototype

This is a **runnable, inspectable prototype** of Architecture B: a **Research Agent** followed by a **Writer Agent**, coordinated through a two-node LangGraph workflow. It searches arXiv by default and optionally bioRxiv, learns from manually recorded reactions, and writes a Markdown research digest.

It is optimized for understanding multi-agent systems, **not** production-grade retrieval quality, statistical preference learning, or popularity ranking.

## Architecture

```mermaid
flowchart TD
    U[CLI topic and research profile] --> S[LangGraph state]
    M[(Local JSON memory)] --> S
    S --> R[Research Agent]
    R <--> T[Paper search and inspect tools]
    R -->|Verified paper records and research notes| W[Writer Agent]
    W --> D[Markdown digest]
    D --> H[(Run history)]
    H --> F[CLI feedback]
    F --> M
```

**The multi-agent aspect is real:** the Research Agent is a LangChain `create_agent` with an LLM-driven tool loop and two source-independent tools. The Writer Agent is a separate `create_agent` with a distinct prompt and a structured output schema. LangGraph transfers typed state between them. A LangChain agent is itself a graph; the outer two-node graph expresses the inter-agent handoff.

Pass `--trace` to see the Research Agent's selected tool names and arguments after the agent finishes. For more detailed model/tool-event tracing, you can optionally enable LangSmith tracing in your environment.

The Research Agent decides which queries to search and which papers to inspect. Its output is validated against **actually retrieved paper records**, so invented paper IDs are dropped. The Writer Agent receives the verified records and the Research Agent's reasoning; it does not search the web itself. A deterministic appendix provides the verified paper URLs. The narrative text is LLM-generated, so read it critically.

## Setup

Requires Python **3.11+** and an API key for a model supported by `langchain-openai`.

```bash
cd arxiv_two_agent_prototype
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e '.[dev]'
cp .env.example .env                  # Windows: copy .env.example .env
# Edit .env and set OPENAI_API_KEY
```

Model choice is configurable through `MODEL_NAME` in `.env`. The default example uses `gpt-4.1-mini`; you can change it to a model enabled for your account.

## Run it

In a new terminal, run `source .venv/bin/activate` from the project root
or use `.venv/bin/paper-recs` directly. Check the installation with `paper-recs --help`.


```bash
# Creates an editable default profile automatically, and writes a report.
paper-recs recommend --topic "self-supervised representation learning" --count 4 --trace

# Inspect recommendation IDs and report paths.
paper-recs history

# Edit topics, interests and dislikes in data/profile.json.
paper-recs profile

# Give feedback on one of the recommended IDs printed by the first command.
paper-recs feedback 2601.01234 --rating up --reason "Interesting new theory"
paper-recs feedback 2601.01234 --rating down --reason "Too incremental"

# Rerun: up to 15 recent feedback records are included in the Research Agent context.
paper-recs recommend --topic "self-supervised representation learning" --count 4
```

Replace the sample arXiv ID with a **real** recommended ID from your `history` output; feedback is rejected for unknown papers.

Reports are saved under `data/reports/digest_<runid>.md`. Memory is stored in `data/profile.json`, `data/feedback.json`, and `data/runs.json`.

You can specify a different memory directory, if desired:

```bash
paper-recs --data-dir /tmp/papers-demo recommend --topic "rough path theory"
```

Run the offline unit tests (no API key or network required):

```bash
pytest -q
```

## Choosing sources

```bash
paper-recs recommend --source biorxiv --topic "single cell data analysis"
paper-recs recommend --source arxiv --source biorxiv --topic "neural decoding"
```

Repeat `--source` to enable multiple providers. The agent is instructed to search each
provider and ranks the combined results under one `--count` limit. Copy the exact ID
from history for feedback, including the `biorxiv:` prefix for bioRxiv DOIs.
Existing arXiv runs and feedback remain readable.

Each bioRxiv search requests the first page for yesterday and today from the
[official bioRxiv API](https://api.biorxiv.org/). It matches all keywords against
the title, abstract and category of each paper on that page. Use short queries
because this covers only a small sample. Searches never reuse a previous response.
If the API fails, the agent reports the failure and can still use other sources.

To check the provider without an OpenAI key, run this in your activated environment.

```bash
python -c 'from paper_recommender.biorxiv_source import BioRxivSource; print([p.url for p in BioRxivSource().search("cell")])'
```

## Adding a provider

Implement the `PaperSource` protocol in `sources.py` with a unique lowercase
`name`, a `query_hint` describing the accepted syntax, and
`search(query, limit=8)`. Return a list of `Paper` objects with `source=self.name`
and a stable source-local `paper_id`. Normalize versions in the adapter.
Pass the instance directly to `ResearchAgent(model, [ArxivSource(), my_source])`.
For CLI support, add the provider class to `SOURCE_TYPES` in `cli.py`.

## File layout

```text
src/paper_recommender/
  cli.py            CLI and run history / feedback entry points
  workflow.py       LangGraph: research_agent -> writer_agent
  agents.py         Agent prompts, tool definitions, structured results
  arxiv_source.py   arXiv adapter
  biorxiv_source.py Official bioRxiv API adapter
  sources.py        PaperSource protocol
  models.py         Pydantic types used between stages
  store.py          JSON profile, run history and feedback
  __main__.py       python -m paper_recommender entry point
tests/               All-offline unit tests
```

## What to change to explore agents

1. **Prompt experimentation:** edit `ResearchAgent` and `WriterAgent` system prompts in `agents.py`. Compare which queries are searched and how recommendations change.
2. **Tool autonomy:** edit `search_papers` or `inspect_paper` (defined inside `ResearchAgent.run`). The model decides which tools to call and with which parameters.
3. **Agent handoff:** inspect `workflow.py`: the research node returns a typed list of recommendations consumed by the writer node.
4. **Feedback adaptation:** run once, record reasons for likes/dislikes, then run again and compare results. The preference profile remains editable independently of feedback.
5. **Swap implementations:** inject fake researcher/writer objects (as the unit tests do) or change the LLM using `.env`.

## Scope and caveats

- **No popularity signal.** The arXiv API gives paper metadata, not social engagement. Recent submissions and personal relevance are the available discovery proxies, not a measurement of popularity.
- **Abstract-level reading only.** There is no PDF parsing or evaluation of full proofs/results; technical judgments need verification against the actual paper.
- **Feedback learning is in-context personalization.** The agent sees recent ratings and reasons plus a profile file. There is no trained ranker, embeddings, or automated rewriting of the profile yet.
- **No production deduplication across runs.** The same paper can recur, and the research agent does not currently see the full run history (only recent ratings). This is intentionally kept simple.
- **Costs and rate limits.** Each recommendation requires LLM calls and one or more provider searches. `arxiv.py` implements polite API delays; model usage is billed by your provider.
- **Prompt injection risk.** Paper metadata and abstracts are external/untrusted content. Treat model-authored summaries as suggestions, not verified literature reviews. The code restricts selected IDs to fetched records, but it is not a full untrusted-text defense.
- **Local, single-user prototype.** JSON files are not safe for concurrent writers; do not run multiple instances writing the same memory directory simultaneously.

## Next steps after the prototype

Add a paper `Source` protocol and adapters for social feeds, explicit discovery evidence records, a lightweight SQLite schema and separate popularity/relevance reasoning. More advanced personalization can then use embedding retrieval or a learned ranker. None of that is required to study the initial two-agent workflow.
