# Multi-source paper recommender — two-agent prototype

This is a **runnable, inspectable prototype** of Architecture B: a **Research Agent** followed by a **Writer Agent**, coordinated through a two-node LangGraph workflow. It searches arXiv by default and optionally bioRxiv and X, learns from manually recorded reactions, and writes a Markdown research digest.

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

Pass `--trace` to see tool calls as they happen and the final selection status for each verified candidate. For more detailed model/tool-event tracing, you can optionally enable LangSmith tracing in your environment.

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

### Discovering papers on X

Set `X_BEARER_TOKEN` in your local `.env` using an app bearer token from the
[X Developer Console](https://developer.x.com/). Keep `OPENAI_API_KEY` configured
for the agents. Check [X API pricing](https://docs.x.com/x-api/getting-started/pricing)
and your account's usage limits before enabling X.

```bash
paper-recs recommend --source x --topic "representation learning" --count 4
paper-recs recommend --source arxiv --source biorxiv --source x --topic "single cell genomics"
```

The agent starts with the requested topic and a related term, for example
`drug discovery OR target discovery`. The CLI prints the actual topic expression,
post count and supported link count for each request. If a search returns zero posts,
the adapter can use the remaining request to relax phrase matching and include
joined spellings such as `drugdiscovery`. If posts contain only unsupported links,
the retry searches across all link domains. Both attempts share the same
two-request budget. Use `--trace` to compare verified and selected paper counts
per source. A mixed digest may omit X results during ranking.

To repeat a particular X query, pin its keyword expression. Keep `--topic` or the
first profile topic as the ranking goal. Here is an example using a separate profile.

```bash
paper-recs --data-dir data/demo recommend --source x --count 5 \
  --x-query 'drug discovery OR target discovery' --trace
```

Pinned mode sends one X request before ranking. It skips model query generation
and automatic retries for X. The usual keyword normalization, link filters and repost
exclusion still apply. The live search window moves, so results can change.
The trace shows the outgoing search parameters, post links, supported IDs,
verification outcomes and ranking decisions. No authorization headers or post bodies
are logged. Treat the trace as private because it includes topics and post URLs.

An ID like `x:arxiv:2612.20282` means discovery on X and verification on arXiv.
The CLI and verified appendix link to the post. `--count` is an upper bound.
A blocked tool call after the request limit does not send another X request.

Each run allows up to two [recent searches](https://docs.x.com/x-api/posts/search/introduction)
including failed requests, with up to 25 posts per search from the past seven days.
The adapter excludes reposts, reads expanded links and attempts at most eight distinct
paper identifiers per search. Papers can be older than the posts that link to them.
The first query targets preprint servers, DOI links, PubMed and journal sites including
Nature, Cell, Science, PNAS, ACS, ScienceDirect, Springer and Wiley.

For journal articles, the adapter extracts DOIs, PubMed IDs or Cell/ScienceDirect
publisher identifiers. It verifies journal metadata through
[Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/rest-api-filters/)
and uses [PubMed](https://www.ncbi.nlm.nih.gov/books/NBK25501/) for PubMed IDs and
missing abstracts. An ID like `x:doi:10.1016/j.cell.2022.11.001` identifies an article
discovered on X. Direct arXiv and bioRxiv lookups still use their respective APIs.
Unsupported URLs, ambiguous records and articles lacking a verifiable abstract
are skipped. The adapter never visits arbitrary post links or reuses old results.
When using the Python API, create one `XSource` instance per run for a fresh budget.

If a paper appears in multiple posts in one search, the adapter keeps the post with
the largest sum of likes, reposts, replies and quotes. The agent uses these signals
to break ties. The verified appendix shows the post link, observation time and available
counts. These measure attention to that post, which may link to multiple papers.
Missing metrics remain unknown. Direct discoveries retain their own IDs, so a paper
can appear through multiple sources. For feedback, copy the ID printed by `history`,
including the full prefix, for example `x:arxiv:2601.01234`.

Post IDs, links, timestamps and public metrics are included in the agent inputs and
saved with selected papers in local history. Post text and credentials are excluded.
Review the [X developer policy](https://docs.x.com/developer-terms/policy) before
sharing reports or retaining X data. The prototype has no automated deletion sync.
If the token is missing, X is skipped and any other enabled sources remain available.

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
  x_source.py       X recent search and academic link verification
  journals.py       DOI, Cell/ScienceDirect and PubMed lookups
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

- **Abstract-level reading only.** There is no PDF parsing or evaluation of full proofs/results; technical judgments need verification against the actual paper.
- **Feedback learning is in-context personalization.** The agent sees recent ratings and reasons plus a profile file. There is no trained ranker, embeddings, or automated rewriting of the profile yet.
- **No production deduplication across runs.** The same paper can recur, and the research agent does not currently see the full run history (only recent ratings). This is intentionally kept simple.
- **Costs and rate limits.** Each recommendation requires LLM calls and one or more provider searches. `arxiv.py` implements polite API delays; model usage is billed by your provider.
- **Prompt injection risk.** Paper metadata and abstracts are external/untrusted content. Treat model-authored summaries as suggestions, not verified literature reviews. The code restricts selected IDs to fetched records, but it is not a full untrusted-text defense.
- **Local, single-user prototype.** JSON files are not safe for concurrent writers; do not run multiple instances writing the same memory directory simultaneously.

## Next steps after the prototype

Possible extensions include more paper providers, SQLite storage for concurrent use and a learned ranker for personalization.
