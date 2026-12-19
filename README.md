# Multi-source paper recommender — two-agent prototype

This prototype uses a **Research Agent** and a **Writer Agent** in a two-node LangGraph workflow. It searches arXiv by default and optionally bioRxiv and X, uses feedback to personalize recommendations, and writes a Markdown research digest.

## Architecture

```mermaid
flowchart TD
    U[CLI topic and research profile] --> S[LangGraph state]
    M[(Local JSON memory)] --> S
    S --> R[Research Agent]
    R <--> T[Enabled paper sources]
    R -->|Scores and decisions| H
    R -->|Verified paper records and research notes| W[Writer Agent]
    W --> D[Markdown digest]
    D --> H[(Run history)]
    H --> F[CLI feedback]
    F --> M
```

The Research Agent searches each enabled provider, evaluates the verified abstracts
in batches and applies a common ranking rule in Python. The Writer Agent receives
the selected papers in rank order, the research notes and the same profile. It writes
the digest without searching. Python appends verified links in rank order.

Pass `--trace` to see the active profile path, searches, returned IDs, scores and
selection decisions. The trace includes the arXiv query with any UTC time filter.
Each source gets credit for shared discoveries, so the per-source totals can add
up to more than the number of recommendations. The model generates the evaluations
and narrative, so review them against the original papers.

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

Use a paper from your profile's recommendation history. You can paste its full ID,
the paper URL from **Verified paper links**, or a DOI. For example, a paper saved
as `x:doi:10.1158/1078-0432.ccr-26-1889` can be rated using its DOI link.

```bash
paper-recs feedback "https://doi.org/10.1158/1078-0432.ccr-26-1889" --rating up --reason "Useful application"
```

Feedback checks local history without fetching the link. If several IDs share a
URL, use the full ID printed by `history`.

Reports use the local date and time, for example `data/reports/digest_2026-12-18_21-05-50.md`.
If two reports finish in the same second, the second filename ends in `_2.md`.
Memory is stored in `data/profile.json`, `data/feedback.json`, and `data/runs.json`.
Use the same `--data-dir` for recommendations, history and feedback. Each digest
run prints an example feedback command for the first recommendation.

Git ignores the entire `data/` directory, including profiles, feedback, run
history and reports. To start a separate profile, copy the placeholder
[profile.example.json](profile.example.json) into a new directory and replace
the sample text with your preferences.

```bash
mkdir -p data/demo
cp -n profile.example.json data/demo/profile.json
# Edit data/demo/profile.json before running recommendations.
paper-recs --data-dir data/demo profile
paper-recs --data-dir data/demo recommend
```

Run the offline unit tests (no API key or network required):

```bash
pytest -q
```

## Weekly email with GitHub Actions

[Weekly papers](.github/workflows/weekly-papers.yml) runs Mondays at 8:17 a.m.
New York time. Each run emails up to five papers from the last seven days of
arXiv submissions and, optionally, X posts. A post can link to an older paper.

1. Enable two-step verification on the sending Gmail account and create a
   [Google app password](https://myaccount.google.com/apppasswords) for this workflow.
   Some managed accounts [restrict app passwords](https://support.google.com/accounts/answer/185833).
2. In your repository, open **Settings → Secrets and variables → Actions**.
   Choose **New repository secret** for each entry below. Paste just the value
   for each key. Keep `.env` and `data/` local.

| Repository secret | Value |
| --- | --- |
| `GMAIL_ADDRESS` | Sending Gmail address. This also receives the digest by default. |
| `GMAIL_APP_PASSWORD` | App password created in step 1. Keep your regular password private. |
| `OPENAI_API_KEY` | OpenAI key with access to the CLI's default model. |
| `PAPER_TOPIC` | Search topic, for example `representation learning`. |
| `PROFILE_JSON` | Entire edited profile JSON, using [profile.example.json](profile.example.json) as a guide. |
| `X_BEARER_TOKEN` | Optional. Adding this enables X and its API charges. |
| `FEEDBACK_JSON` | Optional. Contents of the same profile's `feedback.json` array. |
| `EMAIL_TO` | Optional. A different recipient address. |

3. Open **Actions → Weekly papers → Run workflow**, choose the default branch
   and click **Run workflow**. This sends a real email and uses API credits.
   Check the run status and your inbox. The Monday schedule runs automatically
   from the default branch. To pause it, use **… → Disable workflow**.

The email contains the Markdown digest as plain text. Each run uses a fresh
temporary directory. Update the secrets when you change your local profile or
feedback. GitHub runs do not sync history with your computer. The model receives
the profile and recent feedback, and enabled search providers receive the query.
Only give trusted contributors permission to edit workflows.

If no papers qualify or generation fails, the run fails before sending email.
To investigate, try the same topic locally with `--days 7 --count 5 --trace`.
The workflow suppresses CLI output to keep private research details out of logs.

## Choosing sources

```bash
paper-recs recommend --source biorxiv --topic "single cell data analysis"
paper-recs recommend --source arxiv --source biorxiv --topic "neural decoding"
```

Repeat `--source` to enable multiple providers. The agent searches each
provider and ranks the combined results under one `--count` limit. Copy the exact ID
from history for feedback, including the `biorxiv:` prefix for bioRxiv DOIs.
Existing arXiv runs and feedback remain readable.

### Search windows and result counts

`--days N` is optional and applies to every selected discovery source. Use a positive
whole number. With X enabled the maximum is 7. For longer periods select only academic
sources. `--count` accepts 1–12 and caps recommendations across all sources, with
a default of 4. It does not extend the search window or guarantee enough matches.

| Source | Default | With `--days N` |
| --- | --- | --- |
| X | Last 7 days of posts | Posts from the last N × 24 hours. The linked paper can be older. |
| arXiv | Newest submissions first, no cutoff | Original submissions from the last N × 24 hours, in UTC. |
| bioRxiv | Yesterday and today | N calendar dates including today, using the local date. |

```bash
paper-recs recommend --source arxiv --topic "representation learning" --days 30 --count 10
paper-recs recommend --source biorxiv --topic "genetics" --days 1
```

arXiv searches for a plain topic as a phrase across all fields. Uppercase `OR`
separates alternatives. You can also use arXiv syntax such as `ti:"representation learning"`.
The agent requests the newest `max(12, 2 × count)` matches, capped at 24. For example,
`--count 10` retrieves up to 20 arXiv candidates. Older matches may fall outside
that pool even when they are within the date window. X and bioRxiv each return up
to 12 candidates.

Each bioRxiv search requests the first page for the chosen dates from the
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

When X is enabled, an explicit `--topic` supplies both the ranking topic and the X
keyword expression. X receives one request before ranking, without model rewriting
or automatic retries. Keyword normalization, link filters and repost exclusion still
apply. Other sources use the same topic to guide their own queries.

```bash
paper-recs --data-dir data/demo recommend --source x --count 10 \
  --topic 'drug discovery OR target discovery' --days 3 --trace
```

Omit `--topic` to let the researcher generate X queries from the first profile topic
and the user's preferences. It can use up to two requests, including any automatic
retry with broader terms or additional link domains. The live window moves, so
results can change.

The trace shows the outgoing search parameters, post links, supported IDs,
verification outcomes and ranking decisions. No authorization headers or post bodies
are logged. Treat the trace as private because it includes topics and post URLs.

An ID like `x:arxiv:2612.20282` means discovery on X and verification on arXiv.
The CLI and verified appendix link to the post. `--count` is an upper bound.

Each run allows up to two [recent searches](https://docs.x.com/x-api/posts/search/introduction)
including failed requests, with up to 25 posts per search from the past seven days.
The adapter excludes reposts, reads expanded links and attempts at most twelve distinct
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
the largest sum of likes, reposts, replies and quotes. The verified appendix shows the post link, observation time and available
counts. These measure attention to that post, which may link to multiple papers.
Missing metrics remain unknown. For feedback, use the paper URL or the full ID
printed by `history`, for example `x:arxiv:2601.01234`.

Post IDs, links, timestamps and public metrics are passed to the writer and
saved with selected papers in local history. Post text and credentials are excluded.
Review the [X developer policy](https://docs.x.com/developer-terms/policy) before
sharing reports or retaining X data. The prototype has no automated deletion sync.
If the token is missing, X is skipped and any other enabled sources remain available.

## How ranking works

The researcher groups exact matches on provider and paper ID within a run.
For example, `2612.26987` and `x:arxiv:2612.26987` get one evaluation. The X record
keeps the post metadata and both IDs appear under `discovered_as`.

The model sees the topic, profile, up to 15 recent feedback records and batches
of up to eight titles and full abstracts. It receives no source labels or popularity
metrics for the candidates. If a batch skips, repeats or invents an ID, the researcher
retries it once and stops the run if coverage is still incomplete.

Python combines four scores on a 1–10 scale. Papers need at least 5 for topic
relevance to qualify.

| Criterion | Weight |
| --- | ---: |
| Topic relevance | 40% |
| Profile alignment | 35% |
| Technical interest | 15% |
| Novelty potential | 10% |

Ties favor profile alignment, then topic relevance, then technical interest.
When all remaining tied papers have X engagement data, more interactions win.
Otherwise the provider and paper ID give a stable order. Model scores can vary
across runs. All sources compete for the same slots.

Each new entry in `runs.json` includes a profile snapshot, the requested window
and count, `searches` with provider inputs and returned IDs, and `evaluations`
with ranks, component scores, rationales and selection decisions. Keep this file
private. To inspect the last run without making any API calls, use this example
with `jq` and the appropriate data directory.

```bash
jq '.[-1].evaluations[] | {rank, title, discovered_as, score, decision, rationale}' data/runs.json
```

## Adding a provider

Implement the `PaperSource` protocol in `sources.py` with a unique lowercase
`name`, a `query_hint` describing the accepted syntax, and
`search(query, limit=8)`. Return a list of `Paper` objects with `source=self.name`
and a stable source-local `paper_id`. Normalize versions in the adapter.
The default query is the topic. Set `generate_query = True` to have the model
use `query_hint` to generate keywords. Set `max_candidates` to override the
default retrieval cap of 12.
Pass the instance directly to `ResearchAgent(model, [ArxivSource(), my_source])`.
For CLI support, register the provider in `SOURCE_TYPES` in `cli.py` and accept the optional `days` constructor argument.

## File layout

```text
src/paper_recommender/
  cli.py            CLI and run history / feedback entry points
  workflow.py       LangGraph: research_agent -> writer_agent
  agents.py         Source searches, agent prompts and structured results
  ranking.py        Batch validation, scoring and selection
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

1. Edit the prompts in `agents.py` to experiment with query generation and scoring.
2. Adjust the weights or eligibility threshold in `ranking.py` and compare traces.
3. Inspect `workflow.py` for the typed handoff between the researcher and writer.
4. Record feedback, rerun and compare results. The profile remains independently editable.
5. Inject fake agents as the tests do or change the model in `.env`.

## Scope and caveats

- **Abstract-level reading only.** There is no PDF parsing or evaluation of full proofs/results; technical judgments need verification against the actual paper.
- **Feedback learning is in-context personalization.** The agent sees recent ratings and reasons plus a profile file. There is no trained ranker, embeddings, or automated rewriting of the profile yet.
- **No production deduplication across runs.** The same paper can recur, and the research agent does not currently see the full run history (only recent ratings). This is intentionally kept simple.
- **Costs and rate limits.** Expect one model call per evaluation batch, one per generated query and one for the digest. Retries add calls. Larger candidate pools cost more.
- **Prompt injection risk.** Paper metadata and abstracts are external/untrusted content. Treat model-authored summaries as suggestions, not verified literature reviews. The code restricts selected IDs to fetched records, but it is not a full untrusted-text defense.
- **Local, single-user prototype.** JSON files are not safe for concurrent writers; do not run multiple instances writing the same memory directory simultaneously.

## Next steps after the prototype

Possible extensions include more paper providers, SQLite storage for concurrent use and a learned ranker for personalization.
