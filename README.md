# Methylation Patent Intelligence Agent

A LangGraph-based multi-source patent intelligence agent for automated collection,
deduplication, and structured extraction of DNA methylation detection patents.

## Features

- **Multi-source search**: Espacenet (OPS API), Google Patents (web scraping), 专利汇 (web scraping)
- **Patent family deduplication**: INPADOC family annotation with full retention + family_id field
- **LLM-powered extraction**: Methylation sites, detection methods, cancer types, performance metrics
- **Sequence listing download**: ST.25 / ST.26 format parsing
- **Structured output**: SQLite database + CSV + multi-sheet Excel

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
playwright install chromium
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env with your keys:
# - OPS_CONSUMER_KEY / OPS_CONSUMER_SECRET  (register free at https://developers.epo.org/)
# - OPENAI_API_KEY  (for LLM extraction)
```

### 3. Run the agent

```bash
# Default run (all sources, 50 patents/source)
python run.py

# Custom keywords
python run.py --keywords "DNA methylation,EPIC array,bisulfite sequencing,cfDNA"

# Specific sources only
python run.py --sources espacenet google_patents --batch-size 50

# With time range filter
python run.py --time-range "2020,2025"

# Use local Ollama model (no API cost)
python run.py --llm-provider ollama --llm-model llama3.1

# Skip sequence download (faster)
python run.py --skip-sequences
```

## Architecture

```
START
  → keyword_expander          (LLM keyword expansion + IPC/CPC mapping)
  → [espacenet_searcher        (OPS API, CQL queries)
     google_patent_searcher    (Playwright / XHR scraping)
     zhhuanli_searcher]        (httpx + BeautifulSoup)
  → family_deduplicator        (INPADOC > Google family > TF-IDF)
  → relevance_filter           (LLM scoring, threshold=0.6)
  → full_text_fetcher          (OPS full text API + abstract fallback)
  → [metadata_extractor        (field normalization)
     tech_content_extractor]   (LLM: sites/method/cancer/metrics)
  → sequence_downloader        (ST.25/ST.26 download + parse)
  → storage_writer             (SQLite + CSV + Excel)
END
```

## Output Files

| File | Description |
|------|-------------|
| `output/patents_full.csv` | All patents with metadata + tech extraction (32 columns) |
| `output/patents_summary.xlsx` | Multi-sheet Excel: Overview / Patents / Tech_Extractions / Patent_Families / Sequences |
| `data/methylation_patents.db` | SQLite database (4 tables) |
| `data/sequences/{patent_id}/` | Downloaded sequence listing files |

## Configuration

Edit `config.yaml` to adjust:
- `search.batch_size_per_source`: patents per source (default: 50)
- `search.relevance_threshold`: LLM relevance cutoff (default: 0.6)
- `llm.provider`: `openai` | `ollama` | `anthropic`
- `llm.model`: model name (default: `gpt-4o`)
- `ops_api.rate_limit_per_minute`: OPS API rate limit (default: 30)

## Data Sources

### Espacenet (EPO OPS API)
- **Access**: Free registration at https://developers.epo.org/
- **Quota**: 50,000 requests/week (free tier)
- **Coverage**: Global patents, INPADOC family data
- **Query language**: CQL (Contextual Query Language)

### Google Patents
- **Access**: Web scraping (no API key required)
- **Optional**: SerpAPI key for more reliable access (`SERPAPI_KEY` in `.env`)
- **Coverage**: Global patents, family information

### 专利汇 (Zhhuanli.com)
- **Access**: Web scraping (no API key required)
- **Coverage**: Chinese patents (CN), aggregated from CNIPA

## LLM Extraction

The agent extracts the following fields from patent full texts:

| Field | Description |
|-------|-------------|
| `detection_method` | EPIC array / WGBS / RRBS / ddPCR / NGS / pyrosequencing / MSP |
| `platform_mentioned` | Commercial platforms (Illumina EPIC, 450K, Ion Torrent, etc.) |
| `sample_type` | blood / cfDNA / tissue / urine / FFPE |
| `cancer_types` | List of cancer types mentioned |
| `methylation_sites` | CpG sites with gene name, chromosome, position |
| `sensitivity` | Reported sensitivity (%) |
| `specificity` | Reported specificity (%) |
| `auc` | Reported AUC value |
| `key_claims` | Top 3 patent claims summary |
| `epic_platform` | Boolean flag for EPIC/850K platform mention |

## Patent Family Deduplication

All patents are retained with `family_id` annotation. Deduplication priority:

1. **INPADOC** (from OPS API) — most authoritative
2. **Google Patents family list** — from search results
3. **TF-IDF title similarity** (threshold: 0.85) — fallback for unmatched patents

Key fields: `family_id`, `family_size`, `is_earliest_priority`, `family_members`, `dedup_method`

## Project Structure

```
methylation_patent_agent/
├── agent/
│   ├── graph.py              # LangGraph graph definition
│   ├── state.py              # AgentState TypedDict
│   └── nodes/                # 11 processing nodes
├── tools/
│   ├── ops_client.py         # EPO OPS API client
│   ├── google_patents_scraper.py
│   ├── zhhuanli_scraper.py
│   ├── llm_client.py         # Multi-backend LLM (OpenAI/Ollama/Anthropic)
│   └── rate_limiter.py
├── models/
│   ├── patent.py             # Pydantic data models
│   └── extraction.py         # Tech extraction models
├── storage/
│   ├── database.py           # SQLite ORM (SQLAlchemy)
│   └── exporter.py           # CSV/Excel export
├── config.yaml               # Global configuration
├── .env.example              # Environment variables template
├── requirements.txt
└── run.py                    # CLI entry point
```

## Cost Estimate (per run, 50 patents/source)

| Component | Cost |
|-----------|------|
| OPS API | Free (50k req/week) |
| Google Patents scraping | Free |
| 专利汇 scraping | Free |
| GPT-4o (relevance + extraction) | ~$0.50–1.00 |
| Total | ~$0.50–1.00 |

## Extending the Agent

### Add a new data source
1. Create `agent/nodes/new_source_searcher.py`
2. Register in `agent/graph.py` `build_graph()`
3. Add source name to `sources` list in `run.py`

### Switch LLM backend
```yaml
# config.yaml
llm:
  provider: ollama    # or anthropic
  model: llama3.1     # or claude-3-5-sonnet-20241022
```

### Increase batch size
```bash
python run.py --batch-size 200  # 200 patents per source
```
