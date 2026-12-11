# Company AI Knowledge Assistant

Built by extending the uploaded `langgraph-azure-starter` reference project. It preserves the starter's FastAPI + LangGraph + Azure OpenAI v1 + dark chat UI and a fictional sample dataset of 100 customers and 200 orders, then adds document ingestion and ChromaDB retrieval.

## Features

- Local intent routing to uploaded documents, structured business data, or deterministic tools
- Azure OpenAI v1 chat via `ChatOpenAI` and `use_responses_api=True`, called only when retrieved context is available
- Local Hugging Face embeddings for ChromaDB retrieval
- ChromaDB persistent vector store
- PDF, DOCX, TXT, Markdown upload
- FastAPI API and browser chat UI
- Source filename/page metadata returned for document answers
- DeepL translation of questions into the configured document language and optional translated responses
- Automatic response-language detection from the user's question, with an optional response-language override
- Authenticated admin chat-history panel at `/admin`, including filters and detected-language display
- Request, workflow, ingestion, and external-service logs; transient DeepL/Open-Meteo failures are retried
- Current conditions and today's forecast through the free Open-Meteo API

## Azure configuration

Azure is used only to generate answers from retrieved document or business-record context. Document embeddings run locally with Hugging Face; no Azure embedding deployment is needed.

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
- `AZURE_OPENAI_BASE_URL`: e.g. `https://azure-openai-shop.openai.azure.com/openai/v1/`
- `AZURE_OPENAI_API_KEY`: resource key
- `AZURE_OPENAI_DEPLOYMENT`: chat deployment name, currently `gpt-5.4-mini`

Do not put the model family name here unless it is also the deployment name. Never commit `.env`.

## Translation and weather

Set `DEEPL_API_KEY` in `.env` to enable translation. It is required for
document questions because those questions are translated before retrieval.
The default DeepL endpoint
is the free API; set `DEEPL_API_URL=https://api.deepl.com` when using a paid
DeepL key. `DOCUMENT_LANGUAGE` controls the language used for document
retrieval (DeepL language code; defaults to `EN`). A translated copy of the
question is used for retrieval; Azure receives that search query along with
the untouched original question and is instructed to answer in the original
question's language. The chat UI's optional
response-language selector and the chat API's optional
`response_language` field translate the final answer into a DeepL language
code such as `FR` or `HI`. With the UI set to `Auto-detect` (the default),
answers follow the detected language of the question. Non-English questions
are translated to English before local routing so business-data, calculator,
date/time, and weather tools can understand them; tool results are translated
back to the detected language. Document questions are also sent to DeepL for
translation before retrieval, so configure DeepL only if sending those
questions to the external translation service is acceptable. The UI offers
Arabic, German, English, Spanish, French, Hindi, Italian, Japanese, Korean,
Dutch, Portuguese, Russian, Thai, and Chinese response options.
When no response language is selected, the application detects common
languages from the question. Grounded AI answers are prompted in that
language; tool results and fallback messages are translated through DeepL
when necessary.

The admin chat-history display language caches translated question and answer
text in MongoDB, keyed by source-text hash and target language. Re-selecting a
language reuses cached translations; only uncached text/language pairs call
DeepL. Configure `MONGODB_URI` (for example, `mongodb://localhost:27017`) and
optionally `MONGODB_DATABASE` (defaults to `company_ai_assistant`) to use this
cache. MongoDB is required when displaying admin history in a language other
than English.

Set both `ADMIN_USERNAME` and `ADMIN_PASSWORD` in `.env` to enable access to
the admin panel at `/admin`; leave them blank to keep admin access disabled.
Use a strong, unique password. Chat history is stored at `CHAT_HISTORY_PATH`
(default `./data/chat_history.sqlite3`). The browser assigns a random
anonymous ID to associate chat records with a browser without requiring a
user account.

Weather requests such as "weather in Paris" use Open-Meteo's free geocoding
and forecast APIs; no API key or package is required. Include a city or
location in the question.

## Install and run (PowerShell)

```powershell
uv sync
uv run uvicorn app.web:app --reload
```

Open http://127.0.0.1:8000. Swagger docs: http://127.0.0.1:8000/docs.

## API

- `GET /health`
- `GET /admin` (admin chat-history UI; HTTP Basic authentication)
- `GET /api/v1/admin/chats` (authenticated, filterable history API)
- `POST /api/v1/documents/upload` multipart field `file`
- `POST /api/v1/chat` JSON `{"question":"What is our leave policy?","response_language":"FR"}`

See [TOOLS.md](./TOOLS.md) for descriptions, inputs, and outputs for all registered tools.

Upload via Swagger or UI. Document questions use ChromaDB; customer/order questions use the local JSON records. The registered toolset includes customer and order lookups, filtered customer/order lists, sales and product summaries, date-range order search, calculations, current date/time, and weather forecasts. Other requests search the vector database, and if no document context is found the app returns a fallback without calling Azure.

## Azure smoke tests

Chat test:

```python
from openai import OpenAI
from app.config import get_settings
s = get_settings()
client = OpenAI(base_url=s.base_url, api_key=s.api_key)
r = client.chat.completions.create(
    model=s.chat_deployment,
    messages=[{"role":"user","content":"Say hello"}]
)
print(r.choices[0].message.content)
```

Local embedding test:

```python
from app.services.vector_store import get_embeddings
v = get_embeddings().embed_query("embedding connectivity test")
print("Embedding dimensions:", len(v))
```

## Tests

```powershell
uv run pytest
```

## Workflow

```text
START -> detect language -> translate non-English question for local classify
  documents     -> DeepL question translation -> vector retrieval -> grounded Azure answer or fallback -> optional DeepL response translation -> END
  business_data -> business tool -> grounded Azure answer or fallback -> optional DeepL response translation -> END
  calculation   -> calculator tool -> optional DeepL response translation -> END
  date/time     -> datetime tool -> optional DeepL response translation -> END
  weather       -> Open-Meteo geocoding + forecast -> optional DeepL response translation -> END
```

The classifier does not call Azure. Azure receives a request only after the selected retrieval path supplies non-empty context; unmatched document and business queries return a fallback directly.

## Important production gaps

This is a development starter. Before production add authentication, authorization, tenant isolation, persistent conversation memory/checkpointing, document ownership and deletion, malware scanning, file quotas, rate limiting, audit logs, observability, and evaluation of retrieval quality. The sample customer/order data is fictional.
