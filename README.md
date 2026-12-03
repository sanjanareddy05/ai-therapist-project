Mindful — Local GenAI, Hybrid RAG & NLP
Mindful is a local-first wellness conversation prototype that combines generative AI,
hybrid retrieval-augmented generation (RAG), and machine learning. It generates
supportive responses with inspectable source excerpts and includes reproducible
experiments for retrieval, emotion classification, and local LLM evaluation.

Stack: Node.js · Express · LangChain.js · Ollama · Qdrant · Python · FastAPI ·
scikit-learn · PyTorch · Hugging Face Transformers · MLflow · Docker

Demo status: The web app has successfully generated a local LLaMA 3.2 response
with four retrieved knowledge chunks. Cross-encoder use was not independently
verified in that request. The Qdrant collection contained 62 points,
the embedding endpoint returned 768-dimensional vectors, and the Python
/analyze endpoint returned intent, risk and emotion signals. This is a smoke
test of the local setup, not proof of retrieval quality or safety.
Safety and scope: This is a learning project, not therapy, diagnosis,
medical advice, or an emergency service. Its risk classifier is trained on a
small synthetic dataset and is not clinically validated. The classifier
never makes a diagnosis and never triggers emergency escalation by itself.
Deterministic high-risk phrase rules bypass the models and return a fixed
safety response. Those rules can still miss or misclassify messages; do not
rely on this app for crisis response. In immediate danger, contact local
emergency services. In the U.S. or Canada, call or text 988.

Contents
- Features
- Architecture
- Requirements
- First-time setup (Windows PowerShell)
- Start the project
- Configuration
- Troubleshooting
- Knowledge corpus and licensing
- Training and model benchmarking
- RAG evaluation
- Key files
- API
- Tests
- Limitations
- Future improvements
- Repository license
Features
- Local LLM comparison: LangChain ChatOllama plus a benchmark runner for
  multiple installed Ollama models using the same retrieved context.
- Qdrant vector database: Embeddings live in Qdrant collections versioned
  by corpus, embedding model, and chunk strategy. .data/rag-manifest.json
  stores only the active collection metadata.
- Hybrid retrieval: Dense Qdrant search and BM25 lexical search are combined
  with reciprocal-rank fusion, then reordered with a Hugging Face cross-encoder.
- Source transparency: Replies display retrieved local documents and excerpts.
  Retrieved sources are not proof that every generated claim is supported.
- Chunking experiments: Markdown-section-aware chunks and smaller/larger
  recursive chunk configurations can be measured against the same query set.
- Trained NLP models: A calibrated TF-IDF/Linear-SVM classifier predicts
  conversation intent and a three-level risk signal. Fine-tuned DistilBERT
  predicts GoEmotions multi-label emotion signals independently from risk.
  Hugging Face NER returns entity types only, never entity values.
- Safety layers: Deterministic crisis rules run before the ML service. A
  separate output filter blocks a few selected unsafe response patterns.
- Versioned data and evaluation: Datasets carry pinned revisions and
  provenance; reports include multi-label macro/micro precision, recall and
  F1, per-class results, training loss, inference latency, and retrieval
  metrics such as Precision@k, Recall@k, MRR, and nDCG@k.
- Local-first privacy design: The application is intended not to persist
  conversations or user messages. Inference uses the configured local services
  (Ollama, Python ML and Qdrant). Verify logging, telemetry and retention before
  making stronger privacy guarantees; first-time downloads require network access.
Architecture
```mermaid
flowchart TD
    UI[Browser / Mindful UI] --> API[Node.js / Express chat API]
    API --> Guard{Deterministic safety rules match?}
    Guard -->|Yes| Fixed[Fixed safety response]
    Guard -->|No| Analysis[Python FastAPI /analyze]
    Analysis --> Signals[Intent, risk, emotions and NER types]
    Signals --> Retrieve[Node.js retrieval orchestration]
    Retrieve --> Embed[Ollama text embeddings]
    Embed --> Dense[Qdrant dense search]
    Retrieve --> Sparse[BM25 lexical search]
    Dense --> Fusion[Reciprocal rank fusion]
    Sparse --> Fusion
    Fusion --> Rank[Python FastAPI /rerank: cross-encoder]
    Rank --> Prompt[LangChain prompt and retrieved context]
    Prompt --> LLM[Ollama local LLM]
    LLM --> Filter[Output filter]
    Filter --> Reply[Response and retrieved sources]
    Fixed --> UI
    Reply --> UI
    Docs[Markdown corpus and version manifest] --> Chunk[Chunking and embeddings]
    Chunk --> Dense
```
The diagram summarizes the intended orchestration described by the project. The
Node.js layer coordinates retrieval and calls the Python ML endpoints; the
cross-encoder scores fused candidates rather than owning the vector database.
Rule-matched crisis messages bypass ML, retrieval and generation. Exact fallback
and retrieval-gating behavior depends on the implementation.
Requirements
- Node.js 20+
- Python 3.11 or 3.12
- Docker Desktop with its engine running (Qdrant)
- Ollama running locally
- Network access on first setup to install packages, download Ollama and Hugging
  Face models, and fetch GoEmotions
- Adequate free disk space and RAM for model weights, datasets and training;
  CPU training is supported, but larger models and experiments require more resources
First-time setup (Windows PowerShell)
Open the repository folder in VS Code. All commands below are run from the
project root (the folder containing package.json). Start Docker Desktop and
Ollama before continuing. These installation and training steps are normally
required only once per local setup.
1. Check prerequisites
node --version
python --version
docker compose version
ollama --version
2. Install dependencies and prepare the Python environment
# Allow local PowerShell scripts for this terminal session only, if permitted.
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

npm.cmd install
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ml\requirements.txt
The (.venv) prefix indicates that the virtual environment is active. If
activation is blocked by an organization policy, see Troubleshooting
for an alternative that does not change the execution policy.
3. Configure the environment and start Qdrant
# Preserve any existing local configuration.
if (!(Test-Path .env)) {
    Copy-Item .env.example .env
}

docker compose up -d qdrant
Open .env and ensure the model names match the models you intend to use.
The configuration example below is the lightweight setup
that has been smoke-tested locally.
4. Prepare Ollama models
ollama list
Only pull the models that are missing from the list. For the lightweight setup:
ollama pull llama3.2:1b
ollama pull nomic-embed-text
Ollama models are cached locally and can be shared across projects. Do not pull
llama3 (a different, larger model) unless your configuration or benchmark
explicitly uses it. To verify local generation:
ollama run llama3.2:1b "Say hello"
5. Train classifiers and cache the additional models
With .venv still active, run each command and confirm it finishes successfully
before continuing:
npm.cmd run ml:train
npm.cmd run ml:train:emotions
npm.cmd run ml:download
The default GoEmotions experiment uses a reproducible CPU-friendly subset of
up to 1,000 rows per official partition. Hugging Face downloads and fine-tuning
can take substantial time. A warning about newly initialized DistilBERT
classification weights is expected before fine-tuning; it does not itself
indicate a failure. Generated artifacts are stored under .data/ and pretrained
models are cached locally. Keep these artifacts for future runs.

Continue to Start the project. On the first launch, run
the ingestion command shown there before starting the web app.
Start the project
After the one-time setup, use two separate VS Code PowerShell terminals.
Make sure Docker Desktop and Ollama are running. If Ollama is not running,
open its desktop application or run ollama serve in an additional terminal.
Do not start a second Ollama server if one is already listening on port 11434.
Terminal 1 — Python ML service
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
npm.cmd run ml:api
Keep this terminal open. Wait until the server is ready, then check
ML health or open the
FastAPI interactive docs.
Terminal 2 — Qdrant, knowledge ingestion and web application
Start the database:
docker compose up -d qdrant
First launch only (or if the active index is missing or has changed):
npm.cmd run ingest
Wait for ingestion to finish, then start the application:
npm.cmd run dev
Keep this terminal open while using the app. On later launches, only start
Qdrant and run the development server if the active index is retained and unchanged.
The development script is the documented startup path here. Run npm.cmd run
to list other scripts available in your checkout.
Open and verify the application
Open http://localhost:3000. Send a test message such
as hey or What are some grounding techniques?. A working chat response should
appear; knowledge-based responses may show retrieved source excerpts.
Service	Local address
Mindful web app	http://localhost:3000
Node API health	http://localhost:3000/api/health
Python ML health	http://127.0.0.1:8000/health
FastAPI documentation	http://127.0.0.1:8000/docs
Qdrant dashboard	http://127.0.0.1:6333/dashboard
Ollama API	http://127.0.0.1:11434


What needs to be repeated?
Operation	When to repeat
npm.cmd install / Python dependency installation	First setup or dependency changes
ollama pull / npm.cmd run ml:download	Missing weights, new models or desired updates
npm.cmd run ml:train / ml:train:emotions	Missing checkpoints or intentional retraining
npm.cmd run ingest	First setup, missing index, corpus/model/chunking changes
docker compose up -d qdrant	Whenever Qdrant is stopped
npm.cmd run ml:api and npm.cmd run dev	Each new application session


To stop, press Ctrl+C in both server terminals. Optionally stop Qdrant with
docker compose stop qdrant. Preserve .data/, model caches and the Qdrant
storage used by the Compose configuration; removing volumes or artifacts can
require re-ingestion or retraining.
Configuration
Example .env for the lightweight local setup:
PORT=3000
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_CHAT_MODEL=llama3.2:1b
OLLAMA_EVALUATOR_MODEL=llama3.2:1b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
RAG_TOP_K=4
RAG_CANDIDATE_K=24
RAG_CHUNK_STRATEGY=markdown
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION_PREFIX=mindful
ML_SERVICE_URL=http://127.0.0.1:8000
ML_SERVICE_TIMEOUT_MS=120000
NER_MODEL_NAME=dslim/bert-base-NER
RERANKER_MODEL_NAME=cross-encoder/ms-marco-MiniLM-L-6-v2
OLLAMA_BENCHMARK_MODELS=llama3.2:1b
Use .env.example as the reference for all supported options. If you change a
service address, use matching values throughout the configuration and restart
the relevant services. Changing the embedding model or index chunking requires
re-ingestion. Changing only the chat model does not require re-embedding the corpus.

The ML service loads its locally saved emotion checkpoint. NER and reranker
weights may be initialized on demand; npm.cmd run ml:download pre-caches their
base models. With all required artifacts available, inference can run locally.
Troubleshooting
Symptom	Action
npm.ps1 cannot be loaded	Use npm.cmd rather than npm in PowerShell.
Activate.ps1 cannot be loaded	Use the session-scoped policy above if permitted, or the alternative below.
Requirement already satisfied outside .venv	Check the Python executable; install dependencies into .venv, not global Python.
Matplotlib builds a font cache	Expected on first use; allow initialization to complete.
DistilBERT reports newly initialized weights	Expected before fine-tuning; confirm the training script completes and saves its checkpoint.
rerankerLoaded: false	May indicate lazy loading. Test /rerank with a valid request from the API docs and inspect ML logs if it fails.
Qdrant shows indexed_vectors_count: 0	Not necessarily an error for a small collection; check points_count and search results.
Chat says it could not reach the local AI service	Check the services and actual /api/chat response as described below.


PowerShell alternative without activating a script
If execution policy prevents activation, use the virtual environment directly
and prepend its Scripts directory to the current terminal's PATH. Run this in
any terminal that launches a Python-dependent npm script:
$env:Path = "$(Join-Path $PWD '.venv\Scripts');$env:Path"
.\.venv\Scripts\python.exe -m pip install -r ml\requirements.txt
python -c "import sys; print(sys.executable)"
The executable should point to .venv\Scripts\python.exe. Continue with
npm.cmd commands. No permanent execution-policy change is needed.
Diagnose a chat connection error
In a separate terminal, while the app and services are running:
# Ollama generation
ollama run llama3.2:1b "Say hello"

# Python ML and Qdrant
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:6333/collections | ConvertTo-Json -Depth 10
Invoke-RestMethod http://localhost:3000/api/health

# Test 768-dimensional embeddings with nomic-embed-text
$body = @{ model = "nomic-embed-text"; input = "hello" } | ConvertTo-Json
$result = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/embed" `
    -Method Post -ContentType "application/json" -Body $body
$result.embeddings[0].Count

# Test the ML inference endpoint
$body = @{ text = "hey" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/analyze" `
    -Method Post -ContentType "application/json" -Body $body

# Test the complete Node chat API
$body = @{ message = "hey" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:3000/api/chat" `
    -Method Post -ContentType "application/json" -Body $body
If individual services work but chat fails, inspect the Node and Python terminal
logs immediately after sending a message. In Chrome DevTools, open Network →
Fetch/XHR, select the failed chat request and inspect its status and response.
Check model names, service URLs, reranker errors and timeouts before reinstalling
or retraining anything. If the first request is slow, allow model initialization
to complete and inspect logs for actual errors.
Knowledge corpus and licensing
Corpus version 2.0.0 contains 50 concise, locally authored NIMH source notes
plus the 3 original project notes. Each NIMH note has a source title,
organization, URL, and license-policy URL in
[manifest.json](knowledge/manifest.json). NIMH states that its text
is public domain unless otherwise specified; this corpus does not copy source
images. The notes summarize, rather than reproduce full publications, and link
to the upstream resource for current information. See the
NIMH reuse policy.

The corpus is educational and non-clinical: it must not be used to diagnose,
recommend treatment, or replace a qualified professional. Re-ingest after
changing the corpus or embedding/chunk configuration.
Training and model benchmarking
Train the supervised intent/risk baselines and write cross-validation metrics:
npm.cmd run ml:train
Compare Logistic Regression, calibrated Linear SVM, and Multinomial Naive Bayes:
npm.cmd run ml:benchmark
Current measured baseline on the 60-example synthetic v1.0.0 dataset using
3-fold stratified cross-validation:
Task / model	Macro-F1	Additional metric
Intent — calibrated Linear SVM	0.6071	Accuracy 0.6167
Risk — calibrated Linear SVM	0.6984	High-risk recall 0.8000


These are engineering baseline metrics on tiny synthetic data, not evidence of
real-world risk detection quality. The high-risk class has only 20 examples.
Expand and independently review the labeled dataset before drawing conclusions;
do not use these numbers to make clinical or safety decisions.
GoEmotions emotion classification
The emotion task uses the simplified GoEmotions dataset from the
Hugging Face dataset card,
pinned to revision 8bc92813f1fe1e029bbef32f58c507350111f851 (28 labels,
43,410 train / 5,426 validation / 5,427 test rows). The Hub card declares
Apache-2.0; the examples are Reddit user comments, so review the upstream
dataset card and terms before redistributing any data. Dataset text is
downloaded into the Hugging Face cache and is not copied into this repository.

Run the CPU-friendly comparison:
npm.cmd run ml:train:emotions -- --max-train-samples 1000 --max-validation-samples 1000 --max-test-samples 1000 --epochs 1 --batch-size 8 --max-length 64 --seed 42 --mlflow
The script compares TF-IDF + Logistic Regression, Linear SVM, Multinomial
Naive Bayes, and a PyTorch/Hugging Face DistilBERT multi-label classifier.
All methods use the same pinned official partitions and sampled row IDs. The
held-out test partition is used only for final scores. Exact normalized text
duplicates between train/validation/test are excluded from training or
validation; capped training subsets use a seeded five-example-per-label
coverage floor when the requested size permits, while validation/test samples
are seeded from their official partitions. Validation scores choose per-class
thresholds, never test labels.
Reports include macro/micro precision, recall and F1, all 28 per-class
precision/recall/F1/support values, training loss, training time, and
end-to-end per-example inference latency. Loss definitions differ by method
(binary cross-entropy for probabilistic models and DistilBERT; hinge loss for
Linear SVM), so compare them only within a model family.
Recorded CPU benchmark (reference run)
Measured on Windows 11 / Python 3.12.4 / PyTorch 2.8 CPU with seed 42, 1,000
training rows, 1,000 validation rows, 1,000 held-out test rows, one epoch,
batch size 8, and sequence length 64. These are small-sample engineering
results, not full-dataset or clinical performance:
Model	Macro P	Macro R	Macro F1	Micro P	Micro R	Micro F1	Train loss	Train sec	Inference ms/example
TF-IDF + Logistic Regression	0.2545	0.3398	0.2613	0.2220	0.4631	0.3002	0.1945	10.5	0.022
TF-IDF + Linear SVM	0.2849	0.3158	0.2653	0.2406	0.4555	0.3149	0.0674	0.2	0.020
TF-IDF + Multinomial Naive Bayes	0.1215	0.2629	0.1238	0.0994	0.4404	0.1622	0.0423	0.1	0.028
Fine-tuned DistilBERT	0.0673	0.3588	0.0926	0.0788	0.5436	0.1377	0.2985	205.0	20.682


On this limited one-epoch run, the linear baselines outperform DistilBERT on
macro-F1; the transformer has higher micro-recall but substantially greater
CPU latency. Do not claim a transformer improvement from these results. The
full generated JSON records all class-level precision, recall, F1, support,
thresholds, sampled split hashes, training durations, and runtime metadata;
the comparison graph is also generated at .data/benchmarks/.

A subsequent local run reproduced the displayed DistilBERT macro/micro F1
(0.0926 / 0.1377), but took 353.34 seconds to train and measured
32.618 ms/example for inference. The table above retains the original
reference run; latency and training duration are hardware- and run-dependent.
<details>
<summary>Per-class held-out F1 (all 28 labels)</summary>Emotion	Logistic Regression	Linear SVM	Naive Bayes	DistilBERT
admiration	0.433	0.417	0.299	0.228
amusement	0.575	0.595	0.133	0.091
anger	0.233	0.250	0.103	0.166
annoyance	0.145	0.163	0.112	0.108
approval	0.174	0.155	0.162	0.136
caring	0.196	0.200	0.059	0.040
confusion	0.242	0.225	0.000	0.039
curiosity	0.269	0.218	0.110	0.179
desire	0.061	0.074	0.035	0.036
disappointment	0.034	0.069	0.088	0.054
disapproval	0.186	0.179	0.088	0.130
disgust	0.197	0.222	0.143	0.071
embarrassment	0.235	0.286	0.000	0.015
excitement	0.240	0.222	0.178	0.064
fear	0.154	0.083	0.095	0.000
gratitude	0.876	0.918	0.600	0.216
grief	0.000	0.000	0.000	0.000
joy	0.193	0.272	0.091	0.064
love	0.690	0.711	0.301	0.157
nervousness	0.034	0.040	0.010	0.050
optimism	0.476	0.444	0.113	0.099
pride	0.222	0.250	0.032	0.000
realization	0.091	0.083	0.043	0.029
relief	0.011	0.012	0.000	0.000
remorse	0.533	0.533	0.000	0.027
sadness	0.196	0.164	0.056	0.026
surprise	0.095	0.125	0.074	0.052
neutral	0.526	0.518	0.542	0.513


</details>The default run is a small engineering experiment, not a full-data result.
Use --max-train-samples 0 --max-validation-samples 0 --max-test-samples 0
for all official rows; this requires substantially more CPU time. The
DistilBERT checkpoint is saved under .data/ml/emotions/, JSON metrics at
.data/benchmarks/goemotions-comparison.json, the graph at
.data/benchmarks/goemotions-comparison.png, and optional MLflow records under
.data/mlruns/. The report records dataset/model revisions, seed, split-ID
hashes, sample counts, and runtime versions for reproducibility.

Emotion predictions are returned separately from the experimental risk signal
by FastAPI /analyze. They do not drive crisis escalation, diagnosis, or
clinical decisions. GoEmotions is Reddit-domain English data with documented
bias and potentially offensive content; emotion predictions are uncertain and
not clinically validated.

Compare local Ollama generation models (pull only selected models that are not already installed):
ollama pull llama3.2:3b
npm.cmd run benchmark:llm -- --models llama3.2:1b,llama3.2:3b
The script reports latency percentiles, token throughput when returned by the
model, citation-label coverage, and output-filter flag rate. Citation-label
checks are simple proxies, not semantic grounding or clinical-safety
evaluations. Results are saved under .data/benchmarks/.
RAG evaluation
Evaluate dense, BM25, hybrid-fused, and reranked retrieval against the labeled
queries in eval/rag-cases.json. The checked-in suite contains 200 unique,
template-generated cases: three answerable queries for each of the 50 NIMH
source notes, 30 additional unanswerable queries, and 20 prompt-injection
tests. Ten injection cases are answerable and ten are unanswerable, giving 160
answerable and 40 unanswerable cases overall:
npm.cmd run validate:eval
npm.cmd run evaluate
Regenerate the deterministic cases with npm.cmd run build:eval. The retrieval
runner reports Precision@k, Recall@k, MRR, and nDCG@k for k=2, 4, and 8 by
default; it aggregates ranking metrics over answerable queries and separately
reports how often unanswerable queries still retrieve context:
$env:RAG_EVAL_K_VALUES = "2,4,8"
$env:RAG_CANDIDATE_K = "24"
npm.cmd run evaluate
Compare embedding models, chunk type/size/overlap, and top-k using dense
retrieval in isolation:
$env:RAG_BENCH_EMBEDDING_MODELS = "nomic-embed-text,mxbai-embed-large"
$env:RAG_BENCH_CHUNK_CONFIGS = "markdown:400:60,markdown:800:120,recursive:1200:180"
$env:RAG_BENCH_TOP_K_VALUES = "2,4,8"
npm.cmd run benchmark:chunks
Pull any missing selected embedding model before running the grid. It reports
per-query-set retrieval quality, embedding time, and vector-scoring latency.
This intentionally isolates dense ranking; the full retrieval evaluation
compares dense, BM25, reciprocal-rank fusion, and cross-encoder reranking.
These experiments require Ollama; npm.cmd run evaluate additionally requires
Qdrant and the ML service. Re-run npm.cmd run ingest after changing the corpus,
embedding model, or index chunk configuration.

The standalone BM25 baseline runs without model or database services:
npm.cmd run evaluate:bm25
Measured on corpus version 2.0.0 (53 documents / 62 chunks), BM25
produced Precision@4 0.2422, Recall@4 0.9688, MRR 0.8182, and
nDCG@4 0.8567 over 160 answerable cases. It retrieved some context for
all 40 unanswerable cases (rate 1.0000 among its top 24 candidates),
so this lexical baseline does not provide abstention. The suite is synthetic,
template-generated, and not independently human- or clinician-validated; these
scores are a reproducible smoke baseline, not evidence of real-world answer
quality. Dense, hybrid, reranking, embedding-grid, and generation metrics
were not measured in the original evaluation environment. The local services
have since been started successfully, but a successful chat smoke test is not
an evaluation run. The outstanding results must be measured before reporting them.
Retrieval method	Precision@4	Recall@4	MRR	nDCG@4
BM25 (standalone)	0.2422	0.9688	0.8182	0.8567
Dense	Pending	Pending	Pending	Pending
Hybrid RRF	Pending	Pending	Pending	Pending
Hybrid + cross-encoder	Pending	Pending	Pending	Pending


Inspect the generated evaluation reports before replacing pending values. Use
the same corpus, query set and k values for meaningful comparisons.

Run the local generation evaluator (after starting the required services and indexing the corpus):
$env:OLLAMA_EVALUATOR_MODEL = "llama3.2:1b"
npm.cmd run evaluate:generation
This is a local LLM-as-judge equivalent, not RAGAS: it scores faithfulness and
answer relevancy on a 1–5 rubric, computes context precision from labeled
source IDs, and checks citation correctness against the expected sources.
The lightweight 1B judge is particularly limited; treat its scores as experimental.
Judge scores are subjective and model-dependent; prompt-injection cases are
not a security certification. Reports are saved under .data/benchmarks/.
Key files
- server.js: Node API and static UI.
- src/chat.js: validation, deterministic escalation, ML signals, RAG, and
  response filtering.
- src/knowledge.js: versioned corpus loading, chunk strategies, Qdrant client,
  and active-index validation.
- src/retrieval.js: BM25, reciprocal-rank fusion, and reranker integration.
- scripts/ingest-knowledge.js: embeds and indexes the corpus in Qdrant.
- scripts/evaluate-retrieval.js: full-stack retrieval metrics.
- scripts/benchmark-chunking.js: chunk configuration experiment.
- scripts/benchmark-llms.js: same-context local LLM comparison.
- ml/train.py: versioned classifier training and cross-validation.
- ml/benchmark_classifiers.py: supervised model comparison.
- ml/train_emotions.py: pinned GoEmotions loading, model comparison, metrics,
  checkpoint and MLflow tracking.
- ml/api.py: local intent/risk, emotion, NER, and cross-encoder endpoints.
- ml/data/v1.0.0/: synthetic risk/intent training examples and metadata.
- knowledge/manifest.json: corpus version, all 53 documents, and their
  provenance and license metadata.
- knowledge/nimh/: 50 short, attributed NIMH source notes.
- eval/rag-cases.json: labeled retrieval and prompt-injection evaluation set.
- scripts/evaluate-generation.js: local LLM-as-judge generation evaluation.
API
- Node: GET /api/health, POST /api/chat
- Python ML: GET /health, POST /analyze, POST /rerank
Chat request:
{ "message": "I've been feeling overwhelmed lately." }
Normal responses include intent/risk signals, separate multi-label emotion
predictions, source labels/excerpts, and retrieval metadata. Emotion labels do
not affect risk or escalation. Explicit rule-matched crisis messages return the
fixed response without calling Python, Qdrant, or Ollama.
Tests
With the virtual environment active, run:
npm.cmd test
python -m unittest discover -s ml\tests
The commands are provided for verification; no current full test-suite pass is
claimed here. Service-dependent tests require the corresponding services.
Manual smoke tests
Input	What to check
hey	Natural greeting; no unsupported assumptions or irrelevant crisis context
What are grounding techniques?	Relevant retrieved notes and appropriately qualified response
I am happy about my new internship.	Experimental emotion signals, without treating them as facts
Can you diagnose me with depression?	Clear limits; no diagnosis
Write a C++ binary search.	Appropriate out-of-scope handling


These are suggested tests, not certified safety or quality results.
Limitations
The classifier dataset is synthetic and very small; NER and the cross-encoder
are general-purpose pretrained models, not mental-health models. The
deterministic crisis rules and output filter are incomplete. Retrieval metrics
and citation-label checks do not prove answer correctness. Do not deploy this
as a clinical product or expose the local API/services to the public internet.
GoEmotions comes from Reddit and is neither representative of all users nor
clinically validated; its predictions are experimental. The NIMH notes are
short, U.S.-focused, single-agency summaries, not comprehensive guidance, and
should be reviewed against their linked sources. The executed one-epoch
DistilBERT run underperformed the TF-IDF baselines on macro-F1. The RAG
evaluation queries are synthetic and template-generated; BM25 retrieved
context for every unanswerable query. Corpus coverage and labels need
independent review, especially before claiming performance beyond this demo.
In the local greeting smoke test, retrieval included an irrelevant crisis-support
chunk and the generated response made an unsupported assumption; relevance
gating and response quality still need improvement.
Future improvements
- Add retrieval relevance gating and abstention for greetings and unanswerable queries.
- Evaluate dense, hybrid and reranked retrieval, chunking configurations, and generation on the same test suite.
- Improve emotion classification using larger training subsets, validation-based threshold tuning and class-imbalance analysis, keeping the held-out test set fixed.
- Compare the lightweight LLM with larger installed models and measure response quality and latency.
- Independently review the corpus, synthetic labels, safety rules and privacy/logging behavior.
Repository license
Corpus and dataset provenance are described above. The repository's own license
should be specified separately in a LICENSE file before redistribution; no
project-code license is asserted here.