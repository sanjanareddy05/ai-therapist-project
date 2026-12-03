const TOKEN_PATTERN = /[\p{L}\p{N}]+/gu;
const RRF_CONSTANT = 60;

function tokenize(text) {
  return text.toLowerCase().match(TOKEN_PATTERN) || [];
}

export function rankBm25(query, documents, limit) {
  if (!documents.length || limit < 1) return [];

  const tokenizedDocuments = documents.map((document) =>
    tokenize(document.pageContent)
  );
  const documentFrequency = new Map();
  for (const tokens of tokenizedDocuments) {
    for (const token of new Set(tokens)) {
      documentFrequency.set(token, (documentFrequency.get(token) || 0) + 1);
    }
  }

  const documentCount = documents.length;
  const averageLength =
    tokenizedDocuments.reduce((sum, tokens) => sum + tokens.length, 0) /
    documentCount;
  const queryTerms = new Set(tokenize(query));
  const k1 = 1.5;
  const b = 0.75;

  return documents
    .map((document, index) => {
      const tokens = tokenizedDocuments[index];
      const termFrequency = new Map();
      for (const token of tokens) {
        termFrequency.set(token, (termFrequency.get(token) || 0) + 1);
      }

      let score = 0;
      for (const term of queryTerms) {
        const frequency = termFrequency.get(term) || 0;
        if (!frequency) continue;
        const frequencyInCorpus = documentFrequency.get(term) || 0;
        const inverseDocumentFrequency = Math.log(
          1 +
            (documentCount - frequencyInCorpus + 0.5) /
              (frequencyInCorpus + 0.5)
        );
        score +=
          inverseDocumentFrequency *
          (frequency * (k1 + 1)) /
          (frequency + k1 * (1 - b + b * (tokens.length / averageLength)));
      }
      return { document, score };
    })
    .filter((result) => result.score > 0)
    .sort((left, right) => right.score - left.score)
    .slice(0, limit);
}

export function reciprocalRankFusion(denseResults, lexicalResults, limit) {
  const fused = new Map();
  const addRanked = (results, type) => {
    results.forEach((result, index) => {
      const document = result.document || result;
      const key = document.metadata.chunkId;
      if (!key) return;
      let current = fused.get(key);
      if (!current) {
        current = {
          document,
          score: 0,
          denseScore: null,
          bm25Score: null,
          denseRank: null,
          bm25Rank: null
        };
        fused.set(key, current);
      }
      current.score += 1 / (RRF_CONSTANT + index + 1);
      current[type === "dense" ? "denseScore" : "bm25Score"] = result.score;
      current[type === "dense" ? "denseRank" : "bm25Rank"] = index + 1;
    });
  };

  addRanked(denseResults, "dense");
  addRanked(lexicalResults, "lexical");
  return [...fused.values()]
    .sort((left, right) => right.score - left.score)
    .slice(0, limit);
}

export class RerankerServiceError extends Error {
  constructor(message) {
    super(message);
    this.name = "RerankerServiceError";
  }
}

export async function rerankWithCrossEncoder(query, candidates) {
  if (!candidates.length) return [];
  const baseUrl = process.env.ML_SERVICE_URL || "http://127.0.0.1:8000";
  const timeout = Number(process.env.ML_SERVICE_TIMEOUT_MS || 120000);
  let response;
  try {
    response = await fetch(`${baseUrl}/rerank`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        candidates: candidates.map(({ document }) => ({
          id: document.metadata.chunkId,
          text: document.pageContent
        }))
      }),
      signal: AbortSignal.timeout(timeout)
    });
  } catch {
    throw new RerankerServiceError(
      `The local reranker is unavailable at ${baseUrl}. Start the ML service and cache its configured model.`
    );
  }

  let result;
  try {
    result = await response.json();
  } catch {
    throw new RerankerServiceError("The local reranker returned invalid JSON.");
  }
  if (!response.ok) {
    throw new RerankerServiceError(
      result.detail || `The local reranker returned HTTP ${response.status}.`
    );
  }
  if (!Array.isArray(result.results)) {
    throw new RerankerServiceError("The local reranker returned invalid results.");
  }

  const candidateMap = new Map(
    candidates.map((candidate) => [
      candidate.document.metadata.chunkId,
      candidate
    ])
  );
  const ranked = result.results.map((item) => {
    const candidate = candidateMap.get(item.id);
    if (!candidate || !Number.isFinite(item.score)) {
      throw new RerankerServiceError(
        "The local reranker returned an unknown document or invalid score."
      );
    }
    return { ...candidate, rerankScore: item.score };
  });
  if (ranked.length !== candidates.length) {
    throw new RerankerServiceError(
      "The local reranker returned an incomplete ranking."
    );
  }
  return ranked.sort((left, right) => right.rerankScore - left.rerankScore);
}

export async function retrieveKnowledge(query, store, candidateK) {
  const [denseResults, lexicalResults] = await Promise.all([
    store.denseSearch(query, candidateK),
    Promise.resolve(rankBm25(query, store.documents, candidateK))
  ]);
  const hybridResults = reciprocalRankFusion(
    denseResults,
    lexicalResults,
    candidateK
  );
  const rerankedResults = await rerankWithCrossEncoder(
    query,
    hybridResults
  );
  return {
    denseResults,
    lexicalResults,
    hybridResults,
    rerankedResults
  };
}
