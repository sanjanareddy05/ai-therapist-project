import "dotenv/config";
import { performance } from "node:perf_hooks";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  createEmbeddings,
  loadKnowledgeCorpus
} from "../src/knowledge.js";
import { meanMetrics, rankingMetrics } from "../src/metrics.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const cases = JSON.parse(
  await readFile(new URL("../eval/rag-cases.json", import.meta.url), "utf8")
);
const TOP_K_VALUES = (process.env.RAG_BENCH_TOP_K_VALUES || "2,4,8")
  .split(",")
  .map((value) => Number(value.trim()));
const EMBEDDING_MODELS = (
  process.env.RAG_BENCH_EMBEDDING_MODELS ||
  process.env.OLLAMA_EMBEDDING_MODEL ||
  "nomic-embed-text"
)
  .split(",")
  .map((value) => value.trim())
  .filter(Boolean);
const CHUNK_CONFIGS = (
  process.env.RAG_BENCH_CHUNK_CONFIGS ||
  "markdown:400:60,markdown:800:120,recursive:1200:180"
)
  .split(",")
  .map((value) => {
    const [type, chunkSize, chunkOverlap] = value.split(":").map((part) => part.trim());
    if (
      !["markdown", "recursive"].includes(type) ||
      !Number.isInteger(Number(chunkSize)) ||
      !Number.isInteger(Number(chunkOverlap))
    ) {
      throw new Error(
        "RAG_BENCH_CHUNK_CONFIGS must use type:size:overlap entries."
      );
    }
    return {
      type,
      chunkSize: Number(chunkSize),
      chunkOverlap: Number(chunkOverlap),
      strategy: type === "markdown" ? "markdown" : "recursive-small"
    };
  });

if (
  TOP_K_VALUES.length === 0 ||
  TOP_K_VALUES.some(
    (value) => !Number.isInteger(value) || value < 1 || value > 50
  ) ||
  new Set(TOP_K_VALUES).size !== TOP_K_VALUES.length ||
  EMBEDDING_MODELS.length === 0 ||
  CHUNK_CONFIGS.length === 0
) {
  throw new Error(
    "Set distinct top-K values from 1 to 50 and non-empty model and chunk grids."
  );
}

function cosineSimilarity(left, right) {
  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < left.length; index += 1) {
    dot += left[index] * right[index];
    leftNorm += left[index] ** 2;
    rightNorm += right[index] ** 2;
  }
  const denominator = Math.sqrt(leftNorm * rightNorm);
  return denominator ? dot / denominator : 0;
}

async function embedInBatches(texts, batchSize = 24) {
  const vectors = [];
  for (let offset = 0; offset < texts.length; offset += batchSize) {
    vectors.push(
      ...(await embeddings.embedDocuments(texts.slice(offset, offset + batchSize)))
    );
  }
  return vectors;
}

async function main() {
  const metricCases = cases.filter(
    (testCase) => testCase.expectedSources.length > 0
  );
  if (!metricCases.length) {
    throw new Error("The RAG evaluation set contains no answerable queries.");
  }
  const experiments = [];
  for (const modelName of EMBEDDING_MODELS) {
    const embeddings = createEmbeddings(modelName);
    const queryVectors = [];
    const queryEmbeddingStartedAt = performance.now();
    for (const testCase of metricCases) {
      queryVectors.push(await embeddings.embedQuery(testCase.query));
    }
    const queryEmbeddingMeanMs =
      (performance.now() - queryEmbeddingStartedAt) / metricCases.length;

    for (const config of CHUNK_CONFIGS) {
      const startedAt = performance.now();
      const { documents, corpusVersion } = await loadKnowledgeCorpus(
        config.strategy,
        {
          chunkSize: config.chunkSize,
          chunkOverlap: config.chunkOverlap,
          type: config.type
        }
      );
      const vectors = await embedInBatches(
        documents.map((document) => document.pageContent)
      );
      if (vectors.length !== documents.length) {
        throw new Error(
          `Incomplete embeddings for ${modelName} / ${config.type}:${config.chunkSize}:${config.chunkOverlap}.`
        );
      }

      const perQuery = [];
      for (let caseIndex = 0; caseIndex < metricCases.length; caseIndex += 1) {
        const queryStartedAt = performance.now();
        const ranked = vectors
          .map((vector, index) => ({
            source: documents[index].metadata.source,
            score: cosineSimilarity(queryVectors[caseIndex], vector)
          }))
          .sort((left, right) => right.score - left.score)
          .map((result) => result.source);
        perQuery.push({
          rankings: Object.fromEntries(
            TOP_K_VALUES.map((k) => [
              k,
              rankingMetrics(
                ranked,
                metricCases[caseIndex].expectedSources,
                k
              )
            ])
          ),
          latencyMs: performance.now() - queryStartedAt
        });
      }

      experiments.push({
        embeddingModel: modelName,
        chunkType: config.type,
        chunkSize: config.chunkSize,
        chunkOverlap: config.chunkOverlap,
        datasetVersion: corpusVersion,
        chunks: documents.length,
        queryEmbeddingMeanMs: Number(queryEmbeddingMeanMs.toFixed(2)),
        documentEmbeddingSeconds: Number(
          ((performance.now() - startedAt) / 1000).toFixed(2)
        ),
        meanVectorScoringMs: Number(
          (
            perQuery.reduce((sum, item) => sum + item.latencyMs, 0) /
            perQuery.length
          ).toFixed(2)
        ),
        metricsByK: Object.fromEntries(
          TOP_K_VALUES.map((k) => [
            k,
            meanMetrics(perQuery.map((item) => item.rankings[k]))
          ])
        )
      });
    }
  }

  const report = {
    evaluation: "Dense retrieval grid; excludes BM25 fusion, reranking, and generation",
    methodology: "Same labeled queries across each embedding, chunk, and top-K configuration.",
    embeddingModels: EMBEDDING_MODELS,
    chunkConfigurations: CHUNK_CONFIGS.map(
      ({ type, chunkSize, chunkOverlap }) => ({
        type,
        chunkSize,
        chunkOverlap
      })
    ),
    queryCount: cases.length,
    answerableQueryCount: metricCases.length,
    unanswerableQueryCount: cases.length - metricCases.length,
    metricKValues: TOP_K_VALUES,
    experiments
  };
  const outputDirectory = path.join(ROOT, ".data", "benchmarks");
  await mkdir(outputDirectory, { recursive: true });
  const outputFile = path.join(
    outputDirectory,
    `chunking-${new Date().toISOString().replace(/[:.]/g, "-")}.json`
  );
  await writeFile(outputFile, JSON.stringify(report, null, 2), "utf8");
  console.log(JSON.stringify(report, null, 2));
  console.log(`\nSaved report to ${outputFile}`);
}

main().catch((error) => {
  console.error("Chunking benchmark failed:", error.message);
  console.error("Check that Ollama has every selected embedding model installed.");
  process.exitCode = 1;
});
