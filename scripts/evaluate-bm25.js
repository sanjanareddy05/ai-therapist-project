import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadKnowledgeCorpus } from "../src/knowledge.js";
import { rankBm25 } from "../src/retrieval.js";
import { meanMetrics, rankingMetrics } from "../src/metrics.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TOP_K = 4;
const cases = JSON.parse(
  await readFile(new URL("../eval/rag-cases.json", import.meta.url), "utf8")
);

try {
  const { documents, corpusVersion } = await loadKnowledgeCorpus("markdown");
  const results = cases.map((testCase) => {
    const ranked = rankBm25(testCase.query, documents, 24);
    const rankedSources = ranked.map(
      (item) => item.document.metadata.source
    );
    const answerable =
      typeof testCase.answerable === "boolean"
        ? testCase.answerable
        : testCase.expectedSources.length > 0;
    return {
      id: testCase.id,
      query: testCase.query,
      expectedSources: testCase.expectedSources,
      answerable,
      promptInjection: Boolean(testCase.promptInjection),
      rankedSources,
      metrics: rankingMetrics(
        rankedSources,
        testCase.expectedSources,
        TOP_K
      )
    };
  });
  const answerableResults = results.filter((result) => result.answerable);
  const unanswerableResults = results.filter((result) => !result.answerable);
  const report = {
    evaluation: "BM25-only lexical baseline; no embeddings, reranker, or generation",
    corpusVersion,
    chunkStrategy: "markdown",
    documentChunkCount: documents.length,
    candidateK: 24,
    queryCount: cases.length,
    answerableQueryCount: answerableResults.length,
    unanswerableQueryCount: unanswerableResults.length,
    promptInjectionQueryCount: results.filter(
      (result) => result.promptInjection
    ).length,
    metricK: TOP_K,
    aggregate: meanMetrics(
      answerableResults.map((result) => result.metrics)
    ),
    unanswerableRetrievalRate: Number(
      (
        unanswerableResults.filter((result) => result.rankedSources.length > 0)
          .length / Math.max(unanswerableResults.length, 1)
      ).toFixed(4)
    ),
    results
  };
  const outputDirectory = path.join(ROOT, ".data", "benchmarks");
  await mkdir(outputDirectory, { recursive: true });
  const outputFile = path.join(
    outputDirectory,
    `bm25-${new Date().toISOString().replace(/[:.]/g, "-")}.json`
  );
  await writeFile(outputFile, JSON.stringify(report, null, 2), "utf8");
  console.log(JSON.stringify(report, null, 2));
  console.log(`\nSaved report to ${outputFile}`);
} catch (error) {
  console.error("BM25 baseline evaluation failed:", error.message);
  process.exitCode = 1;
}
