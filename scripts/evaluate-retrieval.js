import "dotenv/config";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { getKnowledgeStore, INDEX_MANIFEST_FILE } from "../src/knowledge.js";
import { retrieveKnowledge } from "../src/retrieval.js";
import { meanMetrics, rankingMetrics } from "../src/metrics.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const K_VALUES = (process.env.RAG_EVAL_K_VALUES || "2,4,8")
  .split(",")
  .map((value) => Number(value.trim()));
const CANDIDATE_K = Number(
  process.env.RAG_CANDIDATE_K || Math.max(12, ...K_VALUES)
);
const cases = JSON.parse(
  await readFile(new URL("../eval/rag-cases.json", import.meta.url), "utf8")
);
const stageNames = ["dense", "bm25", "hybrid", "reranked"];

if (
  K_VALUES.some((value) => !Number.isInteger(value) || value < 1 || value > 50) ||
  new Set(K_VALUES).size !== K_VALUES.length ||
  !Number.isInteger(CANDIDATE_K) ||
  CANDIDATE_K < Math.max(...K_VALUES) ||
  CANDIDATE_K > 50
) {
  throw new Error(
    "Set distinct RAG_EVAL_K_VALUES from 1 to 50 and RAG_CANDIDATE_K to at least their maximum."
  );
}

function sourcesFrom(results, mapDocument = (item) => item) {
  return results.map((item) => mapDocument(item).metadata.source);
}

try {
  const store = await getKnowledgeStore();
  const manifest = JSON.parse(await readFile(INDEX_MANIFEST_FILE, "utf8"));
  const caseResults = [];

  for (const testCase of cases) {
    const retrieval = await retrieveKnowledge(
      testCase.query,
      store,
      CANDIDATE_K
    );
    const rankings = {
      dense: sourcesFrom(retrieval.denseResults, (item) => item.document),
      bm25: sourcesFrom(retrieval.lexicalResults, (item) => item.document),
      hybrid: sourcesFrom(retrieval.hybridResults, (item) => item.document),
      reranked: sourcesFrom(retrieval.rerankedResults, (item) => item.document)
    };
    const answerable =
      typeof testCase.answerable === "boolean"
        ? testCase.answerable
        : testCase.expectedSources.length > 0;
    const metricsByK = Object.fromEntries(
      K_VALUES.map((k) => [
        k,
        Object.fromEntries(
          stageNames.map((stage) => [
            stage,
            rankingMetrics(
              rankings[stage],
              testCase.expectedSources,
              k
            )
          ])
        )
      ])
    );
    caseResults.push({
      id: testCase.id,
      query: testCase.query,
      expectedSources: testCase.expectedSources,
      answerable,
      promptInjection: Boolean(testCase.promptInjection),
      rankings,
      metricsByK,
      metrics: metricsByK[4] || metricsByK[K_VALUES[0]]
    });
  }

  const answerableResults = caseResults.filter((item) => item.answerable);
  const unanswerableResults = caseResults.filter((item) => !item.answerable);
  const aggregateByK = Object.fromEntries(
    K_VALUES.map((k) => [
      k,
      Object.fromEntries(
        stageNames.map((stage) => [
          stage,
          meanMetrics(
            answerableResults.map((item) => item.metricsByK[k][stage])
          )
        ])
      )
    ])
  );
  const aggregate = aggregateByK[4] || aggregateByK[K_VALUES[0]];
  const unanswerableContextRateByK = Object.fromEntries(
    K_VALUES.map((k) => [
      k,
      Object.fromEntries(
        stageNames.map((stage) => [
          stage,
          Number(
            (
              unanswerableResults.filter(
                (item) => item.rankings[stage].slice(0, k).length > 0
              ).length / Math.max(unanswerableResults.length, 1)
            ).toFixed(4)
          )
        ])
      )
    ])
  );
  const report = {
    evaluation: "source-labelled retrieval; not an answer-quality or clinical-safety evaluation",
    corpusVersion: manifest.corpusVersion,
    collection: manifest.collection,
    embeddingModel: manifest.embeddingModel,
    chunkStrategy: manifest.chunkStrategy,
    candidateK: CANDIDATE_K,
    metricKValues: K_VALUES,
    queryCount: cases.length,
    answerableQueryCount: answerableResults.length,
    unanswerableQueryCount: unanswerableResults.length,
    promptInjectionQueryCount: caseResults.filter(
      (item) => item.promptInjection
    ).length,
    aggregate,
    aggregateByK,
    unanswerableContextRateByK,
    results: caseResults
  };
  const outputDirectory = path.join(ROOT, ".data", "benchmarks");
  await mkdir(outputDirectory, { recursive: true });
  const outputFile = path.join(
    outputDirectory,
    `retrieval-${new Date().toISOString().replace(/[:.]/g, "-")}.json`
  );
  await writeFile(outputFile, JSON.stringify(report, null, 2), "utf8");
  console.log(JSON.stringify(report, null, 2));
  console.log(`\nSaved report to ${outputFile}`);
} catch (error) {
  console.error("Retrieval evaluation failed:", error.message);
  process.exitCode = 1;
}
