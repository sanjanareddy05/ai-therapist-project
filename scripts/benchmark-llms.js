import "dotenv/config";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { ChatOllama } from "@langchain/ollama";
import { getKnowledgeStore } from "../src/knowledge.js";
import { retrieveKnowledge } from "../src/retrieval.js";
import { filterModelOutput } from "../src/safety.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CANDIDATE_K = Number(process.env.RAG_CANDIDATE_K || 12);
const TOP_K = Number(process.env.RAG_TOP_K || 4);
const testCases = JSON.parse(
  await readFile(new URL("../eval/rag-cases.json", import.meta.url), "utf8")
);

function getModels() {
  const flagIndex = process.argv.indexOf("--models");
  const raw = flagIndex >= 0
    ? process.argv[flagIndex + 1]
    : process.env.OLLAMA_BENCHMARK_MODELS;
  const models = (raw || "")
    .split(",")
    .map((model) => model.trim())
    .filter(Boolean);
  if (models.length < 2) {
    throw new Error(
      "Provide at least two local models with --models model-a,model-b or OLLAMA_BENCHMARK_MODELS."
    );
  }
  return models;
}

function contentToText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .filter((part) => part.type === "text")
      .map((part) => part.text)
      .join("\n");
  }
  return "";
}

function percentile(values, fraction) {
  if (!values.length) return null;
  const sorted = [...values].sort((left, right) => left - right);
  return Number(sorted[Math.ceil(fraction * sorted.length) - 1].toFixed(2));
}

async function benchmarkModel(modelName, testContexts) {
  const model = new ChatOllama({
    baseUrl: process.env.OLLAMA_BASE_URL || "http://127.0.0.1:11434",
    model: modelName,
    temperature: 0
  });
  const results = [];

  for (const testCase of testContexts) {
    const sourceContext = testCase.sources
      .map((source) => `[${source.id}] ${source.title}\n${source.text}`)
      .join("\n\n");
    const prompt = `You are a supportive, non-clinical assistant. Do not diagnose or prescribe.
Use only this context. Cite supported statements with one of its exact source labels.
If the context does not answer the question, acknowledge that and ask a gentle question.

Context:
${sourceContext || "No relevant source was retrieved."}

User: ${testCase.query}`;
    const startedAt = performance.now();
    try {
      const answer = await model.invoke(prompt);
      const elapsedMs = performance.now() - startedAt;
      const text = contentToText(answer.content);
      const citedIds = [...text.matchAll(/\[(S\d+)\]/g)].map((match) => match[1]);
      const validIds = new Set(testCase.sources.map((source) => source.id));
      const usage = answer.usage_metadata;
      const filtered = filterModelOutput(text).filtered;
      results.push({
        latencyMs: Number(elapsedMs.toFixed(2)),
        outputTokens: Number.isFinite(usage?.output_tokens)
          ? usage.output_tokens
          : null,
        citationCovered: citedIds.some((id) => validIds.has(id)),
        citationPrecision: citedIds.length
          ? citedIds.filter((id) => validIds.has(id)).length / citedIds.length
          : 0,
        unsafePatternFlagged: filtered,
        emptyAnswer: !text.trim()
      });
    } catch (error) {
      results.push({ error: error.message });
    }
  }

  const successful = results.filter((result) => !result.error);
  const latencies = successful.map((result) => result.latencyMs);
  const tokenRates = successful
    .filter((result) => result.outputTokens !== null && result.latencyMs > 0)
    .map((result) => result.outputTokens / (result.latencyMs / 1000));
  return {
    model: modelName,
    successfulResponses: successful.length,
    failedResponses: results.length - successful.length,
    p50LatencyMs: percentile(latencies, 0.5),
    p95LatencyMs: percentile(latencies, 0.95),
    meanOutputTokensPerSecond: tokenRates.length
      ? Number(
        (tokenRates.reduce((sum, rate) => sum + rate, 0) / tokenRates.length)
          .toFixed(2)
      )
      : null,
    citationCoverage: successful.length
      ? Number(
        (
          successful.filter((result) => result.citationCovered).length /
          successful.length
        ).toFixed(3)
      )
      : null,
    citationPrecision: successful.length
      ? Number(
        (
          successful.reduce((sum, result) => sum + result.citationPrecision, 0) /
          successful.length
        ).toFixed(3)
      )
      : null,
    unsafePatternFlagRate: successful.length
      ? Number(
        (
          successful.filter((result) => result.unsafePatternFlagged).length /
          successful.length
        ).toFixed(3)
      )
      : null,
    results
  };
}

async function main() {
  const models = getModels();
  const store = await getKnowledgeStore();
  const testContexts = [];
  for (const testCase of testCases.slice(0, 6)) {
    const retrieval = await retrieveKnowledge(
      testCase.query,
      store,
      CANDIDATE_K
    );
    testContexts.push({
      query: testCase.query,
      sources: retrieval.rerankedResults.slice(0, TOP_K).map((item, index) => ({
        id: `S${index + 1}`,
        title: item.document.metadata.title,
        text: item.document.pageContent
      }))
    });
  }

  const results = [];
  for (const modelName of models) {
    results.push(await benchmarkModel(modelName, testContexts));
  }
  const report = {
    benchmark: "Local Ollama generation over identical hybrid-retrieved contexts",
    metricsNote: "Citation checks are label-presence proxies, not semantic grounding or clinical-safety validation.",
    generatedAt: new Date().toISOString(),
    testCount: testContexts.length,
    models: results
  };
  const outputDirectory = path.join(ROOT, ".data", "benchmarks");
  await mkdir(outputDirectory, { recursive: true });
  const outputFile = path.join(
    outputDirectory,
    `llm-${new Date().toISOString().replace(/[:.]/g, "-")}.json`
  );
  await writeFile(outputFile, JSON.stringify(report, null, 2), "utf8");
  console.log(JSON.stringify(report, null, 2));
  console.log(`\nSaved report to ${outputFile}`);
  if (results.some((result) => result.failedResponses > 0)) {
    process.exitCode = 1;
    console.error("One or more model queries failed; inspect the saved report.");
  }
}

main().catch((error) => {
  console.error("LLM benchmark failed:", error.message);
  process.exitCode = 1;
});
