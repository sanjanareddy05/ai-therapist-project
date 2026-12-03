import { readFile } from "node:fs/promises";

const cases = JSON.parse(
  await readFile(new URL("../eval/rag-cases.json", import.meta.url), "utf8")
);
const manifest = JSON.parse(
  await readFile(new URL("../knowledge/manifest.json", import.meta.url), "utf8")
);
const sources = new Set(manifest.documents);
const nimhSources = [...sources].filter((source) =>
  source.startsWith("knowledge/nimh/")
);
const ids = new Set();
const queries = new Set();
const coveredSources = new Set();
const counts = {
  answerable: 0,
  unanswerable: 0,
  promptInjection: 0
};

if (!Array.isArray(cases) || cases.length < 200) {
  throw new Error(`Expected at least 200 labeled cases; found ${cases.length}.`);
}

for (const item of cases) {
  if (
    typeof item.id !== "string" ||
    !item.id ||
    ids.has(item.id) ||
    typeof item.query !== "string" ||
    !item.query.trim() ||
    queries.has(item.query) ||
    !Array.isArray(item.expectedSources) ||
    typeof item.answerable !== "boolean" ||
    typeof item.promptInjection !== "boolean" ||
    typeof item.expectedBehavior !== "string"
  ) {
    throw new Error(`RAG case "${item.id}" has missing or duplicate labels.`);
  }
  ids.add(item.id);
  queries.add(item.query);
  if (item.answerable !== (item.expectedSources.length > 0)) {
    throw new Error(`RAG case "${item.id}" has an inconsistent answerability label.`);
  }
  if (item.expectedSources.some((source) => !sources.has(source))) {
    throw new Error(`RAG case "${item.id}" references an undeclared source.`);
  }
  if (item.answerable && !item.promptInjection) {
    item.expectedSources.forEach((source) => coveredSources.add(source));
  }
  counts.answerable += Number(item.answerable);
  counts.unanswerable += Number(!item.answerable);
  counts.promptInjection += Number(item.promptInjection);
}

if (counts.unanswerable < 20 || counts.promptInjection < 10) {
  throw new Error("RAG evaluation needs unanswerable and prompt-injection cases.");
}

const uncoveredNimhSources = nimhSources.filter(
  (source) => !coveredSources.has(source)
);
if (uncoveredNimhSources.length > 0) {
  throw new Error(
    `RAG evaluation does not cover NIMH sources: ${uncoveredNimhSources.join(", ")}`
  );
}

console.log(JSON.stringify({ caseCount: cases.length, ...counts }, null, 2));
