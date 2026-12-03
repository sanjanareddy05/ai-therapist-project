import test from "node:test";
import assert from "node:assert/strict";
import { Document } from "@langchain/core/documents";
import {
  rankBm25,
  reciprocalRankFusion
} from "../src/retrieval.js";
import { meanMetrics, rankingMetrics } from "../src/metrics.js";

function document(source, chunkId, text) {
  return new Document({
    pageContent: text,
    metadata: { source, chunkId }
  });
}

test("BM25 ranks exact lexical matches above unrelated notes", () => {
  const grounding = document(
    "knowledge/grounding-options.md",
    "grounding#0",
    "An optional grounding exercise can notice sounds and nearby objects."
  );
  const support = document(
    "knowledge/conversation-support.md",
    "support#0",
    "A reflective listening exercise offers support without rushing to fix a problem."
  );
  const ranked = rankBm25("grounding exercise nearby objects", [support, grounding], 2);
  assert.equal(ranked[0].document.metadata.chunkId, "grounding#0");
  assert.ok(ranked[0].score > ranked[1].score);
});

test("reciprocal rank fusion combines lexical and dense candidates", () => {
  const shared = document("knowledge/shared.md", "shared#0", "shared");
  const denseOnly = document("knowledge/dense.md", "dense#0", "dense");
  const lexicalOnly = document("knowledge/lexical.md", "lexical#0", "lexical");
  const fused = reciprocalRankFusion(
    [shared, denseOnly],
    [{ document: shared, score: 2 }, { document: lexicalOnly, score: 1 }],
    3
  );
  assert.equal(fused[0].document.metadata.chunkId, "shared#0");
  assert.equal(fused[0].denseRank, 1);
  assert.equal(fused[0].bm25Rank, 1);
  assert.deepEqual(
    fused.map((item) => item.document.metadata.chunkId).sort(),
    ["dense#0", "lexical#0", "shared#0"]
  );
});

test("retrieval metrics deduplicate chunks from the same source", () => {
  assert.deepEqual(
    rankingMetrics(
      ["knowledge/a.md", "knowledge/a.md", "knowledge/b.md"],
      ["knowledge/b.md"],
      2
    ),
    {
      precisionAtK: 0.5,
      recallAtK: 1,
      reciprocalRank: 0.5,
      ndcgAtK: 0.6309297535714575
    }
  );
  assert.deepEqual(
    meanMetrics([
      { precisionAtK: 0.5, recallAtK: 1 },
      { precisionAtK: 1, recallAtK: 0.5 }
    ]),
    { precisionAtK: 0.75, recallAtK: 0.75 }
  );
});
