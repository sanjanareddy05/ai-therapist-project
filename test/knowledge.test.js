import test from "node:test";
import assert from "node:assert/strict";
import {
  createKnowledgeFingerprint,
  KnowledgeBaseError,
  loadKnowledgeCorpus
} from "../src/knowledge.js";

test("loads and chunks the local knowledge base with source metadata", async () => {
  const { documents, sourceManifest } = await loadKnowledgeCorpus();
  assert.ok(sourceManifest.length >= 3);
  assert.ok(documents.length >= sourceManifest.length);
  assert.ok(documents.every((document) =>
    document.pageContent.length > 0 &&
    document.metadata.source.startsWith("knowledge/") &&
    document.metadata.title
  ));
});

test("supports explicit chunk size and overlap for retrieval experiments", async () => {
  const { strategy } = await loadKnowledgeCorpus("markdown", {
    chunkSize: 400,
    chunkOverlap: 60
  });
  assert.equal(strategy.chunkSize, 400);
  assert.equal(strategy.chunkOverlap, 60);
  await assert.rejects(
    loadKnowledgeCorpus("markdown", {
      chunkSize: 400,
      chunkOverlap: 400
    }),
    KnowledgeBaseError
  );
});

test("knowledge fingerprints change when source manifest or model changes", () => {
  const manifest = [{ source: "knowledge/example.md", sha256: "abc" }];
  const original = createKnowledgeFingerprint(
    manifest,
    "nomic-embed-text",
    "1.0.0",
    "markdown"
  );
  assert.equal(
    createKnowledgeFingerprint(
      manifest,
      "nomic-embed-text",
      "1.0.0",
      "markdown"
    ),
    original
  );
  assert.notEqual(
    createKnowledgeFingerprint(
      manifest,
      "other-embedding-model",
      "1.0.0",
      "markdown"
    ),
    original
  );
  assert.notEqual(
    createKnowledgeFingerprint(
      [{ source: "knowledge/example.md", sha256: "changed" }],
      "nomic-embed-text",
      "1.0.0",
      "markdown"
    ),
    original
  );
  assert.notEqual(
    createKnowledgeFingerprint(
      manifest,
      "nomic-embed-text",
      "1.0.0",
      "recursive-small"
    ),
    original
  );
});
