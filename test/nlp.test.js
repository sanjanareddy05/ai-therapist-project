import assert from "node:assert/strict";
import { test } from "node:test";
import { analyzeMessage, NlpServiceError } from "../src/nlp.js";

const validAnalysis = {
  intent: "emotional_support",
  intentConfidence: 0.91,
  namedEntityTypes: ["PERSON"],
  risk: { level: "low", confidence: 0.88 },
  emotions: [{ label: "sadness", score: 0.82 }],
  classifierDatasetVersion: "1.0.0"
};

test("validates analysis metadata returned by the local ML service", async () => {
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async () => ({
      ok: true,
      status: 200,
      json: async () => validAnalysis
    });

    assert.deepEqual(
      await analyzeMessage("I have been feeling overwhelmed."),
      validAnalysis
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("rejects invalid classifier confidence and missing dataset version", async () => {
  const originalFetch = globalThis.fetch;
  try {
    for (const result of [
      { ...validAnalysis, intentConfidence: 1.01 },
      { ...validAnalysis, classifierDatasetVersion: undefined }
    ]) {
      globalThis.fetch = async () => ({
        ok: true,
        status: 200,
        json: async () => result
      });

      await assert.rejects(
        analyzeMessage("I have been feeling overwhelmed."),
        NlpServiceError
      );
    }
  } finally {
    globalThis.fetch = originalFetch;
  }
});
