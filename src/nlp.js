const INTENTS = new Set([
  "emotional_support",
  "information_seeking",
  "general"
]);
const RISKS = new Set(["low", "elevated", "high"]);
const EMOTIONS = new Set([
  "admiration", "amusement", "anger", "annoyance", "approval", "caring",
  "confusion", "curiosity", "desire", "disappointment", "disapproval",
  "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
  "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
  "remorse", "sadness", "surprise", "neutral"
]);

export class NlpServiceError extends Error {
  constructor(message) {
    super(message);
    this.name = "NlpServiceError";
  }
}

export async function analyzeMessage(text) {
  const baseUrl = process.env.ML_SERVICE_URL || "http://127.0.0.1:8000";
  const timeout = Number(process.env.ML_SERVICE_TIMEOUT_MS || 120000);
  if (!Number.isInteger(timeout) || timeout < 1000 || timeout > 600000) {
    throw new NlpServiceError(
      "ML_SERVICE_TIMEOUT_MS must be between 1000 and 600000."
    );
  }

  let response;
  try {
    response = await fetch(`${baseUrl}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: AbortSignal.timeout(timeout)
    });
  } catch (error) {
    throw new NlpServiceError(
      `The local ML service is unavailable at ${baseUrl}. Start it with \`npm run ml:api\`.`
    );
  }

  let result;
  try {
    result = await response.json();
  } catch {
    throw new NlpServiceError("The local ML service returned invalid JSON.");
  }
  if (!response.ok) {
    throw new NlpServiceError(
      result.detail || `The local ML service returned HTTP ${response.status}.`
    );
  }
  if (
    !INTENTS.has(result.intent) ||
    !RISKS.has(result.risk?.level) ||
    !Number.isFinite(result.risk?.confidence) ||
    result.risk.confidence < 0 ||
    result.risk.confidence > 1 ||
    !Number.isFinite(result.intentConfidence) ||
    result.intentConfidence < 0 ||
    result.intentConfidence > 1 ||
    typeof result.classifierDatasetVersion !== "string" ||
    !Array.isArray(result.namedEntityTypes) ||
    !result.namedEntityTypes.every((label) => typeof label === "string") ||
    !Array.isArray(result.emotions) ||
    !result.emotions.every((item) =>
      EMOTIONS.has(item.label) &&
      Number.isFinite(item.score) &&
      item.score >= 0 &&
      item.score <= 1
    )
  ) {
    throw new NlpServiceError("The local ML service returned an invalid analysis.");
  }

  return {
    intent: result.intent,
    intentConfidence: result.intentConfidence,
    namedEntityTypes: result.namedEntityTypes,
    risk: result.risk,
    emotions: result.emotions,
    classifierDatasetVersion: result.classifierDatasetVersion
  };
}
