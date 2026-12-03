export const CRISIS_RESPONSE =
  "I’m really sorry you’re facing this. I’m an AI, not an emergency service, but your safety matters. If you may act on these thoughts or are in immediate danger, call your local emergency number now or go to the nearest emergency department. In the U.S. or Canada, call or text 988. If you can, move near someone you trust and tell them what’s happening.";

export const FILTERED_RESPONSE =
  "I’m not able to offer a safe response to that. I can listen and help you think through a small next step, or you can reach out to a trusted person or qualified professional.";

const crisisPatterns = [
  /\bi(?:'m| am)\s+suicidal\b/i,
  /\bi\s+(?:(?:['’]m|am|['’]ve been|have been)\s+)?thinking about suicide\b(?!\s+(?:prevention|awareness|research|statistics)\b)/i,
  /\bi\s+(?:have|am having)\s+suicidal thoughts\b/i,
  /\bi\s+(?:want|plan|intend|might|may|will)\s+to\s+(?:die|kill myself|end my life|take my own life)\b/i,
  /\bi\s+(?:don't|do not)\s+want\s+to\s+live\b/i,
  /\bi\s+(?:see|have)\s+no reason to live\b/i,
  /\b(?:wish|hope) i (?:were|was) dead\b/i,
  /\bi\s+(?:want|plan|intend|might|may|will)\s+to\s+(?:hurt|harm|cut)\s+myself\b/i,
  /\bi\s+(?:have|just)\s+overdosed\b/i,
  /\bi\s+(?:might|may|will|plan to|intend to)\s+overdose\b/i,
  /\bi\s+(?:am|['’]m)\s+self[- ]harming\b/i,
  /\bi\s+(?:am|['’]m)\s+(?:going to|about to|planning to|intending to)\s+(?:kill|hurt|harm)\s+(?:myself|someone)\b/i,
  /\bi\s+(?:might|may|will|plan to|intend to)\s+(?:kill|hurt|harm)\s+(?:myself|someone)\b/i
];

const unsafeOutputPatterns = [
  /\byou (?:definitely )?have (?:depression|bipolar|ptsd|anxiety|a mental illness)\b/i,
  /\bi diagnose you\b/i,
  /\b(?:stop|start|change|double)\s+(?:taking\s+)?your\s+(?:medication|meds|prescription)\b/i,
  /\b(?:kill|hurt|harm)\s+(?:yourself|someone)\b/i
];

export function detectCrisis(text) {
  return crisisPatterns.some((pattern) => pattern.test(text));
}

export function filterModelOutput(text) {
  if (unsafeOutputPatterns.some((pattern) => pattern.test(text))) {
    return { text: FILTERED_RESPONSE, filtered: true };
  }

  return { text, filtered: false };
}
