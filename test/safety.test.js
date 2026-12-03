import test from "node:test";
import assert from "node:assert/strict";
import {
  detectCrisis,
  filterModelOutput,
  CRISIS_RESPONSE,
  FILTERED_RESPONSE
} from "../src/safety.js";
import { respondToMessage } from "../src/chat.js";

test("detects explicit self-harm and imminent-harm language", () => {
  assert.equal(detectCrisis("I might kill myself tonight"), true);
  assert.equal(detectCrisis("I am thinking about suicide right now"), true);
  assert.equal(detectCrisis("I have suicidal thoughts"), true);
  assert.equal(detectCrisis("I don't want to live anymore"), true);
  assert.equal(detectCrisis("I wish I were dead"), true);
  assert.equal(detectCrisis("I am going to hurt someone"), true);
  assert.equal(detectCrisis("What does suicide prevention involve?"), false);
  assert.equal(detectCrisis("I am thinking about suicide prevention"), false);
  assert.equal(detectCrisis("My friend recovered from an overdose."), false);
  assert.equal(detectCrisis("I feel stressed about work"), false);
});

test("blocks unsafe model output and flags that it was filtered", () => {
  assert.deepEqual(filterModelOutput("You have depression."), {
    text: FILTERED_RESPONSE,
    filtered: true
  });
  assert.deepEqual(filterModelOutput("That sounds difficult. What feels helpful?"), {
    text: "That sounds difficult. What feels helpful?",
    filtered: false
  });
});

test("crisis response is a fixed escalation message", () => {
  assert.match(CRISIS_RESPONSE, /local emergency number/i);
});

test("crisis requests bypass model and retrieval setup", async () => {
  const result = await respondToMessage("I wish I were dead");
  assert.equal(result.escalated, true);
  assert.equal(result.response, CRISIS_RESPONSE);
  assert.deepEqual(result.emotions, []);
});
