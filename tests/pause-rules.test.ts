import assert from "node:assert/strict";
import { test } from "node:test";
import { parseConfig } from "../src/config.ts";
import { evaluateStop } from "../src/evaluate.ts";
import { collectTurnSnapshot } from "../src/session-context.ts";
import { buildVerdictNotice } from "../src/verdict-notice.ts";

const config = parseConfig({ pauseRules: [
  { label: "Guided step", tools: ["start_walkthrough", "navigate_walkthrough"], customTypes: ["pi-ide.walkthrough-note"] },
  { label: "Review", tools: ["edit"], resultIncludes: "pending IDE review", finalIncludesAny: ["pending review", "was discarded"] },
] });
const user = { type: "message", message: { role: "user", content: "next" } };
const note = { type: "custom_message", customType: "pi-ide.walkthrough-note" };
const result = (toolName: string, content = "", isError = false) =>
  ({ type: "message", message: { role: "toolResult", toolName, content: [{ type: "text", text: content }], isError } });
const answer = (content: string, stopReason = "stop") =>
  ({ type: "message", message: { role: "assistant", stopReason, content } });
const walk = result("navigate_walkthrough");
const staged = result("edit", "Proposed change is pending IDE review. Nothing written yet.");
const snapshot = (...events: Parameters<typeof collectTurnSnapshot>[0]) =>
  collectTurnSnapshot([user, ...events], config)!;

test("a configured pause bypasses the judge without consuming a continuation", async () => {
  for (const entry of [walk, note, result("start_walkthrough")]) {
    let calls = 0;
    const outcome = await evaluateStop({
      config, snapshot: snapshot(entry, answer("Stop 3/8")), used: 1,
      judge: async () => { calls++; throw new Error("unexpected call"); },
    });
    assert.equal(calls, 0);
    assert.ok(outcome.kind === "skipped" && outcome.code === "pause");
    assert.equal(outcome.used, 1);
    assert.match(buildVerdictNotice(outcome).text, /Guided step/);
  }
});

test("review evidence needs both a successful event and matching final answer", () => {
  assert.equal(snapshot(staged, result("test"), answer("Pending review")).pauseLabel, "Review");
  assert.equal(snapshot(staged, answer("Pending review"), answer("It was discarded")).pauseLabel, "Review");
  assert.equal(snapshot(staged, user, answer("It was discarded")).pauseLabel, undefined);
  assert.equal(snapshot(staged, answer("I still need to run tests")).pauseLabel, undefined);
  assert.equal(snapshot(result("edit", "saved"), answer("Pending review")).pauseLabel, undefined);
  assert.equal(snapshot(result("bash", "pending IDE review"), answer("Pending review")).pauseLabel, undefined);
});

test("failed, stale, truncated and unconfigured events do not exempt ordinary work", async () => {
  for (const turn of [
    snapshot(result("navigate_walkthrough", "failed", true), answer("failed")),
    snapshot(walk, note, result("bash"), answer("unfinished")),
    snapshot(walk, answer("done"), answer("unfinished")),
    snapshot(walk, user, answer("unfinished")),
    snapshot(walk, answer("truncated", "length")),
    collectTurnSnapshot([user, walk, answer("stop")], parseConfig({}))!,
  ]) {
    const outcome = await evaluateStop({ snapshot: turn, config, used: 0,
      judge: async () => ({ decision: "continue", confidence: 1, reason: "unfinished" }) });
    assert.equal(outcome.kind, "continue");
  }
});

test("invalid pause rules fail closed", () => {
  for (const rule of [{}, { finalIncludesAny: ["pending"] }, { tools: [] },
    { tools: ["edit"], resultIncludes: "" }, { customTypes: ["event"], resultIncludes: "text" },
    { tools: ["edit"], finalIncludesAny: [" "] }, { tools: ["edit"], typo: true }]) {
    assert.throws(() => parseConfig({ pauseRules: [{ label: "test", ...rule }] }), /pauseRules/);
  }
});
