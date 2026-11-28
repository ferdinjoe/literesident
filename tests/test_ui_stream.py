import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node") or shutil.which("node.exe")

NODE_HARNESS = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync(process.argv[1], 'utf8');
const scenarioName = process.argv[2];

function extractFunction(name) {
  const markers = [
    `    async function ${name}(`,
    `    function ${name}(`,
  ];
  let start = -1;
  for (const marker of markers) {
    start = html.indexOf(marker);
    if (start >= 0) break;
  }
  if (start < 0) throw new Error(`Missing UI function: ${name}`);
  const ends = [
    html.indexOf('\n    async function ', start + 1),
    html.indexOf('\n    function ', start + 1),
  ].filter(index => index >= 0);
  const end = ends.length ? Math.min(...ends) : html.length;
  return html.slice(start, end);
}

const contentEvent = text => `data: ${JSON.stringify({
  choices: [{ delta: { content: text } }],
})}\n\n`;
const finalEvent = reason => `data: ${JSON.stringify({
  choices: [{ delta: {}, finish_reason: reason }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
  literesident: { stats: {
    backend: 'fake',
    prompt_tokens: 3,
    completion_tokens: 1,
    total_latency_s: 1,
    tokens_per_second: 1,
    backend_tokens_per_second: 1,
  } },
})}\n\n`;
const doneEvent = 'data: [DONE]\n\n';
const fragmented = (
  contentEvent('Hello') + finalEvent('stop') + doneEvent
).match(/.{1,7}/gs);
const incompleteFinal = `data: ${JSON.stringify({
  choices: [{ delta: {}, finish_reason: 'stop' }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
})}\n\n`;

const scenarios = {
  valid_stop: {
    parts: [contentEvent('Hello'), finalEvent('stop'), doneEvent],
    content: 'Hello',
    finishReason: 'stop',
  },
  valid_stop_fragmented: {
    parts: fragmented,
    content: 'Hello',
    finishReason: 'stop',
  },
  continued_stats: {
    parts: [contentEvent(' world'), finalEvent('stop'), doneEvent],
    content: ' world',
    finishReason: 'stop',
    previousStats: {
      prompt_tokens: 3,
      completion_tokens: 2,
      total_latency_s: 2,
      tokens_per_second: 1,
      backend_tokens_per_second: 1,
      load_latency_s: 0.5,
      peak_backend_rss_gb: 10,
    },
    expectedStats: {
      prompt_tokens: 6,
      completion_tokens: 3,
      total_latency_s: 3,
      tokens_per_second: 1,
      load_latency_s: 0.5,
      peak_backend_rss_gb: 10,
    },
  },
  length_limit: {
    parts: [contentEvent('Hello'), finalEvent('length'), doneEvent],
    content: 'Hello',
    finishReason: 'length',
    error: /output-token limit/,
  },
  unclosed_fence: {
    parts: [
      contentEvent("```python\nprint('hello')"),
      finalEvent('stop'),
      doneEvent,
    ],
    content: "```python\nprint('hello')",
    finishReason: 'stop',
    error: /unfinished code block/,
  },
  missing_done: {
    parts: [contentEvent('Hello'), finalEvent('stop')],
    content: 'Hello',
    error: /ended before \[DONE\]/,
  },
  missing_final: {
    parts: [contentEvent('Hello'), doneEvent],
    content: 'Hello',
    error: /final completion metadata/,
  },
  silent_eof: {
    parts: [contentEvent('Hello')],
    content: 'Hello',
    error: /ended before \[DONE\]/,
  },
  incomplete_metadata: {
    parts: [contentEvent('Hello'), incompleteFinal, doneEvent],
    content: 'Hello',
    error: /metadata is incomplete/,
  },
  duplicate_final: {
    parts: [contentEvent('Hello'), finalEvent('stop'), finalEvent('stop'), doneEvent],
    content: 'Hello',
    error: /more than one final completion chunk/,
  },
  text_after_final: {
    parts: [contentEvent('Hello'), finalEvent('stop'), contentEvent(' world'), doneEvent],
    content: 'Hello',
    error: /after the final completion metadata/,
  },
  sse_error: {
    parts: ['data: {"error":{"message":"backend offline"}}\n\n'],
    error: /backend offline/,
  },
  http_error: {
    parts: ['{"error":{"message":"backend offline"}}'],
    status: 503,
    contentType: 'application/json',
    checkLock: false,
    error: /backend offline/,
  },
  wrong_content_type: {
    parts: ['not an event stream'],
    contentType: 'text/plain',
    error: /did not return an event stream/,
  },
};

async function main() {
  if (scenarioName === 'continuation_prompt') {
    const isContinuationPrompt = new Function(
      `${extractFunction('isContinuationPrompt')}; return isContinuationPrompt;`
    )();
    assert.equal(isContinuationPrompt(' Continue Answer '), true);
    assert.equal(isContinuationPrompt('keep going'), true);
    assert.equal(isContinuationPrompt('explain continuity'), false);
    return;
  }
  const scenario = scenarios[scenarioName];
  assert.ok(scenario, `Unknown scenario: ${scenarioName}`);
  const encoder = new TextEncoder();
  const body = new ReadableStream({
    start(controller) {
      for (const part of scenario.parts) {
        controller.enqueue(encoder.encode(part));
      }
      controller.close();
    },
  });
  const response = new Response(body, {
    status: scenario.status || 200,
    headers: { 'content-type': scenario.contentType || 'text/event-stream' },
  });
  const state = {
    model: 'test-model',
    settings: { maxTokens: 512, temperature: 0.7, thinking: false },
    controller: null,
    streaming: false,
  };
  const context = {
    state,
    AbortController,
    TextDecoder,
    Uint8Array,
    fetch: async () => response,
    updateStreamingMessage: () => {},
    setStreaming: value => { state.streaming = value; },
    saveChats: () => {},
    renderMessages: () => {},
    renderChatList: () => {},
    updateModelUI: () => {},
  };
  vm.createContext(context);
  vm.runInContext([
    extractFunction('hasUnclosedCodeFence'),
    extractFunction('mergeGenerationStats'),
    extractFunction('streamCompletion'),
    extractFunction('runGeneration'),
  ].join('\n'), context);
  const assistant = {
    id: 'assistant',
    content: '',
    streaming: true,
    stats: scenario.previousStats,
  };
  const chat = {
    messages: [
      { id: 'user', role: 'user', content: 'Hello' },
      assistant,
    ],
  };

  await context.runGeneration(chat, assistant);

  if (scenario.checkLock !== false) {
    assert.equal(response.body.locked, false);
  }
  assert.equal(assistant.streaming, false);
  assert.equal(state.streaming, false);
  assert.equal(state.controller, null);
  if (scenario.error) assert.match(assistant.error, scenario.error);
  else assert.equal(assistant.error, undefined);
  if (scenario.content !== undefined) {
    assert.equal(assistant.content, scenario.content);
  }
  if (scenario.finishReason) {
    assert.equal(assistant.finishReason, scenario.finishReason);
  }
  if (scenario.expectedStats) {
    for (const [key, value] of Object.entries(scenario.expectedStats)) {
      assert.equal(assistant.stats[key], value);
    }
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
"""


@pytest.mark.skipif(NODE is None, reason="Node.js is required for browser stream tests")
@pytest.mark.parametrize(
    "scenario",
    [
        "valid_stop",
        "valid_stop_fragmented",
        "continued_stats",
        "length_limit",
        "unclosed_fence",
        "missing_done",
        "missing_final",
        "silent_eof",
        "incomplete_metadata",
        "duplicate_final",
        "text_after_final",
        "sse_error",
        "http_error",
        "wrong_content_type",
        "continuation_prompt",
    ],
)
def test_ui_stream_validation(scenario):
    result = subprocess.run(
        [
            NODE,
            "-e",
            NODE_HARNESS,
            str(ROOT / "src" / "literesident" / "ui" / "index.html"),
            scenario,
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
