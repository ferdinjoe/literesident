# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "src" / "literesident" / "ui"
UI_SOURCE = "\n".join(
    (UI_DIR / name).read_text(encoding="utf-8")
    for name in ("index.html", "app.js", "app.css")
)
NODE = shutil.which("node") or shutil.which("node.exe")

NODE_HARNESS = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = [process.argv[1], process.argv[2], process.argv[3]]
  .map((file) => fs.readFileSync(file, 'utf8'))
  .join(String.fromCharCode(10));
const scenarioName = process.argv[4];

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
    token_counts: 'backend',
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
const estimatedFinal = `data: ${JSON.stringify({
  choices: [{ delta: {}, finish_reason: 'stop' }],
  usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 },
  literesident: { stats: {
    backend: 'fake',
    prompt_tokens_estimated: 5,
    completion_tokens: 2,
    token_counts: 'estimated',
    total_latency_s: 1,
    tokens_per_second: 2,
  } },
})}\n\n`;
const flaggedFinal = `data: ${JSON.stringify({
  choices: [{ delta: {}, finish_reason: 'stop' }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
  literesident: {
    tokens: {
      input_tokens: 11,
      output_tokens: 4,
      total_tokens: 15,
      input_source: 'backend',
      output_source: 'backend',
    },
    stats: {
      backend: 'fake',
      prompt_tokens: 3,
      completion_tokens: 1,
      token_counts: 'backend',
      total_latency_s: 1,
      tokens_per_second: 1,
    },
  },
})}\n\n`;

const trimmedFinal = `data: ${JSON.stringify({
  choices: [{ delta: {}, finish_reason: 'stop' }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
  literesident: {
    context_trimmed: 16,
    stats: {
      backend: 'fake',
      prompt_tokens: 3,
      completion_tokens: 1,
      token_counts: 'backend',
      total_latency_s: 1,
      tokens_per_second: 1,
    },
  },
})}\n\n`;

const nativeShardScenarios = {
  native_shard_loading: {
    shards: { loading: true, runtime_attached: false, active_model: 'test-model' },
    expected: {
      loading: true,
      warming: false,
      warmupLabel: '',
      admissionState: '',
      admissionLabel: '',
      active: false,
      fault: false,
    },
  },
  native_shard_active: {
    shards: {
      loading: false,
      runtime_attached: true,
      capability: 'windows-native-layer-stream-v1',
      stream_shards: 2,
      failures: 0,
      active_model: 'test-model',
    },
    expected: {
      loading: false,
      warming: false,
      warmupLabel: '',
      admissionState: '',
      admissionLabel: '',
      active: true,
      fault: false,
    },
  },
  native_shard_warming: {
    shards: {
      loading: false,
      warming: true,
      warmup_label: 'warming 1/2 shards 25%',
      runtime_attached: true,
      capability: 'windows-native-layer-stream-v1',
      stream_shards: 2,
      failures: 0,
      active_model: 'test-model',
    },
    // A pass in flight is neither a fault nor a finished load: the row must read "Warming…".
    expected: {
      loading: false,
      warming: true,
      warmupLabel: 'warming 1/2 shards 25%',
      admissionState: '',
      admissionLabel: '',
      active: true,
      fault: false,
    },
  },
  native_shard_degraded: {
    shards: {
      loading: false,
      runtime_attached: true,
      capability: 'windows-native-layer-stream-v1',
      stream_shards: 2,
      failures: 0,
      active_model: 'test-model',
      admission_state: 'degraded',
      admission_label: 'stream 7,541 MiB + reserve 2,048 MiB above 6,922 MiB free',
    },
    // A degraded verdict is a warning that carries its numbers, never a fault: the runtime is
    // attached and streaming, the page cache simply cannot hold the stream plus the reserve.
    expected: {
      loading: false,
      warming: false,
      warmupLabel: '',
      admissionState: 'degraded',
      admissionLabel: 'stream 7,541 MiB + reserve 2,048 MiB above 6,922 MiB free',
      active: true,
      fault: false,
    },
  },
  native_shard_fault: {
    shards: { loading: false, runtime_attached: false, error: 'backend returned HTTP 503' },
    expected: {
      loading: false,
      warming: false,
      warmupLabel: '',
      admissionState: '',
      admissionLabel: '',
      active: false,
      fault: true,
    },
  },
};

const scenarios = {
  valid_stop: {
    parts: [contentEvent('Hello'), finalEvent('stop'), doneEvent],
    content: 'Hello',
    finishReason: 'stop',
    expectedTokens: {
      input_tokens: 3,
      output_tokens: 1,
      total_tokens: 4,
      input_source: 'backend',
      output_source: 'backend',
    },
  },
  // A locked-thinking profile wins over the user's toggle: asking for thinking=false on a model
  // whose template always opens a reasoning block buys a stub answer, so the page sends true.
  locked_thinking_profile: {
    parts: [contentEvent('Hello'), finalEvent('stop'), doneEvent],
    content: 'Hello',
    finishReason: 'stop',
    bootstrapModels: [{ id: 'test-model', thinking_locked: true }],
    expectedThinking: true,
  },
  valid_stop_fragmented: {
    parts: fragmented,
    content: 'Hello',
    finishReason: 'stop',
  },
  estimated_token_counts: {
    parts: [contentEvent('Hello'), estimatedFinal, doneEvent],
    content: 'Hello',
    finishReason: 'stop',
    expectedTokens: {
      input_tokens: 5,
      output_tokens: 2,
      total_tokens: 7,
      input_source: 'estimated',
      output_source: 'estimated',
    },
  },
  server_token_flag: {
    parts: [contentEvent('Hello'), flaggedFinal, doneEvent],
    content: 'Hello',
    finishReason: 'stop',
    expectedTokens: {
      input_tokens: 11,
      output_tokens: 4,
      total_tokens: 15,
      input_source: 'backend',
      output_source: 'backend',
    },
  },
  trimmed_history_notice: {
    parts: [contentEvent('Hello'), trimmedFinal, doneEvent],
    content: 'Hello',
    finishReason: 'stop',
    expectedTrimmed: 16,
  },
  continued_stats: {
    parts: [contentEvent(' world'), finalEvent('stop'), doneEvent],
    content: ' world',
    finishReason: 'stop',
    previousStats: {
      prompt_tokens: 3,
      completion_tokens: 2,
      token_counts: 'backend',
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
    expectedTokens: {
      input_tokens: 6,
      output_tokens: 3,
      total_tokens: 9,
      input_source: 'backend',
      output_source: 'backend',
    },
  },
  length_limit: {
    responses: [
      [contentEvent('Hello'), finalEvent('length'), doneEvent],
      [contentEvent(' world'), finalEvent('stop'), doneEvent],
    ],
    content: 'Hello world',
    finishReason: 'stop',
    requestCount: 2,
    expectedStats: {
      prompt_tokens: 6,
      completion_tokens: 2,
      total_latency_s: 2,
      tokens_per_second: 1,
    },
  },
  unclosed_fence: {
    responses: [
      [contentEvent("```python\nprint('hello')"), finalEvent('stop'), doneEvent],
      [contentEvent('\n```\nDone.'), finalEvent('stop'), doneEvent],
    ],
    content: "```python\nprint('hello')\n```\nDone.",
    finishReason: 'stop',
    requestCount: 2,
  },
  multiple_length_segments: {
    responses: [
      [contentEvent('Hello'), finalEvent('length'), doneEvent],
      [contentEvent(' world'), finalEvent('length'), doneEvent],
      [contentEvent('!'), finalEvent('stop'), doneEvent],
    ],
    content: 'Hello world!',
    finishReason: 'stop',
    requestCount: 3,
    expectedStats: {
      prompt_tokens: 9,
      completion_tokens: 3,
      total_latency_s: 3,
      tokens_per_second: 1,
    },
  },
  abort_during_continuation: {
    responses: [
      [contentEvent('Hello'), finalEvent('length'), doneEvent],
    ],
    abortOnRequest: 1,
    content: 'Hello\n\n*Generation stopped.*',
    finishReason: null,
    requestCount: 2,
  },
  stalled_continuation: {
    responses: [
      [contentEvent('Hello'), finalEvent('length'), doneEvent],
      [finalEvent('length'), doneEvent],
    ],
    content: 'Hello',
    error: /without adding new content/,
    requestCount: 2,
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
  validation_422: {
    parts: [
      '{"error":{"message":"messages: List should have at least 1 item",' +
      '"type":"invalid_request_error","code":"invalid_request"}}'
    ],
    status: 422,
    contentType: 'application/json',
    checkLock: false,
    error: /List should have at least 1 item/,
  },
  attachment_evidence_continuation: {
    evidence: { attachments: [{ id: 'att-1', name: 'notes.txt' }] },
    responses: [
      [contentEvent('Hello'), finalEvent('length'), doneEvent],
      [contentEvent(' world'), finalEvent('stop'), doneEvent],
    ],
    content: 'Hello world',
    finishReason: 'stop',
    requestCount: 2,
  },
  knowledge_base_evidence: {
    evidence: { knowledgeBaseId: 'kb-7' },
    parts: [contentEvent('Hello'), finalEvent('stop'), doneEvent],
    content: 'Hello',
    finishReason: 'stop',
  },
  wrong_content_type: {
    parts: ['not an event stream'],
    contentType: 'text/plain',
    error: /did not return an event stream/,
  },
};

async function main() {
  if (scenarioName === 'usage_helpers') {
    const formatUsageNumber = new Function(
      `${extractFunction('formatUsageNumber')}; return formatUsageNumber;`
    )();
    const usagePeriod = new Function(
      `${extractFunction('usagePeriod')}; return usagePeriod;`
    )();
    assert.equal(formatUsageNumber(1234567), '1,234,567');
    assert.equal(formatUsageNumber(999), '999');
    assert.equal(formatUsageNumber(0), '0');
    assert.equal(formatUsageNumber(undefined), '0');
    assert.equal(formatUsageNumber(-4), '-4');
    const payload = { periods: { today: { usage: { total_tokens: 5 } } } };
    assert.equal(usagePeriod(payload, 'today').usage.total_tokens, 5);
    assert.equal(usagePeriod(payload, '7d'), null);
    assert.equal(usagePeriod(null, 'all'), null);
    return;
  }
  if (scenarioName === 'guide_markdown') {
    const renderMarkdown = new Function(
      `${extractFunction('escapeHTML')};
       ${extractFunction('renderMarkdown')}; return renderMarkdown;`
    )();
    const table = renderMarkdown(
      '| Status | Meaning |\n| --- | --- |\n| `413` | body too large |\n\nplain | pipe | text\n'
    );
    assert.match(table, /<table>/);
    assert.match(table, /<th>Status<\/th>/);
    assert.match(table, /<td data-label="Status"><code>413<\/code><\/td>/);
    assert.match(table, /<td data-label="Meaning">body too large<\/td>/);
    const stacked = renderMarkdown('| **Where** | x |\n| --- | --- |\n| a | b |\n');
    assert.match(stacked, /<td data-label="Where">a<\/td>/);
    assert.ok(!/data-label="[^"]*</.test(stacked), 'markup must not leak into an attribute');
    assert.match(table, /<p>plain \| pipe \| text<\/p>/);
    const fenced = renderMarkdown('```python\nprint("hi")\n```\n');
    assert.match(fenced, /<pre><code>print\(&quot;hi&quot;\)<\/code><\/pre>/);
    const hostile = renderMarkdown('<img src=x onerror=alert(1)> [click](https://evil.example/)');
    assert.ok(!hostile.includes('<img'), 'raw HTML must never become a tag');
    assert.match(hostile, /&lt;img/);
    assert.match(hostile, /rel="noopener noreferrer"/);
    assert.ok(!/<[a-z]+ [^>]*onerror/i.test(hostile), 'no element may carry an event attribute');
    assert.match(renderMarkdown('---\n'), /<hr>/);
    return;
  }
  if (nativeShardScenarios[scenarioName]) {
    const nativeShardState = new Function(
      `${extractFunction('nativeShardState')}; return nativeShardState;`
    )();
    const scenario = nativeShardScenarios[scenarioName];
    assert.deepEqual(nativeShardState(scenario.shards), scenario.expected);
    return;
  }
  const scenario = scenarios[scenarioName];
  assert.ok(scenario, `Unknown scenario: ${scenarioName}`);
  const responses = scenario.responses || [scenario.parts];
  const requestBodies = [];
  const requestSignals = [];
  const responseBodies = [];
  const streamingTransitions = [];
  const encoder = new TextEncoder();
  const state = {
    model: 'test-model',
    settings: { maxTokens: 512, temperature: 0.7, thinking: false },
    // The picker data the real page carries, narrowed to the one field the request body reads:
    // a profile listed as thinking_locked decides the flag, every other model obeys the toggle.
    bootstrap: { models: scenario.bootstrapModels || [{ id: 'test-model' }] },
    controller: null,
    streaming: false,
  };
  const context = {
    state,
    AbortController,
    TextDecoder,
    Uint8Array,
    fetch: async (url, options) => {
      const requestIndex = requestBodies.length;
      const requestBody = JSON.parse(options.body);
      requestBodies.push(requestBody);
      requestSignals.push(options.signal);
      assert.equal(state.streaming, true);
      assert.equal(options.signal, requestSignals[0]);
      assert.equal(requestBody.thinking, scenario.expectedThinking ?? false);
      if (scenario.evidence) {
        assert.deepEqual(
          requestBody.attachment_ids || [],
          (scenario.evidence.attachments || []).map(item => item.id)
        );
        assert.equal(
          requestBody.knowledge_base_id ?? null, scenario.evidence.knowledgeBaseId ?? null
        );
      } else {
        assert.equal('attachment_ids' in requestBody, false);
        assert.equal('knowledge_base_id' in requestBody, false);
      }
      if (requestIndex > 0) {
        assert.equal(requestBody.messages.at(-1).role, 'user');
        assert.match(
          requestBody.messages.at(-1).content,
          /^Continue the previous assistant answer/
        );
        assert.equal(requestBody.messages.at(-2).role, 'assistant');
        assert.equal(requestBody.messages.at(-2).content, assistant.content);
      }
      if (requestIndex === scenario.abortOnRequest) {
        state.controller.abort();
        assert.equal(options.signal.aborted, true);
        throw new DOMException('The operation was aborted.', 'AbortError');
      }
      const parts = responses[requestIndex];
      assert.ok(parts, `Missing response ${requestIndex + 1}`);
      const body = new ReadableStream({
        start(controller) {
          for (const part of parts) {
            controller.enqueue(encoder.encode(part));
          }
          controller.close();
        },
      });
      responseBodies.push(body);
      return new Response(body, {
        status: requestIndex === 0 ? scenario.status || 200 : 200,
        headers: { 'content-type': scenario.contentType || 'text/event-stream' },
      });
    },
    updateStreamingMessage: () => {},
    setStreaming: value => {
      state.streaming = value;
      streamingTransitions.push(value);
    },
    saveChats: () => {},
    renderMessages: () => {},
    renderChatList: () => {},
    updateModelUI: () => {},
    scheduleNativeShardRefresh: () => {},
  };
  vm.createContext(context);
  vm.runInContext([
    extractFunction('hasUnclosedCodeFence'),
    extractFunction('assistantEvidence'),
    extractFunction('thinkingForModel'),
    extractFunction('mergeGenerationStats'),
    extractFunction('tokenUsageFromStats'),
    extractFunction('tokenUsageFromPayload'),
    extractFunction('mergeTokenUsage'),
    extractFunction('streamCompletion'),
    extractFunction('runGeneration'),
  ].join('\n'), context);
  const assistant = {
    id: 'assistant',
    content: '',
    streaming: true,
    stats: scenario.previousStats,
  };
  const userMessage = { id: 'user', role: 'user', content: 'Hello' };
  if (scenario.evidence) {
    userMessage.attachments = scenario.evidence.attachments || [];
    userMessage.knowledgeBaseId = scenario.evidence.knowledgeBaseId || null;
  }
  const chat = { messages: [userMessage, assistant] };

  await context.runGeneration(chat, assistant);

  if (scenario.checkLock !== false) {
    for (const body of responseBodies) assert.equal(body.locked, false);
  }
  assert.equal(assistant.streaming, false);
  assert.equal(state.streaming, false);
  assert.equal(state.controller, null);
  assert.deepEqual(streamingTransitions, [true, false]);
  assert.equal(requestBodies.length, scenario.requestCount || 1);
  if (scenario.error) assert.match(assistant.error, scenario.error);
  else assert.ok(!assistant.error);
  if (scenario.content !== undefined) {
    assert.equal(assistant.content, scenario.content);
  }
  if ('finishReason' in scenario) {
    assert.equal(assistant.finishReason, scenario.finishReason);
  }
  if (scenario.expectedStats) {
    for (const [key, value] of Object.entries(scenario.expectedStats)) {
      assert.equal(assistant.stats[key], value);
    }
  }
  if (scenario.expectedTokens) {
    for (const [key, value] of Object.entries(scenario.expectedTokens)) {
      assert.equal(assistant.tokens[key], value);
    }
  }
  if ('expectedTrimmed' in scenario) {
    assert.equal(assistant.trimmed, scenario.expectedTrimmed);
  } else {
    assert.ok(!assistant.trimmed, 'a prompt that fits must not claim dropped turns');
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
        "locked_thinking_profile",
        "estimated_token_counts",
        "server_token_flag",
        "trimmed_history_notice",
        "continued_stats",
        "length_limit",
        "unclosed_fence",
        "multiple_length_segments",
        "abort_during_continuation",
        "stalled_continuation",
        "missing_done",
        "missing_final",
        "silent_eof",
        "incomplete_metadata",
        "duplicate_final",
        "text_after_final",
        "sse_error",
        "http_error",
        "validation_422",
        "wrong_content_type",
        "native_shard_loading",
        "native_shard_active",
        "native_shard_warming",
        "native_shard_degraded",
        "native_shard_fault",
        "attachment_evidence_continuation",
        "knowledge_base_evidence",
        "usage_helpers",
        "guide_markdown",
    ],
)
def test_ui_stream_validation(scenario):
    result = subprocess.run(
        [
            NODE,
            "-e",
            NODE_HARNESS,
            str(UI_DIR / "index.html"),
            str(UI_DIR / "app.js"),
            str(UI_DIR / "app.css"),
            scenario,
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_kb_card_reports_the_action_it_performed():
    """The attach/detach toast must reflect the click, not the state after it changed."""
    html = UI_SOURCE
    card = html.split("open.textContent = 'Manage sources';", 1)[1]
    card = card.split("actions.append(open, use, remove)", 1)[0]
    capture = card.index("const detach = base.id === state.pendingKb;")
    handler = card.index("use.addEventListener('click'")
    body = card.split("use.addEventListener('click'", 1)[1].split("});", 1)[0]
    assert capture < handler, "the detach decision must be read before selectKnowledgeBase runs"
    assert "detach" in body
    assert "state.pendingKb" not in body, "the handler must not re-read state after mutating it"


def test_kb_menu_opens_upward_and_stays_inside_the_viewport():
    """The picker sits in a bottom-anchored composer, so a downward menu is clipped away."""
    html = UI_SOURCE
    rule = html.split("\n    .kb-wrap .kb-menu {", 1)[1].split("}", 1)[0]
    assert "top: auto" in rule and "bottom:" in rule, "the menu must be raised above the chip"
    menu = html.split("\n    .kb-menu {", 1)[1].split("}", 1)[0]
    assert "overflow-y: auto" in menu, "a long list must scroll instead of running off screen"
    assert "max(140px" in menu, "the menu needs a height floor even when the viewport reports 0"

    clamp = html.split("function clampMenu(menu, wrap) {", 1)[1].split("\n    }", 1)[0]
    assert "document.documentElement.clientWidth" in clamp
    assert "Math.max(12" in clamp, "the menu must be clamped inside the viewport"
    assert "viewport - width" in clamp
    place = html.split("function placeKbMenu() {", 1)[1].split("\n    }", 1)[0]
    assert "clampMenu(menu, wrap)" in place, "the picker must reuse the shared clamp"
    opener = html.split("$('#kbButton').addEventListener('click'", 1)[1].split("});", 1)[0]
    assert "renderKbMenu();" in opener and "placeKbMenu();" in opener
    assert opener.index("renderKbMenu();") < opener.index("placeKbMenu();")


def test_a_chosen_cloud_model_survives_the_status_refresh():
    """Without the key check every status poll drops the choice back to the local model."""
    html = UI_SOURCE
    body = html.split("async function refreshBootstrap() {", 1)[1].split("\n    }", 1)[0]
    assert "models.some(model => model.id === state.model)" in body
    assert "!cloudRefAvailable(state.model)" in body, "a ref with a configured key must be kept"


def test_model_menu_is_clamped_inside_a_phone_viewport():
    """The model picker is wider than a phone screen, so plain left:0 runs off its right edge."""
    html = UI_SOURCE
    opener = html.split("$('#modelButton').addEventListener('click'", 1)[1].split("});", 1)[0]
    assert "clampMenu(menu, wrap)" in opener, "opening the menu must re-clamp it to the viewport"
    assert "menu.closest('.model-wrap')" in opener
    assert html.count("function clampMenu(") == 1, "one shared clamp keeps both menus honest"


NODE_CLOUD_HARNESS = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync(process.argv[1], 'utf8');

function extract(name) {
  const markers = [`    async function ${name}(`, `    function ${name}(`];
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
  return html.slice(start, ends.length ? Math.min(...ends) : html.length);
}

const calls = { toasts: [], stored: [], fetches: [], updates: 0 };
const openai = {
  name: 'openai', display_name: 'OpenAI', configured: true, api_key_env: 'OPENAI_API_KEY',
};
const groq = { name: 'groq', display_name: 'Groq', configured: false, api_key_env: 'GROQ_API_KEY' };
const state = {
  model: null,
  bootstrap: {
    models: [
      { id: 'qwen38-27b-cpu', label: 'Qwen3.8 27B CPU', remote: false, available: true },
      { id: 'gpt-4o', label: 'gpt-4o', remote: true, available: true, provider: 'OpenAI' },
      { id: 'claude-x', label: 'claude-x', remote: true, available: false, provider: 'Anthropic',
        reason: 'add ANTHROPIC_API_KEY to .env to use Anthropic' },
    ],
    providers: [openai, groq],
  },
  cloud: { open: null, models: {}, labels: {}, loading: false, error: null },
};

const chat = {};
const context = {
  assert,
  state,
  chat,
  activeChat: () => chat,
  saveChats: () => {},
  updateModelUI: () => { calls.updates += 1; },
  closeModelMenu: () => {},
  toast: message => calls.toasts.push(message),
  localStorage: { setItem: (key, value) => calls.stored.push([key, value]) },
  fetch: async url => {
    calls.fetches.push(url);
    if (url.includes('groq')) {
      return { ok: false, status: 503, json: async () => ({ error: { message: 'Groq is down' } }) };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({
        cached: false,
        models: [{ id: 'gpt-4o-mini', ref: '@openai:gpt-4o-mini', label: 'gpt-4o-mini' }],
      }),
    };
  },
};
vm.createContext(context);
vm.runInContext([
  'readError', 'isCloudRef', 'cloudRefAvailable', 'modelAvailable', 'cloudLabel', 'selectModel',
  'toggleProvider',
].map(extract).join('\n'), context);

async function main() {
  assert.equal(context.isCloudRef('@openai:gpt-4o-mini'), true);
  assert.equal(context.isCloudRef('gpt-4o-mini'), false, 'a bare id is a registry name');

  state.model = '@openai:gpt-4o-mini';
  assert.equal(context.modelAvailable(), true, 'a configured provider is reachable');
  state.model = '@groq:llama';
  assert.equal(context.modelAvailable(), false, 'no key means no request leaves the machine');
  state.model = 'qwen38-27b-cpu';
  assert.equal(context.modelAvailable(), true);
  state.model = null;

  assert.equal(context.cloudLabel('@openai:gpt-4o-mini'), 'gpt-4o-mini · OpenAI');
  assert.equal(context.cloudLabel('@unknown:model'), 'model · unknown');

  context.selectModel('@openai:gpt-4o-mini', 'gpt-4o-mini · OpenAI');
  assert.equal(state.model, '@openai:gpt-4o-mini');
  assert.deepEqual(chat, { model: '@openai:gpt-4o-mini' });
  assert.deepEqual(calls.stored, [['literesident.model.v2', '"@openai:gpt-4o-mini"']]);
  assert.deepEqual(calls.toasts, ['Using gpt-4o-mini · OpenAI']);

  await context.toggleProvider(openai);
  assert.deepEqual(calls.fetches, ['/v1/providers/openai/models']);
  assert.equal(state.cloud.open, 'openai');
  assert.deepEqual(state.cloud.models.openai.map(model => model.ref), ['@openai:gpt-4o-mini']);
  assert.equal(state.cloud.error, null);

  await context.toggleProvider(openai);
  assert.equal(state.cloud.open, null, 'the same click collapses the list');
  assert.equal(calls.fetches.length, 1, 'an open catalogue is not fetched twice');

  const failing = { name: 'groq', display_name: 'Groq', configured: true, api_key_env: 'X' };
  await context.toggleProvider(failing);
  assert.match(state.cloud.error, /Groq is down/);
  assert.equal(state.cloud.models.groq, undefined, 'a failed list must not look like an empty one');
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
"""


@pytest.mark.skipif(NODE is None, reason="Node.js is required for the cloud picker tests")
def test_cloud_picker_selects_refs_and_never_calls_a_vendor_without_a_key():
    result = subprocess.run(
        [
            NODE,
            "-e",
            NODE_CLOUD_HARNESS,
            str(UI_DIR / "app.js"),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_model_menu_groups_local_and_cloud_models():
    """One menu must show local models and, separately, providers with their key status."""
    html = UI_SOURCE
    menu = html.split("function updateModelUI() {", 1)[1].split("\n    }", 1)[0]
    assert "'Local models'" in menu and "'Cloud models'" in menu
    assert "models.filter(model => !model.remote)" in menu
    assert "models.filter(model => model.remote)" in menu
    assert "providers.forEach" in menu, "every configured provider must be offered"
    assert "add ${provider.api_key_env} to .env" in menu
    assert "toggleProvider(provider)" in menu
    assert "/v1/providers/${provider.name}/models" in html
    assert "runs remotely · no local RAM" in menu


def test_connect_panel_is_linked_from_the_sidebar_and_the_welcome_screen():
    """One click must reach the sample code for every model type, without a build step."""
    page = (UI_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="openConnect"' in page and 'id="welcomeConnect"' in page
    assert 'id="connectView"' in page and 'id="guideBody"' in page
    assert 'href="/connect-a-model.md" download' in page
    assert 'id="copyGuide"' in page and 'id="refreshGuide"' in page
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")
    assert "const GUIDE_URL = '/connect-a-model.md';" in script
    assert "async function loadGuide(" in script
    assert "function showConnect(open)" in script
    assert "setView(open ? 'usage' : null)" in script, "the three overlays share one switch"
    assert "if (location.hash === '#connect') showConnect(true);" in script, "deep-linkable"
    assert "renderMarkdown(state.guide)" in script, "the guide goes through the escaping renderer"
    assert "addGuideCopyButtons(body)" in script
    assert "scrollIntoView" in script, "each model type chip jumps to its section"


def test_guide_offers_every_model_type_the_build_can_reach():
    """The picker of model types is built from live bootstrap data, not a hard-coded list."""
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")
    types = script.split("const GUIDE_TYPES = [", 1)[1].split("];", 1)[0]
    for backend in ("llama_cpp_sharded", "ollama", "llama_cpp"):
        assert f"backend: '{backend}'" in types, backend
    for kind in ("openai_compat", "anthropic", "gemini"):
        assert kind in types, kind
    check = script.split("function guideWired(entry) {", 1)[1].split("\n    }", 1)[0]
    assert "state.bootstrap?.models" in check and "state.bootstrap?.providers" in check
    assert "provider.configured" in check, "a provider without a key is not a connected type"


def test_an_unusable_saved_model_falls_back_loudly_instead_of_blocking_the_composer():
    """A stale cloud pick must not leave the page unusable, nor switch in silence."""
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")
    fallback = script.split("!cloudRefAvailable(state.model))) {", 1)[1].split("\n        }", 1)[0]
    assert 'localStorage.setItem(\'literesident.model.v2\'' in fallback, "the pick is repaired"
    assert "toast(`" in fallback, "and the switch is announced"
    assert "will answer instead" in fallback


def test_a_trimmed_history_is_explained_in_the_message_footer():
    """A silent drop would read as the model forgetting the chat, so the count must be on screen."""
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")
    assert "const trimmed = message.trimmed" in script
    assert "older turn" in script
    assert "trimmed].filter(Boolean)" in script, "the notice joins the token and speed line"
    assert "outgrew the request ceiling" in script, "the tooltip explains why turns vanished"


def test_guide_tables_become_labelled_cards_at_phone_width():
    """An 835 px guard table inside a 322 px box is unreadable, so small screens restack it."""
    css = (UI_DIR / "app.css").read_text(encoding="utf-8")
    mobile = css.split("@media (max-width: 640px)", 1)[1].split("@media", 1)[0]
    assert "attr(data-label)" in mobile, "each card names its own column"
    assert "thead { display: none" in mobile
    assert "white-space: normal" in mobile, "nowrap is what pushes a table past the viewport"
    assert "guide-table-wrap { overflow-x: visible" in mobile.replace("  ", " ")
    desktop = css.split("@media", 1)[0]
    assert "white-space: nowrap" in desktop, "wide screens keep the scrolling grid table"


def test_a_cloud_model_cannot_be_loaded_or_preloaded_from_the_ui():
    """Load means a local RAM reservation, which a provider model never needs."""
    html = UI_SOURCE
    loaders = html.split("[$('#loadModel'), $('#drawerLoadModel')].forEach(button => {", 1)[1]
    loaders = loaders.split("});", 1)[0]
    assert "remoteSelected" in loaders, "the load control must be disabled for cloud models"
    assert "!modelAvailable()" in loaders, "the control follows the same rule as sending"
    badge = html.split("$('#modelBadge').hidden =", 1)[1].split("\n", 1)[0]
    assert "!remoteSelected" in badge, "the badge must survive a selection with no registry entry"
    menu = html.split("function updateModelUI() {", 1)[1].split("\n    }", 1)[0]
    assert "(selected?.label || '').includes('CPU')" not in menu
    scroll = html.split("\n    .menu {", 1)[1].split("}", 1)[0]
    assert "overflow-y: auto" in scroll, "the provider list must scroll, not run past the header"


def test_every_local_menu_row_advertises_the_cpu_runtime_it_runs_on():
    """The menu used to say "Ready · CPU" only for the one profile named in settings.

    Every local profile is served by the sharded CPU runtime, so the status and the detail line
    must follow ``model.available`` rather than a display string the registry happens to hold.
    """
    html = UI_SOURCE
    menu = html.split("function updateModelUI() {", 1)[1].split("\n    }", 1)[0]
    rows = menu.split("models.filter(model => !model.remote).forEach", 1)[1]
    local = rows.split("menu.append(option);", 1)[0]
    assert "model.available ? 'Ready · CPU' : 'Not installed'" in local
    assert "CPU only · ${model.quantization || 'Local model'}" in local
    assert "${model.estimated_ram_gb} GB" in local, "the RAM the profile reserves stays on the row"
    assert "model.label.includes" not in local, "the row text is not keyed off a display name"
    shard_line = "const runtime = model.backend === 'llama_cpp_sharded'"
    assert shard_line in local, "the shard provenance line still distinguishes the backends"
    # An enabled external engine replaces the shard claim with its own label, because the
    # sentence "Native layer shards" would be false for it.
    assert "const external = model.external_engine" in local
    assert "External engine (${model.external_engine})" in local
    assert "&& !external" in local, "the native shard text is suppressed for an engine row"
    badge_text = html.split("$('#modelBadge').textContent =", 1)[1].split(";", 1)[0]
    assert "selected?.external_engine ? 'External'" in badge_text


def test_connect_panel_offers_a_form_for_a_vendor_settings_yaml_does_not_list():
    """The user must be able to add their own cloud endpoint without editing a committed file."""
    page = (UI_DIR / "index.html").read_text(encoding="utf-8")
    start = '<article class="connect-form" id="connectForm">'
    form = page.split(start, 1)[1].split("</article>", 1)[0]
    for field in (
        "extDisplayName", "extBaseUrl", "extKind", "extName",
        "extModelIds", "extApiKey", "extApiKeyEnv", "connectExternalButton", "connectedList",
    ):
        assert f'id="{field}"' in form, field
    assert '<label class="connect-field"' in form, "every control carries its own name"
    assert '<input id="extApiKey" type="password"' in form, "no shoulder-surfing the key"
    for kind in ("openai_compat", "anthropic", "gemini"):
        assert f'value="{kind}"' in form, kind
    assert "<script" not in form and 'style="' not in form, "strict CSP allows neither"


def test_the_pasted_key_is_wiped_from_the_page_the_moment_the_server_holds_it():
    """Leaving it in the box means autofill and a glance both keep working against it."""
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")
    body = script.split("async function connectExternalProvider() {", 1)[1].split("\n    }", 1)[0]
    assert "fetch('/v1/providers/external'" in body
    assert "$('#extApiKey').value = ''" in body
    assert body.index("$('#extApiKey').value = ''") < body.index("await refreshBootstrap()")
    assert "localStorage" not in body, "a key must never reach browser storage"
    assert "sessionStorage" not in body


def test_a_connected_vendor_is_listed_retested_and_removed_from_the_same_panel():
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")
    listing = script.split("function renderConnectedList() {", 1)[1].split("\n    }", 1)[0]
    assert "provider => provider.external" in script, "only runtime vendors are removable"
    assert "{ method: 'DELETE' }" in script
    ref = "/v1/providers/external/${encodeURIComponent(name)}"
    assert ref in script, "a vendor name goes in a path"
    for call in ("testVendor(", "removeVendor("):
        assert call in listing, call
    view = script.split("function setView(name) {", 1)[1].split("\n    }", 1)[0]
    assert "renderConnectedList()" in view, "opening the panel must show what is already connected"
    marker = "async function connectExternalProvider() {"
    connect = script.split(marker, 1)[1].split("\n    }", 1)[0]
    assert "renderConnectedList()" in connect, "adding one must refresh the list without a reload"


def test_the_ui_stops_inventing_a_context_window_for_a_model_it_has_not_asked():
    """An external vendor's window is unknown until it answers, so 4096 was a fabricated claim."""
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")
    assert "(model.context_tokens || 4096)" not in script
    cloud_row = script.split("cloud.forEach(model => {", 1)[1].split("});", 1)[0]
    assert "model.context_tokens ? " in cloud_row, "the row omits the claim instead of guessing"
    usage_row = script.split("{ text: model.context_tokens ?", 1)[1].split("\n", 1)[0]
    assert "'—'" in usage_row


def test_connected_vendor_rows_render_through_text_content_only():
    """A vendor name and base URL are user input arriving from the server."""
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")
    listing = script.split("function renderConnectedList() {", 1)[1]
    listing = listing.split("\n    async function testVendor", 1)[0]
    assert "innerHTML" not in listing
    for property_name in ("heading.textContent", "tag.textContent", "meta.textContent"):
        assert property_name in listing, property_name


NODE_PDF_HARNESS = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync(process.argv[1], 'utf8');

function extract(name) {
  const markers = [`    async function ${name}(`, `    function ${name}(`];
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
  return html.slice(start, ends.length ? Math.min(...ends) : html.length);
}

const calls = { toasts: [], appended: 0, printed: 0, removed: 0 };
const state = {
  model: 'param2-17b-a2-4b-cpu',
  bootstrap: { models: [{ id: 'param2-17b-a2-4b-cpu', label: 'Param2 17B CPU' }] },
};
const answer = {
  id: 'assistant-1',
  role: 'assistant',
  content: '# Head\n\n<script>alert(1)</script> and **bold**\n\n- <img src=x onerror=1>\n',
  reasoning: 'checked <two> things',
  sources: [{ name: 'Q3 notes', origin: 'note://q3', citation: 'S1' }],
  stats: {
    prompt_tokens: 1200, completion_tokens: 300, token_counts: 'backend',
    tokens_per_second: 21.2, total_latency_s: 14.3, peak_backend_rss_gb: 9.1,
  },
  trimmed: 2,
};
const chat = {
  title: 'Best <title> & wiring',
  model: 'param2-17b-a2-4b-cpu',
  updatedAt: Date.parse('2026-12-12T09:00:00Z'),
  messages: [
    { id: 'user-1', role: 'user', content: 'How do I wire "it" <up>?' },
    answer,
  ],
};

class FakeFrame {
  constructor() {
    this.style = {};
    this.attrs = {};
    this.listeners = {};
    this.contentWindow = { focus: () => {}, print: () => { calls.printed += 1; } };
  }
  setAttribute(name, value) { this.attrs[name] = value; }
  addEventListener(type, handler) { this.listeners[type] = handler; }
  remove() { calls.removed += 1; }
}

const context = {
  assert, state, setTimeout,
  activeChat: () => chat,
  toast: message => calls.toasts.push(message),
  document: {
    createElement: () => new FakeFrame(),
    body: { append: frame => { calls.appended += 1; context.frame = frame; } },
  },
};
vm.createContext(context);
vm.runInContext([
  'escapeHTML', 'tokenUsageFromStats', 'formatTokenUsage', 'messageStatsParts',
  'renderMarkdown', 'pdfSafeName', 'answerQuestion', 'answerModelLabel',
  'messagePdfDocument', 'saveMessagePdf',
].map(extract).join('\n'), context);

function main() {
  assert.equal(context.answerQuestion(answer).id, 'user-1');
  assert.equal(context.answerModelLabel(answer), 'Param2 17B CPU');
  assert.equal(context.pdfSafeName('Best <title> & wiring', 'fallback'), 'Best-title-wiring');
  assert.equal(context.pdfSafeName('///', 'fallback'), 'fallback');
  const stats = context.messageStatsParts(answer);
  assert.match(stats.text, new RegExp('Input 1,200 tok .* 21\.2 tok/s .* 9\.10 GB peak '
    + '· 2 older turns dropped'));
  assert.equal(stats.trimmed, true);
  assert.equal(stats.estimated, false);

  const doc = context.messagePdfDocument(answer);
  assert.ok(doc.startsWith('<!doctype html>'), 'a print document, not a fragment');
  assert.ok(!doc.includes('<script>'), 'model output must never reach the print view as markup');
  assert.ok(doc.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
  assert.ok(!doc.includes('<img'), 'attribute payloads must be escaped too');
  assert.ok(doc.includes('<strong>bold</strong>'), 'markdown still renders');
  assert.ok(doc.includes('<h1>Head</h1>'));
  assert.ok(doc.includes('How do I wire &quot;it&quot; &lt;up&gt;?'), 'prompt in document');
  assert.ok(doc.includes('Param2 17B CPU'), 'the model that answered is on the page');
  assert.ok(doc.includes('Q3 notes') && doc.includes('note://q3'), 'citations carry into the PDF');
  assert.ok(doc.includes('21.2 tok/s') && doc.includes('2 older turns dropped'));
  assert.ok(doc.includes('<h2>Reasoning</h2>') && doc.includes('checked &lt;two&gt; things'));
  assert.ok(doc.includes('size: A4'), 'a paper-sized page, not a screen layout');
  assert.match(doc, /<title>Best-title-wiring<\/title>/);

  const noReasoning = context.messagePdfDocument({ ...answer, reasoning: '' });
  assert.ok(!noReasoning.includes('<h2>Reasoning</h2>'), 'an empty channel is not a section');
  const noSources = context.messagePdfDocument({ ...answer, sources: [] });
  assert.ok(!noSources.includes('<h2>Sources</h2>'), 'nothing cited prints nothing');

  context.saveMessagePdf({ ...answer, streaming: true });
  assert.deepEqual(calls.toasts, ['Wait for the answer to finish before exporting it']);
  assert.equal(calls.appended, 0, 'a partial answer must not reach the print view');

  context.saveMessagePdf(answer);
  assert.equal(calls.appended, 1);
  assert.equal(calls.printed, 0, 'printing waits for the frame to load');
  context.frame.listeners.load();
  assert.equal(calls.printed, 1);
  assert.equal(context.frame.attrs['aria-hidden'], 'true');

  calls.toasts.length = 0;
  context.frame.contentWindow.print = () => { throw new Error('blocked'); };
  context.frame.listeners.load();
  assert.deepEqual(calls.toasts, ['The browser blocked the print dialog']);
}

main();
"""


@pytest.mark.skipif(NODE is None, reason="Node.js is required for the PDF export tests")
def test_answer_pdf_export_escapes_model_output_and_prints_only_finished_answers():
    result = subprocess.run(
        [NODE, "-e", NODE_PDF_HARNESS, str(UI_DIR / "app.js")],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_every_assistant_answer_offers_the_pdf_action():
    """The action bar holds one control per answer, so a long chat exports one answer at a time."""
    script = (UI_DIR / "app.js").read_text(encoding="utf-8")
    bar = script.split("actions.className = 'message-actions';", 1)[1]
    bar = bar.split("body.append(actions)", 1)[0]
    assert "pdf.innerHTML = icons.pdf;" in bar
    assert "saveMessagePdf(message)" in bar
    assert "actions.append(copy, regenerate, pdf)" in bar, "the third action is the PDF export"
    assert bar.index("copy.title") < bar.index("pdf.title")
