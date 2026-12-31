import { test } from "node:test";
import assert from "node:assert/strict";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import Adapter from "../dist/index.js";

let replies = [];
let lastRequest;
let requests = 0;
globalThis.fetch = async (_url, init) => {
  requests++;
  lastRequest = JSON.parse(init.body);
  const reply = replies.shift();
  const body = Array.isArray(reply) ? reply.map((chunk) => `data: ${JSON.stringify(chunk)}\r\n\r\n`).join("") : reply;
  return new Response(body, { headers: { "content-type": "text/event-stream" } });
};

const content = (...parts) => ({ candidates: [{ index: 0, content: { role: "model", parts } }] });
const usage = (candidatesTokenCount, thoughtsTokenCount, promptTokenCount = 10000, cachedContentTokenCount = 8000) => ({
  usageMetadata: {
    promptTokenCount,
    cachedContentTokenCount,
    candidatesTokenCount,
    thoughtsTokenCount,
    totalTokenCount: promptTokenCount + candidatesTokenCount + thoughtsTokenCount,
  },
});

function createModel(extraRequestBodyParameters) {
  const adapter = new Adapter({ geminiApiKey: "key", model: "gemini-3.8-flash", extraRequestBodyParameters });
  return adapter.getLangChainAgentSpec({ maxTokens: 1000, purpose: "primary" }).model;
}

async function streamMessage(model, input = "hi") {
  let message;
  for await (const chunk of await model.stream(input)) {
    message = message ? message.concat(chunk) : chunk;
  }
  return message;
}

const streams = {
  "every chunk has usage": [
    { ...content({ text: "thought", thought: true }), ...usage(0, 900) },
    { ...content({ text: "Hello " }), ...usage(80, 1500) },
    { ...content({ text: "world" }), ...usage(200, 1500) },
  ],
  "a chunk in the middle has no usage": [
    { ...content({ text: "Hello " }), ...usage(80, 1500) },
    content({ text: "wor" }),
    { ...content({ text: "ld" }), ...usage(200, 1500) },
  ],
  "the last chunk has usage and no content": [
    { ...content({ text: "Hello " }), ...usage(80, 1500) },
    content({ text: "world" }),
    usage(200, 1500),
  ],
};

for (const [name, chunks] of Object.entries(streams)) {
  test(`streamed usage equals the final usageMetadata of Gemini: ${name}`, async () => {
    replies = [chunks];
    const message = await streamMessage(createModel());

    assert.equal(message.text, "Hello world");
    assert.deepEqual(message.usage_metadata, {
      input_tokens: 10000,
      output_tokens: 1700,
      total_tokens: 11700,
      input_token_details: { cache_read: 8000 },
      output_token_details: { reasoning: 1500 },
    });
  });
}

test("parallel calls of one model keep their own usage", async () => {
  replies = [1, 2].map((n) => [
    { ...content({ text: "a" }), ...usage(n, n, n * 1000, 0) },
    { ...content({ text: "b" }), ...usage(n * 10, n, n * 1000, 0) },
  ]);
  const model = createModel();
  const messages = await Promise.all([streamMessage(model), streamMessage(model)]);

  assert.deepEqual(
    messages.map(({ usage_metadata }) => [usage_metadata.input_tokens, usage_metadata.output_tokens]),
    [[1000, 11], [2000, 22]],
  );
});

test("streamUsage: false leaves usage out", async () => {
  replies = [streams["every chunk has usage"]];
  assert.equal((await streamMessage(createModel({ streamUsage: false }))).usage_metadata, undefined);
  replies = [streams["every chunk has usage"]];
  assert.equal((await streamMessage(createModel().withConfig({ streamUsage: false }))).usage_metadata, undefined);
});

test("an answer without content gives no message, so the agent reports an error", async () => {
  replies = [
    [{ promptFeedback: { blockReason: "SAFETY" }, ...usage(0, 0) }],
    [{ candidates: [{ index: 0, finishReason: "SAFETY" }], ...usage(0, 10) }],
  ];
  assert.equal(await streamMessage(createModel()), undefined);
  assert.equal(await streamMessage(createModel()), undefined);
});

test("a broken stream ends its call and leaves no unhandled rejection", async (t) => {
  const onUnhandled = t.mock.fn();
  process.on("unhandledRejection", onUnhandled);
  replies = [new ReadableStream({ start: (controller) => controller.error(new Error("connection lost")) })];
  await assert.rejects(streamMessage(createModel()), /Error reading from the stream/);
  await new Promise(setImmediate);
  process.off("unhandledRejection", onUnhandled);

  assert.equal(onUnhandled.mock.callCount(), 0);
});

test("a stopped call sends no request", async () => {
  requests = 0;
  replies = [streams["every chunk has usage"]];
  await assert.rejects(streamMessage(createModel().withConfig({ signal: AbortSignal.abort() })), { name: "AbortError" });

  assert.equal(requests, 0);
});

test("tool parameters go as JSON Schema, a list of types and unions included", async () => {
  const parameters = {
    type: "object",
    properties: {
      recordId: { type: ["string", "number"] },
      filter: { anyOf: [{ type: "string" }, { type: "null" }] },
    },
    required: ["recordId"],
  };
  replies = [streams["every chunk has usage"]];
  await streamMessage(createModel().bindTools([
    { type: "function", function: { name: "open_record", description: "Opens a record", parameters } },
    { type: "function", function: { name: "list_all", description: "Lists all", parameters: { type: "object", properties: {} } } },
  ]));

  assert.deepEqual(lastRequest.tools[0].functionDeclarations, [
    { name: "open_record", description: "Opens a record", parametersJsonSchema: parameters },
    { name: "list_all", description: "Lists all", parametersJsonSchema: { type: "object", properties: {} } },
  ]);
});

test("answers of another provider go to Gemini with their text and tool calls only", async () => {
  const { model, middleware } = new Adapter({ geminiApiKey: "key" }).getLangChainAgentSpec({ maxTokens: 1000, purpose: "primary" });
  const answer = (model_provider, content, tool_calls = []) => new AIMessage({ content, tool_calls, response_metadata: { model_provider } });
  const messages = [
    new HumanMessage("hi"),
    answer("openai", [{ type: "reasoning", reasoning: "hm" }, { type: "text", text: "Hello" }]),
    answer("anthropic", [{ type: "tool_use", id: "1", name: "list_all", input: {} }], [{ id: "1", name: "list_all", args: {} }]),
    new ToolMessage({ tool_call_id: "1", name: "list_all", content: "[]" }),
    answer("google-genai", [{ type: "thinking", thinking: "own", signature: "s" }, { type: "text", text: "Done" }]),
    new HumanMessage("thanks"),
  ];
  replies = [streams["every chunk has usage"]];
  await middleware[0].wrapModelCall({ messages }, (request) => streamMessage(model, request.messages));

  const parts = lastRequest.contents.filter(({ role }) => role === "model").flatMap((message) => message.parts);
  assert.deepEqual(parts.map(({ functionCall, ...part }) => functionCall?.name ?? part), [
    { text: "Hello" },
    "list_all",
    { thought: true, text: "own", thoughtSignature: "s" },
    { text: "Done" },
  ]);
});
