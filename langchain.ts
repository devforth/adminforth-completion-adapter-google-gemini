import { AIMessage, AIMessageChunk, type BaseMessage, type UsageMetadata } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { DEFAULT_MODEL, type AdapterOptions } from "./types.js";

export type AgentModelPurpose = "primary" | "summary";

const GOOGLE_LANGCHAIN_AGENT_OPTION_KEYS = [
  "temperature",
  "maxOutputTokens",
  "topP",
  "topK",
  "stopSequences",
  "safetySettings",
  "apiVersion",
  "baseUrl",
  "customHeaders",
  "streaming",
  "json",
  "streamUsage",
  "convertSystemMessageToHumanContent",
  "thinkingConfig",
] as const;

function getGoogleLangChainAgentOptions(
  extraRequestBodyParameters?: Record<string, unknown>,
) {
  const options: Record<string, unknown> = {};

  if (!extraRequestBodyParameters) {
    return options;
  }

  for (const key of GOOGLE_LANGCHAIN_AGENT_OPTION_KEYS) {
    if (key in extraRequestBodyParameters) {
      options[key] = extraRequestBodyParameters[key];
    }
  }

  return options;
}

// `parameters` of Gemini takes a subset of OpenAPI and refuses e.g. a list of types, `parametersJsonSchema` takes JSON Schema
function sendParametersAsJsonSchema(tools: any[]) {
  return tools.map((tool) => tool.functionDeclarations ? {
    ...tool,
    functionDeclarations: tool.functionDeclarations.map(({ parameters, ...declaration }: any) => ({
      ...declaration,
      ...(parameters ? { parametersJsonSchema: parameters } : {}),
    })),
  } : tool);
}

type StreamParams = Parameters<ChatGoogleGenerativeAI["_streamResponseChunks"]>;

function toUsageMetadata(usage: Record<string, number | undefined>): UsageMetadata {
  const reasoning = usage.thoughtsTokenCount ?? 0;

  return {
    input_tokens: usage.promptTokenCount ?? 0,
    output_tokens: (usage.candidatesTokenCount ?? 0) + reasoning,
    total_tokens: usage.totalTokenCount ?? 0,
    input_token_details: { cache_read: usage.cachedContentTokenCount ?? 0 },
    output_token_details: { reasoning },
  };
}

// LangChain leaves out thoughtsTokenCount and adds up the cached tokens of every chunk, though each chunk of Gemini
// carries the total so far. So its own usage is off here, and the last usageMetadata goes out once, after the stream.
class GeminiAgentModel extends ChatGoogleGenerativeAI {
  async *_streamResponseChunks(
    messages: StreamParams[0],
    options: StreamParams[1],
    runManager?: StreamParams[2],
  ): AsyncGenerator<ChatGenerationChunk> {
    let lastUsage: Record<string, number | undefined> | undefined;
    let hasContent = false;
    const client = this["client"];

    async function* rememberUsage(stream: AsyncIterable<any>) {
      for await (const response of stream) {
        lastUsage = response.usageMetadata ?? lastUsage;
        hasContent ||= Boolean(response.candidates?.[0]?.content);
        yield response;
      }
    }

    // a copy per call: parallel calls share the model
    const model = Object.create(this, {
      client: {
        value: {
          generateContentStream: async (...args: Parameters<typeof client.generateContentStream>) => {
            // LangChain repeats a stopped call unless it gets an AbortError, and signal.reason can be any error
            if (options.signal?.aborted) throw new DOMException("This operation was aborted", "AbortError");
            const { stream, response } = await client.generateContentStream(...args);
            // rejects together with the stream, and the stream already reports that error
            response.catch(() => {});
            return { stream: rememberUsage(stream) };
          },
        },
      },
    });

    yield* super._streamResponseChunks.call(model, messages, { ...options, streamUsage: false }, runManager);

    // without content LangChain must see an empty stream and report it
    if (hasContent && lastUsage && this.streamUsage && options.streamUsage !== false) {
      yield new ChatGenerationChunk({
        text: "",
        message: new AIMessageChunk({ content: "", usage_metadata: toUsageMetadata(lastUsage) }),
      });
    }
  }
}

/**
 * Leaves only the text and the tool calls of answers another provider wrote earlier in the chat:
 * Gemini rejects their reasoning blocks and signatures.
 */
function dropForeignBlocks(message: BaseMessage): BaseMessage[] {
  if (!AIMessage.isInstance(message) || !Array.isArray(message.content)) {
    return [message];
  }

  const { model_provider: provider } = message.response_metadata as {
    model_provider?: string;
  };
  if (!provider || provider === "google-genai") {
    return [message];
  }

  const content = message.content.filter((block) => block.type === "text");
  // Gemini also rejects a message without any part.
  if (!content.length && !message.tool_calls?.length) {
    return [];
  }

  return [
    new AIMessage({
      id: message.id,
      content,
      tool_calls: message.tool_calls,
      response_metadata: message.response_metadata as Record<string, unknown>,
    }),
  ];
}

function createForeignBlocksMiddleware() {
  return {
    name: "GeminiForeignBlocksMiddleware",
    async wrapModelCall<T extends { messages: BaseMessage[] }>(
      request: T,
      handler: (request: T) => unknown,
    ) {
      return handler({
        ...request,
        messages: request.messages.flatMap(dropForeignBlocks),
      });
    },
  };
}

export function createLangChainAgentSpec(params: {
  options: AdapterOptions;
  maxTokens: number;
  purpose: AgentModelPurpose;
}) {
  const modelOptions = getGoogleLangChainAgentOptions(
    params.options.extraRequestBodyParameters,
  );

  const model: ChatGoogleGenerativeAI = new GeminiAgentModel({
      model: params.options.model || DEFAULT_MODEL,
      apiKey: params.options.geminiApiKey,
      maxOutputTokens: params.maxTokens,
      ...modelOptions,
    } as any);
  const getInvocationParams = model.invocationParams.bind(model);
  model.invocationParams = ((options) => {
    const request = getInvocationParams(options);

    if (!request.tools) {
      return request;
    }

    return {
      ...request,
      tools: sendParametersAsJsonSchema(request.tools) as typeof request.tools,
    };
  }) as typeof model.invocationParams;

  return {
    model,
    middleware: [createForeignBlocksMiddleware()],
  };
}
