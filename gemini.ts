import { GoogleGenAI } from "@google/genai";
import { logger } from "adminforth";
import pRetry from "p-retry";
import { DEFAULT_MODEL, type AdapterOptions } from "./types.js";

export type CompletionRequestInput = {
  content: string;
  maxTokens?: number;
  outputSchema?: any;
};

type GeminiUsageMetadata = {
  promptTokenCount?: number;
  cachedContentTokenCount?: number;
  candidatesTokenCount?: number;
  thoughtsTokenCount?: number;
  prompt_token_count?: number;
  cached_content_token_count?: number;
  candidates_token_count?: number;
  thoughts_token_count?: number;
};

export type UsedTokens = {
  input_uncached: number;
  input_cached: number;
  output: number;
};

export type CompletionResult = {
  content?: string;
  finishReason?: string;
  error?: string;
  used_tokens?: UsedTokens;
};

// Thinking counts toward maxOutputTokens, without a reserve it cuts off the JSON of a caller with a small maxTokens
const THINKING_TOKENS_RESERVE = 1024;

const JSON_CODE_FENCE_RE = /^```(?:json)?\s*([\s\S]*?)\s*```$/i;

function getResponseJsonSchema(outputSchema?: any) {
  // complete(text, 100) of the positional form passes a number here
  return typeof outputSchema === "object" ? outputSchema?.schema ?? outputSchema : undefined;
}

function unwrapJsonCodeFence(content: string | undefined) {
  return content?.replace(JSON_CODE_FENCE_RE, "$1");
}

function extractUsedTokens(usageMetadata?: GeminiUsageMetadata): UsedTokens | undefined {
  if (!usageMetadata) return undefined;

  const input = usageMetadata.promptTokenCount ?? usageMetadata.prompt_token_count ?? 0;
  const inputCached =
    usageMetadata.cachedContentTokenCount ??
    usageMetadata.cached_content_token_count ??
    0;
  const output =
    usageMetadata.candidatesTokenCount ??
    usageMetadata.candidates_token_count ??
    0;
  const thoughts =
    usageMetadata.thoughtsTokenCount ??
    usageMetadata.thoughts_token_count ??
    0;

  return {
    input_uncached: Math.max(input - inputCached, 0),
    input_cached: inputCached,
    output: output + thoughts,
  };
}

export class GeminiService {
  constructor(private options: AdapterOptions) {}

  private createClient() {
    // since @google/genai 2.29 Node requests have no client-side timeout; restore the old 300 s bound (per attempt, so pRetry retries a hung call)
    // a fresh object per client: the constructor writes baseUrl into httpOptions
    const options = () => ({ apiKey: this.options.geminiApiKey, httpOptions: { timeout: 300_000 } });
    const ai = new GoogleGenAI(options());
    // @google/genai 3 defaults the Gemini Developer API to v1, which lacks preview models and the *-latest aliases; keep v1beta as in 2.x.
    // Vertex/Enterprise mode (GOOGLE_GENAI_USE_VERTEXAI / GOOGLE_GENAI_USE_ENTERPRISE) still defaults to v1beta1, so leave it alone.
    return ai.vertexai ? ai : new GoogleGenAI({ ...options(), apiVersion: "v1beta" });
  }

  validate() {
    if (!this.options.geminiApiKey) {
      throw new Error("geminiApiKey is required");
    }
  }

  async measureTokensCount(content: string): Promise<number> {
    const ai = this.createClient();
    const countTokensResponse = await ai.models.countTokens({
      model: this.options.model || DEFAULT_MODEL,
      contents: content,
    });

    return countTokensResponse.totalTokens;
  }

  async complete(request: CompletionRequestInput): Promise<CompletionResult> {
    const {
      content,
      maxTokens: requestMaxTokens = 50,
      outputSchema: requestOutputSchema,
    } = request;
    const responseJsonSchema = getResponseJsonSchema(requestOutputSchema);
    const ai = this.createClient();
    let isSchemaRefused = false;

    const tryToGenerate = async (): Promise<CompletionResult> => {
      logger.debug("Making Google Gemini API call");
      try {
        const response = await ai.models.generateContent({
          model: this.options.model || DEFAULT_MODEL,
          contents: [
            {
              role: "user",
              parts: [{ text: content }],
            },
          ],
          config: {
            maxOutputTokens: requestMaxTokens + (responseJsonSchema ? THINKING_TOKENS_RESERVE : 0),
            ...this.options.extraRequestBodyParameters,
            ...(responseJsonSchema
              ? {
                  responseMimeType: "application/json",
                  responseSchema: undefined,
                  responseJsonSchema: isSchemaRefused ? undefined : responseJsonSchema,
                }
              : {}),
          },
        });
        logger.debug(`Google Gemini SUCCESSFUL API response: ${response}`);
        return {
          content: responseJsonSchema
            ? unwrapJsonCodeFence(response.text)
            : response.text,
          used_tokens: extractUsedTokens(response.usageMetadata),
        };
      } catch (error) {
        const errorMessage = error instanceof Error ? error.message : String(error);
        // Gemini refuses a schema with a few hundred keys (an i18n batch), plain JSON mode has no such limit
        if (responseJsonSchema && !isSchemaRefused && (error as { status?: number }).status === 400 && /schema/i.test(errorMessage)) {
          logger.warn(`Google Gemini refused the output schema, repeating the request in JSON mode without it: ${errorMessage}`);
          isSchemaRefused = true;
          return tryToGenerate();
        }
        logger.error(`Error during Google Gemini API call: ${error}`);
        let googleErrorMessage = errorMessage;
        try {
          googleErrorMessage = JSON.parse(errorMessage).error.message;
        } catch {
        }
        throw Object.assign(new Error(`Error during Google Gemini API call: ${googleErrorMessage}`), {
          status: (error as { status?: number })?.status,
        });
      }
    };

    return pRetry(tryToGenerate, {
      retries: 5,
      onFailedAttempt: ({ error, attemptNumber, retriesLeft, retriesConsumed }) => {
        logger.debug(`Attempt ${attemptNumber} failed. ${retriesLeft} retries left. ${retriesConsumed} retries consumed.`);
      },
      // a wrong key or request fails the same way again; an error without a status is a network error
      shouldRetry: ({ error }) => {
        const { status } = error as { status?: number };
        return !status || [408, 409, 429].includes(status) || status >= 500;
      },
    }).catch((error: Error) => ({ error: error.message }));
  }
}
