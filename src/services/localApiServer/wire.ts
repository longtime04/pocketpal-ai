import type {RNLlamaOAICompatibleMessage} from 'llama.rn';

import {
  ApiCompletionParams,
  CompletionParams,
  CompletionResult,
  toApiCompletionParams,
} from '../../utils/completionTypes';

export const DEFAULT_MAX_TOKENS = 1024;
/** Thinking models can spend the old 2048 cap before emitting a tool call. */
export const MAX_TOKENS_LIMIT = 8192;

export interface WireError {
  status: number;
  message: string;
  type: string;
  code: string;
}

export interface WireToolFunction {
  name: string;
  description?: string;
  parameters?: Record<string, unknown>;
}

export interface WireTool {
  type: 'function';
  function: WireToolFunction;
}

export type WireToolChoice =
  | 'auto'
  | 'none'
  | 'required'
  | {type: 'function'; function: {name: string}};

export interface WireToolCall {
  id: string;
  type: 'function';
  function: {name: string; arguments: string};
}

export interface WireToolCallDelta {
  index: number;
  id?: string;
  type?: 'function';
  function?: {name?: string; arguments?: string};
}

export interface ValidatedChat {
  messages: RNLlamaOAICompatibleMessage[];
  nPredict: number;
  stop: string[] | undefined;
  sampling: Partial<CompletionParams>;
  responseFormat: CompletionParams['response_format'] | undefined;
  enableThinking: boolean | undefined;
  stream: boolean;
  includeUsage: boolean;
  tools: WireTool[] | undefined;
  toolChoice: WireToolChoice | undefined;
}

export type ValidatedChatRequest =
  | {ok: true; request: ValidatedChat}
  | {ok: false; error: WireError};

type Json = Record<string, unknown>;

const ROLES = new Set(['system', 'user', 'assistant', 'tool', 'developer']);

const MAX_TOOLS = 128;
const MAX_IMAGES_PER_MESSAGE = 8;
const MAX_IMAGES_TOTAL = 16;
/** Decoded-size cap per image; screenshots are far below this. */
const MAX_IMAGE_BYTES = 12 * 1024 * 1024;

type ContentPart =
  | {type: 'text'; text: string}
  | {type: 'image_url'; image_url: {url: string}};

type MessageContent = string | ContentPart[];

const SAMPLING_FIELDS: [string, keyof CompletionParams][] = [
  ['temperature', 'temperature'],
  ['top_p', 'top_p'],
  ['top_k', 'top_k'],
  ['min_p', 'min_p'],
  ['seed', 'seed'],
  ['frequency_penalty', 'penalty_freq'],
  ['presence_penalty', 'penalty_present'],
  ['repeat_penalty', 'penalty_repeat'],
];

class RequestError extends Error {
  constructor(
    message: string,
    readonly code: 'invalid_request' | 'unsupported_parameter',
  ) {
    super(message);
  }
}

const isObject = (value: unknown): value is Json =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const isPresent = (value: unknown) => value !== undefined && value !== null;

function unsupported(name: string): never {
  throw new RequestError(`${name} is not supported`, 'unsupported_parameter');
}

function invalid(message: string): never {
  throw new RequestError(message, 'invalid_request');
}

function rejectUnsupported(body: Json) {
  if (isPresent(body.n) && body.n !== 1) {
    unsupported('n');
  }
  if (body.logprobs === true) {
    unsupported('logprobs');
  }
}

const DATA_IMAGE = /^data:image\/(jpeg|jpg|png);base64,([A-Za-z0-9+/=\s]+)$/;

/**
 * Only inline base64 JPEG/PNG images are accepted. Remote URLs are never
 * fetched and device paths are never read on a client's word: a LAN client
 * must not be able to make the phone open arbitrary files or URLs.
 */
function imagePartUrl(part: Json): string {
  const raw =
    part.type === 'input_image'
      ? isObject(part.image_url)
        ? part.image_url.url
        : part.image_url
      : isObject(part.image_url)
        ? part.image_url.url
        : undefined;
  if (typeof raw !== 'string') {
    invalid('image parts need an image_url url');
  }
  const match = DATA_IMAGE.exec(raw);
  if (!match) {
    invalid(
      'image_url must be a data:image/jpeg;base64 or data:image/png;base64 URI',
    );
  }
  const base64 = match[2].replace(/\s/g, '');
  if (base64.length % 4 !== 0) {
    invalid('image base64 data is malformed');
  }
  const decodedBytes = (base64.length / 4) * 3;
  if (decodedBytes > MAX_IMAGE_BYTES) {
    invalid('image exceeds the 12MB limit');
  }
  const mime = match[1] === 'jpg' ? 'jpeg' : match[1];
  return `data:image/${mime};base64,${base64}`;
}

interface ParsedContent {
  content: MessageContent;
  imageCount: number;
}

function messageContent(content: unknown, role: string): ParsedContent {
  if (typeof content === 'string') {
    return {content, imageCount: 0};
  }
  if (!Array.isArray(content)) {
    invalid('message content must be a string or an array of parts');
  }
  const parts: ContentPart[] = [];
  let imageCount = 0;
  for (const part of content) {
    if (!isObject(part)) {
      invalid('content parts must be objects');
    }
    if (part.type === 'text') {
      if (typeof part.text !== 'string') {
        invalid('text parts need a string text');
      }
      parts.push({type: 'text', text: part.text});
    } else if (part.type === 'image_url' || part.type === 'input_image') {
      if (role === 'system' || role === 'assistant') {
        invalid(`image parts are not accepted in ${role} messages`);
      }
      imageCount += 1;
      if (imageCount > MAX_IMAGES_PER_MESSAGE) {
        invalid(`a message may carry at most ${MAX_IMAGES_PER_MESSAGE} images`);
      }
      parts.push({type: 'image_url', image_url: {url: imagePartUrl(part)}});
    } else {
      unsupported('non-text content parts');
    }
  }
  if (imageCount === 0) {
    return {
      content: parts
        .map(part => (part.type === 'text' ? part.text : ''))
        .join(''),
      imageCount: 0,
    };
  }
  // Mirror the app's own multimodal shape: a text part first (possibly
  // empty), then the images, so chat templates see a familiar layout.
  const hasText = parts.some(part => part.type === 'text');
  return {
    content: hasText ? parts : [{type: 'text', text: ''}, ...parts],
    imageCount,
  };
}

function toolCallArguments(value: unknown): string {
  if (typeof value === 'string') {
    return value;
  }
  if (value === undefined || value === null) {
    return '{}';
  }
  return JSON.stringify(value);
}

function parseToolCalls(
  value: unknown,
  messageIndex: number,
): WireToolCall[] | undefined {
  if (!isPresent(value)) {
    return undefined;
  }
  if (!Array.isArray(value)) {
    invalid('tool_calls must be an array');
  }
  return value.map((call, index) => {
    if (!isObject(call)) {
      invalid('each tool call must be an object');
    }
    if (isPresent(call.type) && call.type !== 'function') {
      unsupported('non-function tool calls');
    }
    const fn = isObject(call.function) ? call.function : call;
    if (typeof fn.name !== 'string' || fn.name.length === 0) {
      invalid('each tool call needs a function name');
    }
    return {
      id:
        typeof call.id === 'string' && call.id.length > 0
          ? call.id
          : `call_${messageIndex}_${index}`,
      type: 'function',
      function: {
        name: fn.name,
        arguments: toolCallArguments(fn.arguments),
      },
    };
  });
}

function toMessages(messages: unknown): RNLlamaOAICompatibleMessage[] {
  if (!Array.isArray(messages) || messages.length === 0) {
    invalid('messages must be a non-empty array');
  }
  const out: Record<string, unknown>[] = [];
  let totalImages = 0;
  messages.forEach((message, messageIndex) => {
    if (!isObject(message) || !ROLES.has(message.role as string)) {
      invalid('each message needs a role of system, user, assistant or tool');
    }
    const role =
      message.role === 'developer' ? 'system' : (message.role as string);
    const toolCalls =
      role === 'assistant'
        ? parseToolCalls(message.tool_calls, messageIndex)
        : undefined;
    const rawContent =
      !isPresent(message.content) && toolCalls !== undefined
        ? ''
        : message.content;
    const {content, imageCount} = messageContent(rawContent, role);
    totalImages += imageCount;
    if (totalImages > MAX_IMAGES_TOTAL) {
      invalid(`a request may carry at most ${MAX_IMAGES_TOTAL} images`);
    }
    if (role === 'tool') {
      if (
        typeof message.tool_call_id !== 'string' ||
        message.tool_call_id.length === 0
      ) {
        invalid('tool messages need a tool_call_id');
      }
      if (Array.isArray(content)) {
        // Chat templates render tool content as text; carry the images in a
        // user message right behind the tool result, where templates and
        // multimodal encoders pick them up.
        const text = content
          .map(part => (part.type === 'text' ? part.text : ''))
          .join('');
        out.push({
          role,
          tool_call_id: message.tool_call_id,
          content: text,
        });
        out.push({role: 'user', content});
      } else {
        out.push({
          role,
          tool_call_id: message.tool_call_id,
          content,
        });
      }
      return;
    }
    out.push({
      role,
      content,
      ...(toolCalls !== undefined ? {tool_calls: toolCalls} : {}),
      ...(role === 'assistant' && typeof message.reasoning_content === 'string'
        ? {reasoning_content: message.reasoning_content}
        : {}),
    });
  });
  return out as unknown as RNLlamaOAICompatibleMessage[];
}

function parseTools(body: Json): WireTool[] | undefined {
  if (!isPresent(body.tools)) {
    return undefined;
  }
  if (!Array.isArray(body.tools)) {
    invalid('tools must be an array');
  }
  if (body.tools.length === 0) {
    return undefined;
  }
  if (body.tools.length > MAX_TOOLS) {
    invalid(`at most ${MAX_TOOLS} tools are accepted`);
  }
  return body.tools.map(tool => {
    if (!isObject(tool)) {
      invalid('each tool must be an object');
    }
    if (isPresent(tool.type) && tool.type !== 'function') {
      unsupported('non-function tools');
    }
    const fn = isObject(tool.function) ? tool.function : tool;
    if (typeof fn.name !== 'string' || fn.name.length === 0) {
      invalid('each tool needs a function name');
    }
    if (fn.name.length > 128) {
      invalid('tool names are limited to 128 characters');
    }
    if (isPresent(fn.description) && typeof fn.description !== 'string') {
      invalid('tool descriptions must be strings');
    }
    if (isPresent(fn.parameters) && !isObject(fn.parameters)) {
      invalid('tool parameters must be a JSON schema object');
    }
    return {
      type: 'function',
      function: {
        name: fn.name,
        ...(typeof fn.description === 'string'
          ? {description: fn.description}
          : {}),
        parameters: isObject(fn.parameters)
          ? fn.parameters
          : {type: 'object', properties: {}},
      },
    };
  });
}

function parseToolChoice(
  body: Json,
  tools: WireTool[] | undefined,
): WireToolChoice | undefined {
  const choice = body.tool_choice;
  if (!isPresent(choice)) {
    return tools ? 'auto' : undefined;
  }
  if (choice === 'auto' || choice === 'none' || choice === 'required') {
    return choice;
  }
  if (isObject(choice)) {
    if (isPresent(choice.type) && choice.type !== 'function') {
      unsupported('non-function tool_choice');
    }
    const fn = isObject(choice.function) ? choice.function : choice;
    if (typeof fn.name !== 'string' || fn.name.length === 0) {
      invalid('a named tool_choice needs a function name');
    }
    if (tools && !tools.some(tool => tool.function.name === fn.name)) {
      invalid(`tool_choice names an undeclared tool: ${fn.name}`);
    }
    return {type: 'function', function: {name: fn.name}};
  }
  invalid('tool_choice must be auto, none, required or a named function');
}

function finiteOrAbsent(body: Json, name: string): number | undefined {
  const value = body[name];
  if (!isPresent(value)) {
    return undefined;
  }
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    invalid(`${name} must be a number`);
  }
  return value;
}

function maxTokens(body: Json): number {
  const requested =
    finiteOrAbsent(body, 'max_completion_tokens') ??
    finiteOrAbsent(body, 'max_tokens');
  if (requested === undefined || requested <= 0) {
    return DEFAULT_MAX_TOKENS;
  }
  return Math.min(MAX_TOKENS_LIMIT, Math.max(1, Math.floor(requested)));
}

function clientStop(stop: unknown): string[] | undefined {
  if (!isPresent(stop)) {
    return undefined;
  }
  const requested = typeof stop === 'string' ? [stop] : stop;
  if (
    !Array.isArray(requested) ||
    requested.some(word => typeof word !== 'string')
  ) {
    invalid('stop must be a string or an array of strings');
  }
  return requested as string[];
}

function sampling(body: Json): Partial<CompletionParams> {
  const fields: Json = {};
  for (const [name, key] of SAMPLING_FIELDS) {
    const value = finiteOrAbsent(body, name);
    if (value !== undefined) {
      fields[key] = value;
    }
  }
  return fields as Partial<CompletionParams>;
}

function requestedThinking(body: Json): boolean | undefined {
  const kwargs = body.chat_template_kwargs;
  if (isObject(kwargs) && typeof kwargs.enable_thinking === 'boolean') {
    return kwargs.enable_thinking;
  }
  return undefined;
}

/**
 * Checks an OpenAI chat-completion body without reading any app state. Fields
 * the server cannot honour are rejected, not dropped, so a client never
 * mistakes an ignored tool or image for a model that declined it.
 */
export function validateChatRequest(body: unknown): ValidatedChatRequest {
  try {
    if (!isObject(body)) {
      invalid('request body must be a JSON object');
    }
    rejectUnsupported(body);
    const tools = parseTools(body);
    const streamOptions = body.stream_options;
    return {
      ok: true,
      request: {
        messages: toMessages(body.messages),
        nPredict: maxTokens(body),
        stop: clientStop(body.stop),
        sampling: sampling(body),
        responseFormat: isObject(body.response_format)
          ? (body.response_format as CompletionParams['response_format'])
          : undefined,
        enableThinking: requestedThinking(body),
        stream: body.stream === true,
        includeUsage:
          isObject(streamOptions) && streamOptions.include_usage === true,
        tools,
        toolChoice: parseToolChoice(body, tools),
      },
    };
  } catch (error) {
    if (error instanceof RequestError) {
      return {
        ok: false,
        error: {
          status: 400,
          message: error.message,
          type: 'invalid_request_error',
          code: error.code,
        },
      };
    }
    throw error;
  }
}

export function buildChatParams(
  chat: ValidatedChat,
  base: CompletionParams,
  stopWords: string[] = [],
): ApiCompletionParams {
  const params: CompletionParams = {
    ...base,
    messages: chat.messages,
    n_predict: chat.nPredict,
    stop: chat.stop ? [...new Set([...stopWords, ...chat.stop])] : stopWords,
    ...chat.sampling,
  };
  if (chat.responseFormat) {
    params.response_format = chat.responseFormat;
  }
  if (chat.tools && chat.toolChoice !== 'none') {
    // llama.cpp's tool_choice parser only takes auto/none/required, so a
    // named choice is honoured by offering only that tool and requiring one.
    const namedChoice =
      typeof chat.toolChoice === 'object' ? chat.toolChoice : undefined;
    params.tools = (
      namedChoice
        ? chat.tools.filter(
            tool => tool.function.name === namedChoice.function.name,
          )
        : chat.tools
    ) as CompletionParams['tools'];
  }
  if (chat.toolChoice !== undefined) {
    params.tool_choice = (
      typeof chat.toolChoice === 'object' ? 'required' : chat.toolChoice
    ) as CompletionParams['tool_choice'];
  }
  const enableThinking = chat.enableThinking ?? base.enable_thinking;

  const apiParams = toApiCompletionParams(params);
  apiParams.reasoning_format = 'auto';
  if (enableThinking !== undefined) {
    apiParams.enable_thinking = enableThinking;
    apiParams.chat_template_kwargs = {
      ...apiParams.chat_template_kwargs,
      enable_thinking: enableThinking,
    };
  }
  return apiParams;
}

export interface CompletionIds {
  id: string;
  /** Unix seconds at request start. */
  created: number;
  model: string;
}

export function newCompletionIds(
  model: string,
  now: number = Date.now(),
): CompletionIds {
  const random = Math.random().toString(36).slice(2, 14);
  return {id: `chatcmpl-${random}`, created: Math.floor(now / 1000), model};
}

/** Engine tool calls in OpenAI wire shape; nameless partials are dropped. */
export function toWireToolCalls(
  toolCalls: CompletionResult['tool_calls'],
): WireToolCall[] {
  if (!toolCalls) {
    return [];
  }
  const out: WireToolCall[] = [];
  toolCalls.forEach((call, index) => {
    const name = call.function?.name ?? '';
    if (!name) {
      return;
    }
    out.push({
      id: call.id ? String(call.id) : `call_${index}`,
      type: 'function',
      function: {
        name,
        arguments: toolCallArguments(call.function?.arguments),
      },
    });
  });
  return out;
}

export function finishReason(
  result: CompletionResult,
): 'length' | 'stop' | 'tool_calls' {
  if (toWireToolCalls(result.tool_calls).length > 0) {
    return 'tool_calls';
  }
  return result.stopped_limit || result.context_full ? 'length' : 'stop';
}

export function usageOf(result: CompletionResult) {
  const promptTokens = result.tokens_evaluated ?? 0;
  const completionTokens = result.tokens_predicted ?? 0;
  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
  };
}

export function toCompletion(result: CompletionResult, ids: CompletionIds) {
  const toolCalls = toWireToolCalls(result.tool_calls);
  return {
    id: ids.id,
    object: 'chat.completion',
    created: ids.created,
    model: ids.model,
    choices: [
      {
        index: 0,
        message: {
          role: 'assistant',
          content:
            toolCalls.length > 0
              ? (result.content ?? '')
              : (result.content ?? result.text),
          ...(toolCalls.length > 0 ? {tool_calls: toolCalls} : {}),
          ...(result.reasoning_content
            ? {reasoning_content: result.reasoning_content}
            : {}),
        },
        finish_reason: finishReason(result),
      },
    ],
    usage: usageOf(result),
  };
}

export interface ChunkDelta {
  role?: 'assistant';
  content?: string;
  reasoning_content?: string;
  tool_calls?: WireToolCallDelta[];
}

/**
 * Turns cumulative engine tool-call snapshots into OpenAI streaming deltas:
 * the first sighting of an index carries id, type and name, later sightings
 * carry only the arguments suffix not yet sent.
 */
export function createToolCallDiffer() {
  const sent = new Map<number, {id: string; name: string; argsSent: string}>();
  return (toolCalls: CompletionResult['tool_calls']): WireToolCallDelta[] => {
    const deltas: WireToolCallDelta[] = [];
    toWireToolCalls(toolCalls).forEach((call, index) => {
      const prior = sent.get(index);
      if (!prior) {
        sent.set(index, {
          id: call.id,
          name: call.function.name,
          argsSent: call.function.arguments,
        });
        deltas.push({
          index,
          id: call.id,
          type: 'function',
          function: {
            name: call.function.name,
            arguments: call.function.arguments,
          },
        });
        return;
      }
      const args = call.function.arguments;
      const suffix = args.startsWith(prior.argsSent)
        ? args.slice(prior.argsSent.length)
        : '';
      if (suffix) {
        prior.argsSent = args;
        deltas.push({index, function: {arguments: suffix}});
      }
    });
    return deltas;
  };
}

export function toChunk(delta: ChunkDelta, ids: CompletionIds) {
  return {
    id: ids.id,
    object: 'chat.completion.chunk',
    created: ids.created,
    model: ids.model,
    choices: [{index: 0, delta, finish_reason: null}],
  };
}

export function toFinalChunk(
  result: CompletionResult,
  ids: CompletionIds,
  includeUsage: boolean,
) {
  return {
    id: ids.id,
    object: 'chat.completion.chunk',
    created: ids.created,
    model: ids.model,
    choices: [{index: 0, delta: {}, finish_reason: finishReason(result)}],
    ...(includeUsage ? {usage: usageOf(result)} : {}),
  };
}

export function errorBody(error: Omit<WireError, 'status'>) {
  return {
    error: {message: error.message, type: error.type, code: error.code},
  };
}
