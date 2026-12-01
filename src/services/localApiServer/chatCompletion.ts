import {toJS} from 'mobx';
import * as RNFS from '@dr.pogodin/react-native-fs';

import {LocalCompletionEngine} from '../../api/completionEngines';
import {
  chatSessionStore,
  defaultCompletionSettings,
  modelStore,
} from '../../store';
import type {GenerationLease} from '../../store/generationLease';
import type {
  CompletionParams,
  CompletionStreamData,
} from '../../utils/completionTypes';
import {stopQuietly} from '../../utils/stopQuietly';

import {
  ResponseSink,
  SSE_DONE,
  writeError,
  writeJson,
  writeSseData,
  writeSseHead,
} from './http';
import {
  buildChatParams,
  ChunkDelta,
  CompletionIds,
  createToolCallDiffer,
  errorBody,
  newCompletionIds,
  toChunk,
  toCompletion,
  toFinalChunk,
  validateChatRequest,
  WireError,
} from './wire';

export interface ResponseChannel extends ResponseSink {
  readonly closed: boolean;
  /** Returns the unsubscribe. */
  onClose(listener: () => void): () => void;
}

const NO_MODEL: WireError = {
  status: 503,
  message: 'No local model is loaded in PocketPal',
  type: 'server_error',
  code: 'no_model',
};

const ABORTED: WireError = {
  status: 503,
  message: 'Generation was stopped before it finished',
  type: 'server_error',
  code: 'generation_aborted',
};

const internalError = (error: unknown): WireError => ({
  status: 500,
  message: error instanceof Error ? error.message : 'Generation failed',
  type: 'server_error',
  code: 'internal_error',
});

const BAD_IMAGE: WireError = {
  status: 400,
  message: 'image data could not be decoded',
  type: 'invalid_request_error',
  code: 'invalid_request',
};

const DATA_IMAGE = /^data:image\/(jpeg|png);base64,(.+)$/;

interface MaterializedImages {
  params: CompletionParams;
  cleanup: () => Promise<void>;
}

/**
 * llama.rn reads multimodal images from device paths, the way the app's own
 * chat sends picked photos. Inline data URIs from API clients are decoded
 * to cache files for the duration of one completion, then removed.
 */
async function materializeImages(
  params: CompletionParams,
): Promise<MaterializedImages> {
  const messages = (params.messages ?? []) as unknown as Record<
    string,
    unknown
  >[];
  const hasImages = messages.some(
    message =>
      Array.isArray(message.content) &&
      message.content.some(
        part =>
          typeof part === 'object' &&
          part !== null &&
          (part as Record<string, unknown>).type === 'image_url',
      ),
  );
  if (!hasImages) {
    return {params, cleanup: async () => {}};
  }
  const dir = `${RNFS.CachesDirectoryPath}/local-api-images`;
  await RNFS.mkdir(dir);
  const written: string[] = [];
  const stamp = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  let counter = 0;
  const rewritten: Record<string, unknown>[] = [];
  try {
    for (const message of messages) {
      if (!Array.isArray(message.content)) {
        rewritten.push(message);
        continue;
      }
      const parts: unknown[] = [];
      for (const part of message.content as Record<string, unknown>[]) {
        if (part.type !== 'image_url') {
          parts.push(part);
          continue;
        }
        const url = (part.image_url as {url?: unknown} | undefined)?.url;
        const match = typeof url === 'string' ? DATA_IMAGE.exec(url) : null;
        if (!match) {
          throw new Error('undecodable image part');
        }
        const path = `${dir}/${stamp}-${counter}.${match[1] === 'png' ? 'png' : 'jpg'}`;
        counter += 1;
        await RNFS.writeFile(path, match[2], 'base64');
        written.push(path);
        parts.push({type: 'image_url', image_url: {url: path}});
      }
      rewritten.push({...message, content: parts});
    }
  } catch (error) {
    await Promise.all(written.map(path => RNFS.unlink(path).catch(() => {})));
    throw error;
  }
  return {
    params: {
      ...params,
      messages: rewritten as unknown as CompletionParams['messages'],
    },
    cleanup: async () => {
      await Promise.all(written.map(path => RNFS.unlink(path).catch(() => {})));
    },
  };
}

/** The global user layer of the chat settings, without tools. */
export function serverBaseParams(): CompletionParams {
  const base: CompletionParams = {
    ...defaultCompletionSettings,
    ...toJS(chatSessionStore.newChatCompletionSettings),
  };
  delete base.tools;
  delete base.tool_choice;
  return base;
}

interface Run {
  lease: GenerationLease;
  params: CompletionParams;
  ids: CompletionIds;
  channel: ResponseChannel;
}

async function completeOnce({lease, params, ids, channel}: Run) {
  try {
    const result = await lease.engine.completion(params);
    if (lease.signal.aborted) {
      writeError(channel, ABORTED.status, ABORTED);
      return;
    }
    writeJson(channel, 200, toCompletion(result, ids));
  } catch (error) {
    const failure = lease.signal.aborted ? ABORTED : internalError(error);
    writeError(channel, failure.status, failure);
  }
}

async function completeStreaming(
  {lease, params, ids, channel}: Run,
  includeUsage: boolean,
) {
  let headSent = false;
  let roleSent = false;
  const send = (data: unknown) => {
    if (!headSent) {
      writeSseHead(channel);
      headSent = true;
    }
    writeSseData(channel, data);
  };
  const sent = {content: '', reasoning_content: ''};
  const diffToolCalls = createToolCallDiffer();
  const unsent = (field: keyof typeof sent, text: string | undefined) =>
    text?.startsWith(sent[field]) ? text.slice(sent[field].length) : '';
  const sendDeltas = (snapshot: CompletionStreamData) => {
    const content = unsent('content', snapshot.content);
    const reasoning = unsent('reasoning_content', snapshot.reasoning_content);
    const toolCalls = diffToolCalls(snapshot.tool_calls);
    if (!content && !reasoning && toolCalls.length === 0) {
      return;
    }
    const delta: ChunkDelta = roleSent ? {} : {role: 'assistant'};
    if (content) {
      delta.content = content;
      sent.content += content;
    }
    if (reasoning) {
      delta.reasoning_content = reasoning;
      sent.reasoning_content += reasoning;
    }
    if (toolCalls.length > 0) {
      delta.tool_calls = toolCalls;
    }
    roleSent = true;
    send(toChunk(delta, ids));
  };
  const onChunk = (data: CompletionStreamData) => {
    if (!lease.signal.aborted) {
      sendDeltas(data);
    }
  };

  let failure: WireError;
  try {
    const result = await lease.engine.completion(params, onChunk);
    if (!lease.signal.aborted) {
      sendDeltas(result);
      send(toFinalChunk(result, ids, includeUsage));
      writeSseData(channel, SSE_DONE);
      return;
    }
    failure = ABORTED;
  } catch (error) {
    failure = lease.signal.aborted ? ABORTED : internalError(error);
  }
  if (headSent) {
    writeSseData(channel, errorBody(failure));
  } else {
    writeError(channel, failure.status, failure);
  }
}

/**
 * Serves one validated chat request on the generation lease. Every path that
 * is granted a lease ends it, last, once the completion has settled.
 */
export async function serveChatCompletion(
  body: unknown,
  channel: ResponseChannel,
): Promise<void> {
  const startedAt = Date.now();
  const validated = validateChatRequest(body);
  if (!validated.ok) {
    writeError(channel, validated.error.status, validated.error);
    return;
  }
  const request = validated.request;

  const lease = await modelStore.acquireGeneration();
  if (!lease) {
    writeError(channel, NO_MODEL.status, NO_MODEL);
    return;
  }
  if (channel.closed) {
    lease.end();
    return;
  }
  if (lease.signal.aborted) {
    lease.end();
    writeError(channel, ABORTED.status, ABORTED);
    return;
  }
  if (!(lease.engine instanceof LocalCompletionEngine)) {
    lease.end();
    writeError(channel, NO_MODEL.status, NO_MODEL);
    return;
  }

  let materialized: MaterializedImages;
  try {
    materialized = await materializeImages(
      buildChatParams(
        request,
        serverBaseParams(),
        toJS(modelStore.activeModel?.stopWords) ?? [],
      ),
    );
  } catch {
    lease.end();
    writeError(channel, BAD_IMAGE.status, BAD_IMAGE);
    return;
  }

  const run: Run = {
    lease,
    params: materialized.params,
    ids: newCompletionIds(modelStore.activeModelId ?? 'local', startedAt),
    channel,
  };
  const onAbort = () => stopQuietly(() => lease.engine.stopCompletion());
  lease.signal.addEventListener('abort', onAbort, {once: true});
  const unsubscribeClose = channel.onClose(() => lease.abort());
  try {
    if (request.stream) {
      await completeStreaming(run, request.includeUsage);
    } else {
      await completeOnce(run);
    }
  } finally {
    unsubscribeClose();
    lease.signal.removeEventListener('abort', onAbort);
    await materialized.cleanup();
    lease.end();
  }
}
