/* eslint-disable @typescript-eslint/no-require-imports -- Initialize browser globals before UI modules. */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, it, mock } from 'node:test';
import React, { act } from 'react';
import axios, { AxiosError } from 'axios';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';
import type { Locale } from '@/types/common';

const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost' });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  localStorage: dom.window.localStorage,
  sessionStorage: dom.window.sessionStorage,
  IS_REACT_ACT_ENVIRONMENT: true,
});
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: dom.window.navigator });

let responseHeaders: Record<string, string>;
let detail: string;
let responseStatus: number;
let responseBody: Blob | undefined;
axios.defaults.adapter = async (config) => {
  throw new AxiosError(
    `Request failed with status code ${responseStatus}`,
    'ERR_BAD_RESPONSE',
    config,
    undefined,
    {
      config,
      data: responseBody ?? { detail },
      status: responseStatus,
      statusText: 'Too Many Requests',
      headers: responseHeaders,
    }
  );
};
let navigations: string[];
const router = { replace: (url: string) => navigations.push(url) };
require('next/navigation');
require.cache[require.resolve('next/navigation')]!.exports = { useRouter: () => router };
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
const { toast } = require('sonner') as typeof import('sonner');
const { I18nProvider } =
  require('@/contexts/i18n-context') as typeof import('@/contexts/i18n-context');
const RequestProvider = require('@/contexts/request-context')
  .default as typeof import('@/contexts/request-context').default;
const request = require('./request').default as typeof import('./request').default;
let notifications: { message: unknown; options: unknown }[];
let root: Root;
let host: HTMLDivElement;

beforeEach(() => {
  responseHeaders = { 'x-xinference-error-code': 'ip_banned', 'retry-after': '120' };
  detail = 'Too many failed attempts. IP temporarily banned.';
  responseStatus = 429;
  responseBody = undefined;
  notifications = [];
  navigations = [];
  localStorage.clear();
  sessionStorage.clear();
  mock.method(toast, 'error', (message: unknown, options: unknown) => {
    notifications.push({ message, options });
    return 'test-toast';
  });
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  mock.restoreAll();
});

async function render(locale: Locale = 'zh') {
  localStorage.setItem('app_locale', locale);
  await act(async () => {
    root.render(
      <I18nProvider initialLocale={locale}>
        <RequestProvider>app</RequestProvider>
      </I18nProvider>
    );
  });
}

it('explains an IP ban in Chinese with recovery steps and remaining time', async () => {
  await render();
  await assert.rejects(request.get('/v1/models'));
  assert.equal(notifications.length, 1);
  assert.match(String(notifications[0].message), /IP.*临时封禁/);
  assert.match(String(notifications[0].message), /系统管理 → 安全设置/);
  assert.match(String(notifications[0].message), /120 秒/);
  assert.deepEqual(notifications[0].options, { id: 'auth-ban-ip' });
  assert.deepEqual(navigations, []);
});

it('distinguishes a key ban from an IP ban', async () => {
  await render();
  responseHeaders['x-xinference-error-code'] = 'key_banned';
  detail = 'Too many failed attempts for this key.';
  await assert.rejects(request.get('/v1/models'));
  assert.match(String(notifications[0].message), /API Key 在此 IP 下被临时封禁/);
  assert.deepEqual(notifications[0].options, { id: 'auth-ban-key' });
});

it('keeps an unrelated model rate limit as a regular 429 error', async () => {
  await render();
  responseHeaders = {};
  detail = 'Rate limit reached for the model';
  await assert.rejects(request.get('/v1/models'));
  assert.equal(notifications[0].message, 'Server error: 429 - Rate limit reached for the model');
});

it('recognizes legacy ban messages without inventing a remaining time', async () => {
  await render();
  responseHeaders = {};
  await assert.rejects(request.get('/v1/models'));
  assert.match(String(notifications[0].message), /临时封禁/);
  assert.doesNotMatch(String(notifications[0].message), /秒后/);
});

it('honors suppressed and request-specific error handling', async () => {
  await render();
  await assert.rejects(request.get('/v1/models', { suppressGlobalError: true }));
  assert.equal(notifications.length, 0);
  await assert.rejects(request.get('/v1/models', { errorMessages: { 429: 'Custom message' } }));
  assert.equal(notifications[0].message, 'Server error: 429 - Custom message');
});

it('displays the backend detail from a speech request with a JSON blob error', async () => {
  await render();
  responseStatus = 400;
  responseHeaders = {};
  responseBody = new Blob([JSON.stringify({ detail: 'Voice sample is required' })], {
    type: 'application/json; charset=utf-8',
  });

  await assert.rejects(request.post('/v1/audio/speech', {}, { responseType: 'blob' }), AxiosError);
  assert.equal(notifications[0].message, 'Server error: 400 - Voice sample is required');
});

it('keeps legacy ban notifications for JSON blob errors', async () => {
  await render();
  responseHeaders = {};
  responseBody = new Blob([JSON.stringify({ detail })], { type: 'application/json' });

  await assert.rejects(request.get('/v1/models', { responseType: 'blob' }), AxiosError);
  assert.match(String(notifications[0].message), /临时封禁/);
  assert.deepEqual(notifications[0].options, { id: 'auth-ban-ip' });
});

it('preserves the original HTTP error when the JSON blob is malformed', async () => {
  await render();
  responseStatus = 400;
  responseHeaders = {};
  responseBody = new Blob(['{broken'], { type: 'application/json' });

  await assert.rejects(request.post('/v1/audio/speech', {}, { responseType: 'blob' }), AxiosError);
  assert.equal(notifications[0].message, 'Server error: 400 - Request failed with status code 400');
});

for (const [locale, expected] of [
  ['en', /temporarily blocked/],
  ['zh-TW', /暫時封鎖/],
  ['ja', /一時的にブロック/],
  ['ko', /일시적으로 차단/],
] as const) {
  it(`uses the selected ${locale} locale`, async () => {
    await render(locale);
    await assert.rejects(request.get('/v1/models'));
    assert.match(String(notifications[0].message), expected);
    assert.match(String(notifications[0].message), /120/);
  });
}
