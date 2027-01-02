/* eslint-disable @typescript-eslint/no-require-imports */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, test } from 'node:test';
import React, { act, useState } from 'react';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';
import type { IdleSleepFormState } from './idle-sleep-config';

const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost' });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  Element: dom.window.Element,
  HTMLElement: dom.window.HTMLElement,
  HTMLInputElement: dom.window.HTMLInputElement,
  Node: dom.window.Node,
  Event: dom.window.Event,
  IS_REACT_ACT_ENVIRONMENT: true,
});
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: dom.window.navigator });

const i18nModule = require('@/contexts/i18n-context') as typeof import('@/contexts/i18n-context');
require.cache[require.resolve('@/contexts/i18n-context')]!.exports = {
  ...i18nModule,
  useI18n: () => ({ t: (key: string) => key }),
};

const idleSleepMod = require('./idle-sleep-config') as typeof import('./idle-sleep-config');
const IdleSleepConfig = idleSleepMod.default;
const { buildIdleSleepPayload, DEFAULT_IDLE_SLEEP_STATE, validateIdleSleepState } = idleSleepMod;
const { ModelStatusBadge } = require('@/components/pages/running-model/model-status-badge') as typeof import('@/components/pages/running-model/model-status-badge');
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');

let root: Root;
let container: HTMLDivElement;

beforeEach(() => {
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
});

test('idle sleep payload defaults to disabled and converts 15m/30m to seconds when enabled', () => {
  assert.equal(DEFAULT_IDLE_SLEEP_STATE.enabled, false);
  assert.equal(DEFAULT_IDLE_SLEEP_STATE.idleUnloadMinutes, 15);
  assert.equal(DEFAULT_IDLE_SLEEP_STATE.idleExitMinutes, 30);
  assert.equal(buildIdleSleepPayload(DEFAULT_IDLE_SLEEP_STATE), undefined);

  const enabled: IdleSleepFormState = { ...DEFAULT_IDLE_SLEEP_STATE, enabled: true };
  assert.equal(validateIdleSleepState(enabled), null);
  assert.deepEqual(buildIdleSleepPayload(enabled), {
    enabled: true,
    idle_unload_seconds: 900,
    idle_exit_seconds: 1800,
    restore_on_demand: true,
  });

  assert.equal(
    validateIdleSleepState({
      enabled: true,
      idleUnloadMinutes: 20,
      idleExitMinutes: 10,
      restoreOnDemand: false,
    }),
    'launchModel.idleSleep.exitBeforeUnload'
  );
});

test('IdleSleepConfig reveals timeout inputs when enabled and ModelStatusBadge renders WARM/COLD', async () => {
  function Harness() {
    const [state, setState] = useState<IdleSleepFormState>(DEFAULT_IDLE_SLEEP_STATE);
    return (
      <>
        <IdleSleepConfig value={state} onChange={setState} />
        <ModelStatusBadge status="WARM" />
        <ModelStatusBadge status="COLD" />
      </>
    );
  }

  await act(async () => root.render(<Harness />));
  assert.equal(container.querySelectorAll('input[type="number"]').length, 0);
  assert.ok(container.textContent?.includes('runningModels.statuses.WARM'));
  assert.ok(container.textContent?.includes('runningModels.statuses.COLD'));

  const toggle = container.querySelector('button[role="switch"]') as HTMLButtonElement;
  assert.ok(toggle);
  await act(async () => {
    toggle.click();
  });
  const inputs = container.querySelectorAll('input[type="number"]');
  assert.equal(inputs.length, 2);
  assert.equal((inputs[0] as HTMLInputElement).value, '15');
  assert.equal((inputs[1] as HTMLInputElement).value, '30');
});
