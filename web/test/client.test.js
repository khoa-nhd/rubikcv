import { describe, it, expect } from 'vitest';
import { Overlay, routeEvent } from '../src/client.js';

function fakes() {
  const calls = [];
  const rec = (name) => (...args) => calls.push([name, ...args]);
  return {
    calls,
    targets: {
      animator: { setState: rec('setState'), setTarget: rec('setTarget'), commit: rec('commit') },
      pose: { setTarget: (q) => calls.push(['pose', q.toArray().map((v) => +v.toFixed(6))]) },
      overlay: { clearMoves: rec('clearMoves'), addMove: rec('addMove'), setStatus: rec('setStatus') },
    },
  };
}

describe('routeEvent', () => {
  it('routes each protocol event', () => {
    const { calls, targets } = fakes();
    const ev = [
      { type: 'hello', version: 1 },
      { type: 'state', facelets: 'S', reason: 'reset' },
      { type: 'state', facelets: 'T', reason: 'resync' },
      { type: 'pose', q: [1, 0, 0, 0], t: [0, 0, 10], tracking: true, ts: 0 },
      { type: 'pose', q: [0, 1, 0, 0], t: [0, 0, 10], tracking: false, ts: 0 },
      { type: 'turn', face: 'R', angle: 12.5 },
      { type: 'turn', face: null, angle: 0 },
      { type: 'move', move: "R'", ts: 1 },
      { type: 'status', mode: 'scan', message: 'm', faces_done: ['U'] },
    ];
    for (const e of ev) routeEvent(e, targets);
    expect(calls).toEqual([
      ['setState', 'S', 'reset'],
      ['clearMoves'],
      ['setState', 'T', 'resync'],
      ['pose', [1, 0, 0, 0]], // identity cube rotation -> C (180 deg about x), Three order x,y,z,w
      ['setTarget', 'R', 12.5],
      ['setTarget', null, 0],
      ['commit', "R'"],
      ['addMove', "R'"],
      ['setStatus', 'scan', 'm', ['U']],
    ]);
  });
});

function fakeRoot() {
  const els = {};
  const el = () => ({ textContent: '', dataset: {}, disabled: false, addEventListener() {} });
  return { els, querySelector: (sel) => (els[sel] ??= el()) };
}

describe('Overlay', () => {
  it('shows demo while offline and an unknown mode once connected until a status arrives', () => {
    const root = fakeRoot();
    const ov = new Overlay(root, { onScan() {}, onReset() {}, onResetView() {} });
    expect(root.els['[data-mode]'].textContent).toBe('demo');
    ov.setConnected(true);
    expect(root.els['[data-mode]'].textContent).toBe('—');
    expect(root.els['[data-scan]'].disabled).toBe(false);
    ov.setStatus('track', 'cube found', []);
    expect(root.els['[data-mode]'].textContent).toBe('track');
  });
});
