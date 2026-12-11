import { describe, it, expect, vi } from 'vitest';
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
      ['addMove', "R'", false],
      ['setStatus', 'scan', 'm', ['U']],
    ]);
  });
});

// a minimal DOM element: the test environment is node, without a document
function fakeEl() {
  return {
    textContent: '', className: '', dataset: {}, disabled: false, children: [],
    addEventListener() {},
    replaceChildren(...kids) {
      this.children = kids;
      this.textContent = kids.map((k) => k.textContent).join('');
    },
    ownerDocument: { createElement: () => fakeEl() },
  };
}

function fakeRoot() {
  const els = {};
  return { els, querySelector: (sel) => (els[sel] ??= fakeEl()) };
}

describe('doubtful moves', () => {
  it('routeEvent move with doubtful tints the move', () => {
    const { calls, targets } = fakes();
    routeEvent({ type: 'move', move: 'U', ts: 1, doubtful: true }, targets);
    expect(calls).toEqual([['commit', 'U'], ['addMove', 'U', true]]);

    const root = fakeRoot();
    const ov = new Overlay(root, { onScan() {}, onReset() {}, onResetView() {} });
    const t = { animator: { commit() {} }, overlay: ov };
    routeEvent({ type: 'move', move: 'R', ts: 1 }, t);
    routeEvent({ type: 'move', move: 'U', ts: 2, doubtful: true }, t);
    const kids = root.els['[data-moves]'].children;
    expect(kids.map((k) => k.textContent)).toEqual(['R', 'U']);
    expect(kids.map((k) => k.className)).toEqual(['', 'doubtful']);
    ov.clearMoves();
    expect(root.els['[data-moves]'].children).toEqual([]);
  });
});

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

describe('framing hints', () => {
  it('a hint after a track status leaves the mode alone and clears itself', () => {
    vi.useFakeTimers();
    const root = fakeRoot();
    const ov = new Overlay(root, { onScan() {}, onReset() {}, onResetView() {} });
    const t = { animator: {}, overlay: ov };
    routeEvent({ type: 'status', mode: 'track', message: 'tracking the cube', faces_done: [] }, t);
    routeEvent({ type: 'status', mode: 'hint', message: 'more light', faces_done: [] }, t);
    expect(root.els['[data-mode]'].textContent).toBe('track');
    expect(root.els['[data-mode]'].dataset.mode).toBe('track');
    expect(root.els['[data-message]'].textContent).toBe('tracking the cube');
    expect(root.els['[data-hint]'].textContent).toBe('more light');
    vi.advanceTimersByTime(5001);
    expect(root.els['[data-hint]'].textContent).toBe('');
    vi.useRealTimers();
  });
});
