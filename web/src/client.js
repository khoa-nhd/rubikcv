// Live link to the Python backend (spec "Giao thức sự kiện") plus the status overlay.
// EventClient reconnects every second; routeEvent sends each event to the animator, the pose
// smoother and the overlay; Overlay is a small DOM panel (index.html #overlay).
import { cvPoseToThree } from './convert.js';

export const RECONNECT_MS = 1000;
export const MAX_MOVES_SHOWN = 10;

export class EventClient {
  /** onEvent(ev) for every parsed message; onConnection(bool) on connect/disconnect. */
  constructor(url, { onEvent, onConnection }) {
    this.url = url;
    this.onEvent = onEvent;
    this.onConnection = onConnection;
    this.ws = null;
    this.connected = false;
  }

  connect() {
    const ws = new WebSocket(this.url);
    this.ws = ws;
    ws.onopen = () => {
      this.connected = true;
      this.onConnection(true);
    };
    ws.onmessage = (msg) => {
      let ev;
      try {
        ev = JSON.parse(msg.data);
      } catch {
        return;
      }
      this.onEvent(ev);
    };
    ws.onclose = () => {
      if (this.connected) this.onConnection(false);
      this.connected = false;
      setTimeout(() => this.connect(), RECONNECT_MS);
    };
    // errors are always followed by close, which schedules the retry
    ws.onerror = () => {};
  }

  send(cmd) {
    if (this.connected) this.ws.send(JSON.stringify({ cmd }));
  }
}

/** Dispatch one backend event. targets: {animator, pose, overlay}. */
export function routeEvent(ev, { animator, pose, overlay }) {
  switch (ev.type) {
    case 'state':
      animator.setState(ev.facelets, ev.reason);
      if (ev.reason === 'reset') overlay.clearMoves();
      break;
    case 'pose':
      if (ev.tracking) pose.setTarget(cvPoseToThree(ev.q, ev.t).quaternion); // else hold the last pose
      break;
    case 'turn':
      animator.setTarget(ev.face ?? null, ev.angle ?? 0);
      break;
    case 'move':
      animator.commit(ev.move);
      overlay.addMove(ev.move, ev.doubtful === true);
      break;
    case 'status':
      if (ev.mode === 'hint') overlay.showHint(ev.message); // framing advice: not a mode
      else overlay.setStatus(ev.mode, ev.message, ev.faces_done ?? []);
      break;
    default: // hello and unknown types
      break;
  }
}

const HINT_MS = 5000;

export class Overlay {
  /** root: the #overlay element; handlers: {onScan, onReset, onResetView}. */
  constructor(root, { onScan, onReset, onResetView }) {
    this.el = {
      conn: root.querySelector('[data-conn]'),
      mode: root.querySelector('[data-mode]'),
      message: root.querySelector('[data-message]'),
      faces: root.querySelector('[data-faces]'),
      hint: root.querySelector('[data-hint]'),
      moves: root.querySelector('[data-moves]'),
      scan: root.querySelector('[data-scan]'),
    };
    this.moves = [];
    this.el.scan.addEventListener('click', onScan);
    root.querySelector('[data-reset]').addEventListener('click', onReset);
    root.querySelector('[data-reset-view]').addEventListener('click', onResetView);
    this.setConnected(false);
  }

  setConnected(on) {
    this.el.conn.textContent = on ? 'connected' : 'offline · demo (U R F D L B, Shift = prime)';
    this.el.conn.dataset.state = on ? 'on' : 'off';
    this.el.scan.disabled = !on;
    // online: unknown until the server's status (it re-sends the last one on connect)
    this.setStatus(on ? '—' : 'demo', '', []);
  }

  setStatus(mode, message, facesDone) {
    this.el.mode.textContent = mode;
    this.el.mode.dataset.mode = mode;
    this.el.message.textContent = message;
    this.el.faces.textContent = mode === 'scan' ? `faces ${facesDone.length}/6 ${facesDone.join(' ')}` : '';
  }

  /** A framing hint, shown on its own line for HINT_MS; the mode display is left alone. */
  showHint(message) {
    this.el.hint.textContent = message;
    clearTimeout(this.hintTimer);
    this.hintTimer = setTimeout(() => { this.el.hint.textContent = ''; }, HINT_MS);
  }

  /** doubtful: the tracker committed it without a clear winner; shown tinted. */
  addMove(move, doubtful = false) {
    this.moves = [...this.moves, { move, doubtful }].slice(-MAX_MOVES_SHOWN);
    const doc = this.el.moves.ownerDocument;
    this.el.moves.replaceChildren(...this.moves.map((m) => {
      const span = doc.createElement('span');
      span.textContent = m.move;
      if (m.doubtful) span.className = 'doubtful';
      return span;
    }));
  }

  clearMoves() {
    this.moves = [];
    this.el.moves.replaceChildren();
  }
}
