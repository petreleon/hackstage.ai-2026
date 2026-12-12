import { MIDI_MAX, MIDI_MIN, midiToA4Point } from '../music/pianoLayout';
import type { PaperFingerOverlay, PaperLockState, PaperStatus } from '../types/piano';

export interface PaperBridgeCallbacks {
  onNoteOn?: (midi: number, velocity: number, source: 'paper' | 'midi') => void;
  onNoteOff?: (midi: number, source: 'paper' | 'midi') => void;
  onStatusChange?: (status: PaperStatus) => void;
  onMidiDevicesChange?: (deviceNames: string[]) => void;
}

export const DEFAULT_PAPER_WS_URL = 'ws://localhost:8765';

function clampVelocity(raw: unknown): number {
  const n = typeof raw === 'number' && Number.isFinite(raw) ? raw : 0.8;
  if (n > 1) return Math.max(0.1, Math.min(1, n / 127));
  return Math.max(0.1, Math.min(1, n));
}

function normalizeLockState(raw: unknown): PaperLockState {
  if (raw === 'LOCKED' || raw === 'HOLD' || raw === 'SEARCHING' || raw === 'DISCONNECTED') {
    return raw;
  }
  return 'SEARCHING';
}

interface RawPaperMessage {
  type?: string;
  event?: string;
  midi?: number;
  velocity?: number;
  state?: string;
  fps?: number;
  dotsVisible?: number;
  dots_visible?: number;
  calibrated?: boolean;
  darkModeBoost?: boolean;
  dark_mode_boost?: boolean;
  activeFingers?: Array<{
    id?: number;
    u?: number;
    v?: number;
    pressed?: boolean;
    midi?: number;
  }>;
  active_fingers?: Array<{
    id?: number;
    u?: number;
    v?: number;
    pressed?: boolean;
    midi?: number;
  }>;
}

export class PaperPianoBridge {
  private callbacks: PaperBridgeCallbacks;
  private ws: WebSocket | null = null;
  private status: PaperStatus;
  private simFingers = new Map<number, PaperFingerOverlay>();
  private simFingerId = 1;
  private simTimer: number | null = null;
  private midiAccess: MIDIAccess | null = null;
  private midiInputs = new Set<MIDIInput>();
  private disposed = false;

  constructor(callbacks: PaperBridgeCallbacks = {}, initialUrl = DEFAULT_PAPER_WS_URL) {
    this.callbacks = callbacks;
    this.status = {
      state: 'DISCONNECTED',
      fps: 0,
      dotsVisible: 0,
      calibrated: false,
      darkModeBoost: false,
      wsUrl: initialUrl,
      simulated: false,
      activeFingers: [],
    };
  }

  public getStatus(): PaperStatus {
    return {
      ...this.status,
      activeFingers: [...this.status.activeFingers],
    };
  }

  public setCallbacks(callbacks: PaperBridgeCallbacks): void {
    this.disposed = false;
    this.callbacks = callbacks;
  }

  private emitStatus(): void {
    if (this.disposed) return;
    this.callbacks.onStatusChange?.(this.getStatus());
  }

  public connect(url?: string): void {
    if (this.disposed) return;
    const targetUrl = (url ?? this.status.wsUrl).trim() || DEFAULT_PAPER_WS_URL;

    // Stop simulation if user explicitly connects to a real backend
    this.stopSimulationInternal();
    this.closeSocketInternal();

    this.status = {
      ...this.status,
      wsUrl: targetUrl,
      simulated: false,
      state: 'SEARCHING',
      fps: 0,
      dotsVisible: 0,
      activeFingers: [],
    };
    this.emitStatus();

    if (typeof WebSocket === 'undefined') {
      this.status = { ...this.status, state: 'DISCONNECTED' };
      this.emitStatus();
      return;
    }

    try {
      const socket = new WebSocket(targetUrl);
      this.ws = socket;

      socket.onopen = () => {
        if (this.ws !== socket || this.disposed) return;
        this.status = {
          ...this.status,
          state: 'SEARCHING',
          fps: 30,
        };
        this.emitStatus();
      };

      socket.onmessage = (event: MessageEvent) => {
        if (this.ws !== socket || this.disposed) return;
        if (typeof event.data !== 'string') return;
        try {
          const parsed = JSON.parse(event.data) as RawPaperMessage;
          this.handleIncomingMessage(parsed);
        } catch {
          // Ignore malformed telemetry packets silently
        }
      };

      socket.onerror = () => {
        // Gracefully handle offline backend without console error spam
        if (this.ws !== socket || this.disposed) return;
        this.closeSocketInternal();
        this.status = {
          ...this.status,
          state: 'DISCONNECTED',
          fps: 0,
          dotsVisible: 0,
          activeFingers: [],
        };
        this.emitStatus();
      };

      socket.onclose = () => {
        if (this.ws !== socket || this.disposed) return;
        this.ws = null;
        if (!this.status.simulated) {
          this.status = {
            ...this.status,
            state: 'DISCONNECTED',
            fps: 0,
            dotsVisible: 0,
            activeFingers: [],
          };
          this.emitStatus();
        }
      };
    } catch {
      this.ws = null;
      this.status = {
        ...this.status,
        state: 'DISCONNECTED',
        fps: 0,
        dotsVisible: 0,
        activeFingers: [],
      };
      this.emitStatus();
    }
  }

  public disconnect(): void {
    this.closeSocketInternal();
    this.stopSimulationInternal();
    this.status = {
      ...this.status,
      state: 'DISCONNECTED',
      simulated: false,
      fps: 0,
      dotsVisible: 0,
      activeFingers: [],
    };
    this.emitStatus();
  }

  public setWsUrl(url: string): void {
    this.status = { ...this.status, wsUrl: url };
    this.emitStatus();
  }

  public setSimulated(enabled: boolean): void {
    if (this.disposed) return;
    if (enabled) {
      this.closeSocketInternal();
      this.simFingers.clear();
      this.status = {
        ...this.status,
        simulated: true,
        state: 'LOCKED',
        fps: 30,
        dotsVisible: 4,
        calibrated: true,
        darkModeBoost: false,
        activeFingers: [],
      };
      this.emitStatus();

      if (this.simTimer === null && typeof window !== 'undefined') {
        this.simTimer = window.setInterval(() => {
          if (!this.status.simulated || this.disposed) return;
          const jitterFps = 29 + (Math.random() > 0.35 ? 1 : 0);
          if (jitterFps !== this.status.fps) {
            this.status = { ...this.status, fps: jitterFps };
            this.emitStatus();
          }
        }, 1200);
      }
    } else {
      this.stopSimulationInternal();
      this.status = {
        ...this.status,
        simulated: false,
        state: this.ws && this.ws.readyState === WebSocket.OPEN ? 'SEARCHING' : 'DISCONNECTED',
        fps: 0,
        dotsVisible: 0,
        activeFingers: [],
      };
      this.emitStatus();
    }
  }

  public setDarkModeBoost(enabled: boolean): void {
    this.status = { ...this.status, darkModeBoost: enabled };
    this.emitStatus();
  }

  /**
   * Mirror a played key onto the simulated A4 paper sheet as a glowing fingertip dot.
   */
  public mirrorNoteOn(midi: number): void {
    if (!this.status.simulated || this.disposed) return;
    if (midi < MIDI_MIN || midi > MIDI_MAX) return;
    const { u, v } = midiToA4Point(midi);
    const existing = this.simFingers.get(midi);
    this.simFingers.set(midi, {
      id: existing?.id ?? this.simFingerId++,
      u,
      v,
      pressed: true,
      midi,
    });
    this.status = {
      ...this.status,
      activeFingers: Array.from(this.simFingers.values()),
    };
    this.emitStatus();
  }

  public mirrorNoteOff(midi: number): void {
    if (!this.status.simulated || this.disposed) return;
    if (!this.simFingers.has(midi)) return;
    this.simFingers.delete(midi);
    this.status = {
      ...this.status,
      activeFingers: Array.from(this.simFingers.values()),
    };
    this.emitStatus();
  }

  public clearMirroredNotes(): void {
    if (!this.status.simulated || this.simFingers.size === 0) return;
    this.simFingers.clear();
    this.status = { ...this.status, activeFingers: [] };
    this.emitStatus();
  }

  private handleIncomingMessage(msg: RawPaperMessage): void {
    const kind = msg.type ?? msg.event;
    if (kind === 'note_on' && typeof msg.midi === 'number') {
      if (msg.midi >= MIDI_MIN && msg.midi <= MIDI_MAX) {
        this.callbacks.onNoteOn?.(msg.midi, clampVelocity(msg.velocity), 'paper');
      }
      return;
    }

    if (kind === 'note_off' && typeof msg.midi === 'number') {
      if (msg.midi >= MIDI_MIN && msg.midi <= MIDI_MAX) {
        this.callbacks.onNoteOff?.(msg.midi, 'paper');
      }
      return;
    }

    if (kind === 'status' || typeof msg.state === 'string') {
      const rawFingers = msg.activeFingers ?? msg.active_fingers;
      const fingers: PaperFingerOverlay[] = Array.isArray(rawFingers)
        ? rawFingers.map((f, idx) => ({
            id: typeof f.id === 'number' ? f.id : idx + 1,
            u: typeof f.u === 'number' ? Math.max(0, Math.min(1, f.u)) : 0.5,
            v: typeof f.v === 'number' ? Math.max(0, Math.min(1, f.v)) : 0.7,
            pressed: Boolean(f.pressed),
            midi: typeof f.midi === 'number' ? f.midi : undefined,
          }))
        : this.status.activeFingers;

      this.status = {
        ...this.status,
        simulated: false,
        state: normalizeLockState(msg.state ?? this.status.state),
        fps: typeof msg.fps === 'number' ? Math.round(msg.fps) : this.status.fps,
        dotsVisible:
          typeof msg.dotsVisible === 'number'
            ? msg.dotsVisible
            : typeof msg.dots_visible === 'number'
              ? msg.dots_visible
              : this.status.dotsVisible,
        calibrated: typeof msg.calibrated === 'boolean' ? msg.calibrated : this.status.calibrated,
        darkModeBoost:
          typeof msg.darkModeBoost === 'boolean'
            ? msg.darkModeBoost
            : typeof msg.dark_mode_boost === 'boolean'
              ? msg.dark_mode_boost
              : this.status.darkModeBoost,
        activeFingers: fingers,
      };
      this.emitStatus();
    }
  }

  public async initWebMidi(): Promise<string[]> {
    if (this.disposed) return [];
    if (typeof navigator === 'undefined' || typeof navigator.requestMIDIAccess !== 'function') {
      return [];
    }

    try {
      const access = await navigator.requestMIDIAccess({ sysex: false });
      if (this.disposed) return [];
      this.midiAccess = access;
      access.onstatechange = () => {
        this.bindMidiInputs();
      };
      return this.bindMidiInputs();
    } catch {
      return [];
    }
  }

  private bindMidiInputs(): string[] {
    if (!this.midiAccess || this.disposed) return [];

    for (const prev of this.midiInputs) {
      prev.onmidimessage = null;
    }
    this.midiInputs.clear();

    const names: string[] = [];
    this.midiAccess.inputs.forEach((input) => {
      if (input.state === 'connected') {
        names.push(input.name || 'MIDI Keyboard');
        input.onmidimessage = (event: MIDIMessageEvent) => {
          this.handleMidiMessage(event.data);
        };
        this.midiInputs.add(input);
      }
    });

    this.callbacks.onMidiDevicesChange?.(names);
    return names;
  }

  private handleMidiMessage(data: Uint8Array | null): void {
    if (!data || data.length < 2 || this.disposed) return;
    const statusByte = data[0] & 0xf0;
    const rawMidi = data[1];
    const velocityByte = data.length > 2 ? data[2] : 0;

    // Fold out-of-range MIDI notes by octaves into compact A4 F3..F5 range
    let midi = rawMidi;
    while (midi < MIDI_MIN) midi += 12;
    while (midi > MIDI_MAX) midi -= 12;

    if (statusByte === 0x90 && velocityByte > 0) {
      const velocity = Math.max(0.15, Math.min(1, velocityByte / 127));
      this.callbacks.onNoteOn?.(midi, velocity, 'midi');
    } else if (statusByte === 0x80 || (statusByte === 0x90 && velocityByte === 0)) {
      this.callbacks.onNoteOff?.(midi, 'midi');
    }
  }

  private stopSimulationInternal(): void {
    if (this.simTimer !== null && typeof window !== 'undefined') {
      window.clearInterval(this.simTimer);
      this.simTimer = null;
    }
    this.simFingers.clear();
  }

  private closeSocketInternal(): void {
    if (this.ws) {
      const s = this.ws;
      this.ws = null;
      s.onopen = null;
      s.onmessage = null;
      s.onerror = null;
      s.onclose = null;
      try {
        s.close();
      } catch {
        // ignore close errors
      }
    }
  }

  public dispose(): void {
    this.disposed = true;
    this.closeSocketInternal();
    this.stopSimulationInternal();
    for (const input of this.midiInputs) {
      input.onmidimessage = null;
    }
    this.midiInputs.clear();
    if (this.midiAccess) {
      this.midiAccess.onstatechange = null;
      this.midiAccess = null;
    }
  }
}
