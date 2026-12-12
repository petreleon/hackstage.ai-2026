import type { TimbreId } from '../types/piano';

interface PartialSpec {
  readonly harmonic: number;
  readonly amp: number;
  readonly detuneCents: number;
  readonly type: OscillatorType;
}

interface TimbreConfig {
  readonly partials: readonly PartialSpec[];
  readonly attackSec: number;
  readonly decayBaseSec: number;
  readonly releaseSec: number;
  readonly filterStartHz: number;
  readonly filterSustainHz: number;
  readonly filterDecaySec: number;
  readonly hammerNoiseGain: number;
  readonly hammerCenterHz: number;
  readonly reverbWet: number;
  readonly voiceGainScale: number;
}

interface ActiveVoice {
  readonly key: string;
  readonly midi: number;
  readonly sourceId: string;
  readonly startedAt: number;
  readonly gainNode: GainNode;
  readonly filterNode: BiquadFilterNode;
  readonly oscillators: OscillatorNode[];
  readonly noiseSource: AudioBufferSourceNode | null;
  released: boolean;
  sustained: boolean;
  cleanupTimer: number | null;
}

const TIMBRE_PRESETS: Record<TimbreId, TimbreConfig> = {
  grand: {
    partials: [
      { harmonic: 1, amp: 1.0, detuneCents: -1.8, type: 'triangle' },
      { harmonic: 1, amp: 0.55, detuneCents: 1.8, type: 'sine' },
      { harmonic: 2, amp: 0.44, detuneCents: 0.7, type: 'sine' },
      { harmonic: 3, amp: 0.22, detuneCents: -0.9, type: 'sine' },
      { harmonic: 4, amp: 0.11, detuneCents: 1.4, type: 'sine' },
    ],
    attackSec: 0.006,
    decayBaseSec: 2.8,
    releaseSec: 0.19,
    filterStartHz: 6200,
    filterSustainHz: 1550,
    filterDecaySec: 0.42,
    hammerNoiseGain: 0.14,
    hammerCenterHz: 2400,
    reverbWet: 0.24,
    voiceGainScale: 0.26,
  },
  warm: {
    partials: [
      { harmonic: 1, amp: 1.0, detuneCents: -1.2, type: 'sine' },
      { harmonic: 1, amp: 0.42, detuneCents: 1.3, type: 'triangle' },
      { harmonic: 2, amp: 0.24, detuneCents: 0.5, type: 'sine' },
      { harmonic: 3, amp: 0.08, detuneCents: -0.6, type: 'sine' },
      { harmonic: 4, amp: 0.03, detuneCents: 0.9, type: 'sine' },
    ],
    attackSec: 0.011,
    decayBaseSec: 3.1,
    releaseSec: 0.24,
    filterStartHz: 3200,
    filterSustainHz: 950,
    filterDecaySec: 0.36,
    hammerNoiseGain: 0.06,
    hammerCenterHz: 1450,
    reverbWet: 0.3,
    voiceGainScale: 0.29,
  },
  bright: {
    partials: [
      { harmonic: 1, amp: 1.0, detuneCents: -2.1, type: 'triangle' },
      { harmonic: 1, amp: 0.5, detuneCents: 2.1, type: 'sine' },
      { harmonic: 2, amp: 0.6, detuneCents: 1.1, type: 'sine' },
      { harmonic: 3, amp: 0.36, detuneCents: -1.3, type: 'sine' },
      { harmonic: 4, amp: 0.22, detuneCents: 1.8, type: 'sine' },
      { harmonic: 5, amp: 0.12, detuneCents: -1.6, type: 'sine' },
    ],
    attackSec: 0.0035,
    decayBaseSec: 2.5,
    releaseSec: 0.16,
    filterStartHz: 9400,
    filterSustainHz: 2500,
    filterDecaySec: 0.5,
    hammerNoiseGain: 0.22,
    hammerCenterHz: 3400,
    reverbWet: 0.2,
    voiceGainScale: 0.24,
  },
};

const MAX_VOICES = 28;
const MIN_EXP_GAIN = 0.0001;

function midiToFrequency(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

/**
 * Polyphonic Web Audio piano synthesizer inspired by HACKA_2's `synth.py`.
 * Uses layered inharmonic partials, velocity-shaped lowpass filtering, a brief
 * hammer-felt noise burst, algorithmic stereo hall reverb, and a master limiter.
 */
export class WebPianoSynth {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private dryGain: GainNode | null = null;
  private wetGain: GainNode | null = null;
  private limiter: DynamicsCompressorNode | null = null;
  private hammerNoiseBuffer: AudioBuffer | null = null;

  private volume = 0.8;
  private timbre: TimbreId = 'grand';
  private sustain = false;
  private voices: ActiveVoice[] = [];

  private initAudioGraph(): AudioContext | null {
    if (this.ctx) {
      return this.ctx;
    }
    if (typeof window === 'undefined') {
      return null;
    }
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) {
      return null;
    }

    try {
      const ctx = new AudioCtx();

      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold.value = -8;
      limiter.knee.value = 14;
      limiter.ratio.value = 8;
      limiter.attack.value = 0.003;
      limiter.release.value = 0.14;

      const masterGain = ctx.createGain();
      masterGain.gain.value = this.volume;

      const dryGain = ctx.createGain();
      dryGain.gain.value = 1.0;

      const wetGain = ctx.createGain();
      wetGain.gain.value = TIMBRE_PRESETS[this.timbre].reverbWet;

      const reverbNode = ctx.createConvolver();
      reverbNode.buffer = this.createStereoReverbImpulse(ctx, 1.4, 2.8);

      const reverbFilter = ctx.createBiquadFilter();
      reverbFilter.type = 'lowpass';
      reverbFilter.frequency.value = 4400;

      dryGain.connect(limiter);
      wetGain.connect(reverbNode);
      reverbNode.connect(reverbFilter);
      reverbFilter.connect(limiter);

      limiter.connect(masterGain);
      masterGain.connect(ctx.destination);

      this.ctx = ctx;
      this.limiter = limiter;
      this.masterGain = masterGain;
      this.dryGain = dryGain;
      this.wetGain = wetGain;
      this.hammerNoiseBuffer = this.createHammerNoiseBuffer(ctx);

      return ctx;
    } catch {
      return null;
    }
  }

  private createStereoReverbImpulse(
    ctx: AudioContext,
    durationSec: number,
    decayCurve: number
  ): AudioBuffer {
    const sr = ctx.sampleRate;
    const length = Math.max(1, Math.floor(sr * durationSec));
    const buffer = ctx.createBuffer(2, length, sr);

    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      let prev = 0;
      const preDelaySamples = Math.floor((0.011 + ch * 0.004) * sr);
      for (let i = 0; i < length; i++) {
        if (i < preDelaySamples) {
          data[i] = 0;
          continue;
        }
        const t = (i - preDelaySamples) / (length - preDelaySamples);
        const env = Math.pow(1 - t, decayCurve);
        const white = Math.random() * 2 - 1;
        // One-pole smoothing gives a warm wooden hall tail rather than harsh hiss
        prev = prev * 0.58 + white * 0.42;
        data[i] = prev * env * 0.55;
      }
    }
    return buffer;
  }

  private createHammerNoiseBuffer(ctx: AudioContext): AudioBuffer {
    const length = Math.max(1, Math.floor(ctx.sampleRate * 0.032));
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      const env = Math.exp(-i / (ctx.sampleRate * 0.0055));
      data[i] = (Math.random() * 2 - 1) * env;
    }
    return buffer;
  }

  async ensureResumed(): Promise<void> {
    const ctx = this.initAudioGraph();
    if (!ctx) {
      return;
    }
    if (ctx.state === 'suspended') {
      try {
        await ctx.resume();
      } catch {
        // Browser may still require a user gesture; ignore safely
      }
    }
  }

  noteOn(midi: number, velocity = 0.78, sourceId = 'default'): void {
    const ctx = this.initAudioGraph();
    if (!ctx || !this.dryGain || !this.wetGain) {
      return;
    }
    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => {});
    }

    const now = ctx.currentTime;
    const vel = clamp(velocity, 0.06, 1.0);
    const preset = TIMBRE_PRESETS[this.timbre];
    const f0 = midiToFrequency(midi);
    const voiceKey = `${midi}:${sourceId}`;

    // Soft-release any existing active voice on the same midi/source to avoid clicks
    for (const v of this.voices) {
      if (v.key === voiceKey && !v.released) {
        this.releaseVoice(v, 0.045);
      }
    }

    // Voice stealing if polyphony exceeds cap
    while (this.voices.length >= MAX_VOICES) {
      const oldest = this.voices.shift();
      if (oldest) {
        this.releaseVoice(oldest, 0.025, true);
      }
    }

    // Pitch-dependent decay inspired by HACKA_2/synth.py
    const pitchFactor = clamp(Math.pow(f0 / 261.63, 0.38), 0.45, 1.85);
    const decaySec = clamp(preset.decayBaseSec / pitchFactor, 0.9, 4.4);
    const velGain = (0.18 + 0.82 * Math.pow(vel, 1.15)) * preset.voiceGainScale;

    const voiceFilter = ctx.createBiquadFilter();
    voiceFilter.type = 'lowpass';
    voiceFilter.Q.value = 0.75;
    const brightFactor = 0.45 + 0.85 * vel;
    const peakCutoff = clamp(preset.filterStartHz * brightFactor, 900, 14000);
    const sustainCutoff = clamp(preset.filterSustainHz * (0.65 + 0.5 * vel), 450, peakCutoff);
    voiceFilter.frequency.setValueAtTime(peakCutoff, now);
    voiceFilter.frequency.exponentialRampToValueAtTime(
      sustainCutoff,
      now + preset.filterDecaySec
    );

    const voiceGain = ctx.createGain();
    voiceGain.gain.setValueAtTime(MIN_EXP_GAIN, now);
    voiceGain.gain.linearRampToValueAtTime(velGain, now + preset.attackSec);
    voiceGain.gain.exponentialRampToValueAtTime(
      Math.max(MIN_EXP_GAIN, velGain * 0.008),
      now + preset.attackSec + decaySec
    );

    // Subtle stereo panning across the keyboard (bass slightly left, treble slightly right)
    const pan = clamp(((midi - 65) / 14) * 0.28, -0.32, 0.32);
    const outputTarget: AudioNode =
      typeof ctx.createStereoPanner === 'function'
        ? (() => {
            const panner = ctx.createStereoPanner();
            panner.pan.value = pan;
            panner.connect(this.dryGain!);
            panner.connect(this.wetGain!);
            return panner;
          })()
        : this.dryGain;

    voiceFilter.connect(voiceGain);
    voiceGain.connect(outputTarget);
    if (outputTarget === this.dryGain) {
      voiceGain.connect(this.wetGain);
    }

    const oscillators: OscillatorNode[] = [];
    const nyquistLimit = ctx.sampleRate * 0.44;
    let partialNorm = 0;
    for (const p of preset.partials) {
      partialNorm += p.amp;
    }
    const normScale = partialNorm > 0 ? 1 / partialNorm : 1;

    for (const p of preset.partials) {
      // Piano string inharmonicity (matches HACKA_2/synth.py 1 + 0.00018 * n^2)
      const inharmonicity = 1 + 0.00018 * p.harmonic * p.harmonic;
      const freq = f0 * p.harmonic * inharmonicity;
      if (freq >= nyquistLimit) {
        continue;
      }

      const osc = ctx.createOscillator();
      osc.type = p.type;
      osc.frequency.setValueAtTime(freq, now);
      osc.detune.setValueAtTime(p.detuneCents, now);

      const pGain = ctx.createGain();
      // Upper partials decay slightly faster than the fundamental
      const partialAmp = p.amp * normScale * (p.harmonic >= 3 ? 0.65 + 0.35 * vel : 1);
      pGain.gain.setValueAtTime(Math.max(MIN_EXP_GAIN, partialAmp), now);
      if (p.harmonic > 1) {
        const partialDecay = Math.max(0.28, decaySec / Math.pow(p.harmonic, 0.55));
        pGain.gain.exponentialRampToValueAtTime(
          Math.max(MIN_EXP_GAIN, partialAmp * 0.015),
          now + partialDecay
        );
      }

      osc.connect(pGain);
      pGain.connect(voiceFilter);
      osc.start(now);
      osc.stop(now + decaySec + 0.6);
      oscillators.push(osc);
    }

    // Brief felt-hammer transient burst
    let noiseSource: AudioBufferSourceNode | null = null;
    if (this.hammerNoiseBuffer && preset.hammerNoiseGain > 0) {
      const noise = ctx.createBufferSource();
      noise.buffer = this.hammerNoiseBuffer;

      const noiseFilter = ctx.createBiquadFilter();
      noiseFilter.type = 'bandpass';
      noiseFilter.frequency.setValueAtTime(
        clamp(preset.hammerCenterHz * (0.7 + 0.5 * (f0 / 440)), 700, 6500),
        now
      );
      noiseFilter.Q.value = 1.4;

      const noiseGain = ctx.createGain();
      const burstGain = preset.hammerNoiseGain * vel * velGain * 1.8;
      noiseGain.gain.setValueAtTime(Math.max(MIN_EXP_GAIN, burstGain), now);
      noiseGain.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.024);

      noise.connect(noiseFilter);
      noiseFilter.connect(noiseGain);
      noiseGain.connect(voiceFilter);
      noise.start(now);
      noise.stop(now + 0.032);
      noiseSource = noise;
    }

    const voice: ActiveVoice = {
      key: voiceKey,
      midi,
      sourceId,
      startedAt: now,
      gainNode: voiceGain,
      filterNode: voiceFilter,
      oscillators,
      noiseSource,
      released: false,
      sustained: false,
      cleanupTimer: null,
    };

    const autoCleanupMs = Math.ceil((decaySec + 0.65) * 1000);
    voice.cleanupTimer = window.setTimeout(() => {
      this.removeVoice(voice);
    }, autoCleanupMs);

    this.voices.push(voice);
  }

  noteOff(midi: number, sourceId?: string): void {
    const preset = TIMBRE_PRESETS[this.timbre];
    for (const v of this.voices) {
      if (v.midi !== midi || v.released) {
        continue;
      }
      if (sourceId !== undefined && v.sourceId !== sourceId) {
        continue;
      }
      if (this.sustain) {
        v.sustained = true;
      } else {
        this.releaseVoice(v, preset.releaseSec);
      }
    }
  }

  stopAll(): void {
    const current = [...this.voices];
    for (const v of current) {
      this.releaseVoice(v, 0.03, true);
    }
    this.voices = [];
  }

  setVolume(v: number): void {
    this.volume = clamp(v, 0, 1);
    if (this.ctx && this.masterGain) {
      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setTargetAtTime(this.volume, now, 0.015);
    }
  }

  getVolume(): number {
    return this.volume;
  }

  setTimbre(t: TimbreId): void {
    this.timbre = t;
    if (this.ctx && this.wetGain) {
      const now = this.ctx.currentTime;
      this.wetGain.gain.cancelScheduledValues(now);
      this.wetGain.gain.setTargetAtTime(TIMBRE_PRESETS[t].reverbWet, now, 0.03);
    }
  }

  getTimbre(): TimbreId {
    return this.timbre;
  }

  setSustain(enabled: boolean): void {
    this.sustain = enabled;
    if (!enabled) {
      const releaseSec = TIMBRE_PRESETS[this.timbre].releaseSec;
      for (const v of this.voices) {
        if (v.sustained && !v.released) {
          v.sustained = false;
          this.releaseVoice(v, releaseSec);
        }
      }
    }
  }

  getSustain(): boolean {
    return this.sustain;
  }

  playMetronomeTick(accent: boolean): void {
    const ctx = this.initAudioGraph();
    if (!ctx || !this.limiter) {
      return;
    }
    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => {});
    }

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(accent ? 1320 : 880, now);
    osc.frequency.exponentialRampToValueAtTime(accent ? 760 : 520, now + 0.032);

    const tickGain = ctx.createGain();
    const amp = accent ? 0.22 : 0.13;
    tickGain.gain.setValueAtTime(MIN_EXP_GAIN, now);
    tickGain.gain.linearRampToValueAtTime(amp, now + 0.002);
    tickGain.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.042);

    osc.connect(tickGain);
    tickGain.connect(this.limiter);
    osc.start(now);
    osc.stop(now + 0.048);
  }

  private releaseVoice(voice: ActiveVoice, releaseSec: number, immediateRemove = false): void {
    if (voice.released) {
      return;
    }
    voice.released = true;
    voice.sustained = false;

    if (voice.cleanupTimer !== null) {
      window.clearTimeout(voice.cleanupTimer);
      voice.cleanupTimer = null;
    }

    const ctx = this.ctx;
    if (!ctx) {
      this.removeVoice(voice);
      return;
    }

    const now = ctx.currentTime;
    const safeRel = Math.max(0.015, releaseSec);

    try {
      const currentVal = Math.max(MIN_EXP_GAIN, voice.gainNode.gain.value);
      voice.gainNode.gain.cancelScheduledValues(now);
      voice.gainNode.gain.setValueAtTime(currentVal, now);
      voice.gainNode.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + safeRel);

      const stopAt = now + safeRel + 0.025;
      for (const osc of voice.oscillators) {
        try {
          osc.stop(stopAt);
        } catch {
          // Oscillator may already have stopped
        }
      }
      if (voice.noiseSource) {
        try {
          voice.noiseSource.stop(stopAt);
        } catch {
          // Already stopped
        }
      }
    } catch {
      // Safe fallback
    }

    if (immediateRemove) {
      this.removeVoice(voice);
    } else {
      voice.cleanupTimer = window.setTimeout(() => {
        this.removeVoice(voice);
      }, Math.ceil((safeRel + 0.06) * 1000));
    }
  }

  private removeVoice(voice: ActiveVoice): void {
    if (voice.cleanupTimer !== null) {
      window.clearTimeout(voice.cleanupTimer);
      voice.cleanupTimer = null;
    }
    const idx = this.voices.indexOf(voice);
    if (idx >= 0) {
      this.voices.splice(idx, 1);
    }
    try {
      voice.gainNode.disconnect();
      voice.filterNode.disconnect();
    } catch {
      // Ignore already disconnected nodes
    }
  }
}

export const pianoSynth = new WebPianoSynth();
