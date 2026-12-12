import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  ChevronDown,
  Gauge,
  ListMusic,
  Minus,
  Music,
  Pause,
  Play,
  Plus,
  Repeat,
  RotateCcw,
  SlidersHorizontal,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import type { PaperLockState, PlayMode, Song, TimbreId } from '../types/piano';

export interface TopTransportBarProps {
  song: Song;
  currentTime: number;
  isPlaying: boolean;
  tempoScale: number;
  loopStart: number | null;
  loopEnd: number | null;
  playMode: PlayMode;
  activeHands: { left: boolean; right: boolean };
  volume: number;
  timbre: TimbreId;
  sustain: boolean;
  metronome: boolean;
  showNoteLabels: boolean;
  showFingerNumbers: boolean;
  showPcShortcuts: boolean;
  paperState: PaperLockState;
  paperSimulated: boolean;
  paperHudOpen: boolean;
  paperKeysLocked?: number;
  paperTotalKeys?: number;
  paperIsBent?: boolean;
  midiDevices: string[];
  onOpenSongLibrary: () => void;
  onTogglePlay: () => void;
  onRestart: () => void;
  onSeek: (timeSec: number) => void;
  onTempoChange: (scale: number) => void;
  onSetLoopA: () => void;
  onSetLoopB: () => void;
  onClearLoop: () => void;
  onPlayModeChange: (mode: PlayMode) => void;
  onToggleHand: (hand: 'left' | 'right') => void;
  onVolumeChange: (v: number) => void;
  onTimbreChange: (t: TimbreId) => void;
  onToggleSustain: () => void;
  onToggleMetronome: () => void;
  onToggleNoteLabels: () => void;
  onToggleFingerNumbers: () => void;
  onTogglePcShortcuts: () => void;
  onTogglePaperHud: () => void;
}

const MODES: Array<{ id: PlayMode; label: string; hint: string }> = [
  { id: 'watch', label: 'Watch', hint: 'Auto-play melody & watch notes fall' },
  { id: 'practice', label: 'Practice', hint: 'Wait mode: pauses until you press target keys' },
  { id: 'rhythm', label: 'Rhythm', hint: 'Continuous timing with score & streak' },
  { id: 'freeplay', label: 'Free', hint: 'Free improvisation with rising notes' },
];

const TIMBRES: Array<{ id: TimbreId; label: string }> = [
  { id: 'grand', label: 'Grand' },
  { id: 'warm', label: 'Warm' },
  { id: 'bright', label: 'Bright' },
];

function formatTime(sec: number): string {
  const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const m = Math.floor(safe / 60);
  const s = Math.floor(safe % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

export const TopTransportBar: React.FC<TopTransportBarProps> = ({
  song,
  currentTime,
  isPlaying,
  tempoScale,
  loopStart,
  loopEnd,
  playMode,
  activeHands,
  volume,
  timbre,
  sustain,
  metronome,
  showNoteLabels,
  showFingerNumbers,
  showPcShortcuts,
  paperState,
  paperSimulated,
  paperHudOpen,
  paperKeysLocked = 0,
  paperTotalKeys = 25,
  paperIsBent = false,
  midiDevices,
  onOpenSongLibrary,
  onTogglePlay,
  onRestart,
  onSeek,
  onTempoChange,
  onSetLoopA,
  onSetLoopB,
  onClearLoop,
  onPlayModeChange,
  onToggleHand,
  onVolumeChange,
  onTimbreChange,
  onToggleSustain,
  onToggleMetronome,
  onToggleNoteLabels,
  onToggleFingerNumbers,
  onTogglePcShortcuts,
  onTogglePaperHud,
}) => {
  const [tempoPopoverOpen, setTempoPopoverOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const tempoRef = useRef<HTMLDivElement>(null);
  const settingsRef = useRef<HTMLDivElement>(null);
  const scrubberRef = useRef<HTMLDivElement>(null);
  const draggingScrubRef = useRef(false);

  useEffect(() => {
    const handlePointerDown = (e: MouseEvent) => {
      if (tempoRef.current && !tempoRef.current.contains(e.target as Node)) {
        setTempoPopoverOpen(false);
      }
      if (settingsRef.current && !settingsRef.current.contains(e.target as Node)) {
        setSettingsOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setTempoPopoverOpen(false);
        setSettingsOpen(false);
      }
    };
    window.addEventListener('mousedown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('mousedown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, []);

  const duration = Math.max(0.1, song.duration);
  const progressPct = Math.max(0, Math.min(100, (currentTime / duration) * 100));
  const loopStartPct = loopStart !== null ? Math.max(0, Math.min(100, (loopStart / duration) * 100)) : null;
  const loopEndPct = loopEnd !== null ? Math.max(0, Math.min(100, (loopEnd / duration) * 100)) : null;
  const hasLoop = loopStart !== null || loopEnd !== null;
  const effectiveBpm = Math.round(song.bpm * tempoScale);
  const tempoPct = Math.round(tempoScale * 100);

  const seekFromClientX = (clientX: number) => {
    const el = scrubberRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    onSeek(ratio * duration);
  };

  const handleScrubPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingScrubRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    seekFromClientX(e.clientX);
  };

  const handleScrubPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingScrubRef.current) return;
    seekFromClientX(e.clientX);
  };

  const handleScrubPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingScrubRef.current) return;
    draggingScrubRef.current = false;
    e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const paperDotClass =
    paperState === 'LOCKED'
      ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.9)]'
      : paperState === 'HOLD'
        ? 'bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.85)]'
        : paperState === 'SEARCHING'
          ? 'bg-sky-400 animate-pulse shadow-[0_0_8px_rgba(56,189,248,0.85)]'
          : 'bg-slate-500';

  return (
    <header className="relative z-30 flex h-16 shrink-0 select-none items-center justify-between gap-3 border-b border-white/10 bg-[#0a0f1d]/92 px-3.5 backdrop-blur-xl lg:px-4">
      {/* Subtle bottom accent hairline */}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-px bg-gradient-to-r from-sky-500/20 via-emerald-400/25 to-sky-500/20" />

      {/* LEFT: Brand + Song Picker */}
      <div className="flex min-w-0 items-center gap-2.5">
        <div className="flex items-center gap-2">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400/25 via-cyan-500/15 to-emerald-400/25 ring-1 ring-white/15 shadow-[0_0_16px_rgba(56,189,248,0.18)]">
            <Music className="h-4 w-4 text-emerald-300" />
          </div>
          <div className="hidden leading-tight xl:block">
            <div className="flex items-center gap-1.5 text-[13px] font-semibold tracking-tight text-slate-100">
              <span>PaperSynthesia</span>
              <span className="rounded bg-white/8 px-1.5 py-0.5 font-mono text-[10px] font-medium text-sky-300 ring-1 ring-white/10">
                A4 F3–F5
              </span>
            </div>
            <div className="text-[10px] text-slate-400">HACKA_2 Vision Studio</div>
          </div>
        </div>

        <div className="h-7 w-px bg-white/10" />

        <button
          type="button"
          onClick={(e) => {
            e.currentTarget.blur();
            onOpenSongLibrary();
          }}
          className="group flex max-w-[200px] items-center gap-2 rounded-xl border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-left transition hover:border-sky-400/40 hover:bg-white/[0.08] lg:max-w-[235px]"
          title="Open Song Library & MIDI Import"
        >
          <ListMusic className="h-4 w-4 shrink-0 text-sky-400 transition group-hover:text-emerald-300" />
          <div className="min-w-0 flex-1">
            <div className="truncate text-xs font-semibold text-slate-100">{song.title}</div>
            <div className="flex items-center gap-1.5 font-mono text-[10px] text-slate-400">
              <span>{effectiveBpm} BPM</span>
              <span>·</span>
              <span className="truncate">{song.difficulty}</span>
            </div>
          </div>
          <ChevronDown className="h-3.5 w-3.5 shrink-0 text-slate-400 transition group-hover:text-slate-200" />
        </button>
      </div>

      {/* CENTER: Transport + Tempo + Scrubber + A-B Loop */}
      <div className="flex min-w-0 flex-1 items-center justify-center gap-2.5 px-1">
        {/* Restart + Play/Pause */}
        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onRestart();
            }}
            className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/10 bg-white/[0.04] text-slate-300 transition hover:border-white/20 hover:bg-white/10 hover:text-white"
            title="Restart song (R)"
            aria-label="Restart song"
          >
            <RotateCcw className="h-4 w-4" />
          </button>

          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onTogglePlay();
            }}
            className={`flex h-9 items-center gap-1.5 rounded-full px-4 text-xs font-semibold tracking-wide transition ${
              isPlaying
                ? 'bg-gradient-to-r from-sky-500 to-emerald-400 text-slate-950 shadow-[0_0_20px_rgba(52,211,153,0.45)] hover:brightness-110'
                : 'bg-gradient-to-r from-emerald-400 to-cyan-400 text-slate-950 shadow-[0_0_18px_rgba(56,189,248,0.4)] hover:brightness-110'
            }`}
            title="Play / Pause (Space)"
            aria-label={isPlaying ? 'Pause' : 'Play'}
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5 fill-current" /> : <Play className="h-3.5 w-3.5 fill-current" />}
            <span>{isPlaying ? 'Pause' : 'Play'}</span>
          </button>
        </div>

        {/* Tempo Control */}
        <div ref={tempoRef} className="relative shrink-0">
          <div className="flex items-center rounded-xl border border-white/10 bg-white/[0.04] p-0.5">
            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                onTempoChange(Math.max(0.5, Math.round((tempoScale - 0.1) * 100) / 100));
              }}
              className="flex h-7 w-6 items-center justify-center rounded-lg text-slate-400 transition hover:bg-white/10 hover:text-white"
              title="Decrease tempo (-10%)"
              aria-label="Decrease tempo"
            >
              <Minus className="h-3 w-3" />
            </button>
            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                setTempoPopoverOpen((v) => !v);
              }}
              className="flex h-7 items-center gap-1 rounded-lg px-1.5 font-mono text-[11px] font-semibold text-slate-200 transition hover:bg-white/10"
              title="Adjust playback speed (50%–150%)"
            >
              <Gauge className="h-3 w-3 text-sky-400" />
              <span>{tempoPct}%</span>
            </button>
            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                onTempoChange(Math.min(1.5, Math.round((tempoScale + 0.1) * 100) / 100));
              }}
              className="flex h-7 w-6 items-center justify-center rounded-lg text-slate-400 transition hover:bg-white/10 hover:text-white"
              title="Increase tempo (+10%)"
              aria-label="Increase tempo"
            >
              <Plus className="h-3 w-3" />
            </button>
          </div>

          {tempoPopoverOpen && (
            <div className="absolute left-1/2 top-11 z-50 w-56 -translate-x-1/2 rounded-2xl border border-white/15 bg-[#0e1526]/95 p-3.5 shadow-2xl backdrop-blur-xl">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">Playback Speed</span>
                <span className="font-mono font-semibold text-sky-300">
                  {tempoPct}% ({effectiveBpm} BPM)
                </span>
              </div>
              <input
                type="range"
                min={50}
                max={150}
                step={5}
                value={tempoPct}
                onChange={(e) => onTempoChange(Number(e.target.value) / 100)}
                className="studio-slider w-full"
              />
              <div className="mt-2.5 grid grid-cols-4 gap-1">
                {[0.5, 0.75, 1, 1.25].map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => onTempoChange(preset)}
                    className={`rounded-lg py-1 font-mono text-[11px] transition ${
                      Math.abs(tempoScale - preset) < 0.01
                        ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/50'
                        : 'bg-white/5 text-slate-400 hover:bg-white/10 hover:text-slate-200'
                    }`}
                  >
                    {Math.round(preset * 100)}%
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Timeline Scrubber + A-B Loop */}
        <div className="hidden min-w-[170px] max-w-[330px] flex-1 items-center gap-2 md:flex">
          <span className="w-9 shrink-0 text-right font-mono text-[11px] text-slate-300">
            {formatTime(currentTime)}
          </span>

          <div
            ref={scrubberRef}
            onPointerDown={handleScrubPointerDown}
            onPointerMove={handleScrubPointerMove}
            onPointerUp={handleScrubPointerUp}
            className="group relative flex h-7 flex-1 cursor-pointer items-center"
            title="Click or drag to seek"
          >
            <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-white/10">
              {/* Loop range highlight */}
              {loopStartPct !== null && loopEndPct !== null && loopEndPct > loopStartPct && (
                <div
                  className="absolute inset-y-0 bg-amber-400/35"
                  style={{
                    left: `${loopStartPct}%`,
                    width: `${loopEndPct - loopStartPct}%`,
                  }}
                />
              )}
              {/* Played progress */}
              <div
                className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-sky-400 to-emerald-400"
                style={{ width: `${progressPct}%` }}
              />
            </div>

            {/* Loop A / B markers */}
            {loopStartPct !== null && (
              <div
                className="pointer-events-none absolute top-1 h-5 w-0.5 bg-amber-300"
                style={{ left: `${loopStartPct}%` }}
              />
            )}
            {loopEndPct !== null && (
              <div
                className="pointer-events-none absolute top-1 h-5 w-0.5 bg-amber-300"
                style={{ left: `${loopEndPct}%` }}
              />
            )}

            {/* Scrubber thumb */}
            <div
              className="pointer-events-none absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border border-white/70 bg-emerald-300 shadow-[0_0_10px_rgba(52,211,153,0.85)] transition-transform group-hover:scale-110"
              style={{ left: `${progressPct}%` }}
            />
          </div>

          <span className="w-9 shrink-0 font-mono text-[11px] text-slate-400">
            {formatTime(duration)}
          </span>

          {/* A-B Loop buttons */}
          <div className="flex shrink-0 items-center gap-0.5 rounded-lg border border-white/10 bg-white/[0.03] p-0.5">
            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                onSetLoopA();
              }}
              className={`flex h-6 w-6 items-center justify-center rounded font-mono text-[10px] font-bold transition ${
                loopStart !== null
                  ? 'bg-amber-400/25 text-amber-200 ring-1 ring-amber-400/50'
                  : 'text-slate-400 hover:bg-white/10 hover:text-slate-200'
              }`}
              title="Set Loop Start (A) at current time"
            >
              A
            </button>
            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                onSetLoopB();
              }}
              className={`flex h-6 w-6 items-center justify-center rounded font-mono text-[10px] font-bold transition ${
                loopEnd !== null
                  ? 'bg-amber-400/25 text-amber-200 ring-1 ring-amber-400/50'
                  : 'text-slate-400 hover:bg-white/10 hover:text-slate-200'
              }`}
              title="Set Loop End (B) at current time"
            >
              B
            </button>
            {hasLoop && (
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onClearLoop();
                }}
                className="flex h-6 w-5 items-center justify-center rounded text-amber-300/80 transition hover:bg-white/10 hover:text-white"
                title="Clear A-B Loop"
                aria-label="Clear loop"
              >
                <X className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>
      </div>

      {/* RIGHT: Modes + Hands + Settings + Paper Cam HUD */}
      <div className="flex shrink-0 items-center gap-2">
        {/* Segmented Mode Selector */}
        <div
          className="flex items-center rounded-xl border border-white/10 bg-white/[0.04] p-0.5"
          role="group"
          aria-label="Play mode"
        >
          {MODES.map((m) => {
            const active = playMode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onPlayModeChange(m.id);
                }}
                title={m.hint}
                className={`rounded-lg px-2.5 py-1.5 text-[11px] font-semibold transition ${
                  active
                    ? 'bg-gradient-to-r from-sky-500/25 to-emerald-500/25 text-white shadow-inner ring-1 ring-white/20'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {m.label}
              </button>
            );
          })}
        </div>

        {/* Left / Right Hand Toggles */}
        <div className="flex items-center gap-1 rounded-xl border border-white/10 bg-white/[0.04] p-0.5">
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleHand('left');
            }}
            className={`flex h-7 w-7 items-center justify-center rounded-lg text-xs font-bold transition ${
              activeHands.left
                ? 'bg-sky-400/25 text-sky-300 ring-1 ring-sky-400/60 shadow-[0_0_10px_rgba(56,189,248,0.28)]'
                : 'text-slate-500 hover:bg-white/5 hover:text-slate-300'
            }`}
            title="Toggle Left Hand (Cyan)"
            aria-label="Toggle Left Hand"
          >
            L
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleHand('right');
            }}
            className={`flex h-7 w-7 items-center justify-center rounded-lg text-xs font-bold transition ${
              activeHands.right
                ? 'bg-emerald-400/25 text-emerald-300 ring-1 ring-emerald-400/60 shadow-[0_0_10px_rgba(52,211,153,0.28)]'
                : 'text-slate-500 hover:bg-white/5 hover:text-slate-300'
            }`}
            title="Toggle Right Hand (Emerald)"
            aria-label="Toggle Right Hand"
          >
            R
          </button>
        </div>

        {/* Audio & Display Settings Popover */}
        <div ref={settingsRef} className="relative">
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              setSettingsOpen((v) => !v);
            }}
            className={`flex h-9 w-9 items-center justify-center rounded-xl border transition ${
              settingsOpen
                ? 'border-sky-400/50 bg-sky-500/15 text-sky-200'
                : 'border-white/10 bg-white/[0.04] text-slate-300 hover:border-white/20 hover:bg-white/10 hover:text-white'
            }`}
            title="Audio & Visual Settings"
            aria-label="Audio & Visual Settings"
          >
            <SlidersHorizontal className="h-4 w-4" />
          </button>

          {settingsOpen && (
            <div className="absolute right-0 top-11 z-50 w-72 rounded-2xl border border-white/15 bg-[#0d1424]/96 p-4 shadow-2xl backdrop-blur-xl">
              <div className="mb-3 flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Sound & Stage
                </span>
                {midiDevices.length > 0 && (
                  <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300 ring-1 ring-emerald-400/30">
                    MIDI Ready
                  </span>
                )}
              </div>

              {/* Volume */}
              <div className="mb-3.5">
                <div className="mb-1.5 flex items-center justify-between text-xs text-slate-300">
                  <span className="flex items-center gap-1.5">
                    {volume === 0 ? (
                      <VolumeX className="h-3.5 w-3.5 text-slate-400" />
                    ) : (
                      <Volume2 className="h-3.5 w-3.5 text-sky-400" />
                    )}
                    Master Volume
                  </span>
                  <span className="font-mono text-[11px] text-slate-400">
                    {Math.round(volume * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={Math.round(volume * 100)}
                  onChange={(e) => onVolumeChange(Number(e.target.value) / 100)}
                  className="studio-slider w-full"
                />
              </div>

              {/* Piano Timbre */}
              <div className="mb-3.5">
                <div className="mb-1.5 text-xs text-slate-300">Piano Timbre</div>
                <div className="grid grid-cols-3 gap-1 rounded-xl bg-white/5 p-1">
                  {TIMBRES.map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => onTimbreChange(t.id)}
                      className={`rounded-lg py-1.5 text-xs font-medium transition ${
                        timbre === t.id
                          ? 'bg-sky-500/25 text-white ring-1 ring-sky-400/50'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Toggles */}
              <div className="space-y-1.5 border-t border-white/10 pt-3">
                {[
                  { label: 'Sustain Pedal', checked: sustain, onToggle: onToggleSustain },
                  { label: 'Metronome Click', checked: metronome, onToggle: onToggleMetronome },
                  { label: 'Note Labels (C4, D4)', checked: showNoteLabels, onToggle: onToggleNoteLabels },
                  { label: 'Finger Numbers (1–5)', checked: showFingerNumbers, onToggle: onToggleFingerNumbers },
                  { label: 'PC Keyboard Hints', checked: showPcShortcuts, onToggle: onTogglePcShortcuts },
                ].map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={item.onToggle}
                    className="flex w-full items-center justify-between rounded-lg px-2 py-1.5 text-xs text-slate-200 transition hover:bg-white/5"
                  >
                    <span>{item.label}</span>
                    <span
                      className={`flex h-5 w-9 items-center rounded-full p-0.5 transition ${
                        item.checked ? 'bg-emerald-500/75 justify-end' : 'bg-white/15 justify-start'
                      }`}
                    >
                      <span className="h-4 w-4 rounded-full bg-white shadow" />
                    </span>
                  </button>
                ))}
              </div>

              {/* Loop indicator hint */}
              {hasLoop && (
                <div className="mt-3 flex items-center justify-between rounded-lg bg-amber-400/10 px-2.5 py-1.5 text-[11px] text-amber-200 ring-1 ring-amber-400/25">
                  <span className="flex items-center gap-1.5">
                    <Repeat className="h-3 w-3" />
                    Loop {loopStart !== null ? formatTime(loopStart) : '—'} →{' '}
                    {loopEnd !== null ? formatTime(loopEnd) : '—'}
                  </span>
                  <button
                    type="button"
                    onClick={onClearLoop}
                    className="font-semibold text-amber-300 hover:underline"
                  >
                    Clear
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Paper Piano Camera HUD Toggle */}
        <button
          type="button"
          onClick={(e) => {
            e.currentTarget.blur();
            onTogglePaperHud();
          }}
          className={`flex h-9 items-center gap-1.5 rounded-xl border px-2.5 text-xs font-semibold transition ${
            paperHudOpen
              ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-200 shadow-[0_0_16px_rgba(52,211,153,0.18)]'
              : 'border-white/10 bg-white/[0.04] text-slate-200 hover:border-white/20 hover:bg-white/10'
          }`}
          title="Toggle Paper Piano A4 Vision HUD"
        >
          <span className={`h-2 w-2 shrink-0 rounded-full ${paperDotClass}`} />
          <Camera className="h-3.5 w-3.5 shrink-0 text-sky-300" />
          <span className="hidden sm:inline">
            {paperSimulated ? 'Paper Sim' : 'Paper Cam'}
          </span>
          {paperState !== 'DISCONNECTED' && (
            <span
              className={`hidden rounded px-1.5 py-0.5 font-mono text-[9px] font-bold ring-1 lg:inline ${
                paperIsBent
                  ? 'bg-amber-500/20 text-amber-300 ring-amber-400/45'
                  : 'bg-emerald-500/15 text-emerald-300 ring-emerald-400/35'
              }`}
            >
              {paperIsBent ? 'BENT' : `${paperKeysLocked}/${paperTotalKeys}`}
            </span>
          )}
        </button>
      </div>
    </header>
  );
};
