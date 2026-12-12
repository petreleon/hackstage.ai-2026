import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  ChevronDown,
  Gauge,
  ListMusic,
  Loader2,
  Minus,
  Music,
  Pause,
  Play,
  Plus,
  Power,
  Repeat,
  RotateCcw,
  SlidersHorizontal,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import type { PaperLockState, Song, TimbreId } from '../types/piano';

export interface TopTransportBarProps {
  song: Song;
  currentTime: number;
  isPlaying: boolean;
  tempoScale: number;
  loopStart: number | null;
  loopEnd: number | null;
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
  browserCameraActive: boolean;
  browserCameraLoading: boolean;
  paperKeysLocked?: number;
  paperTotalKeys?: number;
  paperIsBent?: boolean;
  paperRecording?: boolean;
  midiDevices: string[];
  onOpenSongLibrary: () => void;
  onTogglePlay: () => void;
  onRestart: () => void;
  onSeek: (timeSec: number) => void;
  onTempoChange: (scale: number) => void;
  onSetLoopA: () => void;
  onSetLoopB: () => void;
  onClearLoop: () => void;
  onToggleHand: (hand: 'left' | 'right') => void;
  onVolumeChange: (v: number) => void;
  onTimbreChange: (t: TimbreId) => void;
  onToggleSustain: () => void;
  onToggleMetronome: () => void;
  onToggleNoteLabels: () => void;
  onToggleFingerNumbers: () => void;
  onTogglePcShortcuts: () => void;
  onTogglePaperHud: () => void;
  onStartBrowserAi: () => void;
  onStopBrowserAi: () => void;
  onExitProject: () => void;
}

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
  activeHands,
  volume,
  timbre,
  sustain,
  metronome,
  showNoteLabels,
  showFingerNumbers,
  showPcShortcuts,
  paperState,
  paperSimulated: _paperSimulated,
  paperHudOpen,
  browserCameraActive,
  browserCameraLoading,
  paperKeysLocked = 0,
  paperTotalKeys = 25,
  paperIsBent = false,
  paperRecording = false,
  midiDevices,
  onOpenSongLibrary,
  onTogglePlay,
  onRestart,
  onSeek,
  onTempoChange,
  onSetLoopA,
  onSetLoopB,
  onClearLoop,
  onToggleHand,
  onVolumeChange,
  onTimbreChange,
  onToggleSustain,
  onToggleMetronome,
  onToggleNoteLabels,
  onToggleFingerNumbers,
  onTogglePcShortcuts,
  onTogglePaperHud,
  onStartBrowserAi,
  onStopBrowserAi,
  onExitProject,
}) => {
  const [tempoPopoverOpen, setTempoPopoverOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [hoverInfo, setHoverInfo] = useState<{ pct: number; time: number } | null>(null);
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
  const loopStartPct =
    loopStart !== null ? Math.max(0, Math.min(100, (loopStart / duration) * 100)) : null;
  const loopEndPct =
    loopEnd !== null ? Math.max(0, Math.min(100, (loopEnd / duration) * 100)) : null;
  const hasLoop = loopStart !== null || loopEnd !== null;
  const effectiveBpm = Math.round(song.bpm * tempoScale);
  const tempoPct = Math.round(tempoScale * 100);

  const clientXToRatio = (clientX: number): number | null => {
    const el = scrubberRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return null;
    return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  };

  const handleScrubPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingScrubRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    const ratio = clientXToRatio(e.clientX);
    if (ratio !== null) {
      onSeek(ratio * duration);
      setHoverInfo({ pct: ratio * 100, time: ratio * duration });
    }
  };

  const handleScrubPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const ratio = clientXToRatio(e.clientX);
    if (ratio === null) return;
    setHoverInfo({ pct: ratio * 100, time: ratio * duration });
    if (draggingScrubRef.current) {
      onSeek(ratio * duration);
    }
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
    <header className="relative z-30 flex shrink-0 select-none flex-col border-b border-white/10 bg-[#0a0f1d]/94 backdrop-blur-xl">
      {/* ROW 1: Primary Transport & Controls (52px, scrollable horizontally below lg, zero-overlap everywhere) */}
      <div className="no-scrollbar flex h-[52px] w-full items-center justify-between gap-2 overflow-x-auto pl-[max(0.75rem,env(safe-area-inset-left))] pr-[max(0.75rem,env(safe-area-inset-right))] lg:overflow-visible">
        {/* LEFT: Compact Brand + Song Picker (never crushes on mobile; truncates cleanly on desktop) */}
        <div className="flex shrink-0 items-center gap-2 lg:min-w-0 lg:flex-1 lg:overflow-hidden">
          <div className="flex shrink-0 items-center gap-2">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400/25 via-cyan-500/15 to-emerald-400/25 ring-1 ring-white/15 shadow-[0_0_14px_rgba(56,189,248,0.16)]">
              <Music className="h-4 w-4 text-emerald-300" />
            </div>
            <div className="hidden items-center gap-1.5 xl:flex">
              <span className="whitespace-nowrap text-[13px] font-semibold tracking-tight text-slate-100">
                PaperSynthesia
              </span>
              <span className="whitespace-nowrap rounded bg-white/8 px-1.5 py-0.5 font-mono text-[9.5px] font-medium text-sky-300 ring-1 ring-white/10">
                A4
              </span>
            </div>
          </div>

          <div className="h-5 w-px shrink-0 bg-white/10" />

          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onOpenSongLibrary();
            }}
            className="group flex w-[160px] shrink-0 items-center gap-2 overflow-hidden rounded-xl border border-white/10 bg-white/[0.04] px-2.5 py-1 text-left transition hover:border-sky-400/40 hover:bg-white/[0.08] sm:w-[190px] lg:w-auto lg:min-w-0 lg:max-w-[220px] lg:flex-1"
            title={`${song.title} · ${effectiveBpm} BPM — Open Song Library`}
          >
            <ListMusic className="h-3.5 w-3.5 shrink-0 text-sky-400 transition group-hover:text-emerald-300" />
            <div className="min-w-0 flex-1 overflow-hidden">
              <div className="truncate text-xs font-semibold leading-tight text-slate-100">
                {song.title}
              </div>
              <div className="truncate font-mono text-[10px] leading-tight text-slate-400">
                {effectiveBpm} BPM · {song.difficulty}
              </div>
            </div>
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-slate-400 transition group-hover:text-slate-200" />
          </button>
        </div>

        {/* CENTER: Primary Camera Web + Transport Cluster + Compact Tempo Pill + Practice Badge (strictly shrink-0) */}
        <div className="flex shrink-0 items-center gap-1.5">
          {/* Primary #1 Option: Camera Web (Browser AI) */}
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              if (browserCameraActive) {
                onStopBrowserAi();
              } else {
                onStartBrowserAi();
              }
            }}
            className={`flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-3.5 text-xs font-semibold tracking-wide transition ${
              browserCameraLoading
                ? 'border border-emerald-400/50 bg-emerald-500/20 text-emerald-100'
                : browserCameraActive
                  ? 'border border-emerald-400/60 bg-emerald-500/20 text-emerald-100 shadow-[0_0_16px_rgba(52,211,153,0.3)] hover:bg-emerald-500/30'
                  : 'bg-gradient-to-r from-emerald-400 to-sky-400 text-slate-950 shadow-[0_0_18px_rgba(52,211,153,0.42)] hover:brightness-110'
            }`}
            title={
              browserCameraActive
                ? 'Camera web activă — click pentru a opri'
                : 'Pornește camera web (AI 100% în browser)'
            }
            aria-label={browserCameraActive ? 'Oprește camera web' : 'Pornește camera web'}
          >
            {browserCameraLoading ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-300" />
            ) : browserCameraActive ? (
              <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.95)]" />
            ) : (
              <Camera className="h-3.5 w-3.5" />
            )}
            <span>
              {browserCameraLoading
                ? 'Camera…'
                : browserCameraActive
                  ? 'Camera LIVE'
                  : 'Camera Web'}
            </span>
          </button>

          {/* Restart */}
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onRestart();
            }}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-white/10 bg-white/[0.04] text-slate-300 transition hover:border-white/20 hover:bg-white/10 hover:text-white"
            title="Restart song (R)"
            aria-label="Restart song"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>

          {/* Play / Pause */}
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onTogglePlay();
            }}
            className={`flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-3.5 text-xs font-semibold tracking-wide transition ${
              isPlaying
                ? 'bg-gradient-to-r from-sky-500 to-emerald-400 text-slate-950 shadow-[0_0_18px_rgba(52,211,153,0.42)] hover:brightness-110'
                : 'bg-gradient-to-r from-emerald-400 to-cyan-400 text-slate-950 shadow-[0_0_16px_rgba(56,189,248,0.38)] hover:brightness-110'
            }`}
            title="Play / Pause (Space)"
            aria-label={isPlaying ? 'Pause' : 'Play'}
          >
            {isPlaying ? (
              <Pause className="h-3.5 w-3.5 fill-current" />
            ) : (
              <Play className="h-3.5 w-3.5 fill-current" />
            )}
            <span>{isPlaying ? 'Pause' : 'Play'}</span>
          </button>

          {/* Compact Tempo Pill opening stepper + slider popover */}
          <div ref={tempoRef} className="relative shrink-0">
            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                setTempoPopoverOpen((v) => !v);
              }}
              className={`flex h-8 shrink-0 items-center gap-1 whitespace-nowrap rounded-xl border px-2.5 font-mono text-[11px] font-semibold transition ${
                tempoPopoverOpen || tempoPct !== 100
                  ? 'border-sky-400/45 bg-sky-500/15 text-sky-200'
                  : 'border-white/10 bg-white/[0.04] text-slate-200 hover:border-white/20 hover:bg-white/10'
              }`}
              title="Adjust playback speed (50%–150%)"
              aria-label="Playback speed"
            >
              <Gauge className="h-3.5 w-3.5 text-sky-400" />
              <span>{tempoPct}%</span>
            </button>

            {tempoPopoverOpen && (
              <div className="fixed left-1/2 top-[58px] z-50 w-60 -translate-x-1/2 rounded-2xl border border-white/15 bg-[#0e1526]/96 p-3.5 shadow-2xl backdrop-blur-xl lg:absolute lg:top-10">
                <div className="mb-2.5 flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-300">Playback Speed</span>
                  <span className="font-mono font-semibold text-sky-300">
                    {tempoPct}% · {effectiveBpm} BPM
                  </span>
                </div>

                <div className="mb-2.5 flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      onTempoChange(Math.max(0.5, Math.round((tempoScale - 0.1) * 100) / 100))
                    }
                    className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-300 transition hover:bg-white/10 hover:text-white"
                    aria-label="Decrease tempo 10%"
                  >
                    <Minus className="h-3.5 w-3.5" />
                  </button>
                  <input
                    type="range"
                    min={50}
                    max={150}
                    step={5}
                    value={tempoPct}
                    onChange={(e) => onTempoChange(Number(e.target.value) / 100)}
                    className="studio-slider flex-1"
                  />
                  <button
                    type="button"
                    onClick={() =>
                      onTempoChange(Math.min(1.5, Math.round((tempoScale + 0.1) * 100) / 100))
                    }
                    className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-300 transition hover:bg-white/10 hover:text-white"
                    aria-label="Increase tempo 10%"
                  >
                    <Plus className="h-3.5 w-3.5" />
                  </button>
                </div>

                <div className="grid grid-cols-4 gap-1">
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

          {/* Practice Mode Badge */}
          <div
            className="flex shrink-0 items-center rounded-xl border border-emerald-400/30 bg-gradient-to-r from-sky-500/20 to-emerald-500/20 px-2.5 py-1 text-[11px] font-semibold text-emerald-100 ring-1 ring-white/10"
            title="Practice Wait Mode: pauses until you press target keys"
          >
            Practice
          </div>
        </div>

        {/* RIGHT: L/R Hands + Settings + Paper Cam HUD Toggle (strictly shrink-0) */}
        <div className="flex shrink-0 items-center gap-1.5">
          {/* Left / Right Hand Toggles */}
          <div className="flex shrink-0 items-center gap-0.5 rounded-xl border border-white/10 bg-white/[0.04] p-0.5">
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

          {/* Audio & Stage Settings Popover */}
          <div ref={settingsRef} className="relative shrink-0">
            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                setSettingsOpen((v) => !v);
              }}
              className={`flex h-8 w-8 items-center justify-center rounded-xl border transition ${
                settingsOpen
                  ? 'border-sky-400/50 bg-sky-500/15 text-sky-200'
                  : 'border-white/10 bg-white/[0.04] text-slate-300 hover:border-white/20 hover:bg-white/10 hover:text-white'
              }`}
              title="Audio, Display & Loop Settings"
              aria-label="Audio & Visual Settings"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
            </button>

            {settingsOpen && (
              <div className="fixed right-3 top-[58px] z-50 max-h-[calc(100dvh-72px)] w-72 overflow-y-auto rounded-2xl border border-white/15 bg-[#0d1424]/96 p-4 shadow-2xl backdrop-blur-xl lg:absolute lg:right-0 lg:top-10">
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
                    {
                      label: 'Note Labels (C4, D4)',
                      checked: showNoteLabels,
                      onToggle: onToggleNoteLabels,
                    },
                    {
                      label: 'Finger Numbers (1–5)',
                      checked: showFingerNumbers,
                      onToggle: onToggleFingerNumbers,
                    },
                    {
                      label: 'PC Keyboard Hints',
                      checked: showPcShortcuts,
                      onToggle: onTogglePcShortcuts,
                    },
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
                          item.checked
                            ? 'justify-end bg-emerald-500/75'
                            : 'justify-start bg-white/15'
                        }`}
                      >
                        <span className="h-4 w-4 rounded-full bg-white shadow" />
                      </span>
                    </button>
                  ))}
                </div>

                {/* A-B Loop Controls inside Settings */}
                <div className="mt-3 border-t border-white/10 pt-3">
                  <div className="mb-2 flex items-center justify-between text-[11px] text-slate-300">
                    <span className="flex items-center gap-1.5 font-medium">
                      <Repeat className="h-3.5 w-3.5 text-amber-300" />
                      A-B Section Loop
                    </span>
                    <span className="font-mono text-[10px] text-amber-200/80">
                      {hasLoop
                        ? `${loopStart !== null ? formatTime(loopStart) : '—'} → ${
                            loopEnd !== null ? formatTime(loopEnd) : '—'
                          }`
                        : 'Off'}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    <button
                      type="button"
                      onClick={onSetLoopA}
                      className="rounded-lg bg-white/6 py-1.5 text-[11px] font-semibold text-slate-200 transition hover:bg-amber-500/20 hover:text-amber-200"
                    >
                      Set A
                    </button>
                    <button
                      type="button"
                      onClick={onSetLoopB}
                      className="rounded-lg bg-white/6 py-1.5 text-[11px] font-semibold text-slate-200 transition hover:bg-amber-500/20 hover:text-amber-200"
                    >
                      Set B
                    </button>
                    <button
                      type="button"
                      onClick={onClearLoop}
                      disabled={!hasLoop}
                      className="rounded-lg bg-white/6 py-1.5 text-[11px] font-semibold text-slate-300 transition hover:bg-white/12 disabled:opacity-40"
                    >
                      Clear
                    </button>
                  </div>
                </div>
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
            className={`flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-xl border px-2.5 text-xs font-semibold transition ${
              paperRecording
                ? 'border-rose-400/60 bg-rose-500/18 text-rose-100 shadow-[0_0_16px_rgba(244,63,94,0.3)]'
                : paperHudOpen
                  ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-200 shadow-[0_0_16px_rgba(52,211,153,0.18)]'
                  : 'border-white/10 bg-white/[0.04] text-slate-200 hover:border-white/20 hover:bg-white/10'
            }`}
            title={paperRecording ? 'Recording active — toggle Paper Piano HUD' : 'Toggle Paper Piano A4 Vision HUD'}
          >
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                paperRecording
                  ? 'bg-rose-500 animate-pulse shadow-[0_0_8px_rgba(244,63,94,0.95)]'
                  : paperDotClass
              }`}
            />
            <Camera className="h-3.5 w-3.5 shrink-0 text-sky-300" />
            <span>Cam HUD</span>
            {paperRecording ? (
              <span className="rounded bg-rose-500/30 px-1.5 py-0.5 font-mono text-[9px] font-bold tracking-wider text-rose-100 ring-1 ring-rose-400/60">
                REC
              </span>
            ) : (
              paperState !== 'DISCONNECTED' && (
                <span
                  className={`hidden rounded px-1.5 py-0.5 font-mono text-[9px] font-bold ring-1 xl:inline ${
                    paperIsBent
                      ? 'bg-amber-500/20 text-amber-300 ring-amber-400/45'
                      : 'bg-emerald-500/15 text-emerald-300 ring-emerald-400/35'
                  }`}
                >
                  {paperIsBent ? 'BENT' : `${paperKeysLocked}/${paperTotalKeys}`}
                </span>
              )
            )}
          </button>

          {/* Compact Exit Project Button (Q shortcut) */}
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onExitProject();
            }}
            className="flex h-8 shrink-0 items-center gap-1 whitespace-nowrap rounded-xl border border-rose-400/30 bg-rose-500/12 px-2 text-xs font-semibold text-rose-200 transition hover:border-rose-400/60 hover:bg-rose-500/25 hover:text-white"
            title="Ieșire din proiect (tasta Q)"
            aria-label="Exit project (Q)"
          >
            <Power className="h-3.5 w-3.5 shrink-0 text-rose-300" />
            <span className="font-mono text-[10px] font-bold">Q</span>
          </button>
        </div>
      </div>

      {/* ROW 2: Slim Full-Width Synthesia Timeline Scrubber Strip (24px) */}
      <div className="relative flex h-[24px] w-full items-center gap-2.5 border-t border-white/[0.06] bg-[#070b15]/88 pl-[max(0.75rem,env(safe-area-inset-left))] pr-[max(0.75rem,env(safe-area-inset-right))]">
        <span className="w-8 shrink-0 text-right font-mono text-[10px] tabular-nums text-slate-300">
          {formatTime(currentTime)}
        </span>

        {/* Spacious Interactive Progress Scrubber */}
        <div
          ref={scrubberRef}
          onPointerDown={handleScrubPointerDown}
          onPointerMove={handleScrubPointerMove}
          onPointerUp={handleScrubPointerUp}
          onPointerLeave={() => {
            if (!draggingScrubRef.current) setHoverInfo(null);
          }}
          className="group relative flex h-full flex-1 cursor-pointer items-center"
          title="Click or drag anywhere to seek"
        >
          <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-white/10 transition-[height] group-hover:h-2">
            {/* A-B Loop Range Highlight */}
            {loopStartPct !== null && loopEndPct !== null && loopEndPct > loopStartPct && (
              <div
                className="absolute inset-y-0 bg-amber-400/40"
                style={{
                  left: `${loopStartPct}%`,
                  width: `${loopEndPct - loopStartPct}%`,
                }}
              />
            )}
            {/* Played Progress Fill */}
            <div
              className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-sky-400 to-emerald-400"
              style={{ width: `${progressPct}%` }}
            />
          </div>

          {/* Loop A / B Ticks */}
          {loopStartPct !== null && (
            <div
              className="pointer-events-none absolute top-1 h-4 w-0.5 bg-amber-300"
              style={{ left: `${loopStartPct}%` }}
            />
          )}
          {loopEndPct !== null && (
            <div
              className="pointer-events-none absolute top-1 h-4 w-0.5 bg-amber-300"
              style={{ left: `${loopEndPct}%` }}
            />
          )}

          {/* Hover Time Tooltip */}
          {hoverInfo && (
            <div
              className="pointer-events-none absolute top-6 z-40 -translate-x-1/2 rounded-md border border-white/15 bg-[#0b1120]/95 px-1.5 py-0.5 font-mono text-[9.5px] text-sky-200 shadow-lg"
              style={{ left: `${Math.max(3, Math.min(97, hoverInfo.pct))}%` }}
            >
              {formatTime(hoverInfo.time)}
            </div>
          )}

          {/* Glowing Scrubber Thumb */}
          <div
            className="pointer-events-none absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border border-white/80 bg-emerald-300 shadow-[0_0_10px_rgba(52,211,153,0.9)] transition-transform group-hover:scale-115"
            style={{ left: `${progressPct}%` }}
          />
        </div>

        <span className="w-8 shrink-0 font-mono text-[10px] tabular-nums text-slate-400">
          {formatTime(duration)}
        </span>

        {/* Compact A-B Loop Mini-Buttons */}
        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onSetLoopA();
            }}
            className={`flex h-4.5 w-5 items-center justify-center rounded font-mono text-[9.5px] font-bold transition ${
              loopStart !== null
                ? 'bg-amber-400/25 text-amber-200 ring-1 ring-amber-400/50'
                : 'bg-white/[0.05] text-slate-400 hover:bg-white/10 hover:text-slate-200'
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
            className={`flex h-4.5 w-5 items-center justify-center rounded font-mono text-[9.5px] font-bold transition ${
              loopEnd !== null
                ? 'bg-amber-400/25 text-amber-200 ring-1 ring-amber-400/50'
                : 'bg-white/[0.05] text-slate-400 hover:bg-white/10 hover:text-slate-200'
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
              className="flex h-4.5 w-4.5 items-center justify-center rounded bg-amber-500/15 text-amber-300 transition hover:bg-amber-500/25 hover:text-white"
              title="Clear A-B Loop"
              aria-label="Clear loop"
            >
              <X className="h-2.5 w-2.5" />
            </button>
          )}
        </div>
      </div>

      {/* Subtle bottom studio hairline */}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-px bg-gradient-to-r from-sky-500/20 via-emerald-400/25 to-sky-500/20" />
    </header>
  );
};
