import React, { useEffect, useState } from 'react';
import { Flame, Music2, Play, Radio, Sparkles } from 'lucide-react';
import type { HitFeedback, PlayMode, ScoreStats } from '../types/piano';
import { KEY_BY_MIDI, midiToNoteName } from '../music/pianoLayout';

export interface StageOverlayProps {
  playMode: PlayMode;
  isWaitingForInput: boolean;
  waitingMidis: number[];
  stats: ScoreStats;
  hitFeedbacks: HitFeedback[];
  songTitle: string;
  isPlaying: boolean;
  onStartPlay: () => void;
}

const FEEDBACK_TTL_MS = 850;

export const StageOverlay: React.FC<StageOverlayProps> = ({
  playMode,
  isWaitingForInput,
  waitingMidis,
  stats,
  hitFeedbacks,
  songTitle,
  isPlaying,
  onStartPlay,
}) => {
  const [now, setNow] = useState(() => Date.now());

  // Tick briefly while recent hit feedbacks are animating out so stale popups disappear cleanly
  useEffect(() => {
    if (hitFeedbacks.length === 0) return;
    setNow(Date.now());
    const id = window.setInterval(() => {
      setNow(Date.now());
    }, 120);
    return () => window.clearInterval(id);
  }, [hitFeedbacks]);

  const recentFeedbacks = hitFeedbacks
    .filter((fb) => now - fb.timestamp < FEEDBACK_TTL_MS)
    .slice(-6);

  const uniqueWaitingMidis = Array.from(new Set(waitingMidis)).sort((a, b) => a - b);

  return (
    <div className="pointer-events-none absolute inset-0 z-20 flex flex-col justify-between p-4 overflow-hidden">
      <style>{`
        @keyframes synthesiaFeedbackRise {
          0% { opacity: 0; transform: translate(-50%, 8px) scale(0.84); }
          18% { opacity: 1; transform: translate(-50%, -6px) scale(1.06); }
          100% { opacity: 0; transform: translate(-50%, -44px) scale(0.96); }
        }
        .synthesia-feedback-popup {
          animation: synthesiaFeedbackRise 820ms cubic-bezier(0.22, 1, 0.36, 1) forwards;
        }
      `}</style>

      {/* Top Row: Mode-Specific Live Telemetry Pills */}
      <div className="flex items-start justify-between gap-3">
        {/* Rhythm Mode Score / Combo Streak Pill */}
        {playMode === 'rhythm' && (
          <div className="flex items-center gap-3.5 rounded-2xl bg-[#090f1e]/80 backdrop-blur-md border border-white/10 px-4 py-2 shadow-[0_8px_28px_rgba(0,0,0,0.45)]">
            <div className="flex flex-col">
              <span className="text-[10px] font-semibold uppercase tracking-widest text-slate-400">
                Score
              </span>
              <span className="text-lg font-bold font-mono tabular-nums text-white leading-tight">
                {stats.score.toLocaleString()}
              </span>
            </div>

            <div className="h-7 w-px bg-white/10" />

            <div className="flex items-center gap-1.5">
              <Flame
                className={`w-4 h-4 transition-transform ${
                  stats.streak >= 5
                    ? 'text-amber-400 drop-shadow-[0_0_8px_rgba(251,191,36,0.8)] scale-110'
                    : 'text-slate-500'
                }`}
              />
              <div className="flex flex-col">
                <span className="text-[10px] font-semibold uppercase tracking-widest text-slate-400">
                  Streak
                </span>
                <span
                  className={`text-lg font-bold font-mono tabular-nums leading-tight ${
                    stats.streak >= 10
                      ? 'text-emerald-300'
                      : stats.streak >= 5
                        ? 'text-amber-300'
                        : 'text-slate-100'
                  }`}
                >
                  {stats.streak}x
                </span>
              </div>
            </div>

            <div className="h-7 w-px bg-white/10" />

            <div className="flex flex-col">
              <span className="text-[10px] font-semibold uppercase tracking-widest text-slate-400">
                Accuracy
              </span>
              <span className="text-sm font-semibold font-mono tabular-nums text-sky-300 leading-tight mt-0.5">
                {Math.round(stats.accuracy)}%
              </span>
            </div>
          </div>
        )}

        {/* Freeplay Mode Floating Banner */}
        {playMode === 'freeplay' && (
          <div className="mx-auto flex items-center gap-2.5 rounded-full bg-[#090f1e]/80 backdrop-blur-md border border-emerald-400/25 px-4 py-2 shadow-[0_8px_28px_rgba(0,0,0,0.45)]">
            <span className="relative flex h-2.5 w-2.5">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
              <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-emerald-400" />
            </span>
            <Radio className="w-3.5 h-3.5 text-emerald-300" />
            <span className="text-xs sm:text-sm font-medium text-slate-100 tracking-tight">
              Free Play — Play any key on Paper Piano, MIDI, or Keyboard
            </span>
          </div>
        )}

        {/* Watch / Practice subtle song-ready pill when paused (non-blocking) */}
        {!isPlaying && playMode !== 'freeplay' && !isWaitingForInput && (
          <div className="mx-auto mt-3 pointer-events-auto flex items-center gap-3 rounded-full bg-[#0a1122]/85 backdrop-blur-xl border border-white/12 pl-4 pr-2 py-1.5 shadow-[0_12px_36px_rgba(0,0,0,0.55)]">
            <Music2 className="w-4 h-4 text-sky-400 shrink-0" />
            <div className="flex flex-col pr-1">
              <span className="text-xs font-semibold text-white leading-tight max-w-[220px] truncate">
                {songTitle}
              </span>
              <span className="text-[10px] text-slate-400 leading-tight">
                {playMode === 'practice'
                  ? 'Wait Mode · Pauses for your keys'
                  : playMode === 'rhythm'
                    ? 'Rhythm Mode · Hit notes on time'
                    : 'Watch Mode · Press Space to play'}
              </span>
            </div>
            <button
              type="button"
              onClick={onStartPlay}
              className="flex items-center gap-1.5 rounded-full bg-gradient-to-r from-sky-400 to-emerald-400 hover:from-sky-300 hover:to-emerald-300 active:scale-95 text-slate-950 font-semibold text-xs px-3.5 py-1.5 shadow-[0_0_18px_rgba(52,211,153,0.45)] transition-all cursor-pointer"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              Play
            </button>
          </div>
        )}
      </div>

      {/* Bottom Stage Area: Hit Feedback Popups & Practice Wait Mode Pill */}
      <div className="relative flex flex-col items-center justify-end pb-2">
        {/* Animated PERFECT / GOOD / MISS Popups positioned above struck key */}
        {recentFeedbacks.map((fb) => {
          const keyDef = KEY_BY_MIDI[fb.midi];
          const leftPct = keyDef
            ? (keyDef.xNorm + keyDef.widthNorm * 0.5) * 100
            : 50;

          const label =
            fb.kind === 'perfect'
              ? 'PERFECT'
              : fb.kind === 'good'
                ? 'GOOD'
                : 'MISS';

          const styleClass =
            fb.kind === 'perfect'
              ? 'text-emerald-300 drop-shadow-[0_0_12px_rgba(52,211,153,0.95)]'
              : fb.kind === 'good'
                ? 'text-sky-300 drop-shadow-[0_0_10px_rgba(56,189,248,0.85)]'
                : 'text-rose-400 drop-shadow-[0_0_10px_rgba(251,113,133,0.75)]';

          return (
            <div
              key={fb.id}
              style={{ left: `${Math.max(8, Math.min(92, leftPct))}%` }}
              className={`synthesia-feedback-popup absolute bottom-8 whitespace-nowrap font-extrabold text-xs sm:text-sm tracking-[0.16em] ${styleClass}`}
            >
              {label}
            </div>
          );
        })}

        {/* Practice Wait Mode "Waiting for C4 + E4…" Pill */}
        {playMode === 'practice' &&
          isWaitingForInput &&
          uniqueWaitingMidis.length > 0 && (
            <div className="flex items-center gap-2 rounded-full bg-[#090f1e]/88 backdrop-blur-md border border-amber-400/40 px-4 py-1.5 shadow-[0_8px_28px_rgba(0,0,0,0.6),0_0_20px_rgba(250,204,21,0.2)]">
              <Sparkles className="w-3.5 h-3.5 text-amber-300 animate-pulse" />
              <span className="text-xs font-medium text-amber-100/90">
                Waiting for
              </span>
              <div className="flex items-center gap-1">
                {uniqueWaitingMidis.map((midi, idx) => (
                  <React.Fragment key={midi}>
                    {idx > 0 && (
                      <span className="text-xs font-semibold text-amber-300/70">
                        +
                      </span>
                    )}
                    <span className="rounded-md bg-amber-400/20 border border-amber-300/45 px-2 py-0.5 text-xs font-mono font-bold text-amber-200">
                      {midiToNoteName(midi)}
                    </span>
                  </React.Fragment>
                ))}
              </div>
              <span className="text-xs text-amber-200/70">…</span>
            </div>
          )}
      </div>
    </div>
  );
};

export default StageOverlay;
