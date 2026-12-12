import React, { useEffect, useState } from 'react';
import { Flame, Play, Radio, Sparkles } from 'lucide-react';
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

  const showWaitPrompt =
    playMode === 'practice' && isWaitingForInput && uniqueWaitingMidis.length > 0;

  return (
    <div className="pointer-events-none absolute inset-0 z-20 flex flex-col justify-between p-3 overflow-hidden">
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

      {/* Top-Left Dock: Compact mode telemetry pills (never collide with top-center lyric or top-right PaperCamHud) */}
      <div className="flex flex-wrap items-start gap-2 max-w-[calc(100%-340px)]">
        {/* Rhythm Mode Score / Combo Streak Pill */}
        {playMode === 'rhythm' && (
          <div className="flex items-center gap-3 rounded-xl bg-[#090f1e]/82 backdrop-blur-md border border-white/10 px-3 py-1.5 shadow-[0_8px_24px_rgba(0,0,0,0.45)]">
            <div className="flex flex-col">
              <span className="text-[9px] font-semibold uppercase tracking-widest text-slate-400 leading-none">
                Score
              </span>
              <span className="mt-0.5 text-sm font-bold font-mono tabular-nums text-white leading-none">
                {stats.score.toLocaleString()}
              </span>
            </div>

            <div className="h-6 w-px bg-white/10" />

            <div className="flex items-center gap-1.5">
              <Flame
                className={`w-3.5 h-3.5 transition-transform ${
                  stats.streak >= 5
                    ? 'text-amber-400 drop-shadow-[0_0_8px_rgba(251,191,36,0.8)] scale-110'
                    : 'text-slate-500'
                }`}
              />
              <div className="flex flex-col">
                <span className="text-[9px] font-semibold uppercase tracking-widest text-slate-400 leading-none">
                  Streak
                </span>
                <span
                  className={`mt-0.5 text-sm font-bold font-mono tabular-nums leading-none ${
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

            <div className="h-6 w-px bg-white/10" />

            <div className="flex flex-col">
              <span className="text-[9px] font-semibold uppercase tracking-widest text-slate-400 leading-none">
                Acc
              </span>
              <span className="mt-0.5 text-sm font-semibold font-mono tabular-nums text-sky-300 leading-none">
                {Math.round(stats.accuracy)}%
              </span>
            </div>
          </div>
        )}

        {/* Practice Wait Mode Compact Single/Chord Prompt (top-left, clear of falling notes & lyric pill) */}
        {showWaitPrompt && (
          <div className="flex items-center gap-2 rounded-full bg-[#090f1e]/86 backdrop-blur-md border border-amber-400/40 px-3 py-1.5 shadow-[0_8px_24px_rgba(0,0,0,0.55),0_0_16px_rgba(250,204,21,0.18)]">
            <Sparkles className="w-3.5 h-3.5 text-amber-300 animate-pulse shrink-0" />
            <span className="text-xs font-medium text-amber-100/90 whitespace-nowrap">
              Press
            </span>
            <div className="flex items-center gap-1">
              {uniqueWaitingMidis.map((midi, idx) => (
                <React.Fragment key={midi}>
                  {idx > 0 && (
                    <span className="text-[11px] font-semibold text-amber-300/70">
                      +
                    </span>
                  )}
                  <span className="rounded-md bg-amber-400/20 border border-amber-300/45 px-1.5 py-0.5 text-xs font-mono font-bold text-amber-200 leading-none whitespace-nowrap">
                    {midiToNoteName(midi)}
                  </span>
                </React.Fragment>
              ))}
            </div>
          </div>
        )}

        {/* Freeplay Mode Compact Top-Left Pill */}
        {playMode === 'freeplay' && (
          <div className="flex items-center gap-2 rounded-full bg-[#090f1e]/82 backdrop-blur-md border border-emerald-400/25 px-3.5 py-1.5 shadow-[0_8px_24px_rgba(0,0,0,0.45)]">
            <span className="relative flex h-2 w-2 shrink-0">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-400" />
            </span>
            <Radio className="w-3.5 h-3.5 text-emerald-300 shrink-0" />
            <span className="text-xs font-medium text-slate-100 tracking-tight whitespace-nowrap">
              Free Play — Paper Piano, MIDI, or Keyboard
            </span>
          </div>
        )}
      </div>

      {/* Bottom Stage Area: Hit Feedback Popups & Subtle Bottom-Left Idle Hint */}
      <div className="relative flex items-end justify-start pb-1">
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

        {/* Non-intrusive Bottom-Left Idle Hint (never covers falling notes or right-side HUD) */}
        {!isPlaying && playMode !== 'freeplay' && !isWaitingForInput && (
          <button
            type="button"
            onClick={onStartPlay}
            aria-label={`Play ${songTitle}`}
            className="pointer-events-auto inline-flex items-center gap-1.5 rounded-full bg-[#090f1e]/72 hover:bg-[#0f1830]/88 backdrop-blur-md border border-white/10 hover:border-sky-400/35 px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:text-white shadow-[0_4px_16px_rgba(0,0,0,0.4)] transition-colors cursor-pointer"
          >
            <Play className="w-3 h-3 text-emerald-400 fill-current shrink-0" />
            <span>Press</span>
            <kbd className="rounded bg-white/10 border border-white/15 px-1.5 py-0.5 text-[10px] font-mono text-slate-200 leading-none">
              Space
            </kbd>
            <span>to play</span>
          </button>
        )}
      </div>
    </div>
  );
};

export default StageOverlay;
