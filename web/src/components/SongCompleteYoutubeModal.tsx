import React from 'react';
import { ExternalLink, RotateCcw, Trophy, X } from 'lucide-react';
import type { ScoreStats } from '../types/piano';

export interface SongCompleteYoutubeModalProps {
  open: boolean;
  songTitle: string;
  youtubeVideoId: string;
  stats: ScoreStats;
  onReplay: () => void;
  onClose: () => void;
}

export const SongCompleteYoutubeModal: React.FC<SongCompleteYoutubeModalProps> = ({
  open,
  songTitle,
  youtubeVideoId,
  stats,
  onReplay,
  onClose,
}) => {
  if (!open) {
    return null;
  }

  const embedUrl = `https://www.youtube.com/embed/${youtubeVideoId}?autoplay=1&rel=0&modestbranding=1`;
  const watchUrl = `https://www.youtube.com/watch?v=${youtubeVideoId}`;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-md"
      role="dialog"
      aria-modal="true"
      aria-labelledby="song-complete-youtube-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl overflow-hidden rounded-3xl border border-emerald-400/30 bg-[#0b1120]/96 shadow-[0_28px_90px_rgba(0,0,0,0.85),0_0_45px_rgba(52,211,153,0.16)]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between gap-3 border-b border-white/10 px-5 py-4">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-emerald-400/25 to-sky-400/25 ring-1 ring-emerald-400/45 shadow-[0_0_20px_rgba(52,211,153,0.25)]">
              <Trophy className="h-5 w-5 text-emerald-300" />
            </div>
            <div className="min-w-0">
              <h2
                id="song-complete-youtube-title"
                className="truncate text-base font-bold tracking-tight text-white sm:text-lg"
              >
                Bravo! Ai cântat toată piesa!
              </h2>
              <p className="truncate text-xs text-slate-300">
                {songTitle} · <span className="font-mono text-emerald-300">{stats.totalHit} note</span> · Acum ascultă piesa completă
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-white/10 bg-white/[0.04] text-slate-300 transition hover:bg-white/10 hover:text-white"
            aria-label="Închide"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* 16:9 YouTube Player */}
        <div className="relative aspect-video w-full bg-black">
          <iframe
            className="h-full w-full"
            src={embedUrl}
            title={`${songTitle} — YouTube`}
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
            referrerPolicy="strict-origin-when-cross-origin"
            allowFullScreen
          />
        </div>

        {/* Footer Actions */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 bg-[#080d19]/92 px-5 py-3.5">
          <button
            type="button"
            onClick={onReplay}
            className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-emerald-400 to-cyan-400 px-4 py-2 text-xs font-semibold text-slate-950 shadow-[0_0_18px_rgba(52,211,153,0.35)] transition hover:brightness-110"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Cântă din nou</span>
          </button>

          <div className="flex items-center gap-2">
            <a
              href={watchUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 rounded-xl border border-rose-400/35 bg-rose-500/15 px-3.5 py-2 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25 hover:text-white"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              <span>Deschide pe YouTube</span>
            </a>

            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-white/10 bg-white/[0.05] px-3.5 py-2 text-xs font-semibold text-slate-200 transition hover:bg-white/10 hover:text-white"
            >
              Închide
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export default SongCompleteYoutubeModal;
