import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Clock,
  FileAudio,
  Music2,
  Search,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import { parseMidiFile } from '../music/midiParser';
import type { Song } from '../types/piano';

export interface SongLibraryDrawerProps {
  open: boolean;
  songs: Song[];
  activeSongId: string;
  onClose: () => void;
  onSelectSong: (song: Song) => void;
  onImportSong: (song: Song) => void;
}

type DifficultyFilter = 'All' | 'Beginner' | 'Intermediate' | 'Advanced';

const DIFFICULTY_FILTERS: DifficultyFilter[] = ['All', 'Beginner', 'Intermediate', 'Advanced'];

function formatDuration(sec: number): string {
  const safe = Math.max(0, Math.round(sec));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s.toString().padStart(2, '0')}`;
}

function difficultyBadgeClass(diff: Song['difficulty']): string {
  switch (diff) {
    case 'Beginner':
      return 'bg-emerald-500/15 text-emerald-300 ring-emerald-400/30';
    case 'Intermediate':
      return 'bg-sky-500/15 text-sky-300 ring-sky-400/30';
    case 'Advanced':
      return 'bg-violet-500/15 text-violet-300 ring-violet-400/30';
  }
}

export const SongLibraryDrawer: React.FC<SongLibraryDrawerProps> = ({
  open,
  songs,
  activeSongId,
  onClose,
  onSelectSong,
  onImportSong,
}) => {
  const [query, setQuery] = useState('');
  const [difficulty, setDifficulty] = useState<DifficultyFilter>('All');
  const [dragActive, setDragActive] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [importSuccess, setImportSuccess] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [open, onClose]);

  const filteredSongs = useMemo(() => {
    const q = query.trim().toLowerCase();
    return songs.filter((song) => {
      if (difficulty !== 'All' && song.difficulty !== difficulty) return false;
      if (!q) return true;
      return (
        song.title.toLowerCase().includes(q) ||
        song.artist.toLowerCase().includes(q) ||
        song.description.toLowerCase().includes(q)
      );
    });
  }, [songs, query, difficulty]);

  const handleMidiFile = async (file: File) => {
    setImportError(null);
    setImportSuccess(null);

    if (!/\.(mid|midi)$/i.test(file.name)) {
      setImportError('Please select a Standard MIDI file (.mid or .midi).');
      return;
    }

    try {
      const buffer = await file.arrayBuffer();
      const parsed = parseMidiFile(buffer, file.name);
      if (!parsed.notes.length) {
        setImportError('No playable notes were found in this MIDI file.');
        return;
      }
      onImportSong(parsed);
      setImportSuccess(`Imported "${parsed.title}" (${parsed.notes.length} notes mapped to F3–F5)`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to parse MIDI file.';
      setImportError(msg);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleMidiFile(file);
    }
  };

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex">
      {/* Backdrop */}
      <div
        className="fixed inset-0 bg-black/60 backdrop-blur-sm transition-opacity"
        onClick={onClose}
        aria-hidden="true"
      />

      {/* Slide-over drawer */}
      <aside
        className="relative z-10 flex h-full w-full max-w-md flex-col border-r border-white/10 bg-[#0b1120]/96 shadow-[20px_0_60px_rgba(0,0,0,0.65)] backdrop-blur-2xl"
        role="dialog"
        aria-modal="true"
        aria-label="Song Library"
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-white/10 px-5 py-4">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold tracking-tight text-white">
              <Music2 className="h-4 w-4 text-emerald-400" />
              Song Library
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              All arrangements fitted for the compact A4 F3–F5 keyboard
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-300 transition hover:bg-white/10 hover:text-white"
            aria-label="Close Song Library"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Search + Difficulty Filters */}
        <div className="space-y-3 border-b border-white/10 px-5 py-3.5">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search songs, composers..."
              className="w-full rounded-xl border border-white/10 bg-white/[0.04] py-2 pl-9 pr-8 text-xs text-slate-100 placeholder-slate-500 outline-none transition focus:border-sky-400/50 focus:bg-white/[0.07]"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery('')}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white"
                aria-label="Clear search"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {DIFFICULTY_FILTERS.map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => setDifficulty(d)}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                  difficulty === d
                    ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/45'
                    : 'bg-white/[0.04] text-slate-400 hover:bg-white/[0.08] hover:text-slate-200'
                }`}
              >
                {d}
              </button>
            ))}
          </div>
        </div>

        {/* Song List */}
        <div className="flex-1 space-y-2.5 overflow-y-auto px-5 py-4">
          {filteredSongs.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-white/10 px-4 py-10 text-center text-xs text-slate-400">
              No songs match your search filter.
            </div>
          ) : (
            filteredSongs.map((song) => {
              const isActive = song.id === activeSongId;
              const isHacka2 = song.source === 'hacka2';
              const isMidi = song.source === 'midi';

              return (
                <button
                  key={song.id}
                  type="button"
                  onClick={() => {
                    onSelectSong(song);
                    onClose();
                  }}
                  className={`group relative w-full rounded-2xl border p-3.5 text-left transition ${
                    isActive
                      ? 'border-emerald-400/50 bg-gradient-to-br from-emerald-500/14 via-sky-500/10 to-transparent shadow-[0_0_24px_rgba(52,211,153,0.14)]'
                      : 'border-white/8 bg-white/[0.025] hover:border-sky-400/35 hover:bg-white/[0.06]'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="truncate text-sm font-semibold text-white">
                          {song.title}
                        </span>
                        {isHacka2 && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-gradient-to-r from-emerald-500/25 to-sky-500/25 px-2 py-0.5 text-[10px] font-semibold text-emerald-200 ring-1 ring-emerald-400/45">
                            <Sparkles className="h-2.5 w-2.5" />
                            HACKA_2 Guided
                          </span>
                        )}
                        {isMidi && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold text-amber-200 ring-1 ring-amber-400/35">
                            <FileAudio className="h-2.5 w-2.5" />
                            MIDI
                          </span>
                        )}
                      </div>
                      <div className="mt-0.5 text-xs text-slate-400">{song.artist}</div>
                    </div>

                    <div className="flex shrink-0 items-center gap-1.5">
                      <span
                        className={`rounded-md px-2 py-0.5 text-[10px] font-semibold ring-1 ${difficultyBadgeClass(
                          song.difficulty
                        )}`}
                      >
                        {song.difficulty}
                      </span>
                      {isActive && (
                        <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-400 text-slate-950">
                          <Check className="h-3 w-3 stroke-[3]" />
                        </span>
                      )}
                    </div>
                  </div>

                  <p className="mt-2 line-clamp-2 text-[11px] leading-relaxed text-slate-400">
                    {song.description}
                  </p>

                  <div className="mt-2.5 flex items-center gap-3 font-mono text-[10px] text-slate-400">
                    <span className="text-sky-300">{song.bpm} BPM</span>
                    <span>·</span>
                    <span className="inline-flex items-center gap-1">
                      <Clock className="h-3 w-3 text-slate-500" />
                      {formatDuration(song.duration)}
                    </span>
                    <span>·</span>
                    <span>{song.notes.length} notes</span>
                    <span>·</span>
                    <span>
                      {song.timeSignature[0]}/{song.timeSignature[1]}
                    </span>
                  </div>
                </button>
              );
            })
          )}
        </div>

        {/* Drag & Drop MIDI Import Footer */}
        <div className="border-t border-white/10 bg-[#080d18]/90 px-5 py-4">
          <input
            ref={fileInputRef}
            type="file"
            accept=".mid,.midi,audio/midi,audio/x-midi"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) {
                void handleMidiFile(file);
              }
              e.target.value = '';
            }}
          />
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className={`cursor-pointer rounded-2xl border border-dashed p-3.5 text-center transition ${
              dragActive
                ? 'border-emerald-400 bg-emerald-500/15'
                : 'border-white/15 bg-white/[0.03] hover:border-sky-400/45 hover:bg-white/[0.06]'
            }`}
          >
            <div className="flex items-center justify-center gap-2 text-xs font-semibold text-slate-200">
              <Upload className="h-4 w-4 text-sky-400" />
              <span>Import Standard MIDI (.mid)</span>
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              Drop a .mid file here or click to browse — auto-folds into F3–F5
            </p>
          </div>

          {importError && (
            <div className="mt-2 rounded-lg bg-rose-500/15 px-3 py-1.5 text-[11px] text-rose-200 ring-1 ring-rose-400/30">
              {importError}
            </div>
          )}
          {importSuccess && (
            <div className="mt-2 rounded-lg bg-emerald-500/15 px-3 py-1.5 text-[11px] text-emerald-200 ring-1 ring-emerald-400/30">
              {importSuccess}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
};
