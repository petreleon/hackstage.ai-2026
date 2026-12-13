import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Power } from 'lucide-react';
import { pianoSynth } from './audio/pianoSynth';
import { FallingNotesCanvas } from './components/FallingNotesCanvas';
import { PaperCamHud } from './components/PaperCamHud';
import { PianoKeyboard } from './components/PianoKeyboard';
import { SongCompleteYoutubeModal } from './components/SongCompleteYoutubeModal';
import { SongLibraryDrawer } from './components/SongLibraryDrawer';
import { StageOverlay } from './components/StageOverlay';
import { TopTransportBar } from './components/TopTransportBar';
import { PlaybackEngine } from './engine/playbackEngine';
import { MIDI_MAX, MIDI_MIN, PC_KEY_TO_MIDI } from './music/pianoLayout';
import { BUILTIN_SONGS, DEFAULT_COMPLETION_YOUTUBE_ID } from './music/songs';
import {
  DEFAULT_PAPER_WS_URL,
  PaperPianoBridge,
  createInitialSimulatedStatus,
  type PaperCommandAction,
} from './services/paperBridge';
import { BrowserPianoEngine } from './vision/browserPianoEngine';
import type {
  ActiveKeyState,
  Hand,
  HitFeedback,
  PaperStatus,
  PlaybackSnapshot,
  ScoreStats,
  Song,
  TimbreId,
} from './types/piano';

function shallowEqualHandMap(a: Record<number, Hand>, b: Record<number, Hand>): boolean {
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length !== keysB.length) return false;
  for (let i = 0; i < keysA.length; i++) {
    const k = Number(keysA[i]);
    if (a[k] !== b[k]) return false;
  }
  return true;
}

function sameNumberArray(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export const App: React.FC = () => {
  // Song catalog (HACKA_2 guided + classics + imported MIDI)
  const [songs, setSongs] = useState<Song[]>(() => BUILTIN_SONGS);
  const [activeSong, setActiveSong] = useState<Song>(() => BUILTIN_SONGS[0]);

  // Core playback engine & vision engine refs
  const engineRef = useRef<PlaybackEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new PlaybackEngine(BUILTIN_SONGS[0]);
  }
  const bridgeRef = useRef<PaperPianoBridge | null>(null);
  const browserEngineRef = useRef<BrowserPianoEngine | null>(null);
  const browserVideoRef = useRef<HTMLVideoElement | null>(null);
  const engineModeRef = useRef<'browser' | 'ws' | 'sim'>('sim');

  // High-frequency refs read directly inside rAF canvas
  const currentTimeRef = useRef<number>(0);
  const heldSourcesRef = useRef<Map<number, Map<string, ActiveKeyState>>>(new Map());
  const heldPcKeysRef = useRef<Map<string, number>>(new Map());

  // React UI state synced cleanly from engine & bridge
  const [snapshot, setSnapshot] = useState<PlaybackSnapshot>(() =>
    engineRef.current!.getSnapshot()
  );
  const [activeKeys, setActiveKeys] = useState<Record<number, ActiveKeyState>>({});
  const [upcomingMidis, setUpcomingMidis] = useState<Record<number, Hand>>({});
  const [hitFeedbacks, setHitFeedbacks] = useState<HitFeedback[]>([]);
  const [activeLyric, setActiveLyric] = useState<string | null>(null);

  // Audio & visual preferences
  const [volume, setVolume] = useState<number>(() => pianoSynth.getVolume());
  const [timbre, setTimbre] = useState<TimbreId>(() => pianoSynth.getTimbre());
  const [sustain, setSustain] = useState<boolean>(() => pianoSynth.getSustain());
  const [metronome, setMetronome] = useState<boolean>(false);
  const [showNoteLabels, setShowNoteLabels] = useState<boolean>(true);
  const [showFingerNumbers, setShowFingerNumbers] = useState<boolean>(true);
  const [showPcShortcuts, setShowPcShortcuts] = useState<boolean>(false);

  // Drawers & overlays (open by default on desktop; collapsed on compact mobile viewports for an unobstructed stage)
  const [libraryOpen, setLibraryOpen] = useState<boolean>(false);
  const [paperHudOpen, setPaperHudOpen] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    return !(window.innerWidth < 900 || window.innerHeight < 520);
  });
  const [exited, setExited] = useState<boolean>(false);
  const [completionReward, setCompletionReward] = useState<{
    songTitle: string;
    youtubeVideoId: string;
    stats: ScoreStats;
  } | null>(null);
  const [paperStatus, setPaperStatus] = useState<PaperStatus>(() =>
    createInitialSimulatedStatus(DEFAULT_PAPER_WS_URL)
  );
  const [midiDevices, setMidiDevices] = useState<string[]>([]);

  // Refs to avoid stale closures in event listeners
  const libraryOpenRef = useRef(libraryOpen);
  libraryOpenRef.current = libraryOpen;
  const activeSongRef = useRef(activeSong);
  activeSongRef.current = activeSong;
  const completionRewardRef = useRef(completionReward);
  completionRewardRef.current = completionReward;
  const exitedRef = useRef(false);

  const rebuildActiveKeys = useCallback(() => {
    const next: Record<number, ActiveKeyState> = {};
    for (const [midi, sources] of heldSourcesRef.current.entries()) {
      // Prefer user/paper/midi state over auto state if both hold the same key
      let chosen: ActiveKeyState | undefined;
      for (const state of sources.values()) {
        if (!chosen || (chosen.source === 'auto' && state.source !== 'auto')) {
          chosen = state;
        }
      }
      if (chosen) {
        next[midi] = chosen;
      }
    }
    setActiveKeys(next);
  }, []);

  const setKeyHeld = useCallback(
    (
      midi: number,
      sourceTag: string,
      sourceType: ActiveKeyState['source'],
      velocity: number,
      hand?: Hand
    ) => {
      if (midi < MIDI_MIN || midi > MIDI_MAX) return;
      let sourceMap = heldSourcesRef.current.get(midi);
      if (!sourceMap) {
        sourceMap = new Map<string, ActiveKeyState>();
        heldSourcesRef.current.set(midi, sourceMap);
      }
      sourceMap.set(sourceTag, {
        midi,
        velocity,
        source: sourceType,
        hand: hand ?? (midi < 60 ? 'left' : 'right'),
        startedAt: performance.now(),
      });
      rebuildActiveKeys();
      bridgeRef.current?.mirrorNoteOn(midi);
    },
    [rebuildActiveKeys]
  );

  const releaseKeyHeld = useCallback(
    (midi: number, sourceTag: string) => {
      const sourceMap = heldSourcesRef.current.get(midi);
      if (!sourceMap || !sourceMap.has(sourceTag)) return;
      sourceMap.delete(sourceTag);
      if (sourceMap.size === 0) {
        heldSourcesRef.current.delete(midi);
        bridgeRef.current?.mirrorNoteOff(midi);
      }
      rebuildActiveKeys();
    },
    [rebuildActiveKeys]
  );

  const clearAllHeldKeys = useCallback(
    (sourceFilter?: string) => {
      if (!sourceFilter) {
        heldSourcesRef.current.clear();
        bridgeRef.current?.clearMirroredNotes();
        setActiveKeys({});
        return;
      }
      let changed = false;
      for (const [midi, sourceMap] of Array.from(heldSourcesRef.current.entries())) {
        if (sourceMap.delete(sourceFilter)) {
          changed = true;
          if (sourceMap.size === 0) {
            heldSourcesRef.current.delete(midi);
            bridgeRef.current?.mirrorNoteOff(midi);
          }
        }
      }
      if (changed) {
        rebuildActiveKeys();
      }
    },
    [rebuildActiveKeys]
  );

  const syncSnapshotNow = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    const snap = engine.getSnapshot();
    currentTimeRef.current = snap.currentTime;
    setSnapshot(snap);
    setActiveLyric(engine.getActiveLyric());
    const nextUpcoming = engine.getUpcomingMidis(0.45);
    setUpcomingMidis((prev) => (shallowEqualHandMap(prev, nextUpcoming) ? prev : nextUpcoming));
  }, []);

  // Unified user note trigger (mouse/touch, PC keyboard, Web MIDI, Paper Piano WS)
  const triggerUserNoteOn = useCallback(
    (midi: number, velocity: number, source: 'user' | 'paper' | 'midi', channelTag: string) => {
      if (midi < MIDI_MIN || midi > MIDI_MAX) return;
      void pianoSynth.ensureResumed();
      pianoSynth.noteOn(midi, velocity, channelTag);

      const hand: Hand = midi < 60 ? 'left' : 'right';
      setKeyHeld(midi, channelTag, source, velocity, hand);

      const engine = engineRef.current;
      if (engine) {
        engine.handleUserNoteOn(midi, velocity);
        syncSnapshotNow();
      }
    },
    [setKeyHeld, syncSnapshotNow]
  );

  const triggerUserNoteOff = useCallback(
    (midi: number, channelTag: string) => {
      if (midi < MIDI_MIN || midi > MIDI_MAX) return;
      pianoSynth.noteOff(midi, channelTag);
      releaseKeyHeld(midi, channelTag);

      engineRef.current?.handleUserNoteOff(midi);
    },
    [releaseKeyHeld]
  );

  // Wire PlaybackEngine callbacks once
  useEffect(() => {
    const engine = engineRef.current!;
    engine.setCallbacks({
      onAutoNoteOn: (note) => {
        pianoSynth.noteOn(note.midi, note.velocity, 'auto');
        setKeyHeld(note.midi, 'auto', 'auto', note.velocity, note.hand);
      },
      onAutoNoteOff: (note) => {
        pianoSynth.noteOff(note.midi, 'auto');
        releaseKeyHeld(note.midi, 'auto');
      },
      onPracticeNoteMatched: (note, velocity) => {
        if (note.chordMidis && note.chordMidis.length > 0) {
          pianoSynth.playGuidedChord(note.midi, note.chordMidis, velocity, note.duration);
        }
        if (note.segStartSec !== undefined && note.segEndSec !== undefined) {
          pianoSynth.backingPlaySegment(note.segStartSec, note.segEndSec);
        }
      },
      onHitFeedback: (fb) => {
        // Normalize timestamp to Date.now() so StageOverlay TTL animation aligns cleanly
        const normalized: HitFeedback = {
          ...fb,
          timestamp: Date.now(),
        };
        setHitFeedbacks((prev) => [...prev.slice(-14), normalized]);
      },
      onMetronomeTick: (accent) => {
        pianoSynth.playMetronomeTick(accent);
      },
      onSongComplete: (stats) => {
        pianoSynth.stopAll();
        clearAllHeldKeys('auto');
        syncSnapshotNow();
        setCompletionReward({
          songTitle: activeSongRef.current.title,
          youtubeVideoId: activeSongRef.current.youtubeVideoId ?? DEFAULT_COMPLETION_YOUTUBE_ID,
          stats,
        });
      },
    });
  }, [clearAllHeldKeys, releaseKeyHeld, setKeyHeld, syncSnapshotNow]);

  // Load optional Wait-for-You backing stems for the active song (no-op if assets absent)
  useEffect(() => {
    void pianoSynth.loadBackingTracks(activeSong.backingInstUrl, activeSong.backingVoxUrl);
  }, [activeSong]);

  // One-time iOS Safari Web Audio unlock on first touch/pointer gesture anywhere
  useEffect(() => {
    const unlockAudio = () => {
      void pianoSynth.ensureResumed();
      window.removeEventListener('touchstart', unlockAudio);
      window.removeEventListener('pointerdown', unlockAudio);
    };
    window.addEventListener('touchstart', unlockAudio, { passive: true });
    window.addEventListener('pointerdown', unlockAudio, { passive: true });
    return () => {
      window.removeEventListener('touchstart', unlockAudio);
      window.removeEventListener('pointerdown', unlockAudio);
    };
  }, []);

  // Wire BrowserPianoEngine (0-Python LiteRT WASM) + PaperPianoBridge (optional WS / Sim / Web MIDI)
  useEffect(() => {
    const browserEngine = new BrowserPianoEngine({
      onNoteOn: (midi, velocity, _hand, fingerId) => {
        const tag = fingerId !== undefined ? `browser:${fingerId}` : 'browser';
        triggerUserNoteOn(midi, velocity, 'paper', tag);
      },
      onNoteOff: (midi, fingerId) => {
        const tag = fingerId !== undefined ? `browser:${fingerId}` : 'browser';
        triggerUserNoteOff(midi, tag);
      },
      onStatus: (nextStatus) => {
        const activeOrStarting =
          nextStatus.state !== 'DISCONNECTED' ||
          Boolean(nextStatus.browserLoading) ||
          Boolean(nextStatus.browserError);
        if (activeOrStarting) {
          if (engineModeRef.current !== 'browser') {
            engineModeRef.current = 'browser';
            bridgeRef.current?.disconnect();
          }
          setPaperStatus(nextStatus);
        } else if (engineModeRef.current === 'browser') {
          setPaperStatus(nextStatus);
        }
      },
    });
    browserEngineRef.current = browserEngine;

    const bridge = new PaperPianoBridge(
      {
        onNoteOn: (midi, velocity, source) => {
          triggerUserNoteOn(midi, velocity, source, source);
        },
        onNoteOff: (midi, source) => {
          triggerUserNoteOff(midi, source);
        },
        onStatusChange: (nextStatus) => {
          if (engineModeRef.current === 'browser') return;
          const nextMode: 'ws' | 'sim' = nextStatus.simulated ? 'sim' : 'ws';
          engineModeRef.current = nextMode;
          setPaperStatus({ ...nextStatus, engineMode: nextMode });
        },
        onMidiDevicesChange: (devices) => {
          setMidiDevices(devices);
        },
      },
      DEFAULT_PAPER_WS_URL
    );
    bridgeRef.current = bridge;

    // Auto-connect to optional Python WS backend; fall back silently to Demo Simulator if offline
    bridge.connectOrFallbackToSim(DEFAULT_PAPER_WS_URL);
    void bridge.initWebMidi();

    return () => {
      browserEngine.dispose();
      if (browserEngineRef.current === browserEngine) {
        browserEngineRef.current = null;
      }
      bridge.dispose();
      if (bridgeRef.current === bridge) {
        bridgeRef.current = null;
      }
    };
  }, [triggerUserNoteOn, triggerUserNoteOff]);

  // Master 60fps requestAnimationFrame loop driving PlaybackEngine
  useEffect(() => {
    let rafId = 0;
    let lastFrameMs = performance.now();
    let lastUiSyncMs = 0;
    let lastSyncedSnap = engineRef.current!.getSnapshot();
    let lastLyric: string | null = engineRef.current!.getActiveLyric();

    const tick = (nowMs: number) => {
      const dtSec = Math.min(0.1, Math.max(0, (nowMs - lastFrameMs) / 1000));
      lastFrameMs = nowMs;

      const engine = engineRef.current!;
      engine.update(dtSec);

      const snap = engine.getSnapshot();
      currentTimeRef.current = snap.currentTime;

      const stateChanged =
        snap.isPlaying !== lastSyncedSnap.isPlaying ||
        snap.isWaitingForInput !== lastSyncedSnap.isWaitingForInput ||
        snap.stats.score !== lastSyncedSnap.stats.score ||
        snap.stats.miss !== lastSyncedSnap.stats.miss ||
        !sameNumberArray(snap.waitingMidis, lastSyncedSnap.waitingMidis);

      const timeTickDue = nowMs - lastUiSyncMs >= 65 && Math.abs(snap.currentTime - lastSyncedSnap.currentTime) > 0.004;

      if (stateChanged || timeTickDue) {
        lastUiSyncMs = nowMs;
        lastSyncedSnap = snap;
        setSnapshot(snap);

        const nextUpcoming = engine.getUpcomingMidis(0.45);
        setUpcomingMidis((prev) =>
          shallowEqualHandMap(prev, nextUpcoming) ? prev : nextUpcoming
        );

        const nextLyric = engine.getActiveLyric();
        if (nextLyric !== lastLyric) {
          lastLyric = nextLyric;
          setActiveLyric(nextLyric);
        }
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, []);

  // Transport & control handlers
  const handleTogglePlay = useCallback(() => {
    void pianoSynth.ensureResumed();
    setCompletionReward(null);
    const engine = engineRef.current!;
    const current = engine.getSnapshot();
    const nextPlaying = !current.isPlaying;
    if (!nextPlaying) {
      pianoSynth.stopGuidedAccompaniment();
      pianoSynth.stopAll();
      clearAllHeldKeys('auto');
    }
    engine.setPlaying(nextPlaying);
    syncSnapshotNow();
  }, [clearAllHeldKeys, syncSnapshotNow]);

  const handleRestart = useCallback(() => {
    void pianoSynth.ensureResumed();
    setCompletionReward(null);
    const engine = engineRef.current!;
    const wasPlaying = engine.getSnapshot().isPlaying;
    pianoSynth.stopAll();
    clearAllHeldKeys('auto');
    setHitFeedbacks([]);
    engine.restart();
    if (wasPlaying) {
      engine.setPlaying(true);
    }
    syncSnapshotNow();
  }, [clearAllHeldKeys, syncSnapshotNow]);

  const handleReplayAfterCompletion = useCallback(() => {
    void pianoSynth.ensureResumed();
    setCompletionReward(null);
    const engine = engineRef.current!;
    pianoSynth.stopAll();
    clearAllHeldKeys('auto');
    setHitFeedbacks([]);
    engine.restart();
    engine.setPlaying(true);
    syncSnapshotNow();
  }, [clearAllHeldKeys, syncSnapshotNow]);

  const handleSeek = useCallback(
    (timeSec: number) => {
      setCompletionReward(null);
      pianoSynth.stopGuidedAccompaniment();
      clearAllHeldKeys('auto');
      engineRef.current!.seek(timeSec);
      syncSnapshotNow();
    },
    [clearAllHeldKeys, syncSnapshotNow]
  );

  const handleTempoChange = useCallback(
    (scale: number) => {
      engineRef.current!.setTempoScale(scale);
      syncSnapshotNow();
    },
    [syncSnapshotNow]
  );

  const handleSetLoopA = useCallback(() => {
    const engine = engineRef.current!;
    const snap = engine.getSnapshot();
    const start = snap.currentTime;
    const end = snap.loopEnd !== null && snap.loopEnd > start + 0.35 ? snap.loopEnd : null;
    engine.setLoop(start, end);
    syncSnapshotNow();
  }, [syncSnapshotNow]);

  const handleSetLoopB = useCallback(() => {
    const engine = engineRef.current!;
    const snap = engine.getSnapshot();
    const end = snap.currentTime;
    const start = snap.loopStart !== null ? snap.loopStart : 0;
    if (end > start + 0.35) {
      engine.setLoop(start, end);
      syncSnapshotNow();
    }
  }, [syncSnapshotNow]);

  const handleClearLoop = useCallback(() => {
    engineRef.current!.setLoop(null, null);
    syncSnapshotNow();
  }, [syncSnapshotNow]);

  const handleToggleHand = useCallback(
    (hand: Hand) => {
      const engine = engineRef.current!;
      const cur = engine.getSnapshot().activeHands;
      const next = { ...cur, [hand]: !cur[hand] };
      // Keep at least one hand active so user is never left with empty playback accidentally
      if (!next.left && !next.right) {
        return;
      }
      engine.setActiveHands(next);
      syncSnapshotNow();
    },
    [syncSnapshotNow]
  );

  const handleSelectSong = useCallback(
    (song: Song) => {
      void pianoSynth.ensureResumed();
      setCompletionReward(null);
      pianoSynth.stopAll();
      clearAllHeldKeys();
      setHitFeedbacks([]);
      setActiveSong(song);
      engineRef.current!.setSong(song);
      syncSnapshotNow();
    },
    [clearAllHeldKeys, syncSnapshotNow]
  );

  const handleImportSong = useCallback(
    (imported: Song) => {
      setSongs((prev) => [imported, ...prev]);
      handleSelectSong(imported);
    },
    [handleSelectSong]
  );

  const handleVolumeChange = useCallback((v: number) => {
    setVolume(v);
    pianoSynth.setVolume(v);
  }, []);

  const handleTimbreChange = useCallback((t: TimbreId) => {
    setTimbre(t);
    pianoSynth.setTimbre(t);
  }, []);

  const handleToggleSustain = useCallback(() => {
    setSustain((prev) => {
      const next = !prev;
      pianoSynth.setSustain(next);
      return next;
    });
  }, []);

  const handleToggleMetronome = useCallback(() => {
    setMetronome((prev) => {
      const next = !prev;
      engineRef.current!.setMetronome(next);
      return next;
    });
  }, []);

  const handleStartBrowserAi = useCallback(() => {
    void pianoSynth.ensureResumed();
    setPaperHudOpen(true);
    engineModeRef.current = 'browser';
    bridgeRef.current?.disconnect();
    for (const [midi, sources] of Array.from(heldSourcesRef.current.entries())) {
      if (sources.has('paper')) {
        pianoSynth.noteOff(midi, 'paper');
      }
    }
    clearAllHeldKeys('paper');

    const launch = () => {
      const videoEl = browserVideoRef.current;
      const engine = browserEngineRef.current;
      if (!videoEl || !engine) return;
      void engine.startCamera(videoEl, engine.getCameraFacing());
    };

    if (browserVideoRef.current) {
      launch();
    } else {
      window.requestAnimationFrame(launch);
    }
  }, [clearAllHeldKeys]);

  const handleStopBrowserAi = useCallback(() => {
    browserEngineRef.current?.stop();
    engineModeRef.current = 'sim';
    bridgeRef.current?.setSimulated(true);
  }, []);

  const handleFlipCamera = useCallback(() => {
    const engine = browserEngineRef.current;
    if (!engine) return;
    const nextFacing = engine.getCameraFacing() === 'environment' ? 'user' : 'environment';
    void engine.setFacing(nextFacing);
  }, []);

  const handleConnectWs = useCallback((url: string) => {
    browserEngineRef.current?.stop();
    engineModeRef.current = 'ws';
    bridgeRef.current?.connect(url);
  }, []);

  const handleDisconnectWs = useCallback(() => {
    engineModeRef.current = 'ws';
    bridgeRef.current?.disconnect();
  }, []);

  const handleToggleSimulated = useCallback((enabled: boolean) => {
    if (enabled) {
      browserEngineRef.current?.stop();
      engineModeRef.current = 'sim';
      bridgeRef.current?.setSimulated(true);
    } else {
      bridgeRef.current?.setSimulated(false);
    }
  }, []);

  const handleSendPaperCommand = useCallback((action: PaperCommandAction, value?: unknown) => {
    if (engineModeRef.current === 'browser') {
      const engine = browserEngineRef.current;
      if (!engine) return;
      if (action === 'start_recording') {
        engine.startRecording();
      } else if (action === 'stop_recording') {
        engine.stopRecording();
      } else if (action === 'reset_keys') {
        engine.resetKeys();
      } else if (action === 'set_dark_boost') {
        engine.setDarkBoost(Boolean(value));
      }
      return;
    }
    bridgeRef.current?.sendCommand(action, value);
  }, []);

  const handleExitProject = useCallback(() => {
    if (exitedRef.current) return;
    exitedRef.current = true;
    setCompletionReward(null);

    pianoSynth.stopAll();
    engineRef.current?.setPlaying(false);
    clearAllHeldKeys();
    browserEngineRef.current?.stop();
    bridgeRef.current?.shutdownBackend();

    if (typeof fetch === 'function') {
      void fetch('/__exit', { method: 'POST', keepalive: true }).catch(() => {});
    }

    setExited(true);
    window.setTimeout(() => {
      try {
        window.close();
      } catch {
        // Browser tabs not opened via window.open ignore window.close(); overlay stays visible
      }
    }, 180);
  }, [clearAllHeldKeys]);

  // PC Keyboard shortcuts (Q = Exit project, Space = Play/Pause, R = Restart, 25-key PC_KEY_TO_MIDI)
  useEffect(() => {
    const isEditableTarget = (target: EventTarget | null): boolean => {
      if (!(target instanceof HTMLElement)) return false;
      const tag = target.tagName;
      return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (exitedRef.current) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (isEditableTarget(e.target)) return;

      if (e.key === 'Escape' && completionRewardRef.current) {
        e.preventDefault();
        setCompletionReward(null);
        return;
      }

      const lower = e.key.toLowerCase();
      if (lower === 'q' && !e.repeat) {
        e.preventDefault();
        handleExitProject();
        return;
      }

      if (e.code === 'Space') {
        if (!libraryOpenRef.current) {
          e.preventDefault();
          if (!e.repeat) {
            handleTogglePlay();
          }
        }
        return;
      }

      if (lower === 'r' && !e.repeat && !libraryOpenRef.current) {
        e.preventDefault();
        handleRestart();
        return;
      }

      const midi = PC_KEY_TO_MIDI[lower];
      if (midi !== undefined && !e.repeat) {
        e.preventDefault();
        if (!heldPcKeysRef.current.has(lower)) {
          heldPcKeysRef.current.set(lower, midi);
          triggerUserNoteOn(midi, 0.86, 'user', `pc:${lower}`);
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && completionRewardRef.current) {
        e.preventDefault();
        setCompletionReward(null);
        return;
      }

      const lower = e.key.toLowerCase();
      const midi = heldPcKeysRef.current.get(lower);
      if (midi !== undefined) {
        heldPcKeysRef.current.delete(lower);
        triggerUserNoteOff(midi, `pc:${lower}`);
      }
    };

    const onWindowBlur = () => {
      for (const [lower, midi] of Array.from(heldPcKeysRef.current.entries())) {
        heldPcKeysRef.current.delete(lower);
        triggerUserNoteOff(midi, `pc:${lower}`);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onWindowBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onWindowBlur);
    };
  }, [handleExitProject, handleRestart, handleTogglePlay, triggerUserNoteOff, triggerUserNoteOn]);

  // Piano keyboard pointer handlers
  const handleKeyboardDown = useCallback(
    (midi: number, velocity: number) => {
      triggerUserNoteOn(midi, velocity, 'user', 'pointer');
    },
    [triggerUserNoteOn]
  );

  const handleKeyboardUp = useCallback(
    (midi: number) => {
      triggerUserNoteOff(midi, 'pointer');
    },
    [triggerUserNoteOff]
  );

  // Show fingertip dots on the bottom keyboard when real camera is connected or HUD is open
  const keyboardPaperFingers =
    paperHudOpen || (!paperStatus.simulated && paperStatus.state !== 'DISCONNECTED')
      ? paperStatus.activeFingers
      : undefined;

  const isBrowserMode =
    paperStatus.sourceMode === 'browser' || paperStatus.engineMode === 'browser';
  const browserCameraLoading = isBrowserMode && Boolean(paperStatus.browserLoading);
  const browserCameraActive =
    isBrowserMode && (paperStatus.state !== 'DISCONNECTED' || Boolean(paperStatus.browserLoading));

  return (
    <div className="flex h-[100dvh] w-screen flex-col overflow-hidden bg-[#07090f] text-slate-100">
      {/* Top Synthesia Transport & Control Bar */}
      <TopTransportBar
        song={activeSong}
        currentTime={snapshot.currentTime}
        isPlaying={snapshot.isPlaying}
        tempoScale={snapshot.tempoScale}
        loopStart={snapshot.loopStart}
        loopEnd={snapshot.loopEnd}
        activeHands={snapshot.activeHands}
        volume={volume}
        timbre={timbre}
        sustain={sustain}
        metronome={metronome}
        showNoteLabels={showNoteLabels}
        showFingerNumbers={showFingerNumbers}
        showPcShortcuts={showPcShortcuts}
        paperState={paperStatus.state}
        paperSimulated={paperStatus.simulated}
        paperHudOpen={paperHudOpen}
        browserCameraActive={browserCameraActive}
        browserCameraLoading={browserCameraLoading}
        paperKeysLocked={paperStatus.keysLocked}
        paperTotalKeys={paperStatus.totalKeys}
        paperIsBent={paperStatus.isBent}
        paperRecording={Boolean(paperStatus.recording)}
        midiDevices={midiDevices}
        onOpenSongLibrary={() => setLibraryOpen(true)}
        onTogglePlay={handleTogglePlay}
        onRestart={handleRestart}
        onSeek={handleSeek}
        onTempoChange={handleTempoChange}
        onSetLoopA={handleSetLoopA}
        onSetLoopB={handleSetLoopB}
        onClearLoop={handleClearLoop}
        onToggleHand={handleToggleHand}
        onVolumeChange={handleVolumeChange}
        onTimbreChange={handleTimbreChange}
        onToggleSustain={handleToggleSustain}
        onToggleMetronome={handleToggleMetronome}
        onToggleNoteLabels={() => setShowNoteLabels((v) => !v)}
        onToggleFingerNumbers={() => setShowFingerNumbers((v) => !v)}
        onTogglePcShortcuts={() => setShowPcShortcuts((v) => !v)}
        onTogglePaperHud={() => setPaperHudOpen((v) => !v)}
        onStartBrowserAi={handleStartBrowserAi}
        onStopBrowserAi={handleStopBrowserAi}
        onExitProject={handleExitProject}
      />

      {/* Main Falling-Notes Synthesia Stage (1:1 horizontal alignment with keyboard below) */}
      <main className="relative min-h-0 w-full flex-1 overflow-hidden">
        <FallingNotesCanvas
          song={activeSong}
          currentTimeRef={currentTimeRef}
          isPlaying={snapshot.isPlaying}
          activeHands={snapshot.activeHands}
          activeKeys={activeKeys}
          waitingMidis={snapshot.waitingMidis}
          hitFeedbacks={hitFeedbacks}
          showNoteLabels={showNoteLabels}
          showFingerNumbers={showFingerNumbers}
          lookaheadSeconds={3.2}
          loopStart={snapshot.loopStart}
          loopEnd={snapshot.loopEnd}
        />

        <StageOverlay
          isWaitingForInput={snapshot.isWaitingForInput}
          waitingMidis={snapshot.waitingMidis}
          hitFeedbacks={hitFeedbacks}
          songTitle={activeSong.title}
          isPlaying={snapshot.isPlaying}
          hideIdleHint={Boolean(completionReward)}
          onStartPlay={handleTogglePlay}
        />

        {/* Subtle HACKA_2 Guided Lyric Phrase Cue (top-center, clears right-hand PaperCamHud) */}
        {activeSong.source === 'hacka2' &&
          activeLyric &&
          snapshot.isPlaying && (
            <div
              className={`pointer-events-none absolute inset-x-0 top-3 z-20 flex justify-center px-4 transition-[padding] duration-200 ${
                paperHudOpen ? 'pr-[264px] sm:pr-[348px]' : ''
              }`}
            >
              <div className="max-w-[360px] truncate rounded-full border border-emerald-400/30 bg-[#091121]/85 px-4 py-1 text-xs font-medium tracking-wide text-emerald-200 shadow-[0_8px_24px_rgba(0,0,0,0.5)] backdrop-blur-md">
                ♪ {activeLyric}
              </div>
            </div>
          )}

        {/* Dockable Paper Piano A4 Vision PiP HUD (Browser AI + Optional Python WS + Sim) */}
        <PaperCamHud
          open={paperHudOpen}
          status={paperStatus}
          activeKeys={activeKeys}
          waitingMidis={snapshot.waitingMidis}
          browserVideoRef={browserVideoRef}
          onClose={() => setPaperHudOpen(false)}
          onStartBrowserAi={handleStartBrowserAi}
          onStopBrowserAi={handleStopBrowserAi}
          onFlipCamera={handleFlipCamera}
          onConnect={handleConnectWs}
          onDisconnect={handleDisconnectWs}
          onToggleSimulated={handleToggleSimulated}
          onSendCommand={handleSendPaperCommand}
        />
      </main>

      {/* Bottom 25-Key F3–F5 A4 Piano Keyboard (exact 1:1 width with FallingNotesCanvas, iOS touch-safe) */}
      <footer className="relative h-[28dvh] min-h-[108px] max-h-[220px] w-full shrink-0 touch-none border-t border-white/10 bg-[#06080f] pb-[env(safe-area-inset-bottom)]">
        <PianoKeyboard
          activeKeys={activeKeys}
          waitingMidis={snapshot.waitingMidis}
          upcomingMidis={upcomingMidis}
          paperFingers={keyboardPaperFingers}
          showNoteLabels={showNoteLabels}
          showPcShortcuts={showPcShortcuts}
          onKeyDown={handleKeyboardDown}
          onKeyUp={handleKeyboardUp}
        />
      </footer>

      {/* Slide-Over Song Library & MIDI Import Drawer */}
      <SongLibraryDrawer
        open={libraryOpen}
        songs={songs}
        activeSongId={activeSong.id}
        onClose={() => setLibraryOpen(false)}
        onSelectSong={handleSelectSong}
        onImportSong={handleImportSong}
      />

      {/* YouTube Full-Song Celebration Modal on Song Completion */}
      <SongCompleteYoutubeModal
        open={Boolean(completionReward)}
        songTitle={completionReward?.songTitle ?? activeSong.title}
        youtubeVideoId={completionReward?.youtubeVideoId ?? DEFAULT_COMPLETION_YOUTUBE_ID}
        stats={completionReward?.stats ?? snapshot.stats}
        onReplay={handleReplayAfterCompletion}
        onClose={() => setCompletionReward(null)}
      />

      {/* Full-Screen Studio Exit Overlay when user presses Q or clicks Exit */}
      {exited && (
        <div
          className="fixed inset-0 z-[100] flex items-center justify-center bg-[#07090f]/96 px-6 backdrop-blur-xl"
          role="dialog"
          aria-modal="true"
          aria-label="Proiect închis"
        >
          <div className="w-full max-w-md rounded-3xl border border-white/12 bg-[#0d1424]/95 p-8 text-center shadow-[0_24px_80px_rgba(0,0,0,0.85)]">
            <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-rose-500/15 ring-1 ring-rose-400/40 shadow-[0_0_24px_rgba(244,63,94,0.22)]">
              <Power className="h-7 w-7 text-rose-300" />
            </div>
            <h1 className="text-xl font-semibold tracking-tight text-white">
              Proiect închis (<span className="font-mono text-rose-300">Q</span>)
            </h1>
            <p className="mt-2.5 text-sm leading-relaxed text-slate-300">
              Camera, înregistrarea și serverele locale au fost oprite. Poți închide acest tab.
            </p>
          </div>
        </div>
      )}
    </div>
  );
};

export default App;
