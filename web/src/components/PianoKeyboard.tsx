import React, { useCallback, useEffect, useMemo, useRef } from 'react';
import type { ActiveKeyState, Hand, PaperFingerOverlay } from '../types/piano';
import {
  A4_PIANO_BOUNDS,
  BLACK_KEYS,
  BLACK_TO_WHITE_H_RATIO,
  KEY_BY_MIDI,
  WHITE_KEYS,
} from '../music/pianoLayout';

export interface PianoKeyboardProps {
  activeKeys: Record<number, ActiveKeyState>;
  waitingMidis: number[];
  upcomingMidis?: Record<number, Hand>;
  paperFingers?: PaperFingerOverlay[];
  showNoteLabels: boolean;
  showPcShortcuts: boolean;
  onKeyDown: (midi: number, velocity: number) => void;
  onKeyUp: (midi: number) => void;
}

function resolveHand(midi: number, hand?: Hand): Hand {
  if (hand) return hand;
  return midi < 60 ? 'left' : 'right';
}

export const PianoKeyboard: React.FC<PianoKeyboardProps> = ({
  activeKeys,
  waitingMidis,
  upcomingMidis,
  paperFingers,
  showNoteLabels,
  showPcShortcuts,
  onKeyDown,
  onKeyUp,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  // Track active pointerId -> midi so drag glissando and multi-touch never drop or stick notes
  const pointerMidiMapRef = useRef<Map<number, number>>(new Map());
  const callbacksRef = useRef({ onKeyDown, onKeyUp });
  callbacksRef.current = { onKeyDown, onKeyUp };

  const waitingSet = useMemo(() => new Set(waitingMidis), [waitingMidis]);

  // Release any held pointer keys cleanly on unmount
  useEffect(() => {
    const map = pointerMidiMapRef.current;
    return () => {
      const held = new Set(map.values());
      map.clear();
      held.forEach((midi) => callbacksRef.current.onKeyUp(midi));
    };
  }, []);

  const hitTestClientPoint = useCallback(
    (clientX: number, clientY: number): { midi: number; velocity: number } | null => {
      const el = containerRef.current;
      if (!el) return null;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;

      const xNorm = (clientX - rect.left) / rect.width;
      const yNorm = (clientY - rect.top) / rect.height;
      if (xNorm < 0 || xNorm > 1 || yNorm < 0 || yNorm > 1) return null;

      // Check black keys first since they sit visually above white keys
      if (yNorm <= BLACK_TO_WHITE_H_RATIO) {
        for (let i = 0; i < BLACK_KEYS.length; i++) {
          const bk = BLACK_KEYS[i];
          if (xNorm >= bk.xNorm && xNorm <= bk.xNorm + bk.widthNorm) {
            const relY = yNorm / BLACK_TO_WHITE_H_RATIO;
            const velocity = Math.max(0.55, Math.min(0.98, 0.58 + relY * 0.38));
            return { midi: bk.midi, velocity };
          }
        }
      }

      for (let i = 0; i < WHITE_KEYS.length; i++) {
        const wk = WHITE_KEYS[i];
        if (xNorm >= wk.xNorm && xNorm <= wk.xNorm + wk.widthNorm) {
          const velocity = Math.max(0.55, Math.min(0.98, 0.58 + yNorm * 0.38));
          return { midi: wk.midi, velocity };
        }
      }

      return null;
    },
    [],
  );

  const isMidiHeldByOtherPointer = (midi: number, excludePointerId: number): boolean => {
    for (const [pid, m] of pointerMidiMapRef.current.entries()) {
      if (pid !== excludePointerId && m === midi) return true;
    }
    return false;
  };

  const releasePointer = useCallback((pointerId: number) => {
    const prevMidi = pointerMidiMapRef.current.get(pointerId);
    if (prevMidi === undefined) return;
    pointerMidiMapRef.current.delete(pointerId);
    if (!isMidiHeldByOtherPointer(prevMidi, pointerId)) {
      callbacksRef.current.onKeyUp(prevMidi);
    }
  }, []);

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      e.preventDefault();
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // Ignore capture failure on synthetic events
      }

      const hit = hitTestClientPoint(e.clientX, e.clientY);
      if (!hit) return;

      const prevMidi = pointerMidiMapRef.current.get(e.pointerId);
      if (prevMidi === hit.midi) return;
      if (prevMidi !== undefined && !isMidiHeldByOtherPointer(prevMidi, e.pointerId)) {
        callbacksRef.current.onKeyUp(prevMidi);
      }

      pointerMidiMapRef.current.set(e.pointerId, hit.midi);
      callbacksRef.current.onKeyDown(hit.midi, hit.velocity);
    },
    [hitTestClientPoint],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      // Only perform glissando if this pointer is actively pressed
      if (!pointerMidiMapRef.current.has(e.pointerId)) return;
      if (e.pointerType === 'mouse' && (e.buttons & 1) === 0) {
        releasePointer(e.pointerId);
        return;
      }

      const hit = hitTestClientPoint(e.clientX, e.clientY);
      const prevMidi = pointerMidiMapRef.current.get(e.pointerId);

      if (!hit) {
        if (prevMidi !== undefined) {
          pointerMidiMapRef.current.delete(e.pointerId);
          if (!isMidiHeldByOtherPointer(prevMidi, e.pointerId)) {
            callbacksRef.current.onKeyUp(prevMidi);
          }
        }
        return;
      }

      if (hit.midi !== prevMidi) {
        if (prevMidi !== undefined && !isMidiHeldByOtherPointer(prevMidi, e.pointerId)) {
          callbacksRef.current.onKeyUp(prevMidi);
        }
        pointerMidiMapRef.current.set(e.pointerId, hit.midi);
        callbacksRef.current.onKeyDown(hit.midi, hit.velocity);
      }
    },
    [hitTestClientPoint, releasePointer],
  );

  const handlePointerUpOrCancel = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      releasePointer(e.pointerId);
    },
    [releasePointer],
  );

  return (
    <div
      ref={containerRef}
      role="group"
      aria-label="Interactive F3 to F5 Piano Keyboard"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUpOrCancel}
      onPointerCancel={handlePointerUpOrCancel}
      onLostPointerCapture={handlePointerUpOrCancel}
      className="relative w-full h-full select-none touch-none overflow-hidden bg-[#06080f] shadow-[inset_0_2px_10px_rgba(0,0,0,0.85)]"
    >
      {/* White Keys (F3..F5, 15 keys) */}
      {WHITE_KEYS.map((keyDef) => {
        const active = activeKeys[keyDef.midi];
        const isActive = Boolean(active);
        const isWaiting = waitingSet.has(keyDef.midi);
        const upcomingHand = upcomingMidis?.[keyDef.midi];
        const hand = resolveHand(keyDef.midi, active?.hand ?? upcomingHand);
        const isMiddleC = keyDef.midi === 60;

        const activeBg =
          hand === 'left'
            ? 'linear-gradient(180deg, #7dd3fc 0%, #38bdf8 34%, #0284c7 100%)'
            : 'linear-gradient(180deg, #6ee7b7 0%, #34d399 34%, #059669 100%)';

        const idleBg = isWaiting
          ? 'linear-gradient(180deg, #fef9c3 0%, #fef08a 22%, #f8fafc 74%, #e2e8f0 100%)'
          : 'linear-gradient(180deg, #dce3ef 0%, #f8fafc 10%, #ffffff 80%, #dce4f0 100%)';

        const ledColor = isWaiting
          ? '#facc15'
          : isActive
            ? hand === 'left'
              ? '#7dd3fc'
              : '#6ee7b7'
            : upcomingHand
              ? upcomingHand === 'left'
                ? '#38bdf8'
                : '#34d399'
              : null;

        return (
          <div
            key={keyDef.midi}
            data-midi={keyDef.midi}
            data-note={keyDef.noteName}
            style={{
              left: `${keyDef.xNorm * 100}%`,
              width: `${keyDef.widthNorm * 100}%`,
              height: '100%',
              background: isActive ? activeBg : idleBg,
              boxShadow: isActive
                ? hand === 'left'
                  ? 'inset 0 2px 12px rgba(255,255,255,0.45), inset 0 -2px 4px rgba(2,132,199,0.6), 0 0 20px rgba(56,189,248,0.55)'
                  : 'inset 0 2px 12px rgba(255,255,255,0.45), inset 0 -2px 4px rgba(5,150,105,0.6), 0 0 20px rgba(52,211,153,0.55)'
                : isWaiting
                  ? 'inset 0 0 0 2px rgba(250,204,21,0.85), inset 0 -6px 0 rgba(148,163,184,0.34)'
                  : 'inset 0 -6px 0 rgba(148,163,184,0.34), inset 0 1px 0 rgba(255,255,255,0.8)',
              transform: isActive ? 'translateY(2px)' : 'translateY(0)',
            }}
            className="absolute top-0 z-10 border-r border-slate-400/55 last:border-r-0 rounded-b-[7px] transition-[transform,box-shadow] duration-75 ease-out flex flex-col items-center justify-end pb-2.5 cursor-pointer"
          >
            {/* Top-edge HACKA_2 Follow-the-Glow LED Strip */}
            <div
              className="absolute top-0 left-[4%] right-[4%] h-[5px] rounded-b-full transition-opacity duration-100"
              style={{
                background: ledColor ?? 'rgba(15, 23, 42, 0.24)',
                opacity: ledColor ? (isActive || isWaiting ? 1 : 0.78) : 0.45,
                boxShadow: ledColor
                  ? `0 2px 12px ${ledColor}, 0 0 6px ${ledColor}`
                  : 'none',
              }}
            />

            {/* Practice Wait pulsing target beacon on key face */}
            {isWaiting && !isActive && (
              <div className="pointer-events-none absolute bottom-14 flex items-center justify-center">
                <span className="h-3.5 w-3.5 rounded-full bg-amber-400/90 shadow-[0_0_12px_rgba(250,204,21,0.95)] animate-ping absolute" />
                <span className="h-2.5 w-2.5 rounded-full bg-amber-500 ring-2 ring-amber-200 relative" />
              </div>
            )}

            {/* PC Keyboard shortcut keycap */}
            {showPcShortcuts && keyDef.pcKey && (
              <span
                className={`mb-1 px-1.5 py-0.5 rounded text-[10px] leading-none font-mono font-semibold uppercase tracking-wide whitespace-nowrap border transition-colors ${
                  isActive
                    ? 'bg-slate-950/35 text-white border-white/40'
                    : 'bg-slate-900/8 text-slate-500 border-slate-400/35'
                }`}
              >
                {keyDef.pcKey}
              </span>
            )}

            {/* Note label (Middle C4 highlighted as HACKA_2 calibration anchor) */}
            {showNoteLabels && (
              <span
                className={`text-[11px] font-semibold tracking-tight leading-none px-1.5 py-0.5 rounded-full whitespace-nowrap ${
                  isActive
                    ? 'text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.45)]'
                    : isMiddleC
                      ? 'bg-sky-500/15 text-sky-700 ring-1 ring-sky-500/35 font-bold'
                      : 'text-slate-600'
                }`}
              >
                {keyDef.noteName}
              </span>
            )}
          </div>
        );
      })}

      {/* Black Keys (10 keys, exact A4 compact 73/118 height ratio) */}
      {BLACK_KEYS.map((keyDef) => {
        const active = activeKeys[keyDef.midi];
        const isActive = Boolean(active);
        const isWaiting = waitingSet.has(keyDef.midi);
        const upcomingHand = upcomingMidis?.[keyDef.midi];
        const hand = resolveHand(keyDef.midi, active?.hand ?? upcomingHand);

        const activeBg =
          hand === 'left'
            ? 'linear-gradient(180deg, #38bdf8 0%, #0ea5e9 48%, #0369a1 100%)'
            : 'linear-gradient(180deg, #34d399 0%, #10b981 48%, #047857 100%)';

        const idleBg = isWaiting
          ? 'linear-gradient(180deg, #422006 0%, #854d0e 58%, #451a03 100%)'
          : 'linear-gradient(180deg, #273145 0%, #121724 58%, #080b12 100%)';

        const ledColor = isWaiting
          ? '#fde047'
          : isActive
            ? hand === 'left'
              ? '#7dd3fc'
              : '#6ee7b7'
            : upcomingHand
              ? upcomingHand === 'left'
                ? '#38bdf8'
                : '#34d399'
              : null;

        return (
          <div
            key={keyDef.midi}
            data-midi={keyDef.midi}
            data-note={keyDef.noteName}
            style={{
              left: `${keyDef.xNorm * 100}%`,
              width: `${keyDef.widthNorm * 100}%`,
              height: `${BLACK_TO_WHITE_H_RATIO * 100}%`,
              background: isActive ? activeBg : idleBg,
              boxShadow: isActive
                ? hand === 'left'
                  ? 'inset 0 1px 0 rgba(255,255,255,0.45), inset 0 -3px 0 rgba(3,105,161,0.8), 0 4px 16px rgba(14,165,233,0.65)'
                  : 'inset 0 1px 0 rgba(255,255,255,0.45), inset 0 -3px 0 rgba(4,120,87,0.8), 0 4px 16px rgba(16,185,129,0.65)'
                : isWaiting
                  ? 'inset 0 0 0 1.5px rgba(250,204,21,0.9), inset 0 -6px 0 rgba(0,0,0,0.65), 0 6px 14px rgba(250,204,21,0.35)'
                  : 'inset 0 1px 0 rgba(255,255,255,0.16), inset 0 -7px 0 rgba(0,0,0,0.78), 0 6px 12px rgba(0,0,0,0.65)',
              transform: isActive ? 'translateY(2px)' : 'translateY(0)',
            }}
            className="absolute top-0 z-20 rounded-b-[6px] border-x border-b border-black/80 transition-[transform,box-shadow] duration-75 ease-out flex flex-col items-center justify-end pb-2 cursor-pointer"
          >
            {/* Top-edge Follow-the-Glow LED Strip */}
            <div
              className="absolute top-0 left-[8%] right-[8%] h-[4px] rounded-b-full transition-opacity duration-100"
              style={{
                background: ledColor ?? 'rgba(148, 163, 184, 0.14)',
                opacity: ledColor ? 1 : 0.4,
                boxShadow: ledColor
                  ? `0 2px 10px ${ledColor}, 0 0 6px ${ledColor}`
                  : 'none',
              }}
            />

            {/* Practice Wait beacon on black key (positioned near top below LED strip so it never collides with bottom labels) */}
            {isWaiting && !isActive && (
              <div className="pointer-events-none absolute top-3.5 flex items-center justify-center">
                <span className="h-3 w-3 rounded-full bg-amber-300/90 animate-ping absolute" />
                <span className="h-2 w-2 rounded-full bg-amber-400 ring-1 ring-white relative" />
              </div>
            )}

            {/* PC Keyboard shortcut keycap */}
            {showPcShortcuts && keyDef.pcKey && (
              <span
                className={`mb-1 px-1 py-0.5 rounded text-[9px] leading-none font-mono font-semibold uppercase whitespace-nowrap border ${
                  isActive
                    ? 'bg-slate-950/40 text-white border-white/40'
                    : 'bg-white/8 text-slate-300 border-white/15'
                }`}
              >
                {keyDef.pcKey}
              </span>
            )}

            {/* Short sharp label */}
            {showNoteLabels && (
              <span
                className={`px-0.5 text-[9.5px] font-semibold leading-none tracking-tight whitespace-nowrap ${
                  isActive ? 'text-white' : 'text-slate-400'
                }`}
              >
                {keyDef.noteName.replace(/\d+$/, '')}
              </span>
            )}
          </div>
        );
      })}

      {/* Paper Piano Fingertip Contact Overlays */}
      {paperFingers && paperFingers.length > 0 && (
        <div className="pointer-events-none absolute inset-0 z-30 overflow-hidden">
          {paperFingers.map((finger) => {
            const keyDef =
              typeof finger.midi === 'number' ? KEY_BY_MIDI[finger.midi] : undefined;
            const boardW = A4_PIANO_BOUNDS.u1 - A4_PIANO_BOUNDS.u0;
            const boardH = A4_PIANO_BOUNDS.v1 - A4_PIANO_BOUNDS.v0;
            const mappedU = (finger.u - A4_PIANO_BOUNDS.u0) / boardW;
            const mappedV = (finger.v - A4_PIANO_BOUNDS.v0) / boardH;

            const leftPct = keyDef
              ? (keyDef.xNorm + keyDef.widthNorm * 0.5) * 100
              : Math.max(0, Math.min(1, mappedU)) * 100;
            const topPct =
              mappedV >= 0 && mappedV <= 1
                ? mappedV * 100
                : keyDef?.isBlack
                  ? 34
                  : 76;

            return (
              <div
                key={finger.id}
                style={{
                  left: `${leftPct}%`,
                  top: `${topPct}%`,
                }}
                className="absolute -translate-x-1/2 -translate-y-1/2 transition-all duration-75"
              >
                <div
                  className={`rounded-full border-2 flex items-center justify-center ${
                    finger.pressed
                      ? 'w-6 h-6 bg-emerald-400/35 border-emerald-300 shadow-[0_0_16px_rgba(52,211,153,0.95)] scale-110'
                      : 'w-4 h-4 bg-sky-400/20 border-sky-300/80 shadow-[0_0_10px_rgba(56,189,248,0.65)]'
                  }`}
                >
                  <span
                    className={`rounded-full ${
                      finger.pressed
                        ? 'w-2 h-2 bg-white'
                        : 'w-1.5 h-1.5 bg-sky-200'
                    }`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

export default PianoKeyboard;
