import React, { useEffect, useRef } from 'react';
import type {
  ActiveKeyState,
  Hand,
  HitFeedback,
  PlayMode,
  Song,
  SongNote,
} from '../types/piano';
import {
  BLACK_KEYS,
  KEY_BY_MIDI,
  WHITE_KEYS,
  midiToNoteName,
} from '../music/pianoLayout';
import { StageParticleSystem } from './stageParticles';

export interface FreeplayNoteBar {
  id: number;
  midi: number;
  startedAt: number;
  endedAt: number | null;
  hand: Hand;
}

export interface FallingNotesCanvasProps {
  song: Song;
  currentTimeRef: React.MutableRefObject<number>;
  isPlaying: boolean;
  playMode: PlayMode;
  activeHands: { left: boolean; right: boolean };
  activeKeys: Record<number, ActiveKeyState>;
  waitingMidis: number[];
  hitFeedbacks: HitFeedback[];
  showNoteLabels: boolean;
  showFingerNumbers: boolean;
  lookaheadSeconds?: number;
  loopStart: number | null;
  loopEnd: number | null;
  freeplayNotesRef: React.MutableRefObject<FreeplayNoteBar[]>;
}

interface NotePalette {
  top: string;
  mid: string;
  bottom: string;
  border: string;
  glow: string;
  spark: string;
  beam: string;
  ghostFill: string;
  ghostStroke: string;
}

const PALETTES: Record<Hand, { white: NotePalette; black: NotePalette }> = {
  left: {
    white: {
      top: '#7dd3fc',
      mid: '#38bdf8',
      bottom: '#0284c7',
      border: 'rgba(186, 230, 253, 0.72)',
      glow: '#38bdf8',
      spark: '#bae6fd',
      beam: '56, 189, 248',
      ghostFill: 'rgba(56, 189, 248, 0.11)',
      ghostStroke: 'rgba(56, 189, 248, 0.36)',
    },
    black: {
      top: '#38bdf8',
      mid: '#0ea5e9',
      bottom: '#0369a1',
      border: 'rgba(125, 211, 252, 0.72)',
      glow: '#0ea5e9',
      spark: '#7dd3fc',
      beam: '14, 165, 233',
      ghostFill: 'rgba(14, 165, 233, 0.13)',
      ghostStroke: 'rgba(14, 165, 233, 0.38)',
    },
  },
  right: {
    white: {
      top: '#6ee7b7',
      mid: '#34d399',
      bottom: '#059669',
      border: 'rgba(167, 243, 208, 0.72)',
      glow: '#34d399',
      spark: '#a7f3d0',
      beam: '52, 211, 153',
      ghostFill: 'rgba(52, 211, 153, 0.11)',
      ghostStroke: 'rgba(52, 211, 153, 0.36)',
    },
    black: {
      top: '#34d399',
      mid: '#10b981',
      bottom: '#047857',
      border: 'rgba(110, 231, 183, 0.72)',
      glow: '#10b981',
      spark: '#6ee7b7',
      beam: '16, 185, 129',
      ghostFill: 'rgba(16, 185, 129, 0.13)',
      ghostStroke: 'rgba(16, 185, 129, 0.38)',
    },
  },
};

function getPalette(hand: Hand, isBlack: boolean): NotePalette {
  return isBlack ? PALETTES[hand].black : PALETTES[hand].white;
}

function resolveHandForMidi(midi: number, hand?: Hand): Hand {
  if (hand) return hand;
  return midi < 60 ? 'left' : 'right';
}

function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

export const FallingNotesCanvas: React.FC<FallingNotesCanvasProps> = (props) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const propsRef = useRef<FallingNotesCanvasProps>(props);
  propsRef.current = props;

  const particlesRef = useRef<StageParticleSystem | null>(null);
  const prevActiveMidisRef = useRef<Set<number>>(new Set());
  const seenFeedbackIdsRef = useRef<Set<number>>(new Set());
  const sizeRef = useRef<{ width: number; height: number; dpr: number }>({
    width: 0,
    height: 0,
    dpr: 1,
  });

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    if (!particlesRef.current) {
      particlesRef.current = new StageParticleSystem();
    }
    const particles = particlesRef.current;

    const updateSize = () => {
      const rect = container.getBoundingClientRect();
      const width = Math.max(1, Math.floor(rect.width));
      const height = Math.max(1, Math.floor(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      sizeRef.current = { width, height, dpr };

      const targetW = Math.round(width * dpr);
      const targetH = Math.round(height * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
    };

    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(container);

    let rafId = 0;
    let lastFrameMs = performance.now();

    const renderFrame = (nowMs: number) => {
      rafId = requestAnimationFrame(renderFrame);
      const dt = Math.min(0.05, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
      lastFrameMs = nowMs;

      const { width, height, dpr } = sizeRef.current;
      if (width <= 1 || height <= 1) return;

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const p = propsRef.current;
      const currentTime = p.currentTimeRef.current;
      const lookahead = p.lookaheadSeconds ?? 3.2;
      const hitY = height - 4;
      const pxPerSec = hitY / lookahead;
      const pulse = 0.5 + 0.5 * Math.sin(nowMs * 0.0065);

      ctx.save();
      ctx.scale(dpr, dpr);

      // 1. Concert stage deep obsidian vertical background
      const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
      bgGrad.addColorStop(0, '#05070e');
      bgGrad.addColorStop(0.58, '#090e1c');
      bgGrad.addColorStop(1, '#0e172a');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, width, height);

      // Subtle stage ambient spotlight bloom near bottom center
      const stageBloom = ctx.createRadialGradient(
        width * 0.5,
        hitY + 12,
        10,
        width * 0.5,
        hitY,
        Math.max(width * 0.55, height * 0.65),
      );
      stageBloom.addColorStop(0, 'rgba(30, 58, 138, 0.18)');
      stageBloom.addColorStop(0.55, 'rgba(15, 23, 42, 0.06)');
      stageBloom.addColorStop(1, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = stageBloom;
      ctx.fillRect(0, 0, width, height);

      // 2. White key vertical lane hairlines + C4 / C5 octave markers
      for (let i = 0; i < WHITE_KEYS.length; i++) {
        const k = WHITE_KEYS[i];
        const x = k.xNorm * width;
        const isC = k.midi % 12 === 0; // C4 (60), C5 (72)
        const isF = k.midi % 12 === 5; // F3, F4, F5

        if (i > 0) {
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, hitY);
          if (isC) {
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
            ctx.lineWidth = 1.25;
          } else if (isF) {
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.10)';
            ctx.lineWidth = 1;
          } else {
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.045)';
            ctx.lineWidth = 1;
          }
          ctx.stroke();
        }

        // Subtle octave label near top of C4 & C5 lanes
        if (isC) {
          ctx.fillStyle =
            k.midi === 60
              ? 'rgba(125, 211, 252, 0.34)'
              : 'rgba(148, 163, 184, 0.22)';
          ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'top';
          ctx.fillText(k.noteName, x + 6, 10);
        }
      }

      // 3. Darker recessed lanes behind black keys
      for (let i = 0; i < BLACK_KEYS.length; i++) {
        const bk = BLACK_KEYS[i];
        const x = bk.xNorm * width;
        const w = bk.widthNorm * width;
        ctx.fillStyle = 'rgba(3, 5, 11, 0.42)';
        ctx.fillRect(x, 0, w, hitY);

        ctx.strokeStyle = 'rgba(15, 23, 42, 0.65)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x + 0.5, 0);
        ctx.lineTo(x + 0.5, hitY);
        ctx.moveTo(x + w - 0.5, 0);
        ctx.lineTo(x + w - 0.5, hitY);
        ctx.stroke();
      }

      // 4. Scrolling measure & beat grid + A-B Loop band (song modes only)
      if (p.playMode !== 'freeplay') {
        const bpm = Math.max(20, p.song.bpm || 100);
        const beatsPerMeasure = Math.max(1, p.song.timeSignature?.[0] || 4);
        const beatUnit = Math.max(1, p.song.timeSignature?.[1] || 4);
        const beatSec = (60 / bpm) * (4 / beatUnit);

        const minBeat = Math.max(0, Math.floor((currentTime - 0.4) / beatSec));
        const maxBeat = Math.ceil((currentTime + lookahead + 0.4) / beatSec);

        for (let b = minBeat; b <= maxBeat; b++) {
          const tBeat = b * beatSec;
          const y = hitY - (tBeat - currentTime) * pxPerSec;
          if (y < -2 || y > hitY + 2) continue;

          const isMeasure = b % beatsPerMeasure === 0;
          ctx.beginPath();
          ctx.moveTo(0, y);
          ctx.lineTo(width, y);
          if (isMeasure) {
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
            ctx.lineWidth = 1;
          } else {
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.05)';
            ctx.lineWidth = 1;
          }
          ctx.stroke();

          if (isMeasure) {
            const measureNum = Math.floor(b / beatsPerMeasure) + 1;
            ctx.fillStyle = 'rgba(148, 163, 184, 0.30)';
            ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
            ctx.textAlign = 'left';
            ctx.textBaseline = 'bottom';
            ctx.fillText(String(measureNum), 8, y - 3);
          }
        }

        // A-B Loop Region
        if (p.loopStart !== null && p.loopEnd !== null && p.loopEnd > p.loopStart) {
          const yLoopBottom = hitY - (p.loopStart - currentTime) * pxPerSec;
          const yLoopTop = hitY - (p.loopEnd - currentTime) * pxPerSec;
          const bandTop = Math.max(0, yLoopTop);
          const bandBot = Math.min(hitY, yLoopBottom);
          if (bandBot > bandTop) {
            ctx.fillStyle = 'rgba(56, 189, 248, 0.065)';
            ctx.fillRect(0, bandTop, width, bandBot - bandTop);
          }
          drawLoopMarker(ctx, yLoopBottom, width, hitY, 'A', '#38bdf8');
          drawLoopMarker(ctx, yLoopTop, width, hitY, 'B', '#34d399');
        } else if (p.loopStart !== null) {
          const yLoopA = hitY - (p.loopStart - currentTime) * pxPerSec;
          drawLoopMarker(ctx, yLoopA, width, hitY, 'A', '#38bdf8');
        }
      }

      // 5. Vertical active-key light columns + particle triggers
      const currentActiveSet = new Set<number>();
      const activeEntries = Object.values(p.activeKeys);
      for (let i = 0; i < activeEntries.length; i++) {
        const act = activeEntries[i];
        const keyDef = KEY_BY_MIDI[act.midi];
        if (!keyDef) continue;
        currentActiveSet.add(act.midi);

        const hand = resolveHandForMidi(act.midi, act.hand);
        const pal = getPalette(hand, keyDef.isBlack);
        const x = keyDef.xNorm * width;
        const w = keyDef.widthNorm * width;
        const cx = x + w * 0.5;
        const vel = Math.max(0.35, Math.min(1, act.velocity || 0.8));

        // Vertical luminous beam rising from the active key
        const beamH = Math.min(hitY * 0.58, 220 + vel * 110);
        const beamGrad = ctx.createLinearGradient(0, hitY, 0, hitY - beamH);
        beamGrad.addColorStop(0, `rgba(${pal.beam}, ${(0.34 * vel).toFixed(3)})`);
        beamGrad.addColorStop(0.35, `rgba(${pal.beam}, ${(0.12 * vel).toFixed(3)})`);
        beamGrad.addColorStop(1, `rgba(${pal.beam}, 0)`);
        ctx.fillStyle = beamGrad;
        ctx.fillRect(x + 1, hitY - beamH, Math.max(2, w - 2), beamH);

        // Emit hit burst on new press, sustain embers while held
        if (!prevActiveMidisRef.current.has(act.midi)) {
          particles.emitHit(cx, hitY, w, pal.spark, pal.glow, 0.7 + vel * 0.65);
        } else {
          particles.emitSustain(cx, hitY, w, pal.spark, pal.glow, dt);
        }
      }
      prevActiveMidisRef.current = currentActiveSet;

      // Trigger feedback particle bursts for newly arrived hit feedbacks
      for (let i = 0; i < p.hitFeedbacks.length; i++) {
        const fb = p.hitFeedbacks[i];
        if (seenFeedbackIdsRef.current.has(fb.id)) continue;
        seenFeedbackIdsRef.current.add(fb.id);
        const k = KEY_BY_MIDI[fb.midi];
        if (k) {
          particles.emitFeedbackBurst((k.xNorm + k.widthNorm * 0.5) * width, hitY, fb.kind);
        }
      }
      if (seenFeedbackIdsRef.current.size > 160) {
        const recent = new Set(p.hitFeedbacks.map((f) => f.id));
        seenFeedbackIdsRef.current = recent;
      }

      // 6. Waiting-key highlight lanes in Practice Wait Mode
      const waitingSet = new Set(p.waitingMidis);
      if (p.playMode === 'practice' && waitingSet.size > 0) {
        waitingSet.forEach((midi) => {
          const k = KEY_BY_MIDI[midi];
          if (!k) return;
          const x = k.xNorm * width;
          const w = k.widthNorm * width;
          const laneGrad = ctx.createLinearGradient(0, hitY, 0, hitY - 190);
          laneGrad.addColorStop(0, `rgba(250, 204, 21, ${(0.18 + pulse * 0.14).toFixed(3)})`);
          laneGrad.addColorStop(1, 'rgba(250, 204, 21, 0)');
          ctx.fillStyle = laneGrad;
          ctx.fillRect(x, hitY - 190, w, 190);
        });
      }

      // 7. Render Note Bars (either falling song bars or upward freeplay bars)
      if (p.playMode === 'freeplay') {
        renderFreeplayNotes(
          ctx,
          p.freeplayNotesRef.current,
          width,
          hitY,
          nowMs,
          p.showNoteLabels,
        );
      } else {
        renderSongNotes(
          ctx,
          p.song.notes,
          currentTime,
          lookahead,
          pxPerSec,
          width,
          hitY,
          p.activeHands,
          p.activeKeys,
          waitingSet,
          p.showNoteLabels,
          p.showFingerNumbers,
          pulse,
        );
      }

      // 8. Practice Wait Mode pulsing target rings right at the strike line
      if (p.playMode === 'practice' && waitingSet.size > 0) {
        waitingSet.forEach((midi) => {
          const k = KEY_BY_MIDI[midi];
          if (!k) return;
          const cx = (k.xNorm + k.widthNorm * 0.5) * width;
          const w = k.widthNorm * width;
          const baseR = Math.max(10, Math.min(22, w * 0.42));
          const ringR = baseR + pulse * 7;

          ctx.save();
          // Outer pulsing beacon ring
          ctx.strokeStyle = `rgba(253, 224, 71, ${(0.45 + pulse * 0.45).toFixed(3)})`;
          ctx.lineWidth = 2.2;
          ctx.shadowColor = '#facc15';
          ctx.shadowBlur = 14;
          ctx.beginPath();
          ctx.arc(cx, hitY - 14, ringR, 0, Math.PI * 2);
          ctx.stroke();

          // Inner bright core ring
          ctx.fillStyle = `rgba(254, 240, 138, ${(0.22 + pulse * 0.2).toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(cx, hitY - 14, baseR * 0.65, 0, Math.PI * 2);
          ctx.fill();

          // Downward chevron arrow cueing press
          const arrowY = hitY - 34 - pulse * 5;
          ctx.strokeStyle = 'rgba(254, 249, 195, 0.92)';
          ctx.lineWidth = 2;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.beginPath();
          ctx.moveTo(cx - 5, arrowY - 4);
          ctx.lineTo(cx, arrowY + 2);
          ctx.lineTo(cx + 5, arrowY - 4);
          ctx.stroke();
          ctx.restore();
        });
      }

      // 9. Update & draw rising ember/spark particles
      particles.update(dt);
      particles.render(ctx);

      // 10. Luminous horizontal strike rail right above the keyboard edge
      const railGrad = ctx.createLinearGradient(0, 0, width, 0);
      railGrad.addColorStop(0, 'rgba(56, 189, 248, 0.25)');
      railGrad.addColorStop(0.45, 'rgba(148, 163, 184, 0.42)');
      railGrad.addColorStop(0.55, 'rgba(148, 163, 184, 0.42)');
      railGrad.addColorStop(1, 'rgba(52, 211, 153, 0.25)');

      ctx.fillStyle = '#060912';
      ctx.fillRect(0, hitY, width, height - hitY);

      ctx.strokeStyle = railGrad;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, hitY);
      ctx.lineTo(width, hitY);
      ctx.stroke();

      // Localized incandescent contact highlights on the strike rail for active keys
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      for (let i = 0; i < activeEntries.length; i++) {
        const act = activeEntries[i];
        const k = KEY_BY_MIDI[act.midi];
        if (!k) continue;
        const hand = resolveHandForMidi(act.midi, act.hand);
        const pal = getPalette(hand, k.isBlack);
        const x = k.xNorm * width;
        const w = k.widthNorm * width;
        const cx = x + w * 0.5;

        const bloom = ctx.createRadialGradient(cx, hitY, 1, cx, hitY, Math.max(18, w * 0.9));
        bloom.addColorStop(0, 'rgba(255, 255, 255, 0.95)');
        bloom.addColorStop(0.32, `rgba(${pal.beam}, 0.72)`);
        bloom.addColorStop(1, 'rgba(0, 0, 0, 0)');
        ctx.fillStyle = bloom;
        ctx.fillRect(cx - w, hitY - 10, w * 2, 14);
      }
      ctx.restore();

      ctx.restore();
    };

    rafId = requestAnimationFrame(renderFrame);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full overflow-hidden select-none bg-[#05070e]"
    >
      <canvas
        ref={canvasRef}
        className="block w-full h-full"
        aria-label="Synthesia falling notes waterfall stage"
      />
    </div>
  );
};

function drawLoopMarker(
  ctx: CanvasRenderingContext2D,
  y: number,
  width: number,
  hitY: number,
  label: 'A' | 'B',
  color: string,
): void {
  if (y < 0 || y > hitY) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.65;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 5]);
  ctx.beginPath();
  ctx.moveTo(0, y);
  ctx.lineTo(width, y);
  ctx.stroke();
  ctx.setLineDash([]);

  // Small pill badge on right edge
  ctx.globalAlpha = 0.92;
  ctx.fillStyle = '#090e1c';
  drawRoundedRectPath(ctx, width - 28, y - 9, 20, 18, 4);
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.font = '700 10px "JetBrains Mono", ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, width - 18, y);
  ctx.restore();
}

function renderSongNotes(
  ctx: CanvasRenderingContext2D,
  notes: SongNote[],
  currentTime: number,
  lookahead: number,
  pxPerSec: number,
  width: number,
  hitY: number,
  activeHands: { left: boolean; right: boolean },
  activeKeys: Record<number, ActiveKeyState>,
  waitingSet: Set<number>,
  showNoteLabels: boolean,
  showFingerNumbers: boolean,
  pulse: number,
): void {
  const minTime = currentTime - 0.25;
  const maxTime = currentTime + lookahead + 0.35;

  // Render white-key bars first, then black-key bars so black-key bars stay crisp on top
  for (let pass = 0; pass < 2; pass++) {
    const drawBlackPass = pass === 1;

    for (let i = 0; i < notes.length; i++) {
      const note = notes[i];
      const noteEnd = note.time + Math.max(0.06, note.duration);
      if (noteEnd < minTime || note.time > maxTime) continue;

      const keyDef = KEY_BY_MIDI[note.midi];
      if (!keyDef || keyDef.isBlack !== drawBlackPass) continue;

      const rawBottom = hitY - (note.time - currentTime) * pxPerSec;
      const rawTop = hitY - (noteEnd - currentTime) * pxPerSec;

      if (rawBottom < -6 || rawTop > hitY + 4) continue;

      const isCrossing = note.time <= currentTime + 0.03 && noteEnd >= currentTime - 0.02;
      const isWaitingHit =
        waitingSet.has(note.midi) && Math.abs(note.time - currentTime) < 0.16;
      const isMutedHand = !activeHands[note.hand];
      const isKeyPressed = Boolean(activeKeys[note.midi]);

      // Clip smoothly at the strike line so notes visually melt into the pressed key
      const yBottom = Math.min(hitY, rawBottom);
      const yTop = Math.max(-12, rawTop);
      const barH = Math.max(isCrossing ? 6 : 11, yBottom - yTop);
      const drawY = yBottom - barH;

      const laneX = keyDef.xNorm * width;
      const laneW = keyDef.widthNorm * width;
      const inset = keyDef.isBlack
        ? Math.max(1.2, laneW * 0.06)
        : Math.max(2, laneW * 0.09);
      const barX = laneX + inset;
      const barW = Math.max(8, laneW - inset * 2);
      const radius = Math.min(7, barW * 0.26, barH * 0.42);

      const pal = getPalette(note.hand, keyDef.isBlack);

      if (isMutedHand) {
        // Subtle ghost outline for muted hand so player keeps full musical context
        ctx.save();
        drawRoundedRectPath(ctx, barX, drawY, barW, barH, radius);
        ctx.fillStyle = pal.ghostFill;
        ctx.fill();
        ctx.strokeStyle = pal.ghostStroke;
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.restore();
        continue;
      }

      ctx.save();

      // Outer luminous bloom when crossing strike line or waiting for player
      if (isCrossing || isWaitingHit) {
        ctx.shadowColor = isWaitingHit ? '#fde047' : pal.glow;
        ctx.shadowBlur = isWaitingHit ? 18 + pulse * 10 : isKeyPressed ? 22 : 14;
      }

      // Main sculpted Synthesia vertical-to-horizontal gradient body
      drawRoundedRectPath(ctx, barX, drawY, barW, barH, radius);
      const bodyGrad = ctx.createLinearGradient(barX, drawY, barX + barW, yBottom);
      bodyGrad.addColorStop(0, pal.top);
      bodyGrad.addColorStop(0.52, pal.mid);
      bodyGrad.addColorStop(1, pal.bottom);
      ctx.fillStyle = bodyGrad;
      ctx.fill();

      // Clear shadow before inner details for crisp lines
      ctx.shadowBlur = 0;

      // Crisp luminous border
      ctx.strokeStyle = isWaitingHit
        ? `rgba(254, 240, 138, ${(0.75 + pulse * 0.25).toFixed(3)})`
        : pal.border;
      ctx.lineWidth = isWaitingHit ? 1.8 : 1;
      ctx.stroke();

      // Glossy left specular highlight bevel (classic acrylic Synthesia look)
      if (barW >= 12 && barH >= 14) {
        ctx.save();
        ctx.clip();
        const sheenW = Math.max(3, barW * 0.26);
        const sheenGrad = ctx.createLinearGradient(barX, 0, barX + sheenW, 0);
        sheenGrad.addColorStop(0, 'rgba(255, 255, 255, 0.34)');
        sheenGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
        ctx.fillStyle = sheenGrad;
        ctx.fillRect(barX, drawY, sheenW, barH);

        // Top glass rim reflection
        ctx.fillStyle = 'rgba(255, 255, 255, 0.26)';
        ctx.fillRect(barX + 1, drawY, barW - 2, 2);

        // Incandescent bottom impact cap when crossing strike line
        if (isCrossing || isWaitingHit) {
          const capH = Math.min(14, barH * 0.4);
          const capGrad = ctx.createLinearGradient(0, yBottom - capH, 0, yBottom);
          capGrad.addColorStop(0, 'rgba(255, 255, 255, 0)');
          capGrad.addColorStop(1, 'rgba(255, 255, 255, 0.72)');
          ctx.fillStyle = capGrad;
          ctx.fillRect(barX, yBottom - capH, barW, capH);
        }
        ctx.restore();
      }

      // Optional Note Label and Circled Finger Number inside bar
      const hasFinger = showFingerNumbers && typeof note.finger === 'number' && note.finger >= 1 && note.finger <= 5;
      const cx = barX + barW * 0.5;

      if (barW >= 18 && barH >= 20) {
        if (hasFinger && showNoteLabels && barH >= 46) {
          // Both: note name above, circled finger near bottom
          drawFingerBadge(ctx, cx, yBottom - 13, note.finger!, barW);
          drawNoteLabelText(ctx, cx, yBottom - 31, midiToNoteName(note.midi), barW);
        } else if (hasFinger) {
          drawFingerBadge(ctx, cx, yBottom - Math.min(13, barH * 0.5), note.finger!, barW);
        } else if (showNoteLabels) {
          drawNoteLabelText(ctx, cx, yBottom - Math.min(12, barH * 0.5), midiToNoteName(note.midi), barW);
        }
      }

      ctx.restore();
    }
  }
}

function drawNoteLabelText(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  label: string,
  barW: number,
): void {
  const fontSize = barW >= 34 ? 11 : 9.5;
  ctx.font = `700 ${fontSize}px "Plus Jakarta Sans", "Inter", system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = 'rgba(4, 10, 20, 0.78)';
  ctx.fillText(label, cx, cy + 0.75);
  ctx.fillStyle = '#f8fafc';
  ctx.fillText(label, cx, cy);
}

function drawFingerBadge(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  finger: number,
  barW: number,
): void {
  const r = barW >= 32 ? 8.5 : 7;
  ctx.fillStyle = 'rgba(5, 10, 20, 0.62)';
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.45)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = '#ffffff';
  ctx.font = `700 ${barW >= 32 ? 10 : 9}px "JetBrains Mono", ui-monospace, monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(String(finger), cx, cy + 0.5);
}

function renderFreeplayNotes(
  ctx: CanvasRenderingContext2D,
  bars: FreeplayNoteBar[],
  width: number,
  hitY: number,
  nowMs: number,
  showNoteLabels: boolean,
): void {
  if (!bars || bars.length === 0) return;

  const risePxPerSec = 175;
  const epochNowMs = Date.now();

  for (let i = 0; i < bars.length; i++) {
    const bar = bars[i];
    const keyDef = KEY_BY_MIDI[bar.midi];
    if (!keyDef) continue;

    // Support both performance.now() (ms), Date.now() (ms), or seconds seamlessly
    let startAgeSec: number;
    let endAgeSec: number;
    if (bar.startedAt > 1e11) {
      // Date.now() epoch ms
      startAgeSec = Math.max(0, (epochNowMs - bar.startedAt) / 1000);
      endAgeSec =
        bar.endedAt === null ? 0 : Math.max(0, (epochNowMs - bar.endedAt) / 1000);
    } else if (bar.startedAt > 1e4 || Math.abs(nowMs - bar.startedAt) < 120_000) {
      // performance.now() ms
      startAgeSec = Math.max(0, (nowMs - bar.startedAt) / 1000);
      endAgeSec =
        bar.endedAt === null ? 0 : Math.max(0, (nowMs - bar.endedAt) / 1000);
    } else {
      // Seconds relative to performance.now() / 1000
      const nowSec = nowMs / 1000;
      startAgeSec = Math.max(0, nowSec - bar.startedAt);
      endAgeSec = bar.endedAt === null ? 0 : Math.max(0, nowSec - bar.endedAt);
    }

    const yTop = hitY - startAgeSec * risePxPerSec;
    const yBottom = hitY - endAgeSec * risePxPerSec;
    if (yBottom < -20 || yTop > hitY + 4) continue;

    const clampedBottom = Math.min(hitY, yBottom);
    const barH = Math.max(10, clampedBottom - yTop);
    const drawY = clampedBottom - barH;

    const laneX = keyDef.xNorm * width;
    const laneW = keyDef.widthNorm * width;
    const inset = keyDef.isBlack
      ? Math.max(1.2, laneW * 0.06)
      : Math.max(2, laneW * 0.09);
    const barX = laneX + inset;
    const barW = Math.max(8, laneW - inset * 2);
    const radius = Math.min(7, barW * 0.26, barH * 0.42);
    const pal = getPalette(bar.hand, keyDef.isBlack);

    // Gentle fade-out as rising bars approach the top of the stage
    const topFade = Math.max(0.08, Math.min(1, (clampedBottom + 20) / (hitY * 0.28)));

    ctx.save();
    ctx.globalAlpha = topFade;
    if (bar.endedAt === null) {
      ctx.shadowColor = pal.glow;
      ctx.shadowBlur = 16;
    }

    drawRoundedRectPath(ctx, barX, drawY, barW, barH, radius);
    const grad = ctx.createLinearGradient(barX, drawY, barX + barW, clampedBottom);
    grad.addColorStop(0, pal.top);
    grad.addColorStop(0.55, pal.mid);
    grad.addColorStop(1, pal.bottom);
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    if (showNoteLabels && barW >= 18 && barH >= 22) {
      drawNoteLabelText(
        ctx,
        barX + barW * 0.5,
        clampedBottom - Math.min(13, barH * 0.5),
        midiToNoteName(bar.midi),
        barW,
      );
    }

    ctx.restore();
  }
}

export default FallingNotesCanvas;
