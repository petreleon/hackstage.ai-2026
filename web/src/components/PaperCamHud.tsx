import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Cpu,
  Moon,
  Radio,
  Sparkles,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import { A4_CANVAS_H_MM, A4_CANVAS_W_MM, A4_PIANO_BOUNDS, BLACK_KEYS, WHITE_KEYS } from '../music/pianoLayout';
import type { ActiveKeyState, PaperLockState, PaperStatus } from '../types/piano';

export interface PaperCamHudProps {
  open: boolean;
  status: PaperStatus;
  activeKeys: Record<number, ActiveKeyState>;
  waitingMidis: number[];
  onClose: () => void;
  onConnect: (wsUrl: string) => void;
  onDisconnect: () => void;
  onToggleSimulated: (enabled: boolean) => void;
  onToggleDarkBoost: (enabled: boolean) => void;
}

// A4 landscape reference coordinates matching HACKA_2/piano_geometry.py
const PAGE_W = 297;
const PAGE_H = 210;
const DOT_MARGIN = 16;
const CANVAS_W = A4_CANVAS_W_MM; // 265
const CANVAS_H = A4_CANVAS_H_MM; // 178

const BOARD_X = DOT_MARGIN + A4_PIANO_BOUNDS.u0 * CANVAS_W; // 22.5
const BOARD_Y = DOT_MARGIN + A4_PIANO_BOUNDS.v0 * CANVAS_H; // 46
const BOARD_W = (A4_PIANO_BOUNDS.u1 - A4_PIANO_BOUNDS.u0) * CANVAS_W; // 252
const BOARD_H = (A4_PIANO_BOUNDS.v1 - A4_PIANO_BOUNDS.v0) * CANVAS_H; // 118

const CORNER_DOTS = [
  { x: DOT_MARGIN, y: DOT_MARGIN, label: 'TL' },
  { x: PAGE_W - DOT_MARGIN, y: DOT_MARGIN, label: 'TR' },
  { x: DOT_MARGIN, y: PAGE_H - DOT_MARGIN, label: 'BL' },
  { x: PAGE_W - DOT_MARGIN, y: PAGE_H - DOT_MARGIN, label: 'BR' },
];

function stateBadgeStyle(state: PaperLockState): string {
  switch (state) {
    case 'LOCKED':
      return 'bg-emerald-500/20 text-emerald-300 ring-emerald-400/50';
    case 'HOLD':
      return 'bg-amber-500/20 text-amber-200 ring-amber-400/45';
    case 'SEARCHING':
      return 'bg-sky-500/20 text-sky-200 ring-sky-400/45';
    case 'DISCONNECTED':
      return 'bg-slate-500/20 text-slate-300 ring-slate-400/30';
  }
}

export const PaperCamHud: React.FC<PaperCamHudProps> = ({
  open,
  status,
  activeKeys,
  waitingMidis,
  onClose,
  onConnect,
  onDisconnect,
  onToggleSimulated,
  onToggleDarkBoost,
}) => {
  const [urlInput, setUrlInput] = useState(status.wsUrl);
  const [webcamOn, setWebcamOn] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    setUrlInput(status.wsUrl);
  }, [status.wsUrl]);

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setWebcamOn(false);
  };

  // Stop webcam automatically when HUD closes or unmounts
  useEffect(() => {
    if (!open && webcamOn) {
      stopWebcam();
    }
  }, [open, webcamOn]);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    };
  }, []);

  const toggleWebcam = async () => {
    if (webcamOn) {
      stopWebcam();
      setWebcamError(null);
      return;
    }

    setWebcamError(null);
    if (
      typeof navigator === 'undefined' ||
      !navigator.mediaDevices ||
      typeof navigator.mediaDevices.getUserMedia !== 'function'
    ) {
      setWebcamError('Webcam API unavailable in this browser context.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 360 }, facingMode: 'environment' },
        audio: false,
      });
      streamRef.current = stream;
      setWebcamOn(true);
      // Attach stream once video element mounts
      requestAnimationFrame(() => {
        if (videoRef.current && streamRef.current) {
          videoRef.current.srcObject = streamRef.current;
          void videoRef.current.play().catch(() => {
            // Autoplay blocked silently
          });
        }
      });
    } catch {
      setWebcamError('Camera permission denied or no webcam detected.');
      stopWebcam();
    }
  };

  if (!open) return null;

  const isConnected = status.state !== 'DISCONNECTED' && !status.simulated;
  const waitingSet = new Set(waitingMidis);

  return (
    <section
      className="pointer-events-auto absolute right-4 top-3.5 z-30 w-[332px] overflow-hidden rounded-2xl border border-white/15 bg-[#0a101f]/92 shadow-[0_20px_55px_rgba(0,0,0,0.65)] backdrop-blur-xl"
      aria-label="Paper Piano A4 Vision HUD"
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/10 px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <div className="flex h-6 w-6 items-center justify-center rounded-lg bg-emerald-500/15 ring-1 ring-emerald-400/35">
            <Cpu className="h-3.5 w-3.5 text-emerald-300" />
          </div>
          <div>
            <div className="text-xs font-semibold tracking-tight text-white">
              Paper Piano A4 Vision
            </div>
            <div className="font-mono text-[10px] text-slate-400">
              pian_a4_compact.pdf · 4-dot LiteRT
            </div>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="flex h-6 w-6 items-center justify-center rounded-lg text-slate-400 transition hover:bg-white/10 hover:text-white"
          aria-label="Collapse Paper Piano HUD"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Status Strip */}
      <div className="flex items-center justify-between gap-2 border-b border-white/8 bg-white/[0.02] px-3.5 py-2">
        <div className="flex items-center gap-1.5">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 font-mono text-[10px] font-bold tracking-wider ring-1 ${stateBadgeStyle(
              status.state
            )}`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                status.state === 'LOCKED'
                  ? 'bg-emerald-400'
                  : status.state === 'HOLD'
                    ? 'bg-amber-400'
                    : status.state === 'SEARCHING'
                      ? 'bg-sky-400 animate-pulse'
                      : 'bg-slate-400'
              }`}
            />
            {status.state}
          </span>
          <span className="rounded-md bg-white/[0.05] px-1.5 py-0.5 font-mono text-[10px] text-slate-300 ring-1 ring-white/10">
            {status.dotsVisible}/4 dots
          </span>
        </div>

        <div className="flex items-center gap-1.5 font-mono text-[10px] text-slate-300">
          <span className="rounded-md bg-white/[0.05] px-1.5 py-0.5 ring-1 ring-white/10">
            {status.fps} FPS
          </span>
          {status.calibrated && (
            <span
              className="rounded-md bg-sky-500/15 px-1.5 py-0.5 text-sky-300 ring-1 ring-sky-400/30"
              title="1-key C4 live calibration active"
            >
              C4 OK
            </span>
          )}
        </div>
      </div>

      {/* A4 Compact Sheet Visual / Optional Webcam Background */}
      <div className="relative p-3">
        <div className="relative overflow-hidden rounded-xl border border-white/10 bg-[#060a14]">
          {webcamOn && (
            <video
              ref={videoRef}
              muted
              playsInline
              className={`absolute inset-0 h-full w-full object-cover opacity-55 ${
                status.darkModeBoost ? 'brightness-150 contrast-125' : ''
              }`}
            />
          )}

          {/* A4 Landscape Schematic SVG */}
          <svg
            viewBox={`0 0 ${PAGE_W} ${PAGE_H}`}
            className="relative z-10 block w-full"
            role="img"
            aria-label="A4 compact F3 to F5 paper piano tracker schematic"
          >
            {/* Sheet background */}
            <rect
              x={2}
              y={2}
              width={PAGE_W - 4}
              height={PAGE_H - 4}
              rx={6}
              fill={webcamOn ? 'rgba(8, 13, 24, 0.45)' : 'rgba(15, 23, 42, 0.85)'}
              stroke={
                status.state === 'LOCKED'
                  ? 'rgba(52, 211, 153, 0.55)'
                  : status.state === 'HOLD'
                    ? 'rgba(251, 191, 36, 0.45)'
                    : 'rgba(148, 163, 184, 0.25)'
              }
              strokeWidth={1.6}
            />

            {/* 4-dot homography frame */}
            <rect
              x={DOT_MARGIN}
              y={DOT_MARGIN}
              width={CANVAS_W}
              height={CANVAS_H}
              fill="none"
              stroke={
                status.state === 'LOCKED'
                  ? 'rgba(52, 211, 153, 0.35)'
                  : 'rgba(148, 163, 184, 0.16)'
              }
              strokeDasharray="4 4"
              strokeWidth={1}
            />

            {/* Header label printed on A4 sheet */}
            <text
              x={PAGE_W / 2}
              y={32}
              textAnchor="middle"
              fill="rgba(226, 232, 240, 0.65)"
              fontSize={9}
              fontFamily="ui-monospace, SFMono-Regular, monospace"
            >
              A4 COMPACT PIANO · F3–F5 · PRINTED-KEY LOCK
            </text>

            {/* 4 Corner Fiducial Dots */}
            {CORNER_DOTS.map((dot, idx) => {
              const detected = idx < status.dotsVisible;
              const fill =
                detected && status.state === 'LOCKED'
                  ? '#34d399'
                  : detected
                    ? '#fbbf24'
                    : '#475569';
              return (
                <g key={dot.label}>
                  {detected && (
                    <circle
                      cx={dot.x}
                      cy={dot.y}
                      r={9.5}
                      fill="none"
                      stroke={fill}
                      strokeOpacity={0.4}
                      strokeWidth={1.5}
                    />
                  )}
                  <circle cx={dot.x} cy={dot.y} r={5.2} fill={fill} />
                </g>
              );
            })}

            {/* 15 White Keys */}
            {WHITE_KEYS.map((k) => {
              const x = BOARD_X + k.xNorm * BOARD_W;
              const w = k.widthNorm * BOARD_W;
              const active = activeKeys[k.midi];
              const isWaiting = waitingSet.has(k.midi);
              let fill = 'rgba(241, 245, 249, 0.92)';
              if (active) {
                fill = active.hand === 'left' ? '#38bdf8' : '#34d399';
              } else if (isWaiting) {
                fill = 'rgba(52, 211, 153, 0.45)';
              }
              return (
                <g key={k.midi}>
                  <rect
                    x={x + 0.4}
                    y={BOARD_Y}
                    width={w - 0.8}
                    height={BOARD_H}
                    rx={1.5}
                    fill={fill}
                    stroke="#0f172a"
                    strokeWidth={0.9}
                  />
                  {(k.noteName === 'C4' || k.noteName === 'F3' || k.noteName === 'F5') && (
                    <text
                      x={x + w / 2}
                      y={BOARD_Y + BOARD_H - 6}
                      textAnchor="middle"
                      fill={active ? '#020617' : '#334155'}
                      fontSize={7.5}
                      fontWeight={700}
                      fontFamily="ui-monospace, monospace"
                    >
                      {k.noteName}
                    </text>
                  )}
                </g>
              );
            })}

            {/* 10 Black Keys */}
            {BLACK_KEYS.map((k) => {
              const x = BOARD_X + k.xNorm * BOARD_W;
              const w = k.widthNorm * BOARD_W;
              const h = k.heightNorm * BOARD_H;
              const active = activeKeys[k.midi];
              const isWaiting = waitingSet.has(k.midi);
              let fill = '#0f172a';
              if (active) {
                fill = active.hand === 'left' ? '#0ea5e9' : '#10b981';
              } else if (isWaiting) {
                fill = '#065f46';
              }
              return (
                <rect
                  key={k.midi}
                  x={x}
                  y={BOARD_Y}
                  width={w}
                  height={h}
                  rx={1.5}
                  fill={fill}
                  stroke={active || isWaiting ? '#a7f3d0' : '#334155'}
                  strokeWidth={0.8}
                />
              );
            })}

            {/* Live / Simulated Fingertip Contact Dots (4-dot normalized A4 coordinates) */}
            {status.activeFingers.map((finger) => {
              const cx = DOT_MARGIN + finger.u * CANVAS_W;
              const cy = DOT_MARGIN + finger.v * CANVAS_H;
              return (
                <g key={finger.id}>
                  <circle
                    cx={cx}
                    cy={cy}
                    r={finger.pressed ? 11 : 7}
                    fill={finger.pressed ? 'rgba(52, 211, 153, 0.28)' : 'rgba(56, 189, 248, 0.22)'}
                    stroke={finger.pressed ? '#6ee7b7' : '#38bdf8'}
                    strokeWidth={1.4}
                  />
                  <circle
                    cx={cx}
                    cy={cy}
                    r={4}
                    fill={finger.pressed ? '#34d399' : '#38bdf8'}
                  />
                </g>
              );
            })}
          </svg>
        </div>

        {webcamError && (
          <div className="mt-2 rounded-lg bg-amber-500/12 px-2.5 py-1.5 text-[10px] text-amber-200 ring-1 ring-amber-400/25">
            {webcamError}
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="space-y-2.5 border-t border-white/10 bg-[#080d19]/90 px-3.5 py-3">
        {/* Quick Toggles Row */}
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            onClick={() => onToggleSimulated(!status.simulated)}
            className={`flex items-center justify-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-[11px] font-semibold transition ${
              status.simulated
                ? 'border-emerald-400/50 bg-emerald-500/20 text-emerald-200 shadow-[0_0_14px_rgba(52,211,153,0.18)]'
                : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10 hover:text-white'
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>{status.simulated ? 'Sim Locked' : 'Simulate Lock'}</span>
          </button>

          <button
            type="button"
            onClick={() => void toggleWebcam()}
            className={`flex items-center justify-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-[11px] font-semibold transition ${
              webcamOn
                ? 'border-sky-400/50 bg-sky-500/20 text-sky-200'
                : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10 hover:text-white'
            }`}
          >
            {webcamOn ? <CameraOff className="h-3.5 w-3.5" /> : <Camera className="h-3.5 w-3.5" />}
            <span>{webcamOn ? 'Stop Cam' : 'Webcam Feed'}</span>
          </button>
        </div>

        {/* Dark-Room Boost Toggle */}
        <div className="flex items-center justify-between rounded-xl border border-white/8 bg-white/[0.025] px-2.5 py-1.5 text-[11px] text-slate-300">
          <span className="flex items-center gap-1.5">
            <Moon className="h-3.5 w-3.5 text-sky-300" />
            <span>Dark-Room Boost</span>
          </span>
          <button
            type="button"
            onClick={() => onToggleDarkBoost(!status.darkModeBoost)}
            className={`flex h-4 w-8 items-center rounded-full p-0.5 transition ${
              status.darkModeBoost ? 'justify-end bg-sky-400/80' : 'justify-start bg-white/15'
            }`}
            aria-label="Toggle Dark-Room Boost"
          >
            <span className="h-3 w-3 rounded-full bg-white shadow" />
          </button>
        </div>

        {/* WebSocket Backend Connector */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (isConnected) {
              onDisconnect();
            } else {
              onConnect(urlInput);
            }
          }}
          className="flex items-center gap-1.5"
        >
          <div className="relative flex-1">
            <Radio className="pointer-events-none absolute left-2.5 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              placeholder="ws://localhost:8765"
              className="w-full rounded-lg border border-white/10 bg-white/[0.04] py-1.5 pl-7 pr-2 font-mono text-[10px] text-slate-200 placeholder-slate-500 outline-none transition focus:border-sky-400/50"
            />
          </div>
          <button
            type="submit"
            className={`flex shrink-0 items-center gap-1 rounded-lg px-2.5 py-1.5 text-[11px] font-semibold transition ${
              isConnected
                ? 'bg-rose-500/20 text-rose-200 ring-1 ring-rose-400/40 hover:bg-rose-500/30'
                : 'bg-sky-500/20 text-sky-200 ring-1 ring-sky-400/40 hover:bg-sky-500/30'
            }`}
          >
            {isConnected ? (
              <>
                <WifiOff className="h-3 w-3" />
                <span>Stop</span>
              </>
            ) : (
              <>
                <Wifi className="h-3 w-3" />
                <span>Link</span>
              </>
            )}
          </button>
        </form>
      </div>
    </section>
  );
};
