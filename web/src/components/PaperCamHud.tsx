import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Circle,
  Cpu,
  Maximize2,
  Minimize2,
  Moon,
  Radio,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Video,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import { A4_CANVAS_H_MM, A4_CANVAS_W_MM } from '../music/pianoLayout';
import type { PaperCommandAction } from '../services/paperBridge';
import type {
  ActiveKeyState,
  PaperBendSim,
  PaperLockState,
  PaperStatus,
  TrackedKeyPolygon,
} from '../types/piano';

export interface PaperCamHudProps {
  open: boolean;
  status: PaperStatus;
  activeKeys: Record<number, ActiveKeyState>;
  waitingMidis: number[];
  onClose: () => void;
  onConnect: (wsUrl: string) => void;
  onDisconnect: () => void;
  onToggleSimulated: (enabled: boolean) => void;
  onSendCommand: (action: PaperCommandAction, value?: unknown) => void;
}

const BEND_OPTIONS: Array<{ id: PaperBendSim; label: string }> = [
  { id: 'none', label: 'Flat' },
  { id: 'arch', label: 'Arch' },
  { id: 'crease', label: 'Crease' },
  { id: 'wave', label: 'Wave' },
];

// A4 landscape corner fiducials in 0..1000 normalized page space (for Simulator mode background)
const SIM_CORNERS = [
  { x: (16 / 297) * 1000, y: (16 / 210) * 1000, label: 'TL' },
  { x: ((297 - 16) / 297) * 1000, y: (16 / 210) * 1000, label: 'TR' },
  { x: (16 / 297) * 1000, y: ((210 - 16) / 210) * 1000, label: 'BL' },
  { x: ((297 - 16) / 297) * 1000, y: ((210 - 16) / 210) * 1000, label: 'BR' },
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

function quadToPointsAttr(quadNorm: Array<[number, number]>): string {
  return quadNorm.map(([x, y]) => `${(x * 1000).toFixed(1)},${(y * 1000).toFixed(1)}`).join(' ');
}

/**
 * Compute horizontal polygon width in 0..1000 viewBox units so narrow/distorted quads
 * cleanly suppress labels instead of overlapping adjacent text.
 */
function quadWidthViewBox(quadNorm: Array<[number, number]>): number {
  const [tl, tr, br, bl] = quadNorm;
  const topW = Math.hypot((tr[0] - tl[0]) * 1000, (tr[1] - tl[1]) * 1000);
  const botW = Math.hypot((br[0] - bl[0]) * 1000, (br[1] - bl[1]) * 1000);
  return (topW + botW) * 0.5;
}

/**
 * Compute clean label anchor inside a key quad:
 * - Black keys: geometric center
 * - White keys: lower 84% along the quad so labels sit clearly below adjacent black keys
 */
function quadLabelPoint(key: TrackedKeyPolygon): [number, number] {
  const [tl, tr, br, bl] = key.quadNorm;
  const topMidX = (tl[0] + tr[0]) * 0.5;
  const topMidY = (tl[1] + tr[1]) * 0.5;
  const botMidX = (bl[0] + br[0]) * 0.5;
  const botMidY = (bl[1] + br[1]) * 0.5;
  const t = key.isBlack ? 0.54 : 0.84;
  return [(topMidX + (botMidX - topMidX) * t) * 1000, (topMidY + (botMidY - topMidY) * t) * 1000];
}

function buildStreamSrc(videoUrl: string, nonce: number): string {
  const sep = videoUrl.includes('?') ? '&' : '?';
  return `${videoUrl}${sep}t=${nonce}`;
}

function formatRecDuration(sec: number): string {
  const safe = Math.max(0, Math.floor(Number.isFinite(sec) ? sec : 0));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s.toString().padStart(2, '0')}`;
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
  onSendCommand,
}) => {
  const [urlInput, setUrlInput] = useState(status.wsUrl);
  const [expanded, setExpanded] = useState(false);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [webcamOn, setWebcamOn] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);
  const [streamAspect, setStreamAspect] = useState<number>(16 / 9);
  const [streamFailed, setStreamFailed] = useState(false);
  const [streamLoaded, setStreamLoaded] = useState(false);
  const [streamNonce, setStreamNonce] = useState(1);
  const [dismissedSavedDir, setDismissedSavedDir] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const prevConnectedRef = useRef(false);
  const retryCountRef = useRef(0);
  const retryTimerRef = useRef<number | null>(null);

  const isWsConnected = status.state !== 'DISCONNECTED' && !status.simulated;

  useEffect(() => {
    setUrlInput(status.wsUrl);
  }, [status.wsUrl]);

  // Reset & refresh MJPEG stream cleanly when WS reconnects or videoUrl changes
  useEffect(() => {
    const justConnected = isWsConnected && !prevConnectedRef.current;
    prevConnectedRef.current = isWsConnected;

    if (justConnected || (isWsConnected && status.videoUrl)) {
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
      retryCountRef.current = 0;
      setStreamFailed(false);
      setStreamLoaded(false);
      setStreamNonce((n) => n + 1);
    } else if (!isWsConnected) {
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
      setStreamLoaded(false);
    }
  }, [isWsConnected, status.videoUrl]);

  useEffect(() => {
    return () => {
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
    };
  }, []);

  const handleRetryStream = () => {
    if (retryTimerRef.current !== null) {
      window.clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
    retryCountRef.current = 0;
    setStreamFailed(false);
    setStreamLoaded(false);
    setStreamNonce((n) => n + 1);
  };

  const handleStreamError = () => {
    setStreamLoaded(false);
    if (isWsConnected && retryCountRef.current < 3) {
      retryCountRef.current += 1;
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
      }
      retryTimerRef.current = window.setTimeout(() => {
        retryTimerRef.current = null;
        setStreamFailed(false);
        setStreamNonce((n) => n + 1);
      }, 1200);
      return;
    }
    setStreamFailed(true);
  };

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

  const trackedKeys = status.trackedKeys ?? [];
  const { whiteTracked, blackTracked } = useMemo(() => {
    const whites: TrackedKeyPolygon[] = [];
    const blacks: TrackedKeyPolygon[] = [];
    for (const k of trackedKeys) {
      if (k.isBlack) blacks.push(k);
      else whites.push(k);
    }
    return { whiteTracked: whites, blackTracked: blacks };
  }, [trackedKeys]);

  if (!open) return null;

  const hasLiveMjpeg = Boolean(status.videoUrl) && !status.simulated && !streamFailed;
  const waitingSet = new Set(waitingMidis);
  const totalKeys = status.totalKeys ?? 25;
  const keysLocked = status.keysLocked ?? trackedKeys.length;
  const isBent = Boolean(status.isBent);
  const bendMaxPx = status.bendMaxPx ?? 0;
  const bendSim: PaperBendSim = status.bendSim ?? 'none';
  const sourceMode = status.sourceMode ?? (status.simulated ? 'sim' : 'camera');

  const isRecording = Boolean(status.recording);
  const recDurationSec = status.recordingDurationSec ?? 0;
  const savedDir =
    !isRecording && status.lastRecordingDir && dismissedSavedDir !== status.lastRecordingDir
      ? status.lastRecordingDir
      : null;

  const currentAspect = hasLiveMjpeg ? streamAspect : 16 / 9;
  const viewportAspectStyle: React.CSSProperties = {
    aspectRatio: `${currentAspect}`,
  };

  return (
    <section
      className={`pointer-events-auto absolute right-2 top-2 z-30 flex max-h-[calc(100%-16px)] flex-col overflow-hidden rounded-2xl border border-white/15 bg-[#0a101f]/94 shadow-[0_18px_50px_rgba(0,0,0,0.72)] backdrop-blur-xl transition-[width] duration-200 sm:right-3 sm:top-3 sm:max-h-[calc(100%-24px)] ${
        expanded ? 'w-[min(520px,calc(100vw-1rem))]' : 'w-[252px] sm:w-[320px]'
      }`}
      aria-label="Paper Piano A4 Vision HUD"
    >
      {/* Slim Header */}
      <div className="flex shrink-0 items-center justify-between border-b border-white/10 px-3 py-2">
        <div className="flex min-w-0 items-center gap-2">
          <div className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-emerald-500/15 ring-1 ring-emerald-400/35">
            <Cpu className="h-3 w-3 text-emerald-300" />
          </div>
          <span className="truncate text-xs font-semibold tracking-tight text-white">
            Paper Piano A4
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="flex h-6 w-6 items-center justify-center rounded-lg text-slate-400 transition hover:bg-white/10 hover:text-white"
            title={expanded ? 'Compact HUD (320px)' : 'Expand Inspector (520px)'}
            aria-label={expanded ? 'Compact HUD' : 'Expand HUD'}
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>
          <button
            type="button"
            onClick={onClose}
            className="flex h-6 w-6 items-center justify-center rounded-lg text-slate-400 transition hover:bg-white/10 hover:text-white"
            aria-label="Collapse Paper Piano HUD"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Clean Single-Row / Wrapping Status Strip */}
      <div className="flex shrink-0 flex-wrap items-center gap-1.5 border-b border-white/8 bg-white/[0.02] px-3 py-1.5 font-mono text-[9.5px]">
        <span
          className={`inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 font-bold tracking-wider ring-1 ${stateBadgeStyle(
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

        <span
          className={`rounded-md px-1.5 py-0.5 font-semibold ring-1 ${
            keysLocked >= totalKeys && totalKeys > 0
              ? 'bg-emerald-500/15 text-emerald-300 ring-emerald-400/35'
              : keysLocked > 0
                ? 'bg-amber-500/15 text-amber-200 ring-amber-400/35'
                : 'bg-white/[0.05] text-slate-400 ring-white/10'
          }`}
          title="Individually locked piano keys"
        >
          {keysLocked}/{totalKeys}
        </span>

        <span
          className={`rounded-md px-1.5 py-0.5 font-semibold ring-1 ${
            isBent
              ? 'bg-amber-500/20 text-amber-300 ring-amber-400/45'
              : 'bg-emerald-500/12 text-emerald-300 ring-emerald-400/30'
          }`}
          title={
            isBent
              ? `Bent paper detected (RMS ${(status.bendRmsPx ?? 0).toFixed(1)}px, Max ${bendMaxPx.toFixed(1)}px)`
              : 'Flat planar sheet'
          }
        >
          {isBent ? `BENT ${bendMaxPx.toFixed(1)}px` : 'FLAT'}
        </span>

        {status.shadowModelLoaded && (
          <span
            className="inline-flex items-center gap-1 rounded-md bg-violet-500/20 px-1.5 py-0.5 font-semibold text-violet-200 ring-1 ring-violet-400/45"
            title={`${status.shadowModel || 'BentContactShadowNet'} · ${(status.shadowLatencyMs ?? 0).toFixed(2)} ms/finger`}
          >
            <span className="h-1.5 w-1.5 rounded-full bg-violet-300" />
            ShadowNet
          </span>
        )}

        <span className="ml-auto rounded-md bg-white/[0.05] px-1.5 py-0.5 text-slate-300 ring-1 ring-white/10">
          {status.fps} FPS
        </span>
      </div>

      {/* Scrollable Inner Body (protects tight viewports when Controls drawer opens) */}
      <div className="min-h-0 flex-1 overflow-y-auto">
        {/* Live 16:9 Video / Simulator Viewport + Exact 1:1 25-Key Polygon Overlay */}
        <div className="p-2">
          <div
            style={viewportAspectStyle}
            className="relative w-full overflow-hidden rounded-xl border border-white/12 bg-[#060a14]"
          >
            {/* Layer 1: Live MJPEG stream from Python backend OR optional Browser Webcam */}
            {hasLiveMjpeg && status.videoUrl ? (
              <img
                key={streamNonce}
                src={buildStreamSrc(status.videoUrl, streamNonce)}
                alt="Live Paper Piano Camera Feed"
                onLoad={(e) => {
                  const img = e.currentTarget;
                  if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                    setStreamAspect(img.naturalWidth / img.naturalHeight);
                  }
                  retryCountRef.current = 0;
                  setStreamFailed(false);
                  setStreamLoaded(true);
                }}
                onError={handleStreamError}
                className={`absolute inset-0 h-full w-full object-fill ${
                  status.darkModeBoost ? 'brightness-135 contrast-115' : ''
                }`}
              />
            ) : webcamOn ? (
              <video
                ref={videoRef}
                muted
                playsInline
                className={`absolute inset-0 h-full w-full object-cover opacity-65 ${
                  status.darkModeBoost ? 'brightness-140 contrast-120' : ''
                }`}
              />
            ) : null}

            {/* Connecting / Retry Stream Overlay when WS is connected but MJPEG hasn't loaded yet */}
            {isWsConnected && (!hasLiveMjpeg || !streamLoaded) && (
              <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 bg-[#060a14]/75 backdrop-blur-xs">
                <span className="font-mono text-[10.5px] text-slate-300">
                  {streamFailed ? 'Camera stream interrupted' : 'Camera connecting…'}
                </span>
                {streamFailed && (
                  <button
                    type="button"
                    onClick={handleRetryStream}
                    className="inline-flex items-center gap-1 rounded-lg bg-sky-500/25 px-2.5 py-1 text-[10px] font-semibold text-sky-200 ring-1 ring-sky-400/45 transition hover:bg-sky-500/35"
                  >
                    <RefreshCw className="h-3 w-3" />
                    <span>Retry stream</span>
                  </button>
                )}
              </div>
            )}

            {/* Layer 2: Exact 1:1 Individual 25-Key Polygon SVG Overlay */}
            <svg
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
              className="pointer-events-none absolute inset-0 z-10 h-full w-full"
              role="img"
              aria-label="Individual 25-key bent-paper polygon overlay"
            >
              {/* Simulator A4 sheet backdrop & 4 corner fiducials when not streaming real MJPEG */}
              {!hasLiveMjpeg && (
                <g>
                  <rect
                    x={12}
                    y={12}
                    width={976}
                    height={976}
                    rx={16}
                    fill={webcamOn ? 'rgba(6, 10, 20, 0.35)' : 'rgba(13, 20, 38, 0.92)'}
                    stroke={
                      status.state === 'LOCKED'
                        ? isBent
                          ? 'rgba(251, 191, 36, 0.55)'
                          : 'rgba(52, 211, 153, 0.5)'
                        : 'rgba(148, 163, 184, 0.24)'
                    }
                    strokeWidth={3}
                  />

                  <rect
                    x={SIM_CORNERS[0].x}
                    y={SIM_CORNERS[0].y}
                    width={SIM_CORNERS[1].x - SIM_CORNERS[0].x}
                    height={SIM_CORNERS[2].y - SIM_CORNERS[0].y}
                    fill="none"
                    stroke={
                      status.state === 'LOCKED'
                        ? 'rgba(56, 189, 248, 0.25)'
                        : 'rgba(148, 163, 184, 0.14)'
                    }
                    strokeDasharray="10 10"
                    strokeWidth={2}
                  />

                  {SIM_CORNERS.map((dot, idx) => {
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
                          <ellipse
                            cx={dot.x}
                            cy={dot.y}
                            rx={22 / currentAspect}
                            ry={22}
                            fill="none"
                            stroke={fill}
                            strokeOpacity={0.4}
                            strokeWidth={3}
                          />
                        )}
                        <ellipse
                          cx={dot.x}
                          cy={dot.y}
                          rx={12 / currentAspect}
                          ry={12}
                          fill={fill}
                        />
                      </g>
                    );
                  })}
                </g>
              )}

              {/* 15 Individual White Key Polygons */}
              {whiteTracked.map((k) => {
                const active = activeKeys[k.midi];
                const isWaiting = waitingSet.has(k.midi);
                const pts = quadToPointsAttr(k.quadNorm);
                const widthVb = quadWidthViewBox(k.quadNorm);
                const showLabel = keysLocked > 0 && widthVb >= 26;
                const [lx, ly] = quadLabelPoint(k);
                const fontSize = Math.max(11, Math.min(expanded ? 17 : 18, widthVb * 0.44));

                let fill = hasLiveMjpeg ? 'rgba(224, 242, 254, 0.14)' : 'rgba(241, 245, 249, 0.18)';
                let stroke = 'rgba(125, 211, 252, 0.78)';
                let strokeWidth = expanded ? 2 : 2.4;
                let dash: string | undefined;

                if (active) {
                  fill =
                    active.hand === 'left'
                      ? 'rgba(56, 189, 248, 0.68)'
                      : 'rgba(52, 211, 153, 0.68)';
                  stroke = active.hand === 'left' ? '#e0f2fe' : '#d1fae5';
                  strokeWidth = 3.2;
                } else if (isWaiting) {
                  fill = 'rgba(251, 191, 36, 0.34)';
                  stroke = '#fbbf24';
                  strokeWidth = 3;
                } else if (k.occluded) {
                  fill = 'rgba(245, 158, 11, 0.16)';
                  stroke = '#f59e0b';
                  dash = '10 7';
                }

                return (
                  <g key={k.midi}>
                    <polygon
                      points={pts}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={strokeWidth}
                      strokeLinejoin="round"
                      strokeDasharray={dash}
                    />
                    {showLabel && (
                      <text
                        x={lx}
                        y={ly}
                        textAnchor="middle"
                        dominantBaseline="central"
                        fill={active ? '#020617' : isWaiting ? '#fef3c7' : '#e2e8f0'}
                        stroke={active ? 'none' : 'rgba(6, 10, 20, 0.88)'}
                        strokeWidth={active ? 0 : 3}
                        paintOrder="stroke"
                        fontSize={fontSize}
                        fontWeight={700}
                        fontFamily="ui-monospace, SFMono-Regular, monospace"
                      >
                        {k.noteName}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* 10 Individual Black Key Polygons (rendered above white keys) */}
              {blackTracked.map((k) => {
                const active = activeKeys[k.midi];
                const isWaiting = waitingSet.has(k.midi);
                const pts = quadToPointsAttr(k.quadNorm);
                const widthVb = quadWidthViewBox(k.quadNorm);
                const showLabel = keysLocked > 0 && widthVb >= 26;
                const [lx, ly] = quadLabelPoint(k);
                const fontSize = Math.max(10, Math.min(expanded ? 13 : 14, widthVb * 0.46));

                let fill = hasLiveMjpeg ? 'rgba(30, 27, 75, 0.56)' : 'rgba(15, 23, 42, 0.88)';
                let stroke = 'rgba(167, 139, 250, 0.9)';
                let strokeWidth = expanded ? 2 : 2.4;
                let dash: string | undefined;

                if (active) {
                  fill =
                    active.hand === 'left'
                      ? 'rgba(14, 165, 233, 0.82)'
                      : 'rgba(16, 185, 129, 0.82)';
                  stroke = '#ffffff';
                  strokeWidth = 3.2;
                } else if (isWaiting) {
                  fill = 'rgba(217, 119, 6, 0.72)';
                  stroke = '#fde68a';
                  strokeWidth = 3;
                } else if (k.occluded) {
                  fill = 'rgba(120, 53, 15, 0.55)';
                  stroke = '#f59e0b';
                  dash = '8 6';
                }

                return (
                  <g key={k.midi}>
                    <polygon
                      points={pts}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={strokeWidth}
                      strokeLinejoin="round"
                      strokeDasharray={dash}
                    />
                    {showLabel && (
                      <text
                        x={lx}
                        y={ly}
                        textAnchor="middle"
                        dominantBaseline="central"
                        fill={active ? '#ffffff' : '#ddd6fe'}
                        stroke="rgba(6, 10, 20, 0.9)"
                        strokeWidth={2.5}
                        paintOrder="stroke"
                        fontSize={fontSize}
                        fontWeight={700}
                        fontFamily="ui-monospace, SFMono-Regular, monospace"
                      >
                        {k.noteName.replace(/\d+$/, '')}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Live / Simulated Fingertip Contact Dots + Contact-Shadow Ring/Intensity Meter */}
              {status.activeFingers.map((finger) => {
                const fx =
                  typeof finger.xNorm === 'number'
                    ? finger.xNorm * 1000
                    : ((16 + finger.u * A4_CANVAS_W_MM) / 297) * 1000;
                const fy =
                  typeof finger.yNorm === 'number'
                    ? finger.yNorm * 1000
                    : ((16 + finger.v * A4_CANVAS_H_MM) / 210) * 1000;

                const shadowProb =
                  typeof finger.shadowProb === 'number'
                    ? Math.max(0, Math.min(1, finger.shadowProb))
                    : null;
                const shadowIntensity =
                  typeof finger.shadowIntensity === 'number'
                    ? Math.max(0, Math.min(1, finger.shadowIntensity))
                    : shadowProb;

                const outerRy = finger.pressed ? 24 : 17;
                const innerRy = 8.5;
                const shadowRy = outerRy + 10 + (shadowIntensity ?? 0) * 10;
                const meterRy = outerRy + 6;
                const meterRx = meterRy / currentAspect;
                const hApprox = Math.pow(meterRx - meterRy, 2) / Math.pow(meterRx + meterRy, 2);
                const meterCirc =
                  Math.PI *
                  (meterRx + meterRy) *
                  (1 + (3 * hApprox) / (10 + Math.sqrt(4 - 3 * hApprox)));
                const meterFill = shadowProb !== null ? Math.max(0.06, shadowProb) * meterCirc : 0;
                const ringColor =
                  shadowProb !== null && shadowProb >= 0.5
                    ? '#34d399'
                    : shadowProb !== null && shadowProb >= 0.25
                      ? '#c084fc'
                      : '#38bdf8';

                return (
                  <g key={finger.id}>
                    {shadowIntensity !== null && shadowIntensity > 0.05 && (
                      <ellipse
                        cx={fx}
                        cy={fy}
                        rx={shadowRy / currentAspect}
                        ry={shadowRy}
                        fill={
                          finger.pressed
                            ? `rgba(16, 185, 129, ${(0.12 + shadowIntensity * 0.22).toFixed(2)})`
                            : `rgba(167, 139, 250, ${(0.1 + shadowIntensity * 0.2).toFixed(2)})`
                        }
                      />
                    )}

                    {shadowProb !== null && (
                      <>
                        <ellipse
                          cx={fx}
                          cy={fy}
                          rx={meterRx}
                          ry={meterRy}
                          fill="none"
                          stroke="rgba(148, 163, 184, 0.28)"
                          strokeWidth={2.4}
                        />
                        <ellipse
                          cx={fx}
                          cy={fy}
                          rx={meterRx}
                          ry={meterRy}
                          fill="none"
                          stroke={ringColor}
                          strokeWidth={3.2}
                          strokeLinecap="round"
                          strokeDasharray={`${meterFill.toFixed(1)} ${meterCirc.toFixed(1)}`}
                        />
                      </>
                    )}

                    <ellipse
                      cx={fx}
                      cy={fy}
                      rx={outerRy / currentAspect}
                      ry={outerRy}
                      fill={finger.pressed ? 'rgba(52, 211, 153, 0.34)' : 'rgba(56, 189, 248, 0.24)'}
                      stroke={finger.pressed ? '#6ee7b7' : '#38bdf8'}
                      strokeWidth={3}
                    />
                    <ellipse
                      cx={fx}
                      cy={fy}
                      rx={innerRy / currentAspect}
                      ry={innerRy}
                      fill={finger.pressed ? '#34d399' : '#38bdf8'}
                    />

                    {expanded && shadowProb !== null && (
                      <text
                        x={fx}
                        y={fy - shadowRy - 8}
                        textAnchor="middle"
                        fill={ringColor}
                        stroke="rgba(6, 10, 20, 0.9)"
                        strokeWidth={3}
                        paintOrder="stroke"
                        fontSize={17}
                        fontWeight={700}
                        fontFamily="ui-monospace, SFMono-Regular, monospace"
                      >
                        {Math.round(shadowProb * 100)}%
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>

            {/* Minimal Top-Left Live / Warp Pill inside Video */}
            <div className="pointer-events-none absolute left-2 top-2 z-20 flex items-center gap-1.5">
              {hasLiveMjpeg && (
                <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/85 px-2 py-0.5 font-mono text-[9px] font-bold uppercase tracking-wider text-white shadow">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-white" />
                  LIVE · {sourceMode === 'video' ? 'Demo' : 'Live Cam'}
                </span>
              )}
              {bendSim !== 'none' && (
                <span className="rounded-full bg-amber-500/85 px-2 py-0.5 font-mono text-[9px] font-bold uppercase tracking-wider text-slate-950 shadow">
                  WARP: {bendSim}
                </span>
              )}
            </div>

            {/* Pulsing REC Timer Pill (Top-Right of Video, opposite LIVE, zero overlap) */}
            {isRecording && (
              <div className="pointer-events-none absolute right-2 top-2 z-20 inline-flex items-center gap-1.5 rounded-full bg-rose-600/92 px-2 py-0.5 font-mono text-[9.5px] font-bold tracking-wider text-white ring-1 ring-rose-300/60 shadow-[0_0_14px_rgba(244,63,94,0.65)]">
                <span className="h-1.5 w-1.5 animate-ping rounded-full bg-white" />
                <span>REC {formatRecDuration(recDurationSec)}</span>
              </div>
            )}
          </div>

          {webcamError && (
            <div className="mt-1.5 rounded-lg bg-amber-500/12 px-2.5 py-1 text-[10px] text-amber-200 ring-1 ring-amber-400/25">
              {webcamError}
            </div>
          )}

          {/* Compact 1-line confirmation bar when a recording completes */}
          {savedDir && (
            <div className="mt-1.5 flex items-center justify-between gap-2 rounded-lg bg-emerald-500/14 px-2.5 py-1 text-[10px] text-emerald-200 ring-1 ring-emerald-400/30">
              <span className="flex min-w-0 items-center gap-1.5">
                <CheckCircle2 className="h-3 w-3 shrink-0 text-emerald-400" />
                <span className="truncate font-mono" title={`Saved ${savedDir}`}>
                  Saved {savedDir}
                </span>
              </span>
              <button
                type="button"
                onClick={() => setDismissedSavedDir(savedDir)}
                className="shrink-0 text-emerald-300/70 transition hover:text-white"
                aria-label="Dismiss saved recording notice"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          )}
        </div>

        {/* ONE Compact Bottom Action Bar: Rec + Stop + Controls + Connect/Disconnect */}
        <div className="flex items-center justify-between gap-1 border-t border-white/10 bg-[#080d19]/92 px-2 py-1.5 sm:gap-1.5 sm:px-2.5 sm:py-2">
          <div className="flex min-w-0 items-center gap-1 sm:gap-1.5">
            {isWsConnected ? (
              <>
                <button
                  type="button"
                  disabled={isRecording}
                  onClick={() => {
                    setDismissedSavedDir(null);
                    onSendCommand('start_recording');
                  }}
                  className={`flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg px-2 py-1 text-[10px] font-semibold transition sm:px-2.5 sm:text-[10.5px] ${
                    isRecording
                      ? 'bg-rose-500/25 text-rose-200 ring-1 ring-rose-400/55 shadow-[0_0_12px_rgba(244,63,94,0.3)]'
                      : 'bg-rose-500/18 text-rose-200 ring-1 ring-rose-400/45 hover:bg-rose-500/30 hover:text-white'
                  }`}
                  title="Start recording raw_cam.mp4, overlay_cam.mp4 & events.jsonl"
                  aria-label="Record camera session"
                >
                  <Circle
                    className={`h-2.5 w-2.5 fill-rose-500 text-rose-400 ${
                      isRecording ? 'animate-pulse' : ''
                    }`}
                  />
                  <span>{isRecording ? formatRecDuration(recDurationSec) : 'Rec'}</span>
                </button>

                <button
                  type="button"
                  disabled={!isRecording}
                  onClick={() => onSendCommand('stop_recording')}
                  className={`flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg px-2 py-1 text-[10px] font-semibold transition sm:px-2.5 sm:text-[10.5px] ${
                    isRecording
                      ? 'bg-rose-600 text-white ring-1 ring-rose-300/70 shadow-[0_0_14px_rgba(244,63,94,0.5)] hover:bg-rose-500'
                      : 'bg-white/[0.04] text-slate-500 ring-1 ring-white/10 cursor-not-allowed'
                  }`}
                  title="Stop active camera recording"
                  aria-label="Stop recording"
                >
                  <Square className="h-2.5 w-2.5 fill-current" />
                  <span>Stop</span>
                </button>
              </>
            ) : (
              <button
                type="button"
                onClick={() => onConnect(urlInput)}
                className="flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg bg-sky-500/20 px-2 py-1 text-[10px] font-semibold text-sky-200 ring-1 ring-sky-400/40 transition hover:bg-sky-500/30 sm:px-2.5 sm:text-[10.5px]"
                title={`Connect to ${urlInput}`}
              >
                <Wifi className="h-3 w-3" />
                <span>Connect</span>
              </button>
            )}
          </div>

          {/* Right cluster: Collapsible Controls Drawer Toggle + Disconnect Icon */}
          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              onClick={() => setControlsOpen((v) => !v)}
              className={`flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg border px-1.5 py-1 text-[10px] font-semibold transition sm:px-2 sm:text-[10.5px] ${
                controlsOpen
                  ? 'border-sky-400/45 bg-sky-500/15 text-sky-200'
                  : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10 hover:text-white'
              }`}
              aria-expanded={controlsOpen}
            >
              <SlidersHorizontal className="h-3 w-3" />
              <span>Controls</span>
              {controlsOpen ? (
                <ChevronUp className="h-3 w-3" />
              ) : (
                <ChevronDown className="h-3 w-3" />
              )}
            </button>

            {isWsConnected && (
              <button
                type="button"
                onClick={onDisconnect}
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg border border-white/10 bg-white/[0.04] text-slate-400 transition hover:border-rose-400/40 hover:bg-rose-500/15 hover:text-rose-200"
                title="Disconnect Python vision backend"
                aria-label="Disconnect backend"
              >
                <WifiOff className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>

        {/* Collapsible Secondary Dev Controls Drawer (hidden by default for clean filming) */}
        {controlsOpen && (
          <div className="space-y-2.5 border-t border-white/10 bg-[#070b15]/96 px-3 py-2.5">
            {/* Source Switcher when WS Connected */}
            {isWsConnected && (
              <div className="flex items-center justify-between gap-2">
                <span className="flex shrink-0 items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  <Video className="h-3 w-3 text-sky-400" />
                  Source
                </span>
                <div className="grid grid-cols-2 gap-1 rounded-lg border border-white/10 bg-white/[0.03] p-0.5">
                  <button
                    type="button"
                    onClick={() => onSendCommand('set_source', 'camera')}
                    className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[10px] font-semibold transition ${
                      sourceMode === 'camera'
                        ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/45'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Live Cam
                  </button>
                  <button
                    type="button"
                    onClick={() => onSendCommand('set_source', 'recording')}
                    className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[10px] font-semibold transition ${
                      sourceMode === 'video'
                        ? 'bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-400/45'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Demo Video
                  </button>
                </div>
              </div>
            )}
            {/* Bend Deformation Test Controls */}
            <div className="flex items-center justify-between gap-2">
              <span className="shrink-0 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Bend Test
              </span>
              <div className="grid flex-1 grid-cols-4 gap-1 rounded-lg border border-white/10 bg-white/[0.03] p-0.5">
                {BEND_OPTIONS.map((opt) => {
                  const active = bendSim === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => onSendCommand('set_bend_sim', opt.id)}
                      className={`rounded-md py-1 text-[10px] font-semibold transition ${
                        active
                          ? opt.id === 'none'
                            ? 'bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-400/45'
                            : 'bg-amber-500/25 text-amber-200 ring-1 ring-amber-400/50'
                          : 'text-slate-400 hover:bg-white/5 hover:text-slate-200'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Action Row: Reset / Sim / Browser Cam / Dark Boost */}
            <div className="grid grid-cols-4 gap-1.5">
              <button
                type="button"
                onClick={() => onSendCommand('reset_keys')}
                className="flex items-center justify-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2 py-1.5 text-[10px] font-semibold text-slate-300 transition hover:bg-white/10 hover:text-white"
                title="Reset individual key tracker polygons"
              >
                <RefreshCw className="h-3 w-3 text-sky-300" />
                <span>Reset</span>
              </button>

              <button
                type="button"
                onClick={() => onToggleSimulated(!status.simulated)}
                className={`flex items-center justify-center gap-1 rounded-lg border px-2 py-1.5 text-[10px] font-semibold transition ${
                  status.simulated
                    ? 'border-emerald-400/50 bg-emerald-500/20 text-emerald-200'
                    : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
                title="Toggle Demo Paper-Cam Simulator"
              >
                <Sparkles className="h-3 w-3" />
                <span>Sim</span>
              </button>

              <button
                type="button"
                onClick={() => void toggleWebcam()}
                className={`flex items-center justify-center gap-1 rounded-lg border px-2 py-1.5 text-[10px] font-semibold transition ${
                  webcamOn
                    ? 'border-sky-400/50 bg-sky-500/20 text-sky-200'
                    : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
                title="Toggle local browser webcam preview"
              >
                {webcamOn ? <CameraOff className="h-3 w-3" /> : <Camera className="h-3 w-3" />}
                <span>Cam</span>
              </button>

              <button
                type="button"
                onClick={() => onSendCommand('set_dark_boost', !status.darkModeBoost)}
                className={`flex items-center justify-center gap-1 rounded-lg border px-2 py-1.5 text-[10px] font-semibold transition ${
                  status.darkModeBoost
                    ? 'border-sky-400/50 bg-sky-500/20 text-sky-200'
                    : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
                title="Toggle low-light dark-room boost"
              >
                <Moon className="h-3 w-3" />
                <span>Dark</span>
              </button>
            </div>

            {/* WebSocket URL Input */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (isWsConnected) {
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
                className={`flex shrink-0 items-center gap-1 rounded-lg px-2.5 py-1.5 text-[10.5px] font-semibold transition ${
                  isWsConnected
                    ? 'bg-rose-500/20 text-rose-200 ring-1 ring-rose-400/40 hover:bg-rose-500/30'
                    : 'bg-sky-500/20 text-sky-200 ring-1 ring-sky-400/40 hover:bg-sky-500/30'
                }`}
              >
                {isWsConnected ? 'Unlink' : 'Link'}
              </button>
            </form>
          </div>
        )}
      </div>
    </section>
  );
};
