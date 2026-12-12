/**
 * Lightweight 60fps Canvas particle & strike-ring system for the Synthesia stage.
 * Designed for low allocation pressure and crisp additive concert-stage glow.
 */

export type ParticleKind = 'spark' | 'ember' | 'star';

export interface StageParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  life: number;
  maxLife: number;
  color: string;
  glowColor: string;
  kind: ParticleKind;
  swayPhase: number;
  swaySpeed: number;
  swayAmp: number;
}

export interface StrikeRing {
  x: number;
  y: number;
  width: number;
  radius: number;
  maxRadius: number;
  life: number;
  maxLife: number;
  color: string;
}

const MAX_PARTICLES = 280;
const MAX_RINGS = 36;

export class StageParticleSystem {
  private particles: StageParticle[] = [];
  private rings: StrikeRing[] = [];
  private sustainAccum = 0;

  /** Emit a lively burst of sparks/embers and a horizontal strike bloom on note hit. */
  emitHit(
    x: number,
    y: number,
    width: number,
    color: string,
    glowColor: string,
    intensity = 1,
  ): void {
    const clampedIntensity = Math.max(0.4, Math.min(1.8, intensity));
    const count = Math.round(9 + clampedIntensity * 7);

    for (let i = 0; i < count; i++) {
      if (this.particles.length >= MAX_PARTICLES) {
        this.particles.shift();
      }
      const spreadX = (Math.random() - 0.5) * Math.max(12, width * 0.92);
      const isSpark = Math.random() < 0.58;
      const speedY = isSpark
        ? -(65 + Math.random() * 145) * clampedIntensity
        : -(28 + Math.random() * 68) * clampedIntensity;
      const speedX = (Math.random() - 0.5) * (isSpark ? 72 : 30);
      const maxLife = isSpark
        ? 0.36 + Math.random() * 0.38
        : 0.65 + Math.random() * 0.65;

      this.particles.push({
        x: x + spreadX,
        y: y - Math.random() * 4,
        vx: speedX,
        vy: speedY,
        size: isSpark ? 1.4 + Math.random() * 2.1 : 2.2 + Math.random() * 3.0,
        life: maxLife,
        maxLife,
        color,
        glowColor,
        kind: isSpark ? 'spark' : 'ember',
        swayPhase: Math.random() * Math.PI * 2,
        swaySpeed: 2.5 + Math.random() * 3.5,
        swayAmp: isSpark ? 8 : 18,
      });
    }

    if (this.rings.length >= MAX_RINGS) {
      this.rings.shift();
    }
    this.rings.push({
      x,
      y,
      width: Math.max(16, width),
      radius: Math.max(8, width * 0.35),
      maxRadius: Math.max(32, width * 1.35) * clampedIntensity,
      life: 0.34,
      maxLife: 0.34,
      color: glowColor,
    });
  }

  /** Emit gentle atmospheric floating embers while a key is held down. */
  emitSustain(
    x: number,
    y: number,
    width: number,
    color: string,
    glowColor: string,
    dt: number,
  ): void {
    this.sustainAccum += dt * 19;
    const emitCount = Math.floor(this.sustainAccum);
    if (emitCount <= 0) return;
    this.sustainAccum -= emitCount;

    const capped = Math.min(emitCount, 2);
    for (let i = 0; i < capped; i++) {
      if (this.particles.length >= MAX_PARTICLES) {
        this.particles.shift();
      }
      const spreadX = (Math.random() - 0.5) * Math.max(10, width * 0.85);
      const maxLife = 0.55 + Math.random() * 0.55;
      this.particles.push({
        x: x + spreadX,
        y: y - 2 - Math.random() * 6,
        vx: (Math.random() - 0.5) * 18,
        vy: -(32 + Math.random() * 54),
        size: 1.5 + Math.random() * 2.0,
        life: maxLife,
        maxLife,
        color,
        glowColor,
        kind: 'ember',
        swayPhase: Math.random() * Math.PI * 2,
        swaySpeed: 2.2 + Math.random() * 2.6,
        swayAmp: 14,
      });
    }
  }

  /** Emit celebratory rhythm grading burst above the struck key. */
  emitFeedbackBurst(
    x: number,
    y: number,
    kind: 'perfect' | 'good' | 'miss',
  ): void {
    if (kind === 'miss') {
      for (let i = 0; i < 6; i++) {
        if (this.particles.length >= MAX_PARTICLES) this.particles.shift();
        const maxLife = 0.32 + Math.random() * 0.2;
        this.particles.push({
          x: x + (Math.random() - 0.5) * 20,
          y: y - 4,
          vx: (Math.random() - 0.5) * 44,
          vy: -(18 + Math.random() * 34),
          size: 1.8 + Math.random() * 1.4,
          life: maxLife,
          maxLife,
          color: '#fb7185',
          glowColor: '#f43f5e',
          kind: 'ember',
          swayPhase: 0,
          swaySpeed: 1,
          swayAmp: 4,
        });
      }
      return;
    }

    const isPerfect = kind === 'perfect';
    const color = isPerfect ? '#fef08a' : '#7dd3fc';
    const glowColor = isPerfect ? '#34d399' : '#38bdf8';
    const count = isPerfect ? 14 : 8;

    for (let i = 0; i < count; i++) {
      if (this.particles.length >= MAX_PARTICLES) this.particles.shift();
      const angle = -Math.PI * (0.12 + Math.random() * 0.76);
      const speed = (isPerfect ? 95 : 65) + Math.random() * 85;
      const maxLife = 0.42 + Math.random() * 0.35;
      this.particles.push({
        x,
        y: y - 4,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        size: isPerfect ? 2.1 + Math.random() * 1.8 : 1.7 + Math.random() * 1.3,
        life: maxLife,
        maxLife,
        color,
        glowColor,
        kind: isPerfect ? 'star' : 'spark',
        swayPhase: Math.random() * Math.PI * 2,
        swaySpeed: 3.0,
        swayAmp: 6,
      });
    }
  }

  update(dt: number): void {
    const safeDt = Math.min(0.05, Math.max(0, dt));
    if (safeDt <= 0) return;

    let writeIdx = 0;
    for (let i = 0; i < this.particles.length; i++) {
      const p = this.particles[i];
      p.life -= safeDt;
      if (p.life <= 0) continue;

      p.swayPhase += p.swaySpeed * safeDt;
      const drag = p.kind === 'spark' ? 0.96 : 0.985;
      p.vx *= Math.pow(drag, safeDt * 60);
      p.vy *= Math.pow(0.988, safeDt * 60);

      // Slight upward buoyancy for embers, gentle gravity for fast sparks
      if (p.kind === 'ember') {
        p.vy -= 12 * safeDt;
      } else {
        p.vy += 45 * safeDt;
      }

      p.x += (p.vx + Math.sin(p.swayPhase) * p.swayAmp) * safeDt;
      p.y += p.vy * safeDt;

      this.particles[writeIdx++] = p;
    }
    this.particles.length = writeIdx;

    let ringWrite = 0;
    for (let i = 0; i < this.rings.length; i++) {
      const r = this.rings[i];
      r.life -= safeDt;
      if (r.life <= 0) continue;
      const progress = 1 - r.life / r.maxLife;
      r.radius = r.width * 0.35 + (r.maxRadius - r.width * 0.35) * (1 - Math.pow(1 - progress, 3));
      this.rings[ringWrite++] = r;
    }
    this.rings.length = ringWrite;
  }

  render(ctx: CanvasRenderingContext2D): void {
    if (this.particles.length === 0 && this.rings.length === 0) return;

    ctx.save();
    ctx.globalCompositeOperation = 'lighter';

    // Strike bloom rings along the hit line
    for (let i = 0; i < this.rings.length; i++) {
      const r = this.rings[i];
      const alpha = Math.max(0, r.life / r.maxLife);
      const grad = ctx.createRadialGradient(r.x, r.y, 1, r.x, r.y, r.radius);
      grad.addColorStop(0, `rgba(255, 255, 255, ${(alpha * 0.55).toFixed(3)})`);
      grad.addColorStop(0.35, hexToRgba(r.color, alpha * 0.42));
      grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.ellipse(r.x, r.y, r.radius, r.radius * 0.42, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    // Sparks, glowing embers, and stars
    for (let i = 0; i < this.particles.length; i++) {
      const p = this.particles[i];
      const t = Math.max(0, p.life / p.maxLife);
      const alpha = t * t; // smooth quadratic fade

      if (p.kind === 'ember') {
        const radius = p.size * (0.65 + 0.55 * t);
        const grad = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, radius * 2.6);
        grad.addColorStop(0, hexToRgba(p.color, alpha * 0.9));
        grad.addColorStop(0.45, hexToRgba(p.glowColor, alpha * 0.45));
        grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(p.x, p.y, radius * 2.6, 0, Math.PI * 2);
        ctx.fill();
      } else if (p.kind === 'star') {
        const len = p.size * (1.2 + t * 1.4);
        ctx.strokeStyle = hexToRgba(p.color, alpha * 0.95);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(p.x - len, p.y);
        ctx.lineTo(p.x + len, p.y);
        ctx.moveTo(p.x, p.y - len);
        ctx.lineTo(p.x, p.y + len);
        ctx.stroke();

        ctx.fillStyle = `rgba(255, 255, 255, ${(alpha * 0.95).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size * 0.55, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Spark streak
        const tailX = p.x - p.vx * 0.028;
        const tailY = p.y - p.vy * 0.028;
        ctx.strokeStyle = hexToRgba(p.color, alpha * 0.9);
        ctx.lineWidth = Math.max(1, p.size * 0.72);
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(tailX, tailY);
        ctx.lineTo(p.x, p.y);
        ctx.stroke();

        ctx.fillStyle = `rgba(255, 255, 255, ${(alpha * 0.85).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size * 0.45, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.restore();
  }

  clear(): void {
    this.particles.length = 0;
    this.rings.length = 0;
    this.sustainAccum = 0;
  }
}

function hexToRgba(hex: string, alpha: number): string {
  const clamped = Math.max(0, Math.min(1, alpha));
  const clean = hex.replace('#', '');
  if (clean.length !== 6) {
    return `rgba(56, 189, 248, ${clamped.toFixed(3)})`;
  }
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${clamped.toFixed(3)})`;
}
