import { cameraRect, drawMirroredCamera } from './playground-camera.js';

const WIDTH = 960;
const HEIGHT = 540;
const TARGET = { x: 0.5, y: 1 };
const PALM_RADIUS = 15;
const COOLDOWN_MS = 340;
const COLORS = ['#ff51ac', '#b683ff', '#ffe66a', '#48f4df', '#ff8a62', '#fff5f7'];
const PALM_POINTS = [0, 5, 9, 13, 17];
const FINGERS = [[5, 6, 8], [9, 10, 12], [13, 14, 16], [17, 18, 20]];
const SILHOUETTE = [
  'M 0 -98',
  'C -63 -172 -194 -135 -204 -32',
  'C -219 67 -148 120 -80 120',
  'C -41 120 -17 107 0 83',
  'C 22 113 46 123 85 123',
  'C 163 122 223 57 199 -47',
  'C 175 -142 62 -163 0 -98 Z',
].join(' ');
const PALM_EDGE = Array.from({ length: 16 }, (_, i) => {
  const angle = i * Math.PI / 8;
  return [PALM_RADIUS * Math.cos(angle), PALM_RADIUS * Math.sin(angle)];
});

function openPalm(landmarks, rect) {
  if (landmarks.length !== 21 || landmarks.some(p => !Number.isFinite(p.x) || !Number.isFinite(p.y))) {
    return null;
  }
  // Pixel-aspect distances keep the same pose threshold on 4:3 and 16:9 feeds.
  const points = landmarks.map(p => ({ x: p.x * rect.width, y: p.y * rect.height }));
  const wrist = points[0];
  const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const palmSize = distance(wrist, points[9]);
  if (palmSize < 16) return null;
  const straight = FINGERS.filter(([base, knuckle, tip]) => {
    const [a, b, c] = [points[base], points[knuckle], points[tip]];
    const dot = (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y);
    return dot > 0.65 * distance(a, b) * distance(b, c)
      && distance(wrist, c) > distance(wrist, a) + 0.35 * palmSize;
  });
  if (straight.length < 3) return null;
  const x = PALM_POINTS.reduce((total, index) => total + points[index].x, 0) / PALM_POINTS.length;
  const y = PALM_POINTS.reduce((total, index) => total + points[index].y, 0) / PALM_POINTS.length;
  return { x: (rect.x + rect.width - x) / WIDTH, y: (rect.y + y) / HEIGHT };
}

export function swipeImpact(previous, current, now, contactAt) {
  const dt = (now - previous.time) / 1000;
  const dx = current.x - previous.x;
  const dy = current.y - previous.y;
  const travel = Math.hypot(dx * WIDTH, dy * HEIGHT);
  if (previous.slapped || dt <= 0 || dt > 0.32 || travel < 16 || travel > WIDTH * 0.52) return null;
  const speed = travel / WIDTH / dt;
  if (speed < 0.57) return null;

  // Sweep the full circle so a dropped detector frame cannot jump over the jelly.
  const steps = Math.ceil(travel / (PALM_RADIUS / 2));
  for (let step = 0; step <= steps; step += 1) {
    const fraction = step / steps;
    const contact = contactAt(previous.x + dx * fraction, previous.y + dy * fraction);
    if (contact) {
      return {
        ...contact,
        power: Math.min(1, 0.25 + (speed - 0.57) * 0.38),
        direction: Math.abs(dx * WIDTH) > 12 ? Math.sign(dx) : (contact.x < TARGET.x ? -1 : 1),
      };
    }
  }
  return null;
}

function star(ctx, x, y, radius, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x, y - radius);
  ctx.lineTo(x + radius * 0.24, y - radius * 0.22);
  ctx.lineTo(x + radius, y);
  ctx.lineTo(x + radius * 0.24, y + radius * 0.22);
  ctx.lineTo(x, y + radius);
  ctx.lineTo(x - radius * 0.24, y + radius * 0.22);
  ctx.lineTo(x - radius, y);
  ctx.lineTo(x - radius * 0.24, y - radius * 0.22);
  ctx.fill();
}

function drawArena(ctx, video) {
  if (drawMirroredCamera(ctx, video, WIDTH, HEIGHT)) return;

  const background = ctx.createLinearGradient(0, 0, WIDTH, HEIGHT);
  background.addColorStop(0, '#21124c');
  background.addColorStop(0.54, '#371356');
  background.addColorStop(1, '#101e40');
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, WIDTH, HEIGHT);

  const glow = ctx.createRadialGradient(WIDTH / 2, HEIGHT * 0.51, 8, WIDTH / 2, HEIGHT * 0.51, 380);
  glow.addColorStop(0, '#b91d927d');
  glow.addColorStop(0.6, '#93217e25');
  glow.addColorStop(1, '#93217e00');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, WIDTH, HEIGHT);

  ctx.fillStyle = '#e5beff28';
  for (let y = 20; y < HEIGHT; y += 26) {
    for (let x = 16; x < WIDTH; x += 26) ctx.fillRect(x, y, 1.6, 1.6);
  }
  star(ctx, 254, 136, 19, '#ffe681');
  star(ctx, 715, 306, 23, '#6af1e3');
  star(ctx, 671, 125, 12, '#f7aaff');
  star(ctx, 291, 393, 12, '#c09aff');
  star(ctx, 768, 186, 7, '#ffd2f1');
}

function transformJelly(ctx, { wobble, direction, press }) {
  ctx.translate(TARGET.x * WIDTH, TARGET.y * HEIGHT);
  ctx.translate(direction * 30 * wobble, 6 * Math.abs(wobble) + press * 7);
  ctx.rotate(direction * wobble * 0.11);
  ctx.scale(1 + 0.16 * wobble + press * 0.04, 1 - 0.21 * wobble - press * 0.055);
}

function drawJelly(ctx, silhouette, pose) {
  ctx.save();
  transformJelly(ctx, pose);
  const jelly = ctx.createLinearGradient(-120, -140, 110, 160);
  jelly.addColorStop(0, '#ffd0eb');
  jelly.addColorStop(0.26, '#ff67d4');
  jelly.addColorStop(0.63, '#f22a97');
  jelly.addColorStop(1, '#8724bc');
  ctx.fillStyle = jelly;
  ctx.strokeStyle = '#ffb6ed';
  ctx.lineWidth = 4;
  ctx.fill(silhouette);
  ctx.stroke(silhouette);

  ctx.lineCap = 'round';
  ctx.strokeStyle = '#a5259c80';
  ctx.lineWidth = 8;
  ctx.beginPath();
  ctx.moveTo(2, -66);
  ctx.bezierCurveTo(-23, -30, 26, 40, 0, 83);
  ctx.stroke();
  ctx.strokeStyle = '#ffedf2cd';
  ctx.lineWidth = 13;
  ctx.beginPath();
  ctx.moveTo(-172, -47);
  ctx.quadraticCurveTo(-155, -94, -109, -105);
  ctx.moveTo(54, -100);
  ctx.quadraticCurveTo(103, -126, 138, -91);
  ctx.stroke();
  ctx.lineWidth = 7;
  ctx.beginPath();
  ctx.moveTo(-174, -21);
  ctx.lineTo(-175, -15);
  ctx.stroke();
  ctx.restore();
}

export function createJellySlap(canvas, onScore) {
  const ctx = canvas.getContext('2d');
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const silhouette = new Path2D(SILHOUETTE);
  const pose = { wobble: 0, direction: 1, press: 0 };
  let previousHands = new Map();
  let lastHit = null;
  let particles = [];
  let count = 0;

  function contactAt(x, y, edges = []) {
    ctx.save();
    transformJelly(ctx, pose);
    // Canvas hit testing uses untransformed screen coordinates even though the
    // path follows the animated transform. Ignore the clipped part of the path.
    function contact(offsetX, offsetY) {
      const px = x * WIDTH + offsetX;
      const py = y * HEIGHT + offsetY;
      if (px < 0 || px > WIDTH || py < 0 || py > HEIGHT || !ctx.isPointInPath(silhouette, px, py)) {
        return null;
      }
      return { x: px / WIDTH, y: py / HEIGHT };
    }
    let touched = contact(0, 0);
    for (const [offsetX, offsetY] of edges) {
      if (touched) break;
      touched = contact(offsetX, offsetY);
    }
    ctx.restore();
    return touched;
  }

  function palmContact(x, y) {
    return contactAt(x, y, PALM_EDGE);
  }

  function hit(impact, now) {
    if (lastHit && now - lastHit.time < COOLDOWN_MS) return false;
    lastHit = { ...impact, time: now };
    count += 1;
    onScore(count, Math.round(impact.power * 100));
    const quantity = motion.matches ? 14 : 25 + Math.round(impact.power * 26);
    for (let i = 0; i < quantity; i += 1) {
      const angle = Math.random() * Math.PI * 2;
      const speed = (140 + Math.random() * 270) * (0.65 + impact.power * 0.6);
      particles.push({
        time: now, life: 0.5 + Math.random() * 0.47,
        x: impact.x * WIDTH, y: impact.y * HEIGHT,
        vx: Math.cos(angle) * speed + impact.direction * 95,
        vy: Math.sin(angle) * speed - 130,
        size: 4 + Math.random() * 9,
        spin: (Math.random() - 0.5) * 16,
        color: COLORS[i % COLORS.length],
      });
    }
    particles = particles.slice(-112);
    return true;
  }

  function observe(results, video, now) {
    if (!video.videoWidth || !video.videoHeight) return;
    const rect = cameraRect(video, WIDTH, HEIGHT);
    const seen = new Map();
    const hands = results.multiHandLandmarks || [];
    let strongest = null;
    for (const [index, landmarks] of hands.entries()) {
      const point = openPalm(landmarks, rect);
      const key = results.multiHandedness?.[index]?.label || (hands.length === 1 ? 'palm' : null);
      if (!point || !key) continue;
      if (seen.has(key)) {
        seen.set(key, null);
        continue;
      }
      seen.set(key, { ...point, time: now });
    }
    for (const [key, point] of seen) {
      if (!point) continue;
      const previous = previousHands.get(key);
      point.touching = Boolean(palmContact(point.x, point.y));
      point.slapped = point.touching && Boolean(previous?.slapped);
      const impact = previous && swipeImpact(previous, point, now, palmContact);
      if (impact && (!strongest || impact.power > strongest.impact.power)) strongest = { impact, point };
    }
    previousHands = seen;
    if (strongest && hit(strongest.impact, now)) strongest.point.slapped = strongest.point.touching;
  }

  function draw(video, now) {
    if (canvas.width !== WIDTH || canvas.height !== HEIGHT) {
      canvas.width = WIDTH;
      canvas.height = HEIGHT;
    }
    drawArena(ctx, video);
    const age = lastHit ? Math.max(0, (now - lastHit.time) / 1000) : 1;
    const fresh = [...previousHands.values()].filter(point => point && now - point.time <= 240);
    const pressing = fresh.some(point => point.touching) ? (motion.matches ? 0.3 : 1) : 0;
    pose.press += (pressing - pose.press) * 0.24;
    pose.direction = lastHit?.direction || 1;
    pose.wobble = (lastHit?.power || 0) * (motion.matches ? 0.25 : 1) * Math.exp(-5.6 * age) * Math.cos(30 * age);
    drawJelly(ctx, silhouette, pose);
    for (const point of fresh) {
      ctx.beginPath();
      ctx.arc(point.x * WIDTH, point.y * HEIGHT, PALM_RADIUS, 0, 2 * Math.PI);
      ctx.lineWidth = 3;
      ctx.strokeStyle = point.touching ? '#ffe66a' : '#71ffe7';
      ctx.stroke();
    }
    particles = particles.filter(particle => now - particle.time < particle.life * 1000);
    for (const particle of particles) {
      const elapsed = Math.max(0, (now - particle.time) / 1000);
      ctx.save();
      ctx.globalAlpha = 1 - elapsed / particle.life;
      ctx.translate(particle.x + particle.vx * elapsed, particle.y + particle.vy * elapsed + 260 * elapsed ** 2);
      ctx.rotate(particle.spin * elapsed);
      ctx.fillStyle = particle.color;
      ctx.fillRect(-particle.size / 2, -particle.size / 3, particle.size, particle.size * 0.66);
      ctx.restore();
    }
    return age < 0.9 || particles.length > 0;
  }

  function tap(now, point = { x: TARGET.x, y: TARGET.y - 0.11 }) {
    const contact = contactAt(point.x, point.y);
    if (contact) hit({ ...contact, power: 0.62, direction: point.x < 0.5 ? -1 : 1 }, now);
  }

  function reset() {
    lastHit = null;
    particles = [];
    previousHands.clear();
    Object.assign(pose, { wobble: 0, direction: 1, press: 0 });
    count = 0;
    onScore(0, 0);
  }

  return { observe, draw, tap, reset, clearHands: () => previousHands.clear() };
}
