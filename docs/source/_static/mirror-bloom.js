import { cameraRect, drawMirroredCamera } from './playground-camera.js';

const WIDTH = 960;
const HEIGHT = 540;
const PALM = [0, 5, 9, 13, 17];
const PLANT_HOLD_MS = 150;
const FRAME_GAP_MS = 250;
const SEED_TIMEOUT_MS = 1000;
const PALETTES = [
  ['#e86eeb', '#9b75ff', '#ffc98f', '#fff4c8'],
  ['#58ddbf', '#62acff', '#c4ff9b', '#ffffd1'],
  ['#ff7f98', '#d95bc6', '#ffbd75', '#ffefd2'],
];
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function palm(landmarks, rect) {
  const points = PALM.map(index => landmarks[index]);
  if (points.some(point => !point || !Number.isFinite(point.x) || !Number.isFinite(point.y))) return null;
  const [wrist, index, middle, , pinky] = points;
  const distance = (a, b) => Math.hypot((a.x - b.x) * rect.width, (a.y - b.y) * rect.height);
  const scale = Math.max(distance(wrist, middle), distance(index, pinky));
  if (scale < 14) return null;
  const x = points.reduce((sum, point) => sum + point.x, 0) / points.length;
  const y = points.reduce((sum, point) => sum + point.y, 0) / points.length;
  return { x: rect.x + (1 - x) * rect.width, y: rect.y + y * rect.height, scale };
}

function drawBackground(ctx) {
  const sky = ctx.createLinearGradient(0, 0, WIDTH, HEIGHT);
  sky.addColorStop(0, '#14122d');
  sky.addColorStop(0.53, '#172342');
  sky.addColorStop(1, '#102831');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, WIDTH, HEIGHT);
  ctx.fillStyle = '#c5dfeb36';
  for (let y = 21; y < HEIGHT; y += 29) {
    for (let x = 19; x < WIDTH; x += 29) ctx.fillRect(x, y, 1.4, 1.4);
  }
}

function drawPetals(ctx, count, radius, width, offset, color, vein) {
  ctx.fillStyle = color;
  ctx.strokeStyle = vein;
  ctx.lineWidth = 1.1;
  for (let i = 0; i < count; i += 1) {
    ctx.save();
    ctx.rotate(i * 2 * Math.PI / count + offset);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.bezierCurveTo(-width, -radius * 0.35, -width, -radius * 0.78, 0, -radius);
    ctx.bezierCurveTo(width, -radius * 0.78, width, -radius * 0.35, 0, 0);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, -radius * 0.22);
    ctx.quadraticCurveTo(width * 0.25, -radius * 0.49, 0, -radius * 0.81);
    ctx.stroke();
    ctx.restore();
  }
}

function drawFlower(ctx, flower) {
  const { x, y, rotation, growth, palette } = flower;
  const [outer, inner, center, light] = PALETTES[palette];
  const radius = 18 + 126 * growth;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rotation);
  if (growth > 0.035) {
    const halo = ctx.createRadialGradient(0, 0, radius * 0.18, 0, 0, radius * 1.2);
    halo.addColorStop(0, `${inner}55`);
    halo.addColorStop(0.65, `${outer}28`);
    halo.addColorStop(1, `${outer}00`);
    ctx.fillStyle = halo;
    ctx.fillRect(-radius * 1.2, -radius * 1.2, radius * 2.4, radius * 2.4);
    drawPetals(ctx, 10, radius, radius * (0.11 + 0.17 * growth), 0, `${outer}b5`, `${light}a3`);
    drawPetals(ctx, 10, radius * 0.72, radius * 0.18, Math.PI / 10, `${inner}bc`, `${light}82`);
    drawPetals(ctx, 5, radius * 0.36, radius * 0.12, Math.PI / 10, center, `${light}b5`);
  }
  ctx.shadowColor = center;
  ctx.shadowBlur = 17;
  ctx.fillStyle = light;
  ctx.beginPath();
  ctx.arc(0, 0, 7 + growth * 5, 0, 2 * Math.PI);
  ctx.fill();
  ctx.restore();
}

function drawPalms(ctx, points, near) {
  ctx.save();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = near ? '#ffe49c' : '#c8ffec';
  if (points.length === 2) {
    ctx.setLineDash([4, 7]);
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    ctx.lineTo(points[1].x, points[1].y);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  for (const point of points) {
    ctx.beginPath();
    ctx.arc(point.x, point.y, 14, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.restore();
}

export function createMirrorBloom(canvas, onPhase) {
  const ctx = canvas.getContext('2d');
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const flowers = [];
  let points = [];
  let seed = null;
  let closeSince = null;
  let pairTime = -Infinity;
  let pointsTime = -Infinity;
  let previewStart = null;
  let planted = 0;
  let phase = 'ready';

  function setPhase(next) {
    if (next === phase) return;
    phase = next;
    onPhase(next);
  }

  function plant(x, y, rotation, distance, scale) {
    seed = {
      x: clamp(x, 25, WIDTH - 25), y: clamp(y, 25, HEIGHT - 25), rotation,
      growth: 0, target: 0, distance, spread: Math.max(92, scale * 2.65),
      palette: planted % PALETTES.length,
    };
    planted += 1;
    closeSince = null;
  }

  function observe(results, video, now) {
    if (!video.videoWidth || !video.videoHeight || previewStart !== null) return;
    const rect = cameraRect(video, WIDTH, HEIGHT);
    points = (results.multiHandLandmarks || []).map(hand => palm(hand, rect)).filter(Boolean);
    pointsTime = now;
    if (points.length !== 2) {
      closeSince = null;
      if (!seed && phase === 'close') setPhase('ready');
      return;
    }

    const gap = now - pairTime;
    pairTime = now;
    if (gap > FRAME_GAP_MS) closeSince = null;
    if (gap > SEED_TIMEOUT_MS && seed && seed.target < 1) seed = null;
    const [first, second] = points;
    const angle = Math.atan2(second.y - first.y, second.x - first.x);
    const distance = Math.hypot(second.x - first.x, second.y - first.y);
    const scale = (first.scale + second.scale) / 2;
    if (seed) {
      const turn = angle - seed.rotation;
      seed.rotation += Math.atan2(Math.sin(2 * turn), Math.cos(2 * turn)) * 0.14;
      seed.target = Math.max(seed.target, clamp((distance - seed.distance) / seed.spread, 0, 1));
    } else if (distance <= Math.max(26, 1.34 * scale)) {
      closeSince ??= now;
      setPhase('close');
      if (now - closeSince >= PLANT_HOLD_MS) {
        plant((first.x + second.x) / 2, (first.y + second.y) / 2, angle, distance, scale);
        setPhase('planted');
      }
    } else {
      closeSince = null;
      if (phase === 'close' || phase === 'planted') setPhase('ready');
    }
  }

  function clearInput() {
    points = [];
    closeSince = null;
    pairTime = -Infinity;
    seed = null;
    previewStart = null;
    setPhase('ready');
  }

  function preview(now) {
    clearInput();
    plant(WIDTH * (0.3 + 0.2 * (planted % 3)), HEIGHT * (0.42 + 0.14 * (planted % 2)), 0, 0, 0);
    previewStart = now;
    setPhase('preview');
  }

  function draw(video, now) {
    if (canvas.width !== WIDTH || canvas.height !== HEIGHT) {
      canvas.width = WIDTH;
      canvas.height = HEIGHT;
    }
    if (previewStart !== null) {
      seed.target = clamp((now - previewStart - 220) / (motion.matches ? 1 : 950), 0, 1);
    } else if (seed && seed.target < 1 && now - pairTime > SEED_TIMEOUT_MS) {
      seed = null;
      setPhase('ready');
    } else if (!seed && phase === 'close' && now - pairTime > FRAME_GAP_MS) {
      closeSince = null;
      setPhase('ready');
    }
    if (seed) {
      seed.growth += (seed.target - seed.growth) * (motion.matches ? 1 : 0.19);
      if (seed.growth >= 0.99) {
        seed.growth = 1;
        flowers.push(seed);
        if (flowers.length > 5) flowers.shift();
        seed = null;
        previewStart = null;
        setPhase('bloomed');
      }
    }

    if (!drawMirroredCamera(ctx, video, WIDTH, HEIGHT)) drawBackground(ctx);
    for (const flower of flowers) drawFlower(ctx, flower);
    if (seed) drawFlower(ctx, seed);
    if (now - pointsTime <= FRAME_GAP_MS) drawPalms(ctx, points, phase === 'close');
    return previewStart !== null;
  }

  function reset() {
    clearInput();
    flowers.length = 0;
    planted = 0;
  }

  return { observe, draw, preview, clearInput, reset };
}
