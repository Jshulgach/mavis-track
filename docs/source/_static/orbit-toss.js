import { cameraRect, drawMirroredCamera } from './playground-camera.js';

const WIDTH = 960;
const HEIGHT = 540;
const START = { x: 480, y: 390 };
const HOOP = { x: 480, y: 161, radius: 93 };
const COMET_RADIUS = 20;
const GRAB_RADIUS = 36;
const GRAVITY = 310;
const LOST_HAND_MS = 235;
const MAX_SAMPLE_AGE_MS = 150;
const TRAIL_COLORS = ['#9256ff', '#ff4fdc', '#46ffea'];

function pinchPoint(landmarks, rect, wasPinching) {
  const points = [0, 4, 8, 9, 5, 17].map(index => landmarks[index]);
  if (points.some(p => !p || !Number.isFinite(p.x) || !Number.isFinite(p.y))) return null;
  const [wrist, thumb, index, middle, indexBase, pinkyBase] = points;
  const distance = (a, b) => Math.hypot((a.x - b.x) * rect.width, (a.y - b.y) * rect.height);
  const palmSize = Math.max(distance(wrist, middle), distance(indexBase, pinkyBase));
  if (palmSize < 14) return null;
  return {
    x: rect.x + rect.width * (1 - (thumb.x + index.x) / 2),
    y: rect.y + rect.height * (thumb.y + index.y) / 2,
    pinching: distance(thumb, index) / palmSize < (wasPinching ? 0.49 : 0.34),
  };
}

function releaseVelocity(samples, now) {
  const end = samples.at(-1);
  if (!end || now - end.time > MAX_SAMPLE_AGE_MS) return null;
  const start = samples.find(sample => now - sample.time <= MAX_SAMPLE_AGE_MS && end.time - sample.time >= 24);
  if (!start) return null;
  const elapsed = (end.time - start.time) / 1000;
  const vx = (end.x - start.x) / elapsed * 1.25;
  const vy = (end.y - start.y) / elapsed * 1.25;
  const speed = Math.hypot(vx, vy);
  if (speed < 155) return null;
  const gain = Math.min(1, 1650 / speed);
  return { vx: vx * gain, vy: vy * gain };
}

function flightPosition(flight, seconds) {
  return {
    x: flight.x + flight.vx * seconds,
    y: flight.y + flight.vy * seconds + GRAVITY * seconds ** 2 / 2,
  };
}

function hoopEntry(flight) {
  // Solve the upward crossing so a slow render frame cannot miss a fast toss.
  const discriminant = flight.vy ** 2 - 2 * GRAVITY * (flight.y - HOOP.y);
  if (flight.vy >= 0 || flight.y <= HOOP.y || discriminant <= 0) return Infinity;
  const seconds = (-flight.vy - Math.sqrt(discriminant)) / GRAVITY;
  const x = flightPosition(flight, seconds).x;
  return Math.abs(x - HOOP.x) <= HOOP.radius - COMET_RADIUS ? seconds : Infinity;
}

function drawPracticeBackground(ctx) {
  const background = ctx.createRadialGradient(480, 180, 32, 480, 180, 560);
  background.addColorStop(0, '#262153');
  background.addColorStop(0.54, '#161330');
  background.addColorStop(1, '#070a19');
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, WIDTH, HEIGHT);
  ctx.fillStyle = '#b9b9ed43';
  for (let y = 24; y < HEIGHT; y += 28) {
    for (let x = 18; x < WIDTH; x += 28) ctx.fillRect(x, y, 1.5, 1.5);
  }
}

function drawHoop(ctx, scored) {
  ctx.save();
  const gradient = ctx.createLinearGradient(HOOP.x - HOOP.radius, HOOP.y, HOOP.x + HOOP.radius, HOOP.y);
  gradient.addColorStop(0, '#a386ff');
  gradient.addColorStop(0.48, '#76f9ff');
  gradient.addColorStop(1, '#43ffb5');
  ctx.beginPath();
  ctx.ellipse(HOOP.x, HOOP.y, HOOP.radius, 29, 0, 0, 2 * Math.PI);
  ctx.fillStyle = '#0c172f69';
  ctx.fill();
  ctx.strokeStyle = '#10162f';
  ctx.lineWidth = 13;
  ctx.stroke();
  ctx.shadowBlur = scored ? 25 : 13;
  ctx.shadowColor = '#40f6dc';
  ctx.strokeStyle = scored ? '#eaffb3' : gradient;
  ctx.lineWidth = scored ? 8 : 5;
  ctx.stroke();
  ctx.restore();
}

function drawTrail(ctx, trail) {
  ctx.save();
  ctx.lineCap = 'round';
  for (let i = 1; i < trail.length; i += 1) {
    const strength = i / trail.length;
    ctx.beginPath();
    ctx.moveTo(trail[i - 1].x, trail[i - 1].y);
    ctx.lineTo(trail[i].x, trail[i].y);
    ctx.globalAlpha = strength * 0.86;
    ctx.lineWidth = 2 + 17 * strength ** 2;
    ctx.strokeStyle = TRAIL_COLORS[Math.floor(strength * TRAIL_COLORS.length)];
    ctx.stroke();
  }
  ctx.restore();
}

function drawComet(ctx, point, held) {
  ctx.save();
  ctx.shadowColor = held ? '#4affcf' : '#ff52d4';
  ctx.shadowBlur = 22;
  const gradient = ctx.createRadialGradient(point.x - 7, point.y - 7, 2, point.x, point.y, COMET_RADIUS);
  gradient.addColorStop(0, '#ffffff');
  gradient.addColorStop(0.45, held ? '#b6fff1' : '#ffe5ff');
  gradient.addColorStop(1, held ? '#21cbb6' : '#fa44c5');
  ctx.beginPath();
  ctx.arc(point.x, point.y, COMET_RADIUS, 0, 2 * Math.PI);
  ctx.fillStyle = gradient;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#fff6ff';
  ctx.stroke();
  ctx.restore();
}

export function createOrbitToss(canvas, onScore) {
  const ctx = canvas.getContext('2d');
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const hands = new Map();
  let count = 0;
  let comet = START;
  let hold = null;
  let flight = null;
  let scoredAt = -Infinity;
  let trail = [];

  function clearThrow() {
    comet = START;
    hold = null;
    flight = null;
    trail = [];
  }

  function clearInput() {
    hands.clear();
    if (hold) clearThrow();
  }

  function grab(id, point, now) {
    if (hold || flight || Math.hypot(point.x - comet.x, point.y - comet.y) > GRAB_RADIUS) return false;
    hold = { id, samples: [{ ...point, time: now }], time: now };
    comet = point;
    return true;
  }

  function move(id, point, now) {
    if (hold?.id !== id) return;
    const previous = hold.samples.at(-1);
    if (now - hold.time > LOST_HAND_MS || Math.hypot(point.x - previous.x, point.y - previous.y) > WIDTH * 0.38) {
      clearThrow();
      return;
    }
    hold.time = now;
    hold.samples = hold.samples.filter(sample => now - sample.time <= MAX_SAMPLE_AGE_MS);
    hold.samples.push({ ...point, time: now });
    comet = point;
  }

  function release(id, now) {
    if (hold?.id !== id) return;
    const velocity = releaseVelocity(hold.samples, now);
    if (!velocity) {
      clearThrow();
      return;
    }
    flight = { x: comet.x, y: comet.y, ...velocity, time: now };
    flight.entry = hoopEntry(flight);
    hold = null;
  }

  function observe(results, video, now) {
    if (!video.videoWidth || !video.videoHeight || hold?.id === 'pointer') return;
    const rect = cameraRect(video, WIDTH, HEIGHT);
    const landmarks = results.multiHandLandmarks || [];
    for (let i = 0; i < landmarks.length; i += 1) {
      const id = results.multiHandedness?.[i]?.label || (landmarks.length === 1 ? 'hand' : null);
      if (!id) continue;
      const previous = hands.get(id);
      const wasPinching = now - previous?.time <= LOST_HAND_MS && previous.pinching;
      const point = pinchPoint(landmarks[i], rect, wasPinching);
      if (!point) continue;
      hands.set(id, { ...point, time: now });
      if (point.pinching) {
        if (!wasPinching) grab(id, point, now);
        else move(id, point, now);
      } else {
        release(id, now);
      }
    }
  }

  function draw(video, now) {
    if (canvas.width !== WIDTH || canvas.height !== HEIGHT) {
      canvas.width = WIDTH;
      canvas.height = HEIGHT;
    }
    if (hold && hold.id !== 'pointer' && now - hold.time > LOST_HAND_MS) clearThrow();
    if (flight) {
      const seconds = (now - flight.time) / 1000;
      if (seconds >= flight.entry) {
        flight.entry = Infinity;
        scoredAt = now;
        count += 1;
        onScore(count);
      }
      comet = flightPosition(flight, seconds);
      if (seconds > 2 || comet.x < -30 || comet.x > WIDTH + 30 || comet.y > HEIGHT + 30) clearThrow();
    }
    if (!drawMirroredCamera(ctx, video, WIDTH, HEIGHT)) drawPracticeBackground(ctx);
    const scored = now - scoredAt < 410;
    drawHoop(ctx, scored);
    if (flight || hold) {
      if (trail.at(-1) !== comet) trail.push(comet);
      if (trail.length > 17) trail.shift();
      if (!motion.matches) drawTrail(ctx, trail);
    }
    drawComet(ctx, comet, Boolean(hold));
    for (const point of hands.values()) {
      if (now - point.time > LOST_HAND_MS) continue;
      const inReach = Math.hypot(point.x - comet.x, point.y - comet.y) <= GRAB_RADIUS;
      ctx.beginPath();
      ctx.arc(point.x, point.y, point.pinching ? 9 : 14, 0, 2 * Math.PI);
      ctx.lineWidth = 3;
      ctx.strokeStyle = inReach ? '#50ffcf' : '#f1d5ff';
      ctx.stroke();
    }
    return Boolean(flight || hold || scored);
  }

  function reset() {
    clearThrow();
    hands.clear();
    scoredAt = -Infinity;
    count = 0;
    onScore(count);
  }

  function pointerPoint(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: (event.clientX - rect.left) / rect.width * WIDTH,
      y: (event.clientY - rect.top) / rect.height * HEIGHT,
    };
  }

  return {
    clearInput, draw, observe, reset,
    grabPointer: (event, now) => grab('pointer', pointerPoint(event), now),
    movePointer: (event, now) => move('pointer', pointerPoint(event), now),
    releasePointer: (now) => release('pointer', now),
    cancelPointer: () => { if (hold?.id === 'pointer') clearThrow(); },
  };
}
