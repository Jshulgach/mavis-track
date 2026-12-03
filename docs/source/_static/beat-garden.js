import { cameraRect, drawMirroredCamera } from './playground-camera.js';

const WIDTH = 960;
const HEIGHT = 540;
const STEP_COUNT = 8;
// Eighth notes at 100 BPM.
const STEP_SECONDS = 60 / 100 / 2;
const LOOKAHEAD_SECONDS = 0.075;
const PAD_RADIUS = 63;
const PAD_Y = HEIGHT * 0.53;
const PAD_COLORS = ['#ff70bd', '#a88dff', '#61f7db', '#ffd57d'];
const padX = index => WIDTH * (0.2225 + index * 0.185);

function createDrums(audio) {
  const master = audio.createGain();
  master.gain.value = 0.52;
  master.connect(audio.destination);
  const noise = audio.createBuffer(1, Math.ceil(audio.sampleRate * 0.2), audio.sampleRate);
  const samples = noise.getChannelData(0);
  for (let i = 0; i < samples.length; i += 1) samples[i] = Math.random() * 2 - 1;
  const playing = new Set();

  function voice(source, output, time, gain, duration) {
    const envelope = audio.createGain();
    envelope.gain.setValueAtTime(gain, time);
    envelope.gain.exponentialRampToValueAtTime(0.001, time + duration);
    source.connect(output || envelope);
    if (output) output.connect(envelope);
    envelope.connect(master);
    playing.add(source);
    source.onended = () => {
      playing.delete(source);
      source.disconnect();
      output?.disconnect();
      envelope.disconnect();
    };
    source.start(time);
    source.stop(time + duration);
  }

  function play(pad, time) {
    if (pad === 0 || pad === 3) {
      const tone = audio.createOscillator();
      const kick = pad === 0;
      tone.type = kick ? 'sine' : 'triangle';
      tone.frequency.setValueAtTime(kick ? 145 : 659.25, time);
      if (kick) tone.frequency.exponentialRampToValueAtTime(43, time + 0.13);
      voice(tone, null, time, kick ? 0.85 : 0.2, kick ? 0.2 : 0.32);
      return;
    }
    const burst = audio.createBufferSource();
    burst.buffer = noise;
    const filter = audio.createBiquadFilter();
    const snare = pad === 1;
    filter.type = snare ? 'bandpass' : 'highpass';
    filter.frequency.value = snare ? 1700 : 6700;
    voice(burst, filter, time, snare ? 0.58 : 0.25, snare ? 0.14 : 0.055);
  }

  function silence() {
    for (const source of playing) source.stop();
  }

  return { play, silence };
}

function drawBackground(ctx) {
  const field = ctx.createLinearGradient(0, 0, WIDTH, HEIGHT);
  field.addColorStop(0, '#251234');
  field.addColorStop(0.5, '#141c3d');
  field.addColorStop(1, '#10282c');
  ctx.fillStyle = field;
  ctx.fillRect(0, 0, WIDTH, HEIGHT);
  ctx.fillStyle = '#e1dcff34';
  for (let y = 24; y < HEIGHT; y += 27) {
    for (let x = 21; x < WIDTH; x += 27) ctx.fillRect(x, y, 1.5, 1.5);
  }
}

function indexFinger(landmarks, rect) {
  const tip = landmarks[8];
  if (!tip || !Number.isFinite(tip.x) || !Number.isFinite(tip.y)) return null;
  return { x: rect.x + (1 - tip.x) * rect.width, y: rect.y + tip.y * rect.height };
}

function padDistance(point, pad) {
  return Math.hypot(point.x - padX(pad), point.y - PAD_Y);
}

export function createBeatGarden(canvas, { pads, steps, onTransport, onPattern, onError }) {
  const ctx = canvas.getContext('2d');
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const pattern = Array.from({ length: STEP_COUNT }, () => new Set());
  const fingers = new Map();
  const tapTimes = Array(PAD_COLORS.length).fill(-Infinity);
  let audio;
  let drums;
  let timer = null;
  let starting = false;
  let generation = 0;
  let nextStep = 0;
  let nextTime = 0;
  let pending = [];
  let ripples = [];

  pads.forEach((pad, index) => pad.style.setProperty('--pad-color', PAD_COLORS[index]));

  function showPattern() {
    steps.forEach((step, index) => step.classList.toggle('has-notes', pattern[index].size > 0));
    onPattern(pattern.reduce((total, step) => total + step.size, 0));
  }

  function schedule() {
    const now = audio.currentTime;
    if (nextTime < now) {
      const skipped = Math.ceil((now - nextTime) / STEP_SECONDS);
      nextTime += skipped * STEP_SECONDS;
      nextStep = (nextStep + skipped) % STEP_COUNT;
    }
    while (nextTime < now + LOOKAHEAD_SECONDS) {
      const notes = [...pattern[nextStep]];
      for (const pad of notes) drums.play(pad, nextTime);
      pending.push({ time: nextTime, index: nextStep, notes });
      nextTime += STEP_SECONDS;
      nextStep = (nextStep + 1) % STEP_COUNT;
    }
  }

  async function start() {
    if (timer !== null || starting) return;
    const ticket = ++generation;
    starting = true;
    try {
      if (!audio) {
        audio = new AudioContext();
        drums = createDrums(audio);
      }
      await audio.resume();
      if (ticket !== generation) return;
      nextStep = 0;
      nextTime = audio.currentTime + 0.055;
      timer = window.setInterval(schedule, 25);
      onTransport(true);
      schedule();
    } catch {
      if (ticket === generation) onError();
    } finally {
      if (ticket === generation) starting = false;
    }
  }

  function stop() {
    if (!starting && timer === null) return;
    generation += 1;
    starting = false;
    window.clearInterval(timer);
    timer = null;
    pending = [];
    ripples = [];
    tapTimes.fill(-Infinity);
    drums?.silence();
    audio?.suspend().catch(() => {});
    steps.forEach(step => step.classList.remove('is-current'));
    onTransport(false);
  }

  function hit(pad, now) {
    if (timer === null) return;
    tapTimes[pad] = now;
    pattern[nextStep].add(pad);
    showPattern();
  }

  function observe(results, video, now) {
    if (!video.videoWidth || !video.videoHeight) return;
    const rect = cameraRect(video, WIDTH, HEIGHT);
    const hands = results.multiHandLandmarks || [];
    for (let i = 0; i < hands.length; i += 1) {
      const id = results.multiHandedness?.[i]?.label || (hands.length === 1 ? 'index' : null);
      const point = indexFinger(hands[i], rect);
      if (!id || !point) continue;
      const previous = fingers.get(id);
      const fresh = previous && now - previous.time <= 250;
      const latched = fresh ? previous.pad : -1;
      const pad = latched >= 0 && padDistance(point, latched) <= PAD_RADIUS + 11
        ? latched : pads.findIndex((_, index) => padDistance(point, index) <= PAD_RADIUS);
      if (fresh && pad >= 0 && pad !== latched) hit(pad, now);
      fingers.set(id, { ...point, pad, time: now });
    }
  }

  function draw(video, now) {
    if (canvas.width !== WIDTH || canvas.height !== HEIGHT) {
      canvas.width = WIDTH;
      canvas.height = HEIGHT;
    }
    if (!drawMirroredCamera(ctx, video, WIDTH, HEIGHT)) drawBackground(ctx);
    if (timer !== null) {
      const played = pending.filter(event => event.time <= audio.currentTime);
      pending = pending.slice(played.length);
      const beat = played.at(-1);
      if (beat) {
        steps.forEach((step, index) => step.classList.toggle('is-current', index === beat.index));
        ripples.push(...beat.notes.map(pad => ({ pad, time: now })));
      }
    }
    ripples = ripples.filter(ripple => now - ripple.time < 650);
    for (const { pad, time } of ripples) {
      const life = (now - time) / 650;
      ctx.beginPath();
      ctx.arc(padX(pad), PAD_Y, PAD_RADIUS + 7 + (motion.matches ? 0 : 76 * life), 0, 2 * Math.PI);
      ctx.strokeStyle = PAD_COLORS[pad];
      ctx.lineWidth = 4 - 2 * life;
      ctx.globalAlpha = 0.8 * (1 - life);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    pads.forEach((pad, index) => {
      const ringing = ripples.some(ripple => ripple.pad === index && now - ripple.time < 180);
      pad.classList.toggle('is-lit', ringing || now - tapTimes[index] < 130);
    });
    for (const point of fingers.values()) {
      if (now - point.time > 250) continue;
      ctx.beginPath();
      ctx.arc(point.x, point.y, 14, 0, 2 * Math.PI);
      ctx.lineWidth = 3;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    }
    return timer !== null;
  }

  function reset() {
    for (const step of pattern) step.clear();
    drums?.silence();
    for (const event of pending) event.notes = [];
    ripples = [];
    tapTimes.fill(-Infinity);
    showPattern();
  }

  return {
    draw, observe, start, stop, hit, reset,
    clearHands: () => fingers.clear(),
    isPlaying: () => timer !== null,
  };
}
