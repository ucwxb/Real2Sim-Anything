'use strict';

const scene = document.querySelector('#scene');
const video = document.querySelector('#clip');
const joints = document.querySelector('#joints');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

const hero = document.querySelector('#hero-video');
const frame = document.querySelector('#triptych');
const canvas = document.querySelector('#panes');
const labels = document.querySelector('.pane-labels');
const handles = [...frame.querySelectorAll('.divider')];
const boundaries = [0, 1 / 3, 2 / 3, 1];
const toggle = document.querySelector('#hero-play');

// All panels share one decoded frame, including while seeking or looping.
function paint() {
  if (hero.readyState < 2 || !canvas.width) return;
  const ctx = canvas.getContext('2d');
  const sw = hero.videoWidth / 3, sh = hero.videoHeight;
  for (let i = 0; i < 3; i++) {
    const x = Math.round(boundaries[i] * canvas.width);
    const width = Math.round(boundaries[i + 1] * canvas.width) - x;
    const scale = Math.max(width / sw, canvas.height / sh);
    const w = width / scale, h = canvas.height / scale;
    ctx.drawImage(hero, sw * i + (sw - w) / 2, (sh - h) / 2, w, h, x, 0, width, canvas.height);
  }
}
new ResizeObserver(() => {
  canvas.width = Math.round(frame.clientWidth * devicePixelRatio);
  canvas.height = Math.round(frame.clientHeight * devicePixelRatio);
  paint();
}).observe(frame);
hero.addEventListener('loadeddata', paint);
if (hero.requestVideoFrameCallback) {
  const tick = () => { paint(); hero.requestVideoFrameCallback(tick); };
  hero.requestVideoFrameCallback(tick);
} else {
  hero.addEventListener('timeupdate', paint);
}
function positionHandles() {
  handles.forEach((handle, i) => {
    const k = i + 1;
    handle.style.left = boundaries[k] * 100 + '%';
    handle.setAttribute('aria-valuenow', Math.round(boundaries[k] * 100));
    handle.setAttribute('aria-valuemin', Math.ceil((boundaries[k-1] + .08) * 100));
    handle.setAttribute('aria-valuemax', Math.floor((boundaries[k+1] - .08) * 100));
  });
  labels.style.gridTemplateColumns = boundaries.slice(1).map((v,i) => (v - boundaries[i]) + 'fr').join(' ');
  paint();
}
handles.forEach((handle,i) => {
  const k = i + 1;
  function move(value) {
    boundaries[k] = Math.max(boundaries[k-1]+.08, Math.min(boundaries[k+1]-.08, value));
    positionHandles();
  }
  handle.onpointerdown = e => handle.setPointerCapture(e.pointerId);
  handle.onpointermove = e => {
    if (handle.hasPointerCapture(e.pointerId)) move((e.clientX - frame.getBoundingClientRect().left) / frame.clientWidth);
  };
  handle.onkeydown = e => {
    const step = {ArrowLeft: -.02, ArrowRight: .02, Home: -1, End: 1}[e.key];
    if (step !== undefined) { e.preventDefault(); move(boundaries[k] + step); }
  };
});
positionHandles();
toggle.onclick = () => hero.paused ? hero.play().catch(() => {}) : hero.pause();
hero.onplay = () => { toggle.textContent = 'Pause'; };
hero.onpause = () => { toggle.textContent = 'Play'; };
if (!reducedMotion.matches) hero.play().catch(() => {});
const thumbnails = document.querySelectorAll('[data-scene]');
thumbnails.forEach(button => button.addEventListener('click', () => {
  scene.value = button.dataset.scene;
  scene.dispatchEvent(new Event('change'));
}));

function selectedFromUrl() {
  const url = new URL(location.href);
  const hash = url.hash.slice(1);
  const requested = [...scene.options].some(option => option.value === hash)
    ? hash : url.searchParams.get('scene') || (hash === 'demos' ? 'microwave' : 'pepper');
  return [...scene.options].some(option => option.value === requested) ? requested : 'pepper';
}

function showReplay(autoplay) {
  const name = scene.value;
  thumbnails.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.scene === name)));
  const comparison = name === 'pepper' || name === 'pen';
  const src = 'media/' + name + '-comparison.mp4';
  let caption, links;
  if (comparison) {
    caption = 'Left: DROID recording. Right: Newton RTX Oracle. ' + (name === 'pepper' ? 'Exterior camera.' : 'Wrist camera.');
    links = [['All three views', 'media/' + name + '.mp4']];
  } else if (name === 'policy') {
    caption = 'Left: DROID recording. Right: Astra rollout. Wrist camera.';
    links = [['Download trajectory', 'media/pepper-joints.json']];
  } else {
    const dir = 'media/native/' + name + '/';
    caption = 'Left: DROID recording. Right: Newton SensorCamera. ' + (name === 'bottle' ? 'The cup collected 88.5 mL.' : 'The door rotated 50.28° through release.');
    links = [['Simulation wrist view', dir + 'wrist_left.mp4'], ['Score', dir + 'eval_record.json']];
  }
  if (video.getAttribute('src') !== src) video.src = src;
  video.setAttribute('aria-label', scene.selectedOptions[0].text);
  document.querySelector('#caption').textContent = caption;
  document.querySelector('#resources').replaceChildren(...links.map(([text, href]) => {
    const link = document.createElement('a');
    link.textContent = text;
    link.href = href;
    return link;
  }));
  joints.hidden = name !== 'policy';
  if (autoplay && !reducedMotion.matches) video.play().catch(() => {});
}

scene.addEventListener('change', () => {
  const url = new URL(location.href);
  url.searchParams.set('scene', scene.value);
  url.hash = 'replays';
  history.replaceState(null, '', url);
  showReplay(true);
});
function restoreReplay() {
  scene.value = selectedFromUrl();
  showReplay(true);
}
window.addEventListener('hashchange', restoreReplay);
reducedMotion.addEventListener('change', () => { if (reducedMotion.matches) { video.pause(); hero.pause(); } });
restoreReplay();

joints.addEventListener('toggle', async () => {
  if (!joints.open || joints.querySelector('polyline')) return;
  const response = await fetch('media/pepper-joints.json');
  if (!response.ok) return;
  const samples = await response.json();
  const end = samples.at(-1)[0];
  const angles = samples.flatMap(row => row.slice(1));
  const min = Math.min(...angles), range = Math.max(...angles) - min;
  const head = document.querySelector('#playhead');
  const colors = ['#375966', '#b54a32', '#526d35', '#715093', '#297c86', '#926013', '#5570a0'];
  colors.forEach((color, index) => {
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
    line.setAttribute('points', samples.map(row => (row[0] / end * 700) + ',' + (96 - (row[index + 1] - min) / range * 92)).join(' '));
    line.setAttribute('stroke', color);
    line.setAttribute('fill', 'none');
    head.before(line);
  });
  function movePlayhead() {
    if (joints.hidden) return;
    const x = Math.min(video.currentTime / end, 1) * 700;
    head.setAttribute('x1', x);
    head.setAttribute('x2', x);
    document.querySelector('#time').textContent = video.currentTime.toFixed(2) + ' s';
  }
  video.addEventListener('timeupdate', movePlayhead);
  movePlayhead();
});
