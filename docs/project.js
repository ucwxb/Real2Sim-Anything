'use strict';

const scene = document.querySelector('#scene');
const video = document.querySelector('#clip');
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
  const src = 'media/' + name + '-multiview.mp4';
  if (video.getAttribute('src') !== src) video.src = src;
  video.setAttribute('aria-label', scene.selectedOptions[0].text);
  const views = {
    pepper: 'Main: exterior 1. Below: exterior 2 and wrist.',
    pen: 'Main: wrist. Below: exterior 1 and exterior 2.',
    microwave: 'Main: exterior 1. Below: exterior 2 and wrist.',
    bottle: 'Main: exterior 2. Below: exterior 1 and wrist.'
  };
  document.querySelector('#caption').textContent = 'Left: DROID recording. Right: Newton RTX. ' + views[name];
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
