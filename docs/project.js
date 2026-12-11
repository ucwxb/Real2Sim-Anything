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

// The upper sheet pairs real with RTX. The lower sheet pairs real with SpatialRT.
// Within each half, the primary camera sits above the two auxiliary cameras.
const replayCameras = {
  pepper: ['exterior1', 'exterior2', 'wrist'],
  pen: ['wrist', 'exterior1', 'exterior2'],
  microwave: ['exterior1', 'exterior2', 'wrist'],
  bottle: ['exterior2', 'exterior1', 'wrist']
};
const replayRenderer = document.querySelector('#replay-renderer');
const cameraPanels = [...document.querySelectorAll('[data-camera]')];
function paintReplayViews() {
  if (video.readyState < 2) return;
  const order = replayCameras[scene.value];
  const half = video.videoWidth / 2;
  const sheetHeight = video.videoHeight / 2;
  const top = sheetHeight * 2 / 3;
  const sheetY = replayRenderer.value === 'spatialrt' ? sheetHeight : 0;
  for (const panel of cameraPanels) {
    const slot = order.indexOf(panel.dataset.camera);
    const width = slot === 0 ? half : half / 2;
    const height = slot === 0 ? top : top / 2;
    const x = slot === 2 ? width : 0;
    const y = slot === 0 ? 0 : top;
    const ctx = panel.getContext('2d');
    for (let side = 0; side < 2; side++) {
      ctx.drawImage(video, side * half + x, sheetY + y, width, height,
        side * panel.width / 2, 0, panel.width / 2, panel.height);
    }
  }
}
function chooseRenderer() {
  video.dataset.renderer = replayRenderer.value;
  paintReplayViews();
}
replayRenderer.addEventListener('change', chooseRenderer);
chooseRenderer();
video.addEventListener('loadeddata', paintReplayViews);
video.addEventListener('seeked', paintReplayViews);
if (video.requestVideoFrameCallback) {
  const drawFrame = () => { paintReplayViews(); video.requestVideoFrameCallback(drawFrame); };
  video.requestVideoFrameCallback(drawFrame);
} else {
  video.addEventListener('timeupdate', paintReplayViews);
}

function showReplay(autoplay) {
  const name = scene.value;
  thumbnails.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.scene === name)));
  const src = 'media/' + name + '-renderers.mp4';
  if (video.getAttribute('src') !== src) {
    for (const panel of cameraPanels) panel.getContext('2d').clearRect(0, 0, panel.width, panel.height);
    video.src = src;
  }
  const primaryPanel = cameraPanels.find(panel => panel.dataset.camera === replayCameras[name][0]);
  const camera = primaryPanel.closest('figure').querySelector('figcaption').textContent;
  document.querySelector('#main-camera').textContent = camera;
  video.setAttribute('aria-label', scene.selectedOptions[0].text + ', ' + camera);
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
