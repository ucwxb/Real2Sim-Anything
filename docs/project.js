'use strict';

const scene = document.querySelector('#scene');
const video = document.querySelector('#clip');
const joints = document.querySelector('#joints');
const narrow = matchMedia('(max-width: 600px)');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

const wipe = document.querySelector('#wipe');
wipe.addEventListener('input', () => wipe.parentElement.style.setProperty('--split', wipe.value + '%'));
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
  const stacked = comparison && narrow.matches;
  let src, caption, links;
  if (comparison) {
    src = 'media/' + name + (stacked ? '-stacked.mp4' : '-comparison.mp4');
    const view = name === 'pepper' ? 'Exterior camera.' : 'Wrist camera.';
    caption = (stacked ? 'Top: DROID recording. Bottom: Newton RTX. ' : 'Left: DROID recording. Right: Newton RTX. ') + view;
    links = [['All three views', 'media/' + name + '.mp4']];
  } else if (name === 'policy') {
    src = 'media/pepper-policy.mp4';
    caption = 'Policy rollout from the wrist camera. The gripper lifted the pepper 13.14 cm.';
    links = [['Download trajectory', 'media/pepper-joints.json']];
  } else {
    const dir = 'media/native/' + name + '/';
    src = dir + 'exterior_1_left.mp4';
    caption = 'Newton SensorCamera. ' + (name === 'bottle' ? 'The cup collected 88.5 mL.' : 'The door rotated 50.28° through release.');
    links = [['Wrist view', dir + 'wrist_left.mp4'], ['Score', dir + 'eval_record.json']];
  }
  video.width = stacked ? 640 : comparison ? 1280 : 640;
  video.height = stacked ? 720 : 360;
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
narrow.addEventListener('change', () => showReplay(!video.paused));
reducedMotion.addEventListener('change', () => { if (reducedMotion.matches) video.pause(); });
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
