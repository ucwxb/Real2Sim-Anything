'use strict';
const el=id=>document.getElementById(id);
async function load() {
  const response=await fetch('media/scenes.json');
  if(!response.ok)throw Error('Scene catalog is unavailable.');
  const scenes=await response.json();
  const buttons=scenes.map(scene=>{
    const button=document.createElement('button');button.type='button';button.textContent=scene.title;
    button.onclick=()=>select(scene.slug);el('scene-picks').append(button);return button;
  });
  function select(slug){
    const index=scenes.findIndex(s=>s.slug===slug),s=scenes[index],v=el('clip');
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    v.pause();v.poster='media/'+slug+'.jpg';v.src='media/'+slug+'.mp4';v.load();
    el('kind').textContent=s.kind.toUpperCase();el('scene-title').textContent=s.title;
    el('score').textContent=(s.source.startsWith('Repair')?'Repair':'Oracle')+' · '+(s.passed?'passed':'score '+s.score);
    el('score').dataset.pass=s.passed;
    el('scene-description').textContent=s.description;
    const publishedDemo=['microwave','bottle'].includes(slug);
    el('demo-link').hidden=!publishedDemo;
    const verifiedReplay=el('verified-replay');
    verifiedReplay.hidden=!publishedDemo;
    if(publishedDemo) verifiedReplay.href='media/native/'+slug+'/exterior_1_left.mp4';
    const url=new URL(location.href);url.searchParams.set('scene',slug);history.replaceState(null,'',url);
    el('spec').textContent=s.source+' · '+s.frames+' frames · '+s.fps+' fps · 640×360 / view';
  }
  const requested=new URLSearchParams(location.search).get('scene');
  select(scenes.some(s=>s.slug===requested)?requested:'pepper');
  const samples=await (await fetch('media/pepper-joints.json')).json(), player=el('policy-video'),canvas=el('joints');
  const colors=['#375966','#b54a32','#526d35','#715093','#297c86','#926013','#5570a0'];
  colors.forEach((color,i)=>{const tag=document.createElement('span');tag.style.color=color;tag.textContent='J'+(i+1);el('axes').append(tag);});
  const end=samples.at(-1)[0],angles=samples.flatMap(s=>s.slice(1)),min=Math.min(...angles)-.1,max=Math.max(...angles)+.1;
  function draw(){
    const ratio=window.devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    canvas.width=w*ratio;canvas.height=h*ratio;const g=canvas.getContext('2d');g.scale(ratio,ratio);
    for(let j=1;j<=7;j++){g.strokeStyle=colors[j-1];g.lineWidth=1.6;g.beginPath();
      samples.forEach((s,i)=>{const x=s[0]/end*w,y=h-(s[j]-min)/(max-min)*h;i?g.lineTo(x,y):g.moveTo(x,y);});g.stroke();}
    const t=Math.min(end,player.currentTime);g.strokeStyle='#182b29';g.beginPath();g.moveTo(t/end*w,0);g.lineTo(t/end*w,h);g.stroke();el('clock').textContent=t.toFixed(2)+' s';
  }
  new ResizeObserver(draw).observe(canvas);player.addEventListener('timeupdate',draw);draw();
}
load().catch(error=>{el('scene-description').textContent=error.message;});
