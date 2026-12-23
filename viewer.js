'use strict';
let yawMode=false, magnify=false;
const $ = id => document.getElementById(id);
const ray = document.documentElement.dataset.study === 'ray';
const count = ray ? 13 : 64, start = ray ? 2 : 30000;
const width = ray ? 432 : 64, height = ray ? 240 : 64;
const last = Number($('seek').max);
const labels = ray ? {
  recent:'Last observed',visual:'Visual match',pose:'Nearest pose',single:'Single view',ray:'RGB ray fusion',
  latent_full:'Full ray pool',latent_merge:'Merged rays',freeze:'Frozen view',direct:'Direct projection'
} : {base:'Pretrained',lora:'LoRA',shift:'1 px shift',copy:'Frozen frame',reversed:'Reverse actions'};
const choices = Object.keys(labels).filter(k=>!['freeze','direct'].includes(k));
const canvases = ['ref','first','second'].map(id=>$(id));
for (const c of canvases) { c.width=width; c.height=height; }
const scene=$('scene'),route=$('route'),a=$('a'),b=$('b'),seek=$('seek');
for(let i=0;i<count;i++){
  const name=ray ? study.scenes[i].replaceAll('_',' ').replace(/\b[a-z]/g,s=>s.toUpperCase()) : 'City '+(i+start);
  scene.add(new Option(name,i+start));
}
scene.value=ray?'5':'30000';
for(const el of [a,b])for(const k of choices)el.add(new Option(labels[k],k));
a.value=ray?'latent_full':'shift'; b.value=ray?'latent_merge':'lora';
let frameSet,series,version=0,timer,axisMax,axisMin;
const metric = (v,d=2)=>Number(v).toFixed(d);
const scale = (x,lo,hi)=>lo+x*(hi-lo)/last;
const htmlRow = arr=>arr.map(s=>'<td>'+s+'</td>').join('');
function showMetrics(){
  const format=ray?['Strategy','PSNR ↑','SSIM ↑','LPIPS ↓','Final PSNR ↑','Direction match ↑']:['Method','Pixel MAE ↓','Frame Δ MAE ↓','PSNR ↑','Final MAE ↓'];
  let content='<thead><tr>'+format.map(f=>'<th>'+f+'</th>').join('')+'</tr></thead><tbody>';
  const averaged=$('aggregate').value==='all';
  const rows=ray ? study[route.value].summary : Object.entries(study.summary[route.value]).map(([method,values])=>({method,...values}));
  for(const r of rows){
    if (averaged && r.method==='lora') {
      for (const key of ['mae','delta_mae','psnr','last_mae'])
        r[key]=runs.reduce((sum,v)=>sum+v[route.value][key],0)/runs.length;
    }
    const k=r.method,cls=[a.value,b.value].includes(k)?'active':(!choices.includes(k)?'control':'');
    const numbers=ray?[metric(r.psnr),metric(r.ssim,4),metric(r.lpips,4),metric(r.end_psnr),metric(r.correct_sign*100,1)+'%'] :
      [metric(r.mae,5),metric(r.delta_mae,5),metric(r.psnr),metric(r.last_mae,5)];
    content+='<tr class="'+cls+'">'+htmlRow([labels[k],...numbers])+'</tr>';
  }
  $('metrics').innerHTML=content+'</tbody>';
  const title=route.selectedOptions[0].textContent;
  $('scope').textContent=ray?title+' · 13 scenes × 2 noise seeds. Direction is estimated from first-to-last frame registration. Frozen view and direct projection bypass the model.':
    title+' · 64 scenes × 3 inference seeds, '+(averaged?'LoRA averaged over three runs. Reverse actions uses the displayed run.':'training seed 20261221.')+' Frame Δ MAE measures error in the change between consecutive frames.';
  showRuns();
  $('csv').href=ray?(route.value==='original'?'results':'results_reversed')+'/all_metrics.csv':'results/per_scene.csv';
  $('reel').href=ray?(route.value==='original'?'results':'results_reversed')+'/compare_'+$('seed').value+'.mp4':'results/comparison.mp4';
}
function imageFor(url){
  return new Promise((resolve,reject)=>{
    const im=new Image();
    im.onload=()=>resolve(im);im.onerror=()=>reject(new Error(url));im.src='assets/'+url;
  });
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='▶  Play';$('play').setAttribute('aria-label','Play frames');}
function status(msg){$('status').hidden=!msg;$('status').textContent=msg;}
async function refresh(){
  stop();
  const ticket=++version;
  $('play').disabled=seek.disabled=true;
  const id=scene.value, key=route.value+'-'+(ray?$('seed').value+'-':'')+id+'-';
  const methods=[a.value,b.value];
  const clipData=ray?study[route.value].clips:study.clips;
  const curves=methods.map(m=>clipData[key+m]);
  frameSet=null;
  canvases.forEach(c=>c.getContext('2d').clearRect(0,0,width,height));
  status('Loading frames…');showMetrics();
  try{
    let next;
    if(ray)next=await Promise.all([id+'-truth.webp',...methods.map(m=>key+m+'.webp')].map(imageFor));
    else{
      const sprite=await imageFor(route.value+'-'+id+'.png');
      next=[sprite,sprite,sprite];
    }
    if(ticket!==version)return;
    frameSet=next;series=curves;
    axisMin=ray?Math.floor(Math.min(...series.flat()))-1:0;
    axisMax=ray?Math.ceil(Math.max(...series.flat()))+1:Math.max(.01,Math.ceil(Math.max(...series.flat())*100)/100);
    status('');$('play').disabled=seek.disabled=false;paint();
  }catch(err){
    if(ticket===version){status('Unable to load frames. Choose a different scene or refresh.');console.error(err);}
  }
}
function paint(){
  if(!frameSet)return;
  const f=+seek.value, id=+scene.value, dir=id%2?-1:1;
  const names=['truth',a.value,b.value];
  canvases.forEach((c,i)=>{
    const sx=ray?0:f*width,sy=ray?f*height:study.models.indexOf(names[i])*height;
    const ctx=c.getContext('2d');
    ctx.imageSmoothingEnabled=false;
    if(magnify)ctx.drawImage(frameSet[i],sx+Number($('cropX').value),sy+Number($('cropY').value),22,22,0,0,width,height);
    else ctx.drawImage(frameSet[i],sx,sy,width,height,0,0,width,height);
  });
  $('time').textContent='Frame '+String(ray?f+1:f).padStart(2,'0')+' / '+(ray?17:last);
  const pos=dir*(ray?4+f:route.value==='return'&&f>6?12-f:f);
  $('movement').textContent=(ray?'Reference yaw  ':f===0?'Last observation  ':'Camera offset  ')+(pos>0?'+':'')+pos+(ray?'°':' steps');
  plot(f);
}
function plot(f){
  const x=j=>scale(j,60,601),y=v=>155-136*(v-axisMin)/(axisMax-axisMin);
  const colors=['var(--inkA)','var(--inkB)'];
  let svg='<g font-family="system-ui,sans-serif" font-size="14" fill="var(--muted)">';
  for(let i=0;i<=4;i++){
    const val=axisMin+(axisMax-axisMin)*i/4;
    svg+='<path stroke="var(--line)" d="M60 '+y(val)+'H601"/><text x="51" y="'+(y(val)+5)+'" text-anchor="end">'+metric(val,ray?1:3)+'</text>';
    svg+='<text x="'+x(i*last/4)+'" y="180" text-anchor="middle">'+i*last/4+'</text>';
  }
  svg+='<path stroke="#819090" stroke-dasharray="4 3" d="M'+x(f)+' 10V155"/>';
  series.forEach((arr,i)=>{
    svg+='<polyline stroke="'+colors[i]+'" stroke-width="3" stroke-linejoin="round" fill="none" points="'+arr.map((v,j)=>x(j)+','+y(v)).join(' ')+'"/>';
    svg+='<circle r="5" fill="'+colors[i]+'" stroke="white" stroke-width="1.5" cx="'+x(f)+'" cy="'+y(arr[f])+'"/>';
  });
  $('chart').innerHTML=svg+'</g>';
  $('legend').innerHTML=[a.value,b.value].map((k,i)=>'<span style="--ink:'+colors[i]+'">'+labels[k]+' &nbsp;'+metric(series[i][f],ray?2:5)+'</span>').join('');
}
function shift(i){scene.selectedIndex=(scene.selectedIndex+i+count)%count;refresh();}
$('back').onclick=()=>shift(-1);
$('forward').onclick=()=>shift(1);
for(const el of [a,b]){
  el.onchange=()=>{
    if(a.value===b.value){
      const other=el===a?b:a;
      other.value=other.dataset.previous===el.value?el.dataset.previous:choices.find(k=>k!==el.value);
    }
    a.dataset.previous=a.value;b.dataset.previous=b.value;refresh();
  };
  el.dataset.previous=el.value;
}
function play(){
  if(timer)return stop();
  if(!frameSet)return;
  $('play').textContent='Ⅱ  Pause';$('play').setAttribute('aria-label','Pause frames');
  timer=setInterval(()=>{seek.value=(+seek.value+1)%(last+1);paint();},ray?150:+$('speed').value);
}
$('play').onclick=play;
if(!ray)$('speed').onchange=()=>{if(timer){stop();play();}};
else $('seed').onchange=refresh;
scene.onchange=route.onchange=refresh;
seek.oninput=()=>{stop();paint();};
$('chart').onclick=e=>{
  const rect=$('chart').getBoundingClientRect();stop();
  seek.value=Math.round(((e.clientX-rect.left)*620/rect.width-60)/541*last);paint();
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
function graph(node, steps, series, palette, precision, log=false, mark=false) {
  const transform=v=>log?Math.log10(v):v;
  const nums=series.flat().map(transform);
  const lo=Math.min(...nums),hi=Math.max(...nums);
  const x=i=>61+392*(steps[i]-steps[0])/(steps.at(-1)-steps[0]);
  const y=v=>167-135*(transform(v)-lo)/(hi-lo||1);
  let html='<svg class="spark" viewBox="0 0 494 212" font-size="12" role="img" aria-label="'+node.id+' by '+(ray?'record count':'training step')+'">';
  for(let i=0;i<=4;i++){
    const pos=167-i*135/4, tick=lo+(hi-lo)*i/4;
    html+='<path d="M61 '+pos+' H453" stroke="var(--line)"/><text x="53" y="'+(pos+4)+'" text-anchor="end" fill="var(--muted)">'+(log?10**tick:tick).toFixed(precision)+'</text>';
  }
  steps.forEach((step,i)=>{
    if(steps.length>6 && step%300 && i!==0)return;
    html+='<text x="'+x(i)+'" y="193" text-anchor="middle" fill="var(--muted)">'+step+'</text>';
  });
  series.forEach((vs,n)=>{
    const color=palette[n];
    html+='<polyline fill="none" stroke="'+color+'" stroke-width="2.4" stroke-linejoin="round" points="'+vs.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
    vs.forEach((v,i)=>{
      if(mark && vs.indexOf(Math.min(...vs))===i)html+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="7" stroke="'+color+'" fill="none"/>';
      html+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(vs.length>6?2:4)+'" fill="'+color+'"><title>'+steps[i]+' · '+v.toFixed(5)+'</title></circle>';
    });
  });
  node.innerHTML=html+'</svg>';
}
const palette=['#5549c4','#008674','#c6691a'];
function showRuns(){
  $('runDetails').innerHTML='<thead><tr><th>Training seed</th><th>Selected step</th><th>Pixel MAE ↓</th><th>Frame Δ MAE ↓</th></tr></thead><tbody>'+
    runs.map(r=>'<tr>'+htmlRow([r.seed,r.chosen,r[route.value].mae.toFixed(5),r[route.value].delta_mae.toFixed(5)])+'</tr>').join('')+'</tbody>';
}
$('aggregate').onchange=showMetrics;
$('key').innerHTML=runs.map((r,i)=>'<b style="--ink:'+palette[i]+'">'+r.seed+(i?' · A40':' · M4')+'</b>').join('');
graph($('loss'),runs[0].loss.map((v,i)=>(i+1)*50),runs.map(r=>r.loss),palette,3,true);
graph($('validation'),[300,600,900,1200,1500],runs.map(r=>r.validation),palette,4,false,true);
$('detail').onclick=()=>{
  magnify=!magnify;
  $('detail').setAttribute('aria-pressed',magnify);
  $('detail').textContent=magnify?'Full frame':'Zoom 3×';
  $('zone').hidden=!magnify;
  paint();
};
$('cropX').oninput=$('cropY').oninput=paint;
refresh();
