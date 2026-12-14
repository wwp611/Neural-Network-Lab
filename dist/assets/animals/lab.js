function createAnimalScene() {
  "use strict";
  const el=id=>document.getElementById("af-"+id);
  const cases=[...document.querySelectorAll("#animal-lab [data-af-case]")];
  const maps=[...document.querySelectorAll("#animal-lab .af-maps canvas")];
  const names=["猫","狗","野生动物"], levels=[64,32,16,8,16,32,64], N=3*64*64;
  const ids=["e0b","e1b","e2b_at","m2","u2b_at","u1b","u0b"];
  const local=!!el("manifest");
  const gpuProblem="当前浏览器未提供 WebGPU。可继续使用 CPU 实测回放，或用新版 Chrome 打开后生成。";
  const digest="616c5e7867ae4d7f8ec199499cda8281b7a489099caacb8fee3645b7411d0321";
  let frames=[], pos=0, timer=0, label="", count=24, job=0, visible=false, busy=false, net=null;
  let controller=null, running=false, networkSeed=2026;
  const notice=(message,error=false)=>{
    el("status").textContent=message;
    el("status").dataset.error=String(error);
  };
  const hint=()=>{el("hint").textContent=!navigator.gpu?gpuProblem:net?
    "已校验并加载权重。更换种子可以从新的噪声开始生成。":local?
    "文件已内嵌 46.5 MB 权重。点击开始生成后，浏览器会校验并执行模型。":
    "首次实时生成将下载 46.5 MB 权重，计算在浏览器内完成。";};
  async function readFile(name,signal) {
    if (local) {
      const text=el(name).textContent.trim();
      if(Uint8Array.fromBase64) return Uint8Array.fromBase64(text);
      const str=atob(text), a=new Uint8Array(str.length);
      for(let j=0;j<str.length;j++) a[j]=str.charCodeAt(j);
      return a;
    }
    const response=await fetch("assets/animals/"+name+".bin",{signal});
    if(!response.ok)throw Error("无法读取 "+name+"，HTTP "+response.status);
    return new Uint8Array(await response.arrayBuffer());
  }
  const plates=["before","free","target","clean","state"];
  const bandIds=["r","g","b"], bands=["红","绿","蓝"];
  let row=31,col=31,band=0,activeClass=0;
  function unpack(bytes) {
    if(bytes.length!==4626436 || String.fromCharCode(...bytes.subarray(0,4))!=="AFR2")
      throw Error("实测回放文件不完整，请重新加载。");
    const data=bytes.byteOffset%4 ? bytes.slice() : bytes;
    let k=4;
    function read(){
      const a=new Float32Array(data.buffer,data.byteOffset+k,N);
      k+=N*4;return a;
    }
    function feature(n) {
      const a=new Float32Array(n);
      for(let i=0;i<n;i++)a[i]=data[k++]/127.5-1;
      return a;
    }
    const frames=[{x:read()}];
    for(let i=0;i<24;i++) {
      const frame={x:read(),cond:read(),base:read(),layers:levels.map(s=>feature(4*s*s))};
      examine(frames[i].x,frame,i,24);
      frames.push(frame);
    }
    return frames;
  }
  // Euler integration runs backward from t=1. Keep unclipped values for the
  // pixel inspector and verify both the recorded and GPU paths pointwise.
  function examine(input,frame,i,total){
    const t=1-i/total;
    const {base,cond,x}=frame;
    const v=new Float32Array(N),free=new Float32Array(N),target=new Float32Array(N);
    const guided=frame.clean||new Float32Array(N);
    let error=0;
    for(let j=0;j<N;j++){
      v[j]=base[j]+2*(cond[j]-base[j]);
      free[j]=input[j]-t*base[j];
      target[j]=input[j]-t*cond[j];
      const endpoint=input[j]-t*v[j];
      if(!frame.clean)guided[j]=endpoint;
      error=Math.max(error,Math.abs(input[j]-v[j]/total-x[j]),Math.abs(endpoint-guided[j]));
    }
    if(!Number.isFinite(error)||error>0.0001)throw Error("本步记录与模型预测不一致，已停止展示。");
    Object.assign(frame,{v,free,target,clean:guided});
    return frame;
  }
  const put=(id,x)=>{el(id).textContent=x;};
  const pretty=x=>Math.abs(x)<.000005?"0.00000":x.toFixed(5).replace("-","−");
  const bracket=x=>x<0?"("+pretty(x)+")":pretty(x);
  const channel=(a,p)=>Uint8ClampedArray.from([0,1,2],c=>(a[c*4096+p]+1)*127.5);
  function probe(){
    const f=frames[pos];if(!f)return;
    const old=frames[Math.max(0,pos-1)].x;
    const p=row*64+col, j=p+4096*band;
    put("position","第 "+(row+1)+" 行 · 第 "+(col+1)+" 列");
    for(let id of plates){
      const m=el("mark-"+id);
      m.hidden=!pos && id!=="state" && id!=="before";
      m.style.left=(col+.5)*100/64+"%";m.style.top=(row+.5)*100/64+"%";
    }
    bandIds.forEach((id,b)=>el(id).setAttribute("aria-pressed",String(b===band)));
    const a=channel(old,p),b=channel(f.x,p);
    el("old-swatch").style.backgroundColor="rgb("+a+")";
    el("new-swatch").style.backgroundColor="rgb("+b+")";
    put("rgb","RGB ("+a.join(", ")+") → ("+b.join(", ")+")");
    if(!pos){
      put("mix","等待第一次预测");
      put("move","初始值 "+pretty(f.x[j]));
      put("change","还没有更新像素。");
      put("delta-info","点“+1”，查看网络第一次给出的方向。");
      draw(el("delta"));return;
    }
    const base=f.base[j],cond=f.cond[j],v=f.v[j],d=f.x[j]-old[j];
    put("mix",pretty(base)+" + 2 × ("+pretty(cond)+" − "+bracket(base)+") ≈ "+pretty(v));
    put("move",pretty(old[j])+" − "+bracket(v)+" ÷ "+count+" ≈ "+pretty(f.x[j]));
    put("change",bands[band]+"通道"+(d===0?"没有变化":(d>0?"增加 ":"减少 ")+pretty(Math.abs(d)))+" · "+(v<0?"预测速度为负，反向走会让数值变大。":v>0?"预测速度为正，反向走会让数值变小。":"模型在这个位置没有预测到变化。"));
    const delta=f.x.subarray(band*4096,(band+1)*4096).map((val,i)=>val-old[i+band*4096]);
    draw(el("delta"),delta,64,1,true);
    put("delta-info","本步改动图 · 金色表示增加，蓝色表示减少，颜色越亮改动越大。");
  }
  function paintStep(f){
    const before=frames[Math.max(pos-1,0)].x;
    const remaining=count-pos+1, t=remaining/count, tn=1-pos/count;
    put("condition","指定"+names[activeClass]);
    put("clock",pos?"第 "+pos+" 步 · t = "+t.toFixed(3)+" → "+tn.toFixed(3):"初始状态 · t = 1");
    put("guide","种子 "+networkSeed+" · 类别引导 2×");
    put("note-before",pos<=1?"同一份初始噪声":"来自第 "+(pos-1)+" 步");
    put("note-free",pos?"预测终图":"尚未计算");
    put("note-target",pos?"预测终图":"尚未计算");
    put("note-clean",pos?"按当前速度走到 t = 0":"尚未计算");
    put("note-state",pos===count?"最终生成图":pos?"送入第 "+(pos+1)+" 步":"等待第一次更新");
    put("fraction",!pos?"起点是随机噪声":remaining===1?"最后一步，走到终点":"本步走完差距的 1/"+remaining);
    put("explain",!pos?"模型先读入这张图、时间 t 和目标类别。点“+1”开始观察。":remaining===1?
      "此时时间只剩一个步长，右侧的结果就是这一步预测的终图。":
      "剩余 "+remaining+" 步。沿当前图到引导后终图的方向走 "+(100/remaining).toFixed(1)+"%，再用更新后的图重新预测。");
    draw(el("before"),before);
    draw(el("free"),f.free);
    draw(el("target"),f.target);
    draw(el("clean"),f.clean);
    draw(el("state"),f.x);
    const l=Number(el("layer").value),side=levels[l],s=side*side;
    maps.forEach((c,j)=>draw(c,f.layers?.[l].subarray(j*s,(j+1)*s),side,1,true));
    put("map-caption",pos ? ids[l]+" · 条件分支前 4 个通道，逐通道归一化" : "第 1 步开始显示网络输出");
    const place=l<3?"编码器在较低分辨率上逐步汇集图像信息。":l===3?"在 8 × 8 的瓶颈层，每个位置都能结合远处的信息。":"解码器把粗尺度特征和编码器保留的细节结合起来。";
    put("layer-note",pos?"当前条件为"+names[activeClass]+"，输入时间为 "+t.toFixed(3)+"。"+place:"选择一个采样步骤查看激活。");
    probe();
  }
  function bindProbe(){
    for(const id of plates){
      const c=el(id);
      c.onclick=e=>{
        const r=c.getBoundingClientRect();
        if(!r.width||!r.height)return;
        pause();
        col=Math.max(0,Math.min(63,Math.floor((e.clientX-r.left)*64/r.width)));
        row=Math.max(0,Math.min(63,Math.floor((e.clientY-r.top)*64/r.height)));
        probe();
      };
      c.onkeydown=e=>{
        const d={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
        if(!d)return;e.preventDefault();pause();
        row=Math.max(0,Math.min(63,row+d[1]));col=Math.max(0,Math.min(63,col+d[0]));probe();
      };
    }
    bandIds.forEach((id,b)=>el(id).onclick=()=>{pause();band=b;probe();});
  }
  function draw(canvas,a,side=64,scale=1,mono=false) {
    if(canvas.width!==side) canvas.width=canvas.height=side;
    const ctx=canvas.getContext("2d");
    if(!a){ctx.clearRect(0,0,side,side);return;}
    const m=side*side,img=ctx.createImageData(side,side), d=img.data;
    if(mono){
      scale=1e-5;
      for(const val of a)scale=Math.max(Math.abs(val),scale);
    }
    for(let i=0;i<m;i++){
      if(mono) {
        const v=a[i]/scale, a0=Math.abs(v);
        d[4*i]=28+a0*(v<0?56:220);
        d[4*i+1]=38+a0*(v<0?113:158);
        d[4*i+2]=66+a0*(v<0?181:47);
      }else{
        for(let z=0;z<3;z++) d[i*4+z]=127.5*(1+a[z*m+i]/scale);
      }
      d[4*i+3]=255;
    }
    ctx.putImageData(img,0,0);
  }
  function render(i) {
    const last=frames.length-1;
    pos=Math.min(Math.max(0,i),Math.max(0,last));
    el("range").max=running?count:Math.max(0,last);
    el("range").value=pos;
    el("count").textContent=pos+" / "+count+" 步";
    el("name").textContent=label;
    el("back").disabled=busy||pos===0;
    el("fwd").disabled=busy||pos>=last;
    el("range").disabled=el("play").disabled=busy||last<1;
    el("save").disabled=last<0;
    const f=frames[pos];
    if(!f)return;
    paintStep(f);
  }
  function pause(){clearTimeout(timer);timer=0;el("play").textContent="播放";}
  function play(){
    pause();
    if(busy||frames.length<2||!visible)return;
    if(pos===frames.length-1)render(0);
    el("play").textContent="暂停";
    const next=()=>{
      render(pos+1);
      if(pos>=frames.length-1) pause();
      else timer=setTimeout(next,Number(el("rate").value));
    };
    timer=setTimeout(next,Number(el("rate").value));
  }
  function setBusy(value,live=false){
    busy=value;
    running=live&&value;
    for(const id of ["class","seed","steps","random","run"])el(id).disabled=value;
    for(const b of cases)b.disabled=running;
    el("stop").hidden=!running;
    render(pos);
  }
  function selectCase(cls){cases.forEach((b,i)=>b.setAttribute("aria-pressed",String(i===cls)));}
  function begin(live) {
    pause();
    controller?.abort();
    controller=new AbortController();
    setBusy(true,live);
    return ++job;
  }
  function cancel(){
    pause();
    if(!busy)return;
    job++;controller?.abort();
    notice("已停止。已完成的步骤仍可查看。");
    setBusy(false);
  }
  async function replay(cls){
    if(running)return;
    const id=begin(false);
    notice("正在读取 CPU 实测回放…");
    try{
      const bytes=await readFile("trace-"+cls,controller.signal);
      if(id!==job)return;
      const keepStep=frames.length===25&&label.includes("CPU");
      frames=unpack(bytes);activeClass=cls;
      count=24;networkSeed=2026;
      if(!keepStep)pos=16;
      label=names[cls]+" · CPU 回放";
      selectCase(cls);
      el("class").value=String(cls);
      el("seed").value="2026";
      el("steps").value="24";
      notice("CPU 实测回放 · "+names[cls]+" · 种子 2026 · 24 步。点播放或拖动滑块查看生成过程。");
    }catch(e){if(id===job)notice("回放加载失败。"+e.message,true);}
    finally{if(id===job)setBusy(false);}
  }
  async function model(id,signal){
    if(net)return net;
    if(!navigator.gpu || !crypto.subtle) throw Error(gpuProblem);
    const adapter=await navigator.gpu.requestAdapter();
    if(!adapter)throw Error(gpuProblem);
    signal.throwIfAborted();
    const raw=new Uint8Array(46455942);
    for(let i=0;i<3;i++){
      notice("读取预训练权重 "+(i+1)+" / 3 · 共 46.5 MB");
      const chunk=await readFile("model-"+i,signal);
      if(chunk.length!==15485314)throw Error("权重分块大小不符，请重试。");
      raw.set(chunk,i*15485314);
      signal.throwIfAborted();
    }
    const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",raw));
    if(Array.from(hash,x=>x.toString(16).padStart(2,"0")).join("")!==digest)throw Error("权重校验失败，已取消执行。");
    const manifest=local ? JSON.parse(el("manifest").textContent):
      await (await fetch("assets/animals/manifest.json",{signal})).json();
    if(manifest.n*2!==raw.length||manifest.names.join()!=="cat,dog,wild")throw Error("模型与类别清单不一致。");
    signal.throwIfAborted();
    notice("权重已校验，正在准备 WebGPU…");
    const device=await adapter.requestDevice();
    try {
      signal.throwIfAborted();
      device.pushErrorScope("validation");
      const runner=new animalRuntime.ImageDiffusion(device,manifest,animalRuntime.f16ToF32(new Uint16Array(raw.buffer)));
      runner.plan(2,64,64);
      const error=await device.popErrorScope();
      if(error)throw Error(error.message);
      signal.throwIfAborted();
      device.lost.then(()=>{
        if(net===runner){net=null;cancel();notice("WebGPU 连接已断开，可重新生成。",true);hint();}
      });
      net=runner;hint();
      return net;
    }catch(e){device.destroy();throw e;}
  }
  async function generate(event){
    event.preventDefault();
    if(busy)return;
    const cls=Number(el("class").value),seed=Number(el("seed").value),steps=Number(el("steps").value);
    const id=begin(true);
    notice("正在检查 WebGPU…");
    try{
      const runner=await model(id,controller.signal);
      if(id!==job)return;
      selectCase(-1);
      activeClass=cls;label=names[cls]+" · WebGPU";
      networkSeed=seed;
      frames=[{x:animalRuntime.gaussian(N,seed)}];count=steps;
      render(0);
      const start=performance.now();
      runner.device.pushErrorScope("validation");
      let ok,err;
      try {
        ok=await runner.sample({cls,steps,seed,cfg:2,noise:frames[0].x,
          shouldStop:()=>id!==job,
          onStep:async i=>{
            if(id!==job)return;
            const f=await runner.capture();
            if(id!==job)return;
            const prev=frames[i].x;
            examine(prev,f,i,steps);
            frames.push(f);render(i+1);
            notice("WebGPU 实时生成 · "+names[cls]+" · 种子 "+seed+" · 第 "+(i+1)+" 步");
          }});
      }finally{err=await runner.device.popErrorScope();}
      if(id!==job)return;
      if(err)throw Error(err.message);
      if(ok)notice("WebGPU 生成完成 · "+names[cls]+" · 种子 "+seed+" · "+steps+" 步 · 采样用时 "+((performance.now()-start)/1000).toFixed(2)+" 秒。可拖动滑块查看每一步。");
    }catch(e){if(id===job)notice("实时生成未完成。"+e.message,true);}
    finally{if(id===job)setBusy(false);}
  }
  bindProbe();
  cases.forEach((b,i)=>b.addEventListener("click",()=>replay(i)));
  el("play").onclick=()=>timer?pause():play();
  el("range").oninput=e=>{pause();render(Number(e.target.value));};
  el("back").onclick=()=>{pause();render(pos-1);};
  el("fwd").onclick=()=>{pause();render(pos+1);};
  el("layer").onchange=()=>render(pos);
  el("random").onclick=()=>{el("seed").value=String(crypto.getRandomValues(new Uint32Array(1))[0]);};
  el("generate").onsubmit=generate;
  el("stop").onclick=cancel;
  el("save").onclick=()=>{
    const a=document.createElement("a");
    a.download="animal-"+label.split(" ")[0]+"-"+networkSeed+"-"+pos+".png";
    a.href=el("state").toDataURL("image/png");a.click();
  };
  return {setVisible(v){
    if(visible===v)return;
    visible=v;
    if(!v){cancel();return;}
    hint();
    if(!frames.length)replay(0);
  }};
}
