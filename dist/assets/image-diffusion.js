function createImageDiffusion(bridge) {
  let scene;
  return {setVisible(show) {
    if (show && !scene) scene = makeImageLab(bridge);
    scene?.visible(show);
  }};
}

function makeImageLab(bridge) {
  const el = key => document.getElementById("im-"+key);
  const put = (key,text) => { el(key).textContent=text; };
  const on = (key,fn) => el(key).addEventListener("click",fn);
  const pressed = (button,yes) => button.setAttribute("aria-pressed",String(yes));
  const limit = (x,min,max) => Math.min(max,Math.max(min,x));
  const {steps,sizes,channels} = mono;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const button = (title,fn) => {
    const b=document.createElement("button");
    b.type="button"; b.setAttribute("aria-label",title); b.onclick=fn;
    return b;
  };
  const canvas = size => {
    const c=document.createElement("canvas"); c.width=c.height=size;
    c.setAttribute("aria-hidden","true");
    return c;
  };
  const ctxs=new WeakMap();
  function plot(c,arr,range=1,feature=false) {
    if (!ctxs.has(c)) {
      const g=c.getContext("2d");
      ctxs.set(c,{g,im:g.createImageData(c.width,c.height)});
    }
    const {g,im}=ctxs.get(c);
    if (feature) {
      range=.000001;
      for (const x of arr) range=Math.max(range,Math.abs(x));
    }
    for (let i=0,p=0;i<arr.length;i++,p+=4) {
      const v=limit(arr[i]/range,-1,1), a=Math.abs(v);
      if (feature) {
        im.data[p]=244-a*(v<0?31:207);
        im.data[p+1]=247-a*(v<0?142:158);
        im.data[p+2]=255-a*(v<0?221:37);
      } else {
        const u=.5+.5*v;
        im.data[p]=12+240*u; im.data[p+1]=18+236*u; im.data[p+2]=34+221*u;
      }
      im.data[p+3]=255;
    }
    g.putImageData(im,0,0);
  }
  let restore=false, source=bridge.sample(), sourceLabel=7, label=2, seed=3;
  let job=0, worker, opts, frames=[], result, position=0, wantPlay=false;
  let active=false, started=false, timer, fileNumber=0, pixel=-1;
  let layer=3, channel=[0,1,0,0,1,2];
  const digitButtons=Array.from({length:10},(_,i)=>{
    const b=button("数字 "+i,()=>{ if (label!==i) {label=i; run();} });
    b.textContent=i;
    el("digits").append(b);
    return b;
  });
  const film=[0,9,16,22,27,31,36].map(k=>{
    const b=button("查看第 "+k+" 步",()=>seek(k)), c=canvas(28);
    b.append(c,k===steps ? "成图" : k===0 ? "起点" : "第 "+k+" 步");
    el("film").append(b);
    return {b,c,k};
  });
  const names=["输入卷积","下采样 1","下采样 2","中间层","上采样 1","上采样 2"];
  const maps=names.map((name,i)=>{
    const b=button(name,()=>{pause(); layer=i; buildChannels(); render();}), c=canvas(sizes[i]);
    const small=document.createElement("small");
    small.textContent=sizes[i]+"×"+sizes[i]+" · "+channels[i]+" 通道";
    b.append(c,name,small); el("layers").append(b);
    return {b,c};
  });
  let channelButtons=[];
  function buildChannels() {
    const container=el("channels");
    container.replaceChildren();
    channelButtons=Array.from({length:channels[layer]},(_,j)=>{
      const b=button("通道 "+(j+1),()=>{pause(); channel[layer]=j; render();});
      const c=canvas(sizes[layer]);
      b.append(c,j+1); container.append(b);
      return {b,c};
    });
  }
  function showMaps(frame) {
    if (!el("inspect").open) return;
    const single=(i,j)=>{
      const area=sizes[i]**2;
      return frame.layers[i].subarray(j*area,(j+1)*area);
    };
    maps.forEach(({b,c},i)=>{
      plot(c,single(i,channel[i]),1,true); pressed(b,i===layer);
    });
    channelButtons.forEach(({b,c},j)=>{
      plot(c,single(layer,j),1,true); pressed(b,j===channel[layer]);
    });
    put("layer-name",names[layer]+" · 通道 "+(channel[layer]+1)+" / "+channels[layer]);
    put("explain","时间步 t = "+frame.t+"，目标数字 "+label+"。左边两次下采样提取笔画，右边两次上采样结合先前保留的细节，最后由输出卷积预测噪声。每一步复用同一套权重。");
  }
  function pixelInfo(frame) {
    const show=pixel>=0;
    el("pixel").hidden=el("cursor").hidden=!show;
    if (!show) return;
    const col=pixel%28, row=Math.floor(pixel/28);
    const cursor=el("cursor");
    cursor.style.left=(col*100/28)+"%"; cursor.style.top=(row*100/28)+"%";
    put("at","第 "+(row+1)+" 行 · 第 "+(col+1)+" 列");
    const container=el("numbers"); container.replaceChildren();
    for (const [name,value] of [["输入",frame.x],["预测噪声",frame.noise],["预估成图",frame.clean],[position===steps ? "最终值" : "下一步",frame.next]]) {
      const span=document.createElement("span"), num=document.createElement("b");
      num.textContent=value[pixel].toFixed(3); span.append(name,num);
      container.append(span);
    }
  }
  function controls() {
    const ended=position===steps;
    put("play",wantPlay ? "暂停" : ended ? "重播" : "播放");
    pressed(el("play"),wantPlay);
    el("prev").disabled=!position;
    el("next").disabled=ended || (frames.length<=position+1 && frames.length<steps);
    el("seek").value=position;
    el("seek").style.setProperty("--filled",position/steps*100+"%");
    put("step",position+" / "+steps);
    const near=film.reduce((a,b)=>Math.abs(a.k-position)<=Math.abs(b.k-position)?a:b);
    film.forEach(item=>pressed(item.b,item===near));
  }
  function render() {
    controls();
    const done=position===steps, frame=frames[Math.min(position,steps-1)];
    if (!frame) return;
    plot(el("image"),done ? frame.next : frame.x);
    plot(el("noise"),frame.noise,2);
    plot(el("clean"),frame.clean);
    put("title",done ? (restore ? "去噪结果" : "生成结果") : position===0 ? (restore?"加噪后的图片":"随机噪声") : "去噪中的图像");
    put("time",done ? "36 步完成" : "t = "+frame.t);
    put("guide-title",done ? "最后一步的计算" : "预测第 "+(position+1)+" 步");
    put("caption",pixel!==-1 ? "已跟踪选中像素，拖动进度条看变化" : "点击像素，查看它在这一步的变化");
    pixelInfo(frame); showMaps(frame);
  }
  function pause() {
    wantPlay=false;
    clearTimeout(timer); controls();
  }
  function seek(k) {
    if (!frames.length) return;
    pause(); position=limit(k,0,frames.length===steps ? steps : frames.length-1); render();
  }
  function queue() {
    clearTimeout(timer);
    if (!wantPlay || !active || !frames.length) return;
    timer=setTimeout(()=>{
      if (!wantPlay || !active) return;
      if (position+1>=frames.length && frames.length<steps) { queue(); return; }
      position++;
      if (position>=steps) { position=steps; wantPlay=false; }
      render();
      if (wantPlay) queue();
    },230/Number(el("speed").value));
  }
  function play() {
    if (position===steps) position=0;
    wantPlay=true;
    render(); queue();
  }
  function report(text) {
    el("notice").hidden=!text;
    put("notice",text);
  }
  function failure() {
    pause();
    worker?.terminate(); worker=undefined;
    el("loading").hidden=false;
    el("loading").replaceChildren(button("重试加载模型",run));
    el("loading").firstChild.textContent="重试加载模型";
    put("title","暂时无法加载模型");
    put("inference","请检查网络后重试");
  }
  function receive({data}) {
    if (data.id!==job) return;
    if (data.error) return failure();
    const {k,frame}=data;
    frames[k]=frame;
    for (const item of film) {
      if (k===item.k || item.k===steps && k===steps-1) {
        plot(item.c,k===item.k ? frame.x : frame.next);
        item.b.disabled=false;
      }
    }
    if (k===0) {
      el("loading").hidden=true;
      el("play").disabled=el("seek").disabled=el("inspect").inert=false;
      render(); queue();
    }
    if (k===position+1) controls();
    if (k===steps-1) {
      result=frame.next.map(x=>(x+1)/2);
      const guessed=bridge.recognize(result);
      put("inference","目标 "+label+"　CNN 识别为 "+guessed);
      el("inference").classList.toggle("miss",guessed!==label);
      el("classify").disabled=false;
      if (reduced && !wantPlay && position===0) seek(steps);
      controls();
    } else if (k%5===0) put("inference","计算中 "+(k+1)+" / "+steps);
  }
  function run() {
    pause();
    ++job;
    frames=[]; result=null; position=0; pixel=-1;
    wantPlay=!reduced && active;
    report("");
    opts={label,seed,start:restore ? Number(el("strength").value) : 999,source:restore ? source : null};
    pressed(el("create"),!restore); pressed(el("restore"),restore);
    digitButtons.forEach((b,i)=>pressed(b,i===label));
    el("inputs").hidden=!restore;
    el("inference").classList.remove("miss");
    put("source-title",restore ? "原始图片" : "初始噪声");
    put("seed","噪声种子 "+seed);
    el("revert").hidden=seed===3;
    put("seed-info","当前噪声种子 "+seed+"，生成结果可能与目标不同。");
    put("title","准备图像");
    put("time","");
    put("guide-title","这一步的计算");
    put("inference","正在计算…");
    put("loading",started ? "正在计算…" : "加载 MonoDiffuse…");
    el("loading").hidden=false;
    el("pixel").hidden=el("cursor").hidden=true;
    el("classify").disabled=el("play").disabled=el("seek").disabled=el("inspect").inert=true;
    for (const item of film) {
      item.c.getContext("2d").clearRect(0,0,28,28); item.b.disabled=true;
    }
    const input=mono.initial(opts);
    plot(el("source"),restore ? source.map(v=>2*v-1) : input);
    plot(el("image"),input);
    for (const id of ["clean","noise"]) el(id).getContext("2d").clearRect(0,0,28,28);
    controls();
    el("inspect").open=false;
    if (!worker) {
      try {
        worker=new Worker("assets/mono/worker.js?v=1");
        worker.onmessage=receive;
        worker.onerror=failure;
      } catch { failure(); return; }
    }
    worker.postMessage({id:job,options:opts}); started=true;
  }
  on("prev",()=>seek(position-1)); on("next",()=>seek(position+1));
  on("play",()=>wantPlay ? pause() : play());
  el("seek").addEventListener("input",e=>seek(Number(e.target.value)));
  el("speed").addEventListener("change",queue);
  on("create",()=>{ if (restore) { ++fileNumber; restore=false; run(); } });
  on("restore",()=>{ if (!restore) { restore=true; label=sourceLabel; run(); } });
  on("reset",()=>{seed=3; run();});
  on("random",()=>{seed=4+Math.floor(Math.random()*999999);run();});
  on("classify",()=>{if (result) bridge.send(result,label);});
  el("strength").addEventListener("change",run);
  el("inspect").addEventListener("toggle",()=>{
    if (el("inspect").open) { pause(); buildChannels(); render(); }
  });
  on("dismiss",()=>{pixel=-1;render();});
  on("image",event=>{
    const r=el("image").getBoundingClientRect();
    if (!frames.length) return;
    pause();
    const x=limit(Math.floor(28*(event.clientX-r.left)/r.width),0,27);
    const y=limit(Math.floor(28*(event.clientY-r.top)/r.height),0,27);
    pixel=y*28+x; render();
  });
  el("image").addEventListener("keydown",e=>{
    if (!frames.length) return;
    if (e.key===" ") {e.preventDefault(); return wantPlay?pause():play();}
    if (!["ArrowDown","ArrowUp","ArrowRight","ArrowLeft","Enter","Escape"].includes(e.key)) return;
    e.preventDefault(); pause();
    if (pixel<0) pixel=406;
    if (e.key==="Escape") pixel=-1;
    else {
      const row=limit(Math.floor(pixel/28)+(e.key==="ArrowDown")-(e.key==="ArrowUp"),0,27);
      const col=limit(pixel%28+(e.key==="ArrowRight")-(e.key==="ArrowLeft"),0,27);
      pixel=row*28+col;
    }
    render();
  });
  function useImage(input,known) {
    if (Math.max(...input)-Math.min(...input)<.07) {
      report("图片过于单一，请换一张有清晰笔画的数字图。"); return;
    }
    source=input; restore=true;
    label=sourceLabel=known ?? bridge.recognize(input);
    run();
    if (known==null) report("CNN 把原图识别为 "+label+"，你可以点击上方数字更改生成目标。");
  }
  on("example",()=>{++fileNumber;useImage(bridge.sample(),7);});
  el("file").addEventListener("change",event=>{
    const file=event.target.files[0];
    event.target.value="";
    if (!file) return;
    if (!/^image\/(png|webp|jpeg)$/.test(file.type)) return report("请选择 PNG、JPEG 或 WebP 格式的数字图片。");
    const seq=++fileNumber;
    const url=URL.createObjectURL(file), image=new Image();
    const invalid=()=>{ if (seq===fileNumber) report("未能读取图片，请更换 PNG、JPEG 或 WebP 文件。"); };
    image.onload=()=>{
      URL.revokeObjectURL(url);
      if (seq!==fileNumber) return;
      try { useImage(bridge.resize(image)); } catch { invalid(); }
    };
    image.onerror=()=>{URL.revokeObjectURL(url); invalid();};
    image.src=url;
  });
  const paper=el("paper"), pen=paper.getContext("2d",{willReadFrequently:true});
  let stroke=null;
  function clear() {
    pen.fillStyle="#000"; pen.fillRect(0,0,280,280);
    el("use").disabled=true; stroke=null;
  }
  on("draw",()=>{++fileNumber; pause(); clear(); el("pad").showModal();});
  on("clear",clear); on("cancel",()=>el("pad").close());
  on("use",()=>{
    const c=canvas(28), g=c.getContext("2d");
    g.imageSmoothingQuality="high";
    g.drawImage(paper,0,0,28,28);
    const pixels=g.getImageData(0,0,28,28).data;
    el("pad").close(); useImage(Float32Array.from({length:784},(_,i)=>pixels[4*i]/255));
  });
  function point(e) {
    const rect=paper.getBoundingClientRect();
    return [(e.clientX-rect.left)/rect.width*280,(e.clientY-rect.top)/rect.height*280];
  }
  function ink(e) {
    const p=point(e);
    pen.beginPath(); pen.lineCap="round"; pen.lineWidth=25; pen.strokeStyle="white";
    pen.moveTo(...stroke.xy); pen.lineTo(...p); pen.stroke();
    stroke.xy=p; el("use").disabled=false;
  }
  paper.addEventListener("pointerdown",e=>{
    if (stroke || e.button!==0) return;
    paper.setPointerCapture(e.pointerId); stroke={id:e.pointerId,xy:point(e)}; ink(e);
  });
  paper.addEventListener("pointermove",e=>{if (stroke?.id===e.pointerId) ink(e);});
  paper.addEventListener("lostpointercapture",()=>{stroke=null;});
  document.addEventListener("visibilitychange",()=>{if (document.hidden) pause();});
  return {visible(show) {
    active=show;
    if (!show) { pause(); ++fileNumber; if (el("pad").open) el("pad").close(); return; }
    if (!started) run();
    else render();
  }};
}
