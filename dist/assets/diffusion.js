function createParticleScene() {
  let scene;
  return {setVisible(show) {
    if (show && !scene) scene = setupParticleLab();
    scene?.setVisible(show);
  }};
}

function setupParticleLab() {
  const {steps, count, theta} = particleMath;
  const byId = id => document.getElementById("diff-" + id);
  const set = (id, value) => {
    const node = byId(id);
    if (node.textContent !== String(value)) node.textContent = value;
  };
  const press = (id, value) => byId(id).setAttribute("aria-pressed", String(value));
  const on = (id, fn) => byId(id).addEventListener("click", fn);
  const shapes = ["spiral","moons","rings","heart"];
  const palette = ["#6244d2","#5546e2","#394ada","#344fe9","#2563e2","#1673d4","#0988bd","#00999f","#00a499"];
  const canvas = byId("canvas"), ctx = canvas.getContext("2d");
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const cache = new Map(), weights = new Map();
  let width, height, scale, ratio;
  let shape = "spiral", seed = 42, checkpoint = 2, forward = false, centers, drawingId = 0;
  let worker, request = 0, frames, model, reference, bins, selection = -1;
  let visible = false, playing = false, busy = false, sketch = false;
  let cursor = 0, lastTick, raf, strokes = [], activePointer;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const timeAt = p => forward ? p : steps - p;
  const offset = t => 2 * count * t;
  const px = x => width / 2 + x * scale;
  const py = y => height / 2 - y * scale;
  const pair = (x,y) => "(" + x.toFixed(3) + ", " + y.toFixed(3) + ")";
  const number = n => String(n).padStart(2,"0");
  const custom = () => shape === "draw";

  function miniature(el, array, start = 0, icon = false) {
    const w = el.width, h = el.height, z = Math.min(w,h) / (icon ? 4.8 : 5.3);
    const g = el.getContext("2d");
    g.clearRect(0,0,w,h);
    g.globalAlpha = icon ? .78 : .69;
    const n = icon ? array.length / 2 : count;
    for (let i=0; i<n; i++) {
      const j = start + 2*i, x = array[j], y = array[j+1];
      g.fillStyle = palette[clamp(Math.floor(4.5 + 2.3*x + y),0,8)];
      g.beginPath();
      g.arc(w/2 + z*x, h/2 - z*y, icon ? 2.05 : 1.62, 0, Math.PI*2);
      g.fill();
    }
  }
  for (const id of shapes) {
    miniature(byId(id).querySelector("canvas"), particleMath.target(id,321,null,490), 0, true);
    on(id, () => { if (!sketch) { shape = id; loadRun(); } });
  }
  const milestones = [0, 37, 53, 66, 80];
  const film = milestones.map((_, i) => {
    const button = document.createElement("button"), tile = document.createElement("canvas");
    const label = document.createElement("span");
    button.type = "button";
    tile.width = 380; tile.height = 208;
    tile.setAttribute("aria-hidden","true");
    button.append(tile,label);
    byId("film").append(button);
    button.onclick = () => seek(film[i].p);
    return {button,tile,label};
  });
  function buildFilm() {
    film.forEach((item, i) => {
      item.p = forward ? steps - milestones[milestones.length-1-i] : milestones[i];
      const t = timeAt(item.p);
      item.label.textContent = "t = " + t;
      item.button.setAttribute("aria-label","跳到 t = " + t);
      miniature(item.tile, frames, offset(t));
    });
  }
  let pickedValue = null;
  const grids = ["位置与时间 · 32", "隐藏层 1 · 40", "隐藏层 2 · 40", "输出 v · 2"].map(title => {
    const box = document.createElement("div"), grid = document.createElement("canvas");
    box.append(grid, title); grid.width = 176; grid.height = 110;
    byId("network").append(box);
    grid.tabIndex = 0;
    grid.setAttribute("aria-label",title + "，用左右键查看数值");
    const i = byId("network").children.length - 1;
    function chooseCell(j) {
      if (!model?.layers || forward || busy) return;
      pickedValue = [i,clamp(j,0,model.layers[i].length-1)];
      lastDetail = null; render();
    }
    grid.addEventListener("pointerdown",e => {
      const rect=grid.getBoundingClientRect(), x=(e.clientX-rect.left)*176/rect.width, y=(e.clientY-rect.top)*110/rect.height;
      const col=Math.floor(x/22), row=Math.floor((y-(i===0 ? 11 : 0))/22);
      chooseCell(i===3 ? Number(x>88) : Math.max(0,row)*8+col);
    });
    grid.addEventListener("keydown",e => {
      if (!["ArrowLeft","ArrowRight"].includes(e.key)) return;
      e.preventDefault();
      chooseCell(pickedValue?.[0]===i ? pickedValue[1] + (e.key==="ArrowRight" ? 1 : -1) : 0);
    });
    return grid;
  });
  function inspect(t, t2, x, y) {
    if (!byId("inspect").open) return;
    byId("network").hidden = forward || custom();
    byId("feature").hidden = forward || custom();
    const a = theta(t);
    if (forward) {
      const k = 2*selection, j = offset(steps) + k;
      set("formula","正向加噪把原始点与固定噪声按不同权重混合。这里用同一份噪声展示各时刻的分布。");
      set("values","t = " + t + " 时，原始点 " + pair(frames[k],frames[k+1]) + " × " + Math.cos(a).toFixed(4) +
        " + 噪声 " + pair(frames[j],frames[j+1]) + " × " + Math.sin(a).toFixed(4) + " = " + pair(x,y));
      return;
    }
    const v = model.predict(x,y,a), delta = theta(t2) - a;
    if (model.layers) {
      model.layers.forEach((layer,i) => {
        const g = grids[i].getContext("2d");
        g.clearRect(0,0,176,110);
        const r = i === 3 ? 48 : 20;
        const x0 = i === 3 ? 36 : 1, y0 = i === 3 ? 31 : i === 0 ? 12 : 1;
        layer.forEach((value,j) => {
          g.fillStyle = value < 0 ? "#c16923" : "#354add";
          g.globalAlpha = .08 + .92 * Math.min(1,Math.abs(value));
          const gx=x0+(r+2)*(j%8), gy=y0+(r+2)*Math.floor(j/8);
          g.fillRect(gx,gy,r,r);
          if (pickedValue?.[0]===i && pickedValue[1]===j) {
            g.strokeStyle="#161e44"; g.lineWidth=3; g.globalAlpha=1;
            g.strokeRect(gx+1,gy+1,r-2,r-2);
          }
        });
      });
    }
    if (model.layers) {
      if (pickedValue) {
        const [i,j] = pickedValue;
        const name = ["输入编码","隐藏层 1","隐藏层 2","输出 v"][i];
        set("feature",name + " · 第 " + (j+1) + " 格　" + model.layers[i][j].toFixed(5));
      } else set("feature","点击方格查看具体数值");
    }
    set("formula",custom() ? "手绘模式用笔迹采样点构成高斯混合分布，直接估计 v，不训练新网络。" :
      "每格是这个粒子在该层的一个数值。蓝色为正，橙色为负，颜色越深绝对值越大。所有粒子共享这个网络的 3,042 个参数。");
    set("values","t = " + t + " 时预测 v = " + pair(...v) + "。将位置 " + pair(x,y) + " × " + Math.cos(delta).toFixed(5) +
      " − v × " + (-Math.sin(delta)).toFixed(5) + "，得到 t = " + t2 + " 的位置。");
  }
  function describe(p) {
    const end = p === steps, t = timeAt(end ? p-1 : p), t2 = timeAt(end ? p : p+1);
    const j = offset(t) + selection*2, k = offset(t2) + selection*2;
    const x = frames[j], y = frames[j+1], u = frames[k], v = frames[k+1];
    set("time","t = " + number(timeAt(p)));
    set("caption",!forward && byId("arrows").checked ? (end ? "箭头显示最后一步的方向" : "箭头显示去噪方向") : "点击粒子，跟踪它的移动");
    set("counter",p + " / " + steps);
    byId("seek").value = p;
    byId("seek").style.setProperty("--filled",(100*p/steps)+"%");
    byId("back").disabled = p === 0;
    byId("step").disabled = end;
    set("index", "#" + (selection+1));
    set("current-label",end ? "上一步位置" : "当前位置");
    set("shift-label",end ? "最后一步位移" : "这一步的位移");
    set("next-label",end ? "当前位置" : "下一步位置");
    set("current",pair(x,y));
    set("shift",pair(u-x,v-y));
    set("result",pair(u,v));
    set("explanation",forward ? "橙色轨迹记录这个点怎样从原始图案走向随机噪声。" :
      end ? (custom() ? "橙色轨迹记录这个点从随机噪声到手绘图案的路径。" : "切换训练步数，对比同一个起点最后落在哪儿。") :
      "橙色轨迹是它走过的路。当前位置加上这一步的位移，就得到下一步位置。");
    byId("inspect").querySelector("summary").textContent = end ? "这个粒子的最后一步怎么算？" : "这个粒子下一步怎么算？";
    const nearest = film.reduce((a,b) => Math.abs(a.p-p) <= Math.abs(b.p-p) ? a : b);
    for (const item of film) item.button.setAttribute("aria-pressed", String(nearest===item));
    inspect(t,t2,x,y);
  }

  function resize() {
    if (!visible) return;
    width = canvas.clientWidth; height = canvas.clientHeight;
    if (!width || !height) return;
    ratio = Math.min(2, window.devicePixelRatio || 1);
    scale = Math.min((width-18)/4.9, (height-72)/4.95);
    canvas.width = Math.round(width*ratio); canvas.height = Math.round(height*ratio);
    ctx.setTransform(ratio,0,0,ratio,0,0);
    render();
  }
  function drawArrows(t) {
    const a = theta(t), d = theta(t-1) - a, s = Math.sin(d), c = Math.cos(d)-1;
    const gap = width > 500 ? 36 : 29;
    ctx.beginPath();
    for (let i=width/2 % gap; i<width; i+=gap) {
      for (let j=height/2 % gap; j<height; j+=gap) {
        const x = (i-width/2)/scale, y = (height/2-j)/scale;
        const v = model.predict(x,y,a);
        let u = c*x + s*v[0], w = -c*y - s*v[1];
        const mag = Math.hypot(u,w);
        if (mag < .00008) continue;
        u /= mag; w /= mag;
        const l = 4 + Math.min(5,mag*290), ex = i+u*l, ey = j+w*l;
        ctx.moveTo(i-u*l,j-w*l); ctx.lineTo(ex,ey);
        ctx.moveTo(ex-4*u-3*w, ey-4*w+3*u); ctx.lineTo(ex,ey); ctx.lineTo(ex-4*u+3*w,ey-4*w-3*u);
      }
    }
    ctx.strokeStyle = "#495b9770"; ctx.lineWidth = 1.15; ctx.stroke();
  }
  function drawSketch() {
    const side = scale * 4.36;
    ctx.save();
    ctx.setLineDash([5,6]);
    ctx.strokeStyle = "#a4b2e6"; ctx.lineWidth = 1.3;
    ctx.strokeRect((width-side)/2,(height-side)/2,side,side);
    ctx.restore();
    ctx.strokeStyle = "#4355df"; ctx.fillStyle = "#4355df"; ctx.lineWidth = 4;
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    for (const line of strokes) {
      ctx.beginPath();
      for (const [x,y] of line) ctx.lineTo(px(x),py(y));
      ctx.stroke();
      if (line.length === 1) {
        ctx.beginPath(); ctx.arc(px(line[0][0]),py(line[0][1]),2,0,Math.PI*2); ctx.fill();
      }
    }
    if (!strokes.length) {
      ctx.textAlign = "center"; ctx.font = "15px system-ui"; ctx.fillStyle = "#64749b";
      ctx.fillText("在虚线框内画图，可以分多笔",width/2,height/2);
    }
  }
  let lastDetail;
  function render() {
    if (!visible || !width) return;
    ctx.clearRect(0,0,width,height);
    if (sketch) return drawSketch();
    if (!frames || busy) return;
    const p = Math.min(steps,Math.floor(cursor)), t = timeAt(p), m = offset(t);
    const next = offset(timeAt(Math.min(p+1, steps))), fraction = cursor - p;
    const old = offset(timeAt(Math.max(0,p-5)));
    const xAt = i => px(frames[m+i] + fraction*(frames[next+i] - frames[m+i]));
    const yAt = i => py(frames[m+i+1] + fraction*(frames[next+i+1] - frames[m+i+1]));
    const r = clamp(scale*.021,1.24,2.45);
    if (!forward && byId("arrows").checked) drawArrows(Math.max(1,t));
    if (byId("target").checked) {
      ctx.fillStyle = "#616a8628";
      for (let i=0; i<reference.length; i+=2) ctx.fillRect(px(reference[i])-r,py(reference[i+1])-r,2*r,2*r);
    }
    for (let b=0; b<bins.length; b++) {
      const bin = bins[b];
      if (byId("trails").checked && cursor) {
        ctx.beginPath();
        for (const i of bin) {
          ctx.moveTo(px(frames[old+i]),py(frames[old+i+1]));
          ctx.lineTo(xAt(i),yAt(i));
        }
        ctx.lineWidth = r*.78; ctx.strokeStyle = palette[b]+"40"; ctx.stroke();
      }
      ctx.beginPath();
      for (const i of bin) {
        const x = xAt(i), y = yAt(i);
        ctx.moveTo(x+r,y); ctx.arc(x,y,r,0,Math.PI*2);
      }
      ctx.fillStyle = palette[b]+"ce"; ctx.fill();
    }
    const k = selection*2, x = xAt(k), y = yAt(k);
    ctx.beginPath();
    for (let i=0; i<=p; i++) {
      const j = offset(timeAt(i)) + k;
      ctx.lineTo(px(frames[j]),py(frames[j+1]));
    }
    ctx.lineTo(x,y); ctx.lineWidth = 4; ctx.strokeStyle = "#ffffffe0"; ctx.stroke();
    ctx.lineWidth = 2.25; ctx.strokeStyle = "#f07a24"; ctx.stroke();
    for (const [radius,color] of [[12,"#f47b2438"],[7.5,"white"],[5.2,"#ef7117"]]) {
      ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
    }
    const detail = p+"-"+selection;
    if (lastDetail !== detail) { describe(p); lastDetail = detail; }
  }
  function controls() {
    const lock = busy || sketch || !frames;
    byId("player").inert = lock;
    byId("film").inert = lock;
    byId("inspect").inert = lock;
    byId("another").disabled = lock;
    byId("sketch").disabled = lock;
    byId("plot").classList.toggle("sketching",sketch);
    byId("plot").classList.toggle("computing",busy);
    byId("sketchbar").hidden = !sketch;
    byId("loading").hidden = !busy;
    byId("play").disabled = lock;
    set("play",playing ? "暂停" : cursor===steps ? "重播" : "播放");
    press("play",playing);
  }
  function stop() {
    cancelAnimationFrame(raf); playing = false; lastTick = undefined;
    cursor = Math.round(cursor);
    controls(); render();
  }
  function tick(now) {
    if (!playing || !visible) return;
    if (lastTick != null) cursor += Math.min(100,now-lastTick) * .008 * Number(byId("speed").value);
    lastTick = now;
    if (cursor >= steps) { cursor = steps; stop(); return; }
    render(); raf = requestAnimationFrame(tick);
  }
  function play() {
    if (!frames || busy || sketch || !visible) return;
    if (cursor>=steps) cursor = 0;
    playing = true; controls(); lastTick = undefined;
    cancelAnimationFrame(raf); raf = requestAnimationFrame(tick);
  }
  function seek(p) {
    if (busy || sketch || !frames) return;
    cursor = clamp(p,0,steps); stop();
  }
  function choose() {
    let best = -1, picked = 0;
    for (let i=0; i<count; i++) {
      const a = 2*i, b = a + offset(steps);
      const x = frames[a], y = frames[a+1], u = frames[b], v = frames[b+1];
      if (Math.hypot(u,v)>2.03 || Math.max(Math.abs(x),Math.abs(y))>2.12) continue;
      const score = Math.hypot(x-u,y-v) + .2*Math.hypot(x,y);
      if (score>best) { picked = i; best = score; }
    }
    return picked;
  }
  function refreshLabels() {
    for (const id of shapes) press(id,shape===id);
    for (let i=0; i<3; i++) press("ck"+i,i===checkpoint);
    press("forward",forward); press("reverse",!forward);
    byId("training").hidden = forward || custom();
    byId("mode-note").hidden = !forward && !custom();
    byId("arrows-label").hidden = forward;
    set("kind",forward ? "从图案到噪声" : "手绘图案");
    set("kind-note",forward ? "给目标样本混入越来越多的高斯噪声。这个过程不需要神经网络。" : "根据你的笔迹直接估计去噪方向，无需训练新模型。");
    set("left",forward ? "原始图案" : "随机噪声"); set("right",forward ? "随机噪声" : "生成结果");
    set("seed","噪声种子 " + seed);
    set("caption","点击粒子，跟踪它的移动");
    byId("sketch").lastChild.nodeValue = custom() ? "重新画" : "自己画";
  }
  async function loadRun(compare = false) {
    const token = ++request, resume = compare ? playing : !reduce;
    worker?.terminate(); worker = null;
    busy = true; stop(); refreshLabels();
    if (!compare) cursor = reduce ? steps : 0;
    lastDetail = undefined;
    const key = [shape,custom() ? drawingId : 0,seed,forward ? "forward" : checkpoint].join("/");
    const status = byId("loading");
    set("loading","正在计算粒子轨迹…");
    function error() {
      if (token!==request) return;
      const retry = document.createElement("button");
      retry.type = "button"; retry.textContent = "重新加载模型";
      retry.onclick = () => loadRun();
      status.replaceChildren(retry);
    }
    try {
      if (!custom() && !forward && !weights.has(shape)) {
        const name = shape;
        const response = await fetch("assets/diffusion/"+name+".json");
        if (!response.ok) throw new Error("Model unavailable");
        weights.set(name, await response.json());
      }
      if (token!==request) return;
      const data = custom() || forward ? null : weights.get(shape);
      model = forward ? null : data ? particleMath.neural(data,checkpoint) : particleMath.drawn(centers);
      const options = {shape,seed,forward,data,checkpoint,centers};
      function ready(result) {
        if (token!==request) return;
        worker?.terminate(); worker=null;
        frames = result;
        cache.set(key,frames);
        if (cache.size>5) cache.delete(cache.keys().next().value);
        reference = particleMath.target(shape,seed,centers,3600);
        bins = palette.map(() => []);
        for (let i=0; i<2*count; i+=2) {
          const j = offset(steps)+i;
          const b = clamp(Math.floor(4.5 + 2.35*frames[j] + frames[j+1]),0,8);
          bins[b].push(i);
        }
        if (selection<0 || !compare) selection = choose();
        buildFilm();
        busy = false; controls(); render();
        if (resume && cursor < steps) play();
      }
      if (cache.has(key)) return ready(cache.get(key));
      if (forward) return ready(particleMath.simulate(options));
      function fallback() {
        if (token!==request) return;
        worker?.terminate(); worker=null;
        try { ready(particleMath.simulate(options)); } catch { error(); }
      }
      try {
        worker = new Worker("assets/diffusion-worker.js?v=1");
        worker.onmessage = ({data}) => {
          if (token!==request) return;
          if (data.frames) ready(data.frames);
          else set("loading","正在计算轨迹  " + data.progress + " / 80");
        };
        worker.onerror = fallback;
        worker.postMessage(options);
      } catch { fallback(); }
    } catch { error(); }
  }
  on("play",() => playing ? stop() : play());
  on("step",() => seek(Math.floor(cursor)+1));
  on("back",() => seek(Math.floor(cursor)-1));
  byId("seek").addEventListener("input",e => seek(Number(e.target.value)));
  for (const id of ["trails","arrows","target"]) byId(id).addEventListener("input",() => { lastDetail = null; render(); });
  for (const dir of [false,true]) on(dir ? "forward" : "reverse",() => {
    if (forward!==dir) { forward = dir; loadRun(); }
  });
  for (let i=0; i<3; i++) on("ck"+i,() => {
    if (checkpoint!==i && !sketch) { checkpoint = i; loadRun(true); }
  });
  on("newseed",() => { seed = 1 + (seed*48271)%99999; loadRun(); });
  function another(delta) {
    if (busy || sketch) return;
    for (let i=0; i<count; i++) {
      selection = (selection + count + delta)%count;
      const k = offset(timeAt(Math.round(cursor))) + selection*2;
      if (Math.abs(frames[k]) < 2 && Math.abs(frames[k+1]) < 1.85) break;
    }
    stop();
  }
  on("another",() => another(1));
  byId("inspect").addEventListener("toggle",() => {
    if (byId("inspect").open && !busy) { lastDetail = undefined; stop(); }
  });
  canvas.addEventListener("keydown",event => {
    if (sketch || busy) return;
    const action = {" ":() => playing ? stop() : play(),ArrowLeft:() => seek(Math.round(cursor)-1),
      ArrowRight:() => seek(Math.round(cursor)+1),ArrowUp:() => another(1),ArrowDown:() => another(-1)}[event.key];
    if (action) { event.preventDefault(); action(); }
  });

  function startSketch(enable) {
    sketch = enable; strokes=[]; activePointer = undefined;
    byId("generate").disabled = true;
    byId("sketch").closest("aside").inert = enable;
    stop();
  }
  on("sketch",() => startSketch(true));
  on("cancel",() => startSketch(false));
  on("clear",() => startSketch(true));
  on("generate",() => {
    const samples = strokes.flat();
    if (!samples.length) return;
    const n = Math.min(192,samples.length);
    centers = Array.from({length:n},(_,i) => samples[Math.floor((i+.5)*samples.length/n)]);
    startSketch(false);
    drawingId++; shape="draw"; forward=false;
    loadRun();
  });
  function xy(e) {
    const rect = canvas.getBoundingClientRect();
    return [(e.clientX-rect.left-width/2)/scale,(height/2-e.clientY+rect.top)/scale];
  }
  function extend(e) {
    const stroke = strokes[strokes.length-1], pos = xy(e);
    const limit = Math.min(2.18,(height/2 - 12)/scale);
    const x = clamp(pos[0],-limit,limit), y = clamp(pos[1],-limit,limit);
    if (!stroke.length) stroke.push([x,y]);
    else {
      const [u,v] = stroke[stroke.length-1], n = Math.floor(Math.hypot(x-u,y-v)/.021);
      for (let i=1; i<=n; i++) stroke.push([u+(x-u)*i/n,v+(y-v)*i/n]);
    }
    byId("generate").disabled = false; render();
  }
  canvas.addEventListener("pointerdown",e => {
    if (busy || e.button!==0 || activePointer != null) return;
    if (sketch) {
      if (xy(e).some(v => Math.abs(v)>2.18)) return;
      activePointer=e.pointerId; canvas.setPointerCapture(e.pointerId);
      strokes.push([]); extend(e);
    } else {
      const [x,y] = xy(e);
      let best=Infinity;
      const k=offset(timeAt(Math.round(cursor)));
      for (let i=0; i<count; i++) {
        const j=k+2*i, distance=(frames[j]-x)**2+(frames[j+1]-y)**2;
        if (distance<best) { best=distance; selection=i; }
      }
      stop();
    }
  });
  canvas.addEventListener("pointermove",e => { if (sketch && e.pointerId===activePointer) extend(e); });
  canvas.addEventListener("lostpointercapture",() => { activePointer=undefined; });
  new ResizeObserver(resize).observe(canvas);
  document.addEventListener("visibilitychange",() => { if (document.hidden && playing) stop(); });
  return {setVisible(show) {
    visible = show;
    if (!show) { if (playing) stop(); return; }
    resize();
    if (!frames && !busy) loadRun();
    else { lastDetail = undefined; render(); }
  }};
}
