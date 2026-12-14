function createDenseModel(model) {
  const {dims} = model;
  const params = model.params.map(encoded => {
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float32Array.from({length: bytes.length / 4}, (_, i) => view.getFloat32(i * 4, true));
  });
  const size = params.reduce((count, p) => count + p.length, 0);
  const weight = (layer, src, dst) => params[2 * layer - 2][src * dims[layer] + dst];
  const bias = (layer, dst) => params[2 * layer - 1][dst];
  function forward(image, mutedLayer = -1, mutedIndex = -1) {
    const layers = [image];
    for (let l = 1; l <= 3; l++) {
      const x = layers[l - 1];
      const y = new Float64Array(dims[l]);
      for (let j = 0; j < y.length; j++) {
        let sum = 0;
        for (let i = 0; i < x.length; i++) sum += x[i] * weight(l, i, j);
        const z = sum + bias(l, j);
        y[j] = l === 3 ? z : Math.max(0, z);
      }
      if (l === mutedLayer) y[mutedIndex] = 0;
      layers.push(y);
    }
    const max = Math.max(...layers[3]);
    const exp = layers[3].map(s => Math.exp(s - max));
    const normalizer = exp.reduce((a, b) => a + b, 0);
    layers.push(exp.map(v => v / normalizer));
    return {layers, exp, normalizer, max};
  }

  function describe(trace, layer, index) {
    const x = trace.layers[layer - 1];
    const weights = Float64Array.from(x, (_, i) => weight(layer, i, index));
    const products = weights.map((w, i) => w * x[i]);
    const dot = products.reduce((sum, v) => sum + v, 0);
    const b = bias(layer, index);
    return {x, weights, products, dot, bias: b, z: dot + b, value: trace.layers[layer][index]};
  }
  return {size, forward, describe, weight};
}

function createDenseScene({model, playback, bestClass, drawMap, colorBetween, coords, stepGrid, getSide, setSide, edit, reset}) {
  const net = createDenseModel(model);
  const get = id => document.getElementById("dense-" + id);
  const text = (id, v) => { get(id).textContent = v; };
  const names = ["展平", "隐藏层 1", "隐藏层 2", "输出层", "分类概率"];
  const blue = [56, 75, 209], orange = [190, 97, 35], ink = [35, 42, 63], paper = [245, 247, 252];
  const peak = a => a.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  const absMax = a => a.reduce((best, v, i) => Math.abs(v) > Math.abs(a[best]) ? i : best, 0);
  const num = v => Math.abs(v) < .0005 && v !== 0 ? v.toExponential(1) : v.toFixed(3);
  const signed = v => v > 0 ? "+" + num(v) : num(v);
  const probability = v => v >= .99995 && v < 1 ? ">99.99%" : v < .00005 && v > 0 ? "<0.01%" : (v * 100).toFixed(2) + "%";
  const pixelLabel = i => "第 " + (Math.floor(i / 28) + 1) + " 行 · 第 " + (i % 28 + 1) + " 列";
  const unitName = (l, i) => l === 0 ? "展平" : l >= 3 ? "数字 " + i : names[l] + " · 神经元 " + (i + 1);
  const galleryCache = new Map();
  const maps = ["source", "weights", "contrib"].map(get);
  const seek = get("seek"), play = get("play");
  const frames = [{layer: 0, unit: 0}];
  for (let l = 1; l <= 3; l++) {
    for (let i = 0; i < model.dims[l]; i++) frames.push({layer: l, unit: i});
  }
  frames.push({layer: 4});
  seek.max = String(frames.length);
  let state, trace, detail, previousEdit;
  let visible = false, previousInput, previousSide, previousResult;
  let layer = 1, unit = 0, term = 0, pixel = 0;
  let elapsed = 0, start = null, requestId = null;
  let playbackState = "idle";
  const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
  const graph = createDenseGraph({
    get, net, names, model, colorBetween, drawMap, num, probability, bestClass,
    onSelect(l, i) { pick(l, i); fitGraph(); },
    onPixel: i => { pixel = i; pick(0, 0); fitGraph(); }
  });
  const frameIndex = () => layer === 4 ? frames.length - 1 : layer === 0 ? 0 : 1 + (layer - 1) * 16 + unit;
  text("parameters", net.size.toLocaleString("en-US") + " 个训练参数");
  text("accuracy", "训练 " + model.epochs + " 轮，在 " + model.tested.toLocaleString("en-US") +
    " 张独立测试图中正确识别 " + model.correct.toLocaleString("en-US") + " 张，准确率 " +
    probability(model.correct / model.tested) + "。");

  function drawPlane(canvas, values, n, selected, gray = false, numbers = false) {
    const max = gray ? 1 : peak(values) || 1;
    const intensity = v => Math.pow(Math.abs(v) / max, .76);
    const hue = v => colorBetween(paper, gray ? ink : v < 0 ? orange : blue, intensity(v));
    const pos = {row: Math.floor(selected / n), col: selected % n};
    drawMap(canvas, n, values, hue, null, pos, {grid: true, gridColor: "#d9dfed", markerColor: "#172f87"});
    const ctx = canvas.getContext("2d");
    const size = canvas.width / n;
    const left = pos.col * size, top = pos.row * size;
    ctx.strokeStyle = "white";
    ctx.lineWidth = n === 4 ? 5 : 3;
    ctx.strokeRect(left + 1, top + 1, size - 2, size - 2);
    ctx.strokeStyle = "#192d77";
    ctx.lineWidth = n === 4 ? 4 : 2;
    ctx.strokeRect(left, top, size, size);
    if (!numbers) return;
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";
    values.forEach((v, i) => {
      const x = (i % n + .5) * size;
      const y = (Math.floor(i / n) + .5) * size;
      ctx.fillStyle = intensity(v) > .68 ? "#fff" : "#28375e";
      ctx.font = "18px system-ui";
      ctx.fillText(String(i + 1), x, y - size * .18);
      ctx.font = "600 21px ui-monospace,monospace";
      ctx.fillText(Math.abs(v) < .005 ? "0.00" : v.toFixed(2), x, y + size * .15, size - 8);
    });
  }

  function showProduct() {
    const n = layer === 1 ? 28 : 4;
    const {x, weights, products} = detail;
    [x, weights, products].forEach((values, i) => {
      drawPlane(maps[i], values, n, term, layer === 1 && i === 0, n === 4);
      maps[i].setAttribute("aria-label", [layer === 1 ? "输入像素" : "上层激活", "权重", "贡献"][i] +
        "，选中第 " + (term + 1) + " 项，值 " + num(values[term]) + "。方向键逐格查看。");
    });
    text("picked", layer === 1 ? pixelLabel(term) : names[layer - 1] + " · 神经元 " + (term + 1));
    text("product", num(x[term]) + " × (" + num(weights[term]) + ") ≈ " + signed(products[term]));
    get("product").dataset.sign = products[term] < 0 ? "negative" : "positive";
    if (layer === 1) pixel = term;
    else get("trace").textContent = "查看上层神经元 " + (term + 1);
  }

  function showMath() {
    const {x, products, dot, bias, z, value} = detail;
    const input = layer === 1;
    text("description", input ? "同一张图里的 784 个像素各乘一个权重，全部相加后再加偏置。"
      : "每格对应上层的一个神经元，按编号排成 4 × 4。点选格子查看它的贡献。");
    text("source-label", input ? "输入像素" : names[layer - 1] + " 的激活");
    text("items", "合计 " + x.length + " 项");
    text("dot", num(dot));
    text("bias", signed(bias));
    text("value-label", layer === 3 ? "分类分数" : "ReLU 输出");
    text("value", num(value));
    text("explain", layer === 3 ? "这个分数会和其他 9 个分数一起计算分类概率。"
      : "加偏置后为 " + num(z) + (z > 0 ? "，ReLU 保留这个值并传给下一层。" : "，ReLU 将它置为 0。"));
    get("positive").disabled = !products.some(v => v > 0);
    get("negative").disabled = !products.some(v => v < 0);
    showProduct();
  }

  function showInsights() {
    const key = layer + "-" + unit;
    if (!galleryCache.has(key)) {
      galleryCache.set(key, model.examples[layer - 1][unit].map(sample => {
        const image = Float32Array.from(atob(sample.pixels), byte => byte.charCodeAt(0) / 255);
        const activation = net.forward(image).layers[layer][unit];
        const item = document.createElement("figure");
        const canvas = document.createElement("canvas");
        canvas.width = canvas.height = 28;
        canvas.setAttribute("aria-label", "训练样本，数字 " + sample.digit);
        drawMap(canvas, 28, image, value => colorBetween(paper, ink, value));
        const caption = document.createElement("figcaption");
        caption.textContent = num(activation);
        item.append(canvas, caption);
        return item;
      }));
    }
    get("gallery").replaceChildren(...galleryCache.get(key));
    const actual = trace.layers[4];
    const predicted = bestClass(actual);
    const muted = net.forward(trace.layers[0], layer, unit).layers[4];
    const result = bestClass(muted);
    const baseline = probability(actual[predicted]), changed = probability(muted[predicted]);
    const impact = baseline === changed ? "数字 " + predicted + " 的概率变化小于 0.01 个百分点。"
      : "数字 " + predicted + " 的概率从 " + baseline + " 变为 " + changed + "。";
    text("whatif", detail.value === 0 ? "这个神经元的输出已经是 0，预测不变。"
      : impact + (result === predicted ? "预测仍是 " : "预测变为 ") + result + "。");
  }

  function showInput() {
    drawPlane(get("original"), state.a, 28, pixel, true);
    drawPlane(get("editor"), state.b, 28, pixel, true);
    const row = Math.floor(pixel / 28) + 1, col = pixel % 28 + 1;
    text("coords", pixelLabel(pixel) + " 对应向量第 (" + row + " − 1) × 28 + " + col + " = " + (pixel + 1) + " 项。");
    text("values", "原图 A 为 " + num(state.a[pixel]) + "，编辑 B 为 " + num(state.b[pixel]) + "。");
    text("description", "展开只改变排列顺序。点原图定位，点编辑图切换像素，两个模型都会重新预测。");
  }

  function showSoftmax() {
    const {layers, exp, normalizer, max} = trace;
    text("description", "把每个分数减去最高分后求指数，再除以全部 10 个指数之和。");
    text("chosen-class", "数字 " + unit + " 的概率");
    text("normalize", "exp(" + num(layers[3][unit]) + " − (" + num(max) + ")) ≈ " + num(exp[unit]));
    const percent = probability(layers[4][unit]);
    text("probability", num(exp[unit]) + " ÷ " + num(normalizer) + (/^[<>]/.test(percent) ? " " : " ≈ ") + percent);
    get("exp-bars").replaceChildren(...Array.from(exp, (v, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.setAttribute("aria-pressed", String(i === unit));
      btn.textContent = i + " · " + probability(layers[4][i]);
      btn.addEventListener("click", () => pick(4, i));
      return btn;
    }));
  }

  function showControls() {
    const index = frameIndex();
    seek.value = String(index + 1);
    seek.style.setProperty("--filled", index / (frames.length - 1) * 100 + "%");
    const label = layer === 4 ? "Softmax" : unitName(layer, unit);
    text("position", label);
    seek.setAttribute("aria-valuetext", label);
    text("count", (index + 1) + " / " + frames.length);
    text("pace", playback.pace().replace("格", "步"));
    get("next").disabled = index === frames.length - 1;
    get("prev").disabled = index === 0;
    play.setAttribute("aria-pressed", String(playbackState === "playing"));
    text("play", playbackState === "playing" ? "暂停播放" : playbackState === "paused" ? "继续播放" : "播放整网");
  }

  function showDetail() {
    const hiddenLayer = layer === 1 || layer === 2;
    const math = layer > 0 && layer < 4;
    get("input-view").hidden = layer !== 0;
    get("math").hidden = !math;
    get("softmax").hidden = layer !== 4;
    get("insights").hidden = !hiddenLayer;
    get("unit-field").hidden = !layer;
    get("peak").hidden = !layer;
    text("peak", hiddenLayer ? "最强响应" : "最高分");
    text("unit-name", hiddenLayer ? "神经元" : "数字");
    const count = hiddenLayer ? 16 : 10;
    const field = get("unit");
    if (field.options.length !== count || field.dataset.offset !== String(+hiddenLayer)) {
      field.replaceChildren(...Array.from({length: count}, (_, i) => new Option(String(i + +hiddenLayer), i)));
      field.dataset.offset = String(+hiddenLayer);
    }
    field.value = String(unit);
    text("detail-title", !layer ? "输入与展平" : layer > 2 ? names[layer] + " · 数字 " + unit : unitName(layer, unit));
    text("trace", ["跟到隐藏层 1", "跟到隐藏层 2", "查看来源", "查看来源", "查看分类分数"][layer]);
    if (math) showMath();
    if (!layer) showInput();
    if (layer === 4) showSoftmax();
    if (hiddenLayer) showInsights();
    get("follow").hidden = layer < 2 || layer > 3;
    text("follow", layer === 2 ? "跟到输出层" : "查看分类概率");
  }

  function paintGraph() {
    graph.render(trace, layer, unit, term, pixel, playbackState !== "idle");
  }

  function select(l, i, source) {
    layer = l;
    unit = i ?? (layer === 0 ? 0 : bestClass(trace.layers[layer]));
    detail = l > 0 && l <= 3 ? net.describe(trace, l, unit) : null;
    term = source ?? (detail ? absMax(detail.products) : 0);
    showDetail();
    showControls();
    paintGraph();
  }

  function pick(l, i, source) {
    stop();
    select(l, i, source);
  }

  function changeTerm(i) {
    if (!detail) return;
    pause();
    term = i;
    showProduct();
    paintGraph();
  }

  function follow() {
    if (layer === 3) return pick(4, unit);
    if (layer === 4) return pick(3, unit);
    const src = layer === 0 ? pixel : unit;
    const weights = Array.from({length: model.dims[layer + 1]}, (_, j) => net.weight(layer + 1, src, j));
    pick(layer + 1, absMax(weights), src);
  }

  function cancel() {
    if (requestId !== null) cancelAnimationFrame(requestId);
    requestId = null;
    start = null;
  }
  function stop() {
    cancel();
    playbackState = "idle";
    elapsed = 0;
  }
  function pause() {
    if (playbackState !== "playing") return;
    cancel();
    playbackState = "paused";
    showControls();
  }
  function jump(index) {
    cancel();
    const frame = frames[Math.max(0, Math.min(frames.length - 1, index))];
    playbackState = "paused";
    elapsed = 0;
    select(frame.layer, frame.unit);
  }
  function tick(now) {
    requestId = null;
    if (playbackState !== "playing" || !visible) return;
    const t = playback.time(now);
    if (start === null) start = t - elapsed;
    elapsed = Math.max(elapsed, t - start);
    if (elapsed >= playback.cellDuration) {
      const frame = frames[frameIndex() + 1];
      if (!frame) {
        stop();
        showControls();
        paintGraph();
        return;
      }
      elapsed %= playback.cellDuration;
      start = t - elapsed;
      select(frame.layer, frame.unit);
    }
    if (!reduced) graph.draw(elapsed / playback.cellDuration);
    requestId = requestAnimationFrame(tick);
  }
  function fitGraph() {
    if (!window.innerHeight || window.innerWidth < 791) return;
    const graphTop = get("graph").getBoundingClientRect().top;
    const bottom = (layer === 0 ? get("input-view") : layer === 4 ? get("softmax") : get("math")).getBoundingClientRect().bottom;
    const shift = Math.min(graphTop - 6, bottom - window.innerHeight + 14);
    if (shift > 10) window.scrollBy({top: shift, behavior: reduced ? "instant" : "smooth"});
  }
  function toggle() {
    if (playbackState === "playing") return pause();
    if (playbackState === "idle") jump(0);
    fitGraph();
    playbackState = "playing";
    showControls();
    requestId = requestAnimationFrame(tick);
  }

  function refresh() {
    if (!state || !visible) return;
    const side = getSide();
    const cnn = side === "a" ? state.ta : state.tb;
    if (previousResult === cnn && previousSide === side && previousInput === state.a && previousEdit === state.tb) {
      paintGraph();
      return;
    }
    const fresh = previousInput !== state.a;
    stop();
    previousInput = state.a;
    previousSide = side;
    previousResult = cnn;
    previousEdit = state.tb;
    trace = net.forward(state[side]);
    const prediction = bestClass(trace.layers[4]);
    const cnnClass = bestClass(cnn.probabilities);
    text("class", prediction);
    text("confidence", probability(trace.layers[4][prediction]));
    text("cnn-class", cnnClass);
    text("cnn-confidence", probability(cnn.probabilities[cnnClass]));
    for (const s of ["a","b"]) get(s).setAttribute("aria-pressed", String(side === s));
    if (fresh) pixel = absMax(trace.layers[0]);
    if (fresh && layer !== 0) select(1);
    else select(layer, unit, term);
  }

  function setVisible(show) {
    visible = show;
    if (show) refresh();
    else pause();
  }
  function capture(next) {
    state = next;
    refresh();
  }

  for (const side of ["a","b"]) get(side).addEventListener("click", () => { setSide(side); refresh(); });
  get("edit").addEventListener("click", () => {
    pick(0, 0);
    get("detail-title").scrollIntoView({block: "start", behavior: reduced ? "instant" : "smooth"});
  });
  get("reset").addEventListener("click", () => {
    setSide("b");
    reset();
  });
  get("draw").addEventListener("click", () => setSide("b"));
  get("unit").addEventListener("change", () => pick(layer, Number(get("unit").value)));
  get("peak").addEventListener("click", () => pick(layer));
  get("trace").addEventListener("click", () => {
    if (layer === 2 || layer === 3) pick(layer - 1, term);
    else follow();
  });
  get("follow").addEventListener("click", follow);
  get("positive").addEventListener("click", () => changeTerm(detail.products.indexOf(Math.max(...detail.products))));
  get("negative").addEventListener("click", () => changeTerm(detail.products.indexOf(Math.min(...detail.products))));
  function gridControls(canvas, n, position, apply) {
    canvas.addEventListener("click", event => {
      const size = n();
      const {row, col} = coords(event, canvas, size);
      apply(row * size + col);
    });
    canvas.addEventListener("keydown", event => {
      const size = n(), index = position();
      stepGrid(event, Math.floor(index / size), index % size, size, (r,c) => apply(r * size + c));
    });
  }
  maps.forEach(canvas => gridControls(canvas, () => layer === 1 ? 28 : 4, () => term, changeTerm));
  function selectPixel(i) {
    pause();
    pixel = i;
    showInput();
    paintGraph();
  }
  gridControls(get("original"), () => 28, () => pixel, selectPixel);
  const flip = () => { setSide("b"); edit(pixel); };
  gridControls(get("editor"), () => 28, () => pixel, selectPixel);
  get("editor").addEventListener("click", flip);
  get("editor").addEventListener("keydown", event => { if (event.key === "Enter") flip(); });
  playback.onChange(showControls);
  play.addEventListener("click", toggle);
  get("prev").addEventListener("click", () => jump(frameIndex() - 1));
  get("next").addEventListener("click", () => jump(frameIndex() + 1));
  seek.addEventListener("pointerdown", pause);
  seek.addEventListener("input", () => jump(Number(seek.value) - 1));
  window.addEventListener("keydown", event => {
    if (!visible || event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.target.matches("select, input, textarea, summary, a, [contenteditable]")) return;
    if (event.code === "Space" && (!event.target.matches("button") || event.target === play)) {
      event.preventDefault();
      if (!event.repeat) toggle();
    } else if (!event.target.matches("canvas") && ["ArrowLeft", "ArrowRight"].includes(event.key)) {
      event.preventDefault();
      jump(frameIndex() + (event.key === "ArrowRight" ? 1 : -1));
    }
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  return {capture, setVisible};
}
