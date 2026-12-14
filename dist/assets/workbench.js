const imageSize = 28;
const changedThreshold = 1e-6;
const examplePixel = {row: 8, col: 14, value: 41 / 255};
const stages = [
  {id: "conv1", name: "卷积 1", operation: "5×5 · ReLU", size: 28, channels: 8, stride: 1, offset: -2, field: 5, note: "5 × 5 卷积、加偏置、ReLU"},
  {id: "pool1", name: "池化 1", operation: "2×2 最大池化", size: 14, channels: 8, stride: 2, offset: -2, field: 6, note: "每个 2 × 2 区域保留最大值"},
  {id: "conv2", name: "卷积 2", operation: "5×5 · ReLU", size: 14, channels: 16, stride: 2, offset: -6, field: 14, note: "5 × 5 卷积，聚合上一层的 8 个通道，再加偏置并通过 ReLU"},
  {id: "pool2", name: "池化 2", operation: "3×3 最大池化", size: 4, channels: 16, stride: 6, offset: -6, field: 18, note: "每个 3 × 3 区域保留最大值，展平后输入分类层"}
];

function convolution(input, inputChannels, size, kernel, bias) {
  const plane = size * size;
  const output = new Float32Array(bias.length * plane);
  for (let channel = 0; channel < bias.length; channel++) {
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        let sum = 0;
        for (let source = 0; source < inputChannels; source++) {
          const kernelOffset = (channel * inputChannels + source) * 25;
          for (let kr = Math.max(0, 2 - row); kr < Math.min(5, size + 2 - row); kr++) {
            const imageOffset = source * plane + (row + kr - 2) * size + col - 2;
            for (let kc = Math.max(0, 2 - col); kc < Math.min(5, size + 2 - col); kc++) {
              sum += input[imageOffset + kc] * kernel[kernelOffset + kr * 5 + kc];
            }
          }
        }
        output[channel * plane + row * size + col] = Math.max(0, Math.fround(Math.fround(sum) + bias[channel]));
      }
    }
  }
  return output;
}

function maxPool(input, channels, size, width) {
  const nextSize = Math.floor(size / width);
  const output = new Float32Array(channels * nextSize * nextSize);
  for (let channel = 0; channel < channels; channel++) {
    for (let row = 0; row < nextSize; row++) {
      for (let col = 0; col < nextSize; col++) {
        let max = -Infinity;
        for (let r = 0; r < width; r++) {
          for (let c = 0; c < width; c++) {
            const index = (channel * size + row * width + r) * size + col * width + c;
            max = Math.max(max, input[index]);
          }
        }
        output[(channel * nextSize + row) * nextSize + col] = max;
      }
    }
  }
  return output;
}

function linearDot(input, label) {
  let dot = 0;
  for (let i = 0; i < input.length; i++) dot += input[i] * weights.dense[i * 10 + label];
  return Math.fround(dot);
}

function forward(input) {
  const conv1 = convolution(input, 1, 28, weights.conv1, weights.bias1);
  const pool1 = maxPool(conv1, 8, 28, 2);
  const conv2 = convolution(pool1, 8, 14, weights.conv2, weights.bias2);
  const pool2 = maxPool(conv2, 16, 14, 3);
  const logits = Float32Array.from(weights.biasOut, (bias, label) => linearDot(pool2, label) + bias);
  const maximum = Math.max(...logits);
  const exponents = Float64Array.from(logits, value => Math.exp(value - maximum));
  const normalizer = exponents.reduce((sum, value) => sum + value, 0);
  return {layers: [conv1, pool1, conv2, pool2], logits, probabilities: exponents.map(value => value / normalizer)};
}

function readWindow(input, size, channel, top, left, width) {
  return Array.from({length: width ** 2}, (_, index) => {
    const row = top + Math.floor(index / width);
    const col = left + index % width;
    const inside = row >= 0 && row < size && col >= 0 && col < size;
    return {row, col, inside, value: inside ? input[(channel * size + row) * size + col] : 0};
  });
}

function convolutionWindows(input, size, inputChannels, kernel, channel, row, col) {
  return Array.from({length: inputChannels}, (_, sourceChannel) => {
    const offset = (channel * inputChannels + sourceChannel) * 25;
    const cells = readWindow(input, size, sourceChannel, row - 2, col - 2, 5).map((cell, i) => {
      const weight = kernel[offset + i];
      return {...cell, weight, product: cell.value * weight};
    });
    return {cells, sum: cells.reduce((total, cell) => total + cell.product, 0)};
  });
}

function describeOperation(id, image, trace, channel, row, col) {
  const index = stages.findIndex(stage => stage.id === id);
  const stage = stages[index];
  const source = stages[index - 1];
  const inputSize = source ? source.size : imageSize;
  const inputChannels = source ? source.channels : 1;
  const input = source ? trace.layers[index - 1] : image;
  const plane = stage.size ** 2;
  const output = trace.layers[index].subarray(channel * plane, (channel + 1) * plane);
  const isPool = index % 2 === 1;
  const width = isPool ? (index === 1 ? 2 : 3) : 5;
  const top = isPool ? row * width : row - 2;
  const left = isPool ? col * width : col - 2;
  const value = output[row * stage.size + col];
  const info = {isPool, width, top, left, input, inputSize, inputChannels, output, size: stage.size, value};
  if (isPool) {
    return {...info, windows: [{cells: readWindow(input, inputSize, channel, top, left, width)}]};
  }
  const kernel = index === 0 ? weights.conv1 : weights.conv2;
  const bias = (index === 0 ? weights.bias1 : weights.bias2)[channel];
  const windows = convolutionWindows(input, inputSize, inputChannels, kernel, channel, row, col);
  let sum = 0;
  for (const window of windows) for (const cell of window.cells) sum += cell.product;
  const dot = Math.fround(sum);
  return {...info, windows, dot, bias, beforeRelu: Math.fround(dot + bias)};
}

const $ = id => document.getElementById(id);
const picker = $("sample-picker");
const editor = $("editor");
const channelSelect = $("channel");
const digitSelect = $("digit");
const modeButtons = Array.from(document.querySelectorAll("[data-mode]"));
const mapCanvases = Array.from(document.querySelectorAll("[data-map]"));
const baseColor = [16, 27, 48];
const positiveColor = [255, 178, 95];
const negativeColor = [128, 155, 255];
const activationColor = [101, 228, 228];
const state = {
  a: null, b: null, ta: null, tb: null,
  focus: "conv1", stage: 0, digit: 0, channel: 0, row: 10, col: 13,
  pixelRow: 10, pixelCol: 13, mode: "erase"
};
const layerParameters = [weights.conv1.length + weights.bias1.length, 0, weights.conv2.length + weights.bias2.length, 0];
const linearParameters = weights.dense.length + weights.biasOut.length;
const totalParameters = layerParameters.reduce((sum, count) => sum + count, linearParameters);
const overview = createNetworkOverview(stages, {
  layers: layerParameters,
  linear: linearParameters,
  total: totalParameters
}, selectNode, differenceCount);
const clamp = (x, low, high) => Math.max(low, Math.min(x, high));
const format = value => value !== 0 && Math.abs(value) < .001 ? value.toExponential(1) : value.toFixed(3);
const signed = value => value > 0 ? "+" + format(value) : format(value);
const pct = value => (100 * value).toFixed(1) + "%";
function createPlaybackClock() {
  const controls = Array.from(document.querySelectorAll("[data-playback-speed]"));
  const rates = [0.125, 0.25, 0.5, 0.75, 1, 1.5, 2];
  const listeners = [];
  const slider = $("flow-rate-slider");
  const preference = "cnn-lab.playback-rate";
  let rate = 0.25;
  try {
    const saved = Number(window.localStorage.getItem(preference));
    if (rates.includes(saved)) rate = saved;
  } catch { /* A private browser may block storage. */ }
  let wallTime = performance.now();
  let elapsed = 0;

  // Rebase the clock when the speed changes so playback keeps its current position.
  function time(now = performance.now()) {
    return elapsed + (now - wallTime) * rate;
  }

  const cellDuration = 250;
  const pace = () => +(cellDuration / rate / 1000).toFixed(3) + " 秒/格";

  function synchronize() {
    controls.forEach(select => { select.value = String(rate); });
    slider.value = String(rates.indexOf(rate));
    slider.style.setProperty("--filled", (100 * rates.indexOf(rate) / (rates.length - 1)) + "%");
    slider.setAttribute("aria-valuetext", rate + " 倍速");
    $("flow-row-speed").textContent = rate + "×";
    $("walk-pace").textContent = pace();
  }

  function setRate(next) {
    if (!rates.includes(next) || next === rate) return;
    const now = performance.now();
    elapsed = time(now);
    wallTime = now;
    rate = next;
    synchronize();
    listeners.forEach(listener => listener());
    try { window.localStorage.setItem(preference, String(rate)); } catch { /* Keep in memory. */ }
  }

  for (const control of controls) {
    control.replaceChildren(...rates.map(value => new Option(value + "×", value)));
    control.addEventListener("change", () => setRate(Number(control.value)));
  }
  slider.max = String(rates.length - 1);
  slider.addEventListener("input", () => setRate(rates[Number(slider.value)]));
  synchronize();

  return {time, get rate() { return rate; }, cellDuration, pace, onChange: listener => listeners.push(listener)};
}

const playback = createPlaybackClock();
const walkthrough = createConvolutionWalkthrough({
  stages, playback, describeOperation, drawMap, coords, stepGrid, format, signed, colorBetween,
  choose: (id, position) => {
    overview.stop();
    selectNode(id, position);
  },
  showModel: () => pageNavigation.openModel()
});
let layerExamples;
function cachedLayerExamples() {
  if (!layerExamples) layerExamples = samples.map(sample => {
    const image = Float32Array.from(atob(sample.pixels), byte => byte.charCodeAt(0) / 255);
    return {image, label: sample.label, trace: forward(image)};
  });
  return layerExamples;
}

const flowScene = createNetworkFlow({
  stages, bestClass, pct, totalParameters, playback,
  layerTools: {weights, describeOperation, drawMap, coords, stepGrid, colorBetween, format, signed, getExamples: cachedLayerExamples},
  editPixel(row, col) {
    const index = row * imageSize + col;
    state.b[index] = state.b[index] >= .5 ? 0 : 1;
    state.pixelRow = row;
    state.pixelCol = col;
    updatePrediction();
  },
  inspect(id, position, imageSide) {
    selectNode(id, position);
    pageNavigation.inspect(id, imageSide);
    walkthrough.selectImage(imageSide, position);
  }
});
const denseScene = createDenseScene({
  model: mlpData, playback, bestClass, drawMap, colorBetween, coords, stepGrid,
  getSide: flowScene.getSide, setSide: flowScene.setSide,
  edit(index) {
    state.b[index] = state.b[index] >= .5 ? 0 : 1;
    state.pixelRow = Math.floor(index / 28);
    state.pixelCol = index % 28;
    updatePrediction();
  },
  reset() {
    state.b = state.a.slice();
    updatePrediction();
  }
});
const animalScene = createAnimalScene();
const particleScene = createParticleScene();
const imageScene = createImageDiffusion({
  sample: () => Float32Array.from(atob(samples[0].pixels), byte => byte.charCodeAt(0)/255),
  resize: image => resizeImage(image).values,
  recognize: input => bestClass(forward(input).probabilities),
  send(input, label) {
    uploadSequence++;
    custom.hidden = false;
    picker.value = "custom";
    loadInput(input,"图像扩散生成 · 目标数字 " + label);
    pageNavigation.show("flow");
    window.scrollTo(0,0);
  }
});
const pageNavigation = createCnnPageNavigation((page, visible) => {
  overview.stop();
  walkthrough.setPresentation(page === "guide", visible);
  flowScene.setVisible(page === "flow");
  denseScene.setVisible(page === "dnn");
  particleScene.setVisible(page === "particles");
  imageScene.setVisible(page === "diffusion");
  animalScene.setVisible(page === "animals");
});

function colorBetween(low, high, fraction) {
  return "rgb(" + low.map((value, i) => Math.round(value + fraction * (high[i] - value))).join(",") + ")";
}

function deltaColor(value, max) {
  return colorBetween(baseColor, value < 0 ? negativeColor : positiveColor, max ? Math.abs(value) / max : 0);
}

function drawMap(canvas, size, values, getColor, outline, marker, options = {}) {
  const ctx = canvas.getContext("2d");
  const unit = canvas.width / size;
  const gap = options.grid ? 0.7 : 0;
  if (gap) {
    ctx.fillStyle = options.gridColor || "#dce7e5";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  for (let r = 0; r < size; r++) {
    const top = Math.round(r * unit);
    const height = Math.round((r + 1) * unit) - top;
    for (let c = 0; c < size; c++) {
      const left = Math.round(c * unit);
      const width = Math.round((c + 1) * unit) - left;
      ctx.fillStyle = getColor(values[r * size + c], r, c);
      ctx.fillRect(left + gap / 2, top + gap / 2, width - gap, height - gap);
    }
  }
  if (outline) {
    ctx.strokeStyle = options.outlineColor || "#ffbd71";
    ctx.lineWidth = 3;
    ctx.strokeRect(outline.col * unit + 1.5, outline.row * unit + 1.5, outline.width * unit - 3, outline.height * unit - 3);
  }
  if (marker) {
    ctx.strokeStyle = options.markerColor || "#ffffff";
    ctx.lineWidth = 2;
    ctx.strokeRect(marker.col * unit + 1.5, marker.row * unit + 1.5, unit - 3, unit - 3);
  }
}

function receptiveField(stage, row, col) {
  const top = row * stage.stride + stage.offset;
  const left = col * stage.stride + stage.offset;
  const r = clamp(top, 0, imageSize);
  const c = clamp(left, 0, imageSize);
  return {row: r, col: c, height: Math.min(top + stage.field, imageSize) - r, width: Math.min(left + stage.field, imageSize) - c};
}

function showInputs(stage) {
  const field = isSpatial() || state.focus === "flat" ? receptiveField(stage, state.row, state.col) : null;
  const marker = state.mode === "pixel" || state.focus === "input" ? {row: state.pixelRow, col: state.pixelCol} : null;
  $("input-note").textContent = field
    ? "在 B 画、擦或点选像素。橙框标出当前特征格对应的原图区域。"
    : "在 B 画、擦或点选像素，比较编辑前后的前向结果。";
  const gray = value => {
    const intensity = Math.round(value * 255);
    return "rgb(" + intensity + "," + intensity + "," + intensity + ")";
  };
  drawMap($("reference"), imageSize, state.a, gray, field, marker);
  drawMap(editor, imageSize, state.b, gray, field, marker);
  $("pixel-controls").hidden = state.mode !== "pixel";
  if (state.mode === "pixel") {
    const index = state.pixelRow * imageSize + state.pixelCol;
    $("pixel-value").value = Math.round(state.b[index] * 255);
    $("pixel-label").textContent = "像素 (" + (state.pixelRow + 1) + ", " + (state.pixelCol + 1) + ") · A " + format(state.a[index]) + " / B " + format(state.b[index]);
  }
}

function isSpatial() {
  return stages[state.stage].id === state.focus;
}

function mapSelection(stage = stages[state.stage]) {
  if (state.focus === "input") {
    return {size: imageSize, row: state.pixelRow, col: state.pixelCol, a: state.a, b: state.b};
  }
  if (state.focus === "flat") {
    return {
      size: 16, row: state.channel, col: state.row * stage.size + state.col,
      a: state.ta.layers[3], b: state.tb.layers[3]
    };
  }
  const plane = stage.size ** 2;
  const start = state.channel * plane;
  return {
    size: stage.size, row: state.row, col: state.col,
    a: state.ta.layers[state.stage].subarray(start, start + plane),
    b: state.tb.layers[state.stage].subarray(start, start + plane)
  };
}

function showFeatures({size, row, col, a, b}) {
  const delta = b.map((value, i) => value - a[i]);
  const max = Math.max(...a, ...b);
  const maxDelta = Math.max(...delta.map(Math.abs));
  const marked = {row, col};
  const heat = value => colorBetween(baseColor, activationColor, max ? value / max : 0);
  drawMap($("feature-a"), size, a, heat, null, marked);
  drawMap($("feature-b"), size, b, heat, null, marked);
  drawMap($("feature-delta"), size, delta, value => deltaColor(value, maxDelta), null, marked);
  $("value-max").textContent = format(max);
  $("diff-min").textContent = format(-maxDelta);
  $("diff-max").textContent = signed(maxDelta);
  const selected = row * size + col;
  if (state.focus === "flat") {
    $("cell-title").textContent = "展平向量第 " + (selected + 1) + " 个元素";
  } else {
    $("cell-title").textContent = "第 " + (row + 1) + " 行 · 第 " + (col + 1) + " 列";
  }
  $("cell-values").textContent = "A " + format(a[selected]) + " → B " + format(b[selected]) + "   ·   Δ " + signed(delta[selected]);
  $("change-count").textContent = differenceCount(a, b) + " / " + a.length + " 项变化";
}

function showOutputValues() {
  const isProbability = state.focus === "softmax";
  const key = isProbability ? "probabilities" : "logits";
  const a = state.ta[key][state.digit];
  const b = state.tb[key][state.digit];
  const value = isProbability ? pct : format;
  const diff = isProbability ? signed(100 * (b - a)) + " 个百分点" : signed(b - a);
  $("view-value-a").textContent = value(a);
  $("view-value-b").textContent = value(b);
  $("view-value-delta").textContent = diff;
  $("cell-title").textContent = "数字 " + state.digit;
  $("cell-values").textContent = isProbability ? "Softmax 概率" : "Softmax 前的原始分数";
  $("change-count").textContent = differenceCount(state.ta[key], state.tb[key]) + " / 10 类发生变化";
}

function showSelectedLayer(stage) {
  const head = state.focus === "linear" || state.focus === "softmax";
  $("map-detail").hidden = head;
  $("value-compare").hidden = !head;
  $("channel-control").hidden = !isSpatial();
  $("digit-control").hidden = !head;
  if (isSpatial()) {
    $("feature-title").textContent = stage.name + " · 特征图";
    $("stage-note").textContent = stage.note + "。点特征格查看它对应的原图区域。";
    channelSelect.value = String(state.channel);
  } else if (state.focus === "input") {
    $("feature-title").textContent = "输入张量";
    $("stage-note").textContent = "1 个灰度通道，28 × 28 个像素。点图选择一个像素。";
  } else if (state.focus === "flat") {
    $("feature-title").textContent = "展平向量";
    $("stage-note").textContent = "每行对应池化 2 的一个通道，从左到右依次排列该通道的 16 个值。";
  } else {
    $("feature-title").textContent = state.focus === "linear" ? "全连接分数" : "Softmax 概率";
    $("stage-note").textContent = state.focus === "linear"
      ? "256 个输入共同决定每个数字的分类分数。"
      : "将 10 个分类分数换算为总和为 1 的概率。";
    digitSelect.value = String(state.digit);
  }
  if (head) showOutputValues();
  else showFeatures(mapSelection(stage));
}

function bestClass(probabilities) {
  return probabilities.indexOf(Math.max(...probabilities));
}

function differenceCount(a, b) {
  return a.reduce((count, value, i) => count + (Math.abs(value - b[i]) > changedThreshold), 0);
}

function showPrediction() {
  const a = state.ta.probabilities;
  const b = state.tb.probabilities;
  const referenceClass = bestClass(a);
  $("changed-pixels").textContent = "改动像素 " + differenceCount(state.a, state.b) + " / 784";
  overview.capture(state);
  flowScene.capture(state);
  denseScene.capture(state);
  $("prediction-shift").textContent = "数字 " + referenceClass + " · " + pct(a[referenceClass]) + " → " + pct(b[referenceClass]);
  for (const [key, values] of [["a", a], ["b", b]]) {
    const best = bestClass(values);
    $("class-" + key).textContent = best;
    $("confidence-" + key).textContent = pct(values[best]);
  }
  $("probabilities").innerHTML = Array.from(a, (value, i) =>
    '<tr><th scope="row">' + i + '</th><td class="prob-track" aria-hidden="true"><span><i style="width:' + 100 * value +
    '%"></i></span><span><i style="width:' + 100 * b[i] + '%"></i></span></td><td>' + pct(value) + '</td><td>' + pct(b[i]) + '</td></tr>'
  ).join("");
}

function matrix(element, values, background, foreground) {
  element.innerHTML = Array.from(values, value =>
    '<span style="background:' + background(value) + ';color:' + foreground(value) + '" title="' + value +
    '">' + value.toFixed(2) + '</span>'
  ).join("");
}

function showFirstConvolution() {
  const {channel, row, col} = state;
  const operation = describeOperation("conv1", state.b, state.tb, channel, row, col);
  const terms = operation.windows[0].cells;
  const patch = terms.map(cell => cell.value);
  const kernel = terms.map(cell => cell.weight);
  const maxWeight = Math.max(...kernel.map(Math.abs));
  matrix($("patch"), patch, value => colorBetween([0, 0, 0], [255, 255, 255], value), value => value > .56 ? "#172235" : "#fff");
  matrix($("kernel"), kernel, value => deltaColor(value, maxWeight), value => Math.abs(value) > .65 * maxWeight ? "#101b30" : "#fff");
  $("equation").textContent = "B · 逐项乘积求和 " + format(operation.dot) + " + 偏置 (" + format(operation.bias) + ") ≈ "
    + format(operation.beforeRelu) + "，ReLU 后为 " + format(operation.value);
  const index = (channel * imageSize + row) * imageSize + col;
  $("activation-a").textContent = "A · 同一卷积核、同一位置的激活为 " + format(state.ta.layers[0][index]);
}

function showPooling() {
  const {channel, row, col, focus} = state;
  const a = describeOperation(focus, state.a, state.ta, channel, row, col);
  const b = describeOperation(focus, state.b, state.tb, channel, row, col);
  for (const [key, operation] of [["a", a], ["b", b]]) {
    const grid = $("pool-window-" + key);
    grid.style.gridTemplateColumns = "repeat(" + operation.width + ", minmax(0, 1fr))";
    grid.innerHTML = operation.windows[0].cells.map(({value}) =>
      '<span class="' + (value === operation.value ? "maximum" : "") + '">' + format(value) + '</span>'
    ).join("");
  }
  $("pool-note").textContent = "从上一层同一通道的 " + b.width + " × " + b.width + " 窗口中保留最大值。橙框标出窗口里的最大值。";
  $("pool-result").textContent = "池化结果 A " + format(a.value) + " → B " + format(b.value);
}

function secondConvolutionContributions(input) {
  const {row, col, channel} = state;
  const {size, channels} = stages[1];
  return convolutionWindows(input, size, channels, weights.conv2, channel, row, col).map(window => window.sum);
}

function showSecondConvolution() {
  const {row, col, channel} = state;
  const a = secondConvolutionContributions(state.ta.layers[1]);
  const b = describeOperation("conv2", state.b, state.tb, channel, row, col);
  $("channel-sums").innerHTML = a.map((value, i) => {
    const sum = b.windows[i].sum;
    return '<tr><th scope="row">' + (i + 1) + '</th><td>' + format(value) + '</td><td>' + format(sum)
      + '</td><td>' + signed(sum - value) + '</td></tr>';
  }).join("");
  const size = stages[2].size;
  const i = (channel * size + row) * size + col;
  $("conv2-equation").textContent = "B · 8 通道求和 " + format(b.dot) + " + 偏置 (" + format(b.bias)
    + ") ≈ " + format(b.beforeRelu) + "，ReLU 后为 " + format(b.value);
  $("conv2-activation-a").textContent = "A · 同一位置的激活为 " + format(state.ta.layers[2][i]);
}

function strongestLinearChanges(label, a, b) {
  return Array.from(a, (value, index) => {
    const weight = weights.dense[index * 10 + label];
    const delta = b[index] - value;
    return {index, weight, delta, contribution: weight * delta};
  }).sort((left, right) => Math.abs(right.contribution) - Math.abs(left.contribution)).slice(0, 5);
}

function showVectorCalculation() {
  const focus = state.focus;
  const title = $("calculation-title");
  const location = $("calculation-location");
  const note = $("vector-note");
  const before = $("vector-a");
  const after = $("vector-b");
  $("linear-terms").hidden = focus !== "linear";
  if (focus === "input") {
    title.textContent = "输入怎样进入卷积层";
    location.textContent = "1 × 28 × 28";
    note.textContent = "灰度输入按 255 归一化。黑色为 0、白色为 1，再作为第一个卷积层的输入。";
    const i = state.pixelRow * imageSize + state.pixelCol;
    before.textContent = "A · 选中像素 " + Math.round(255 * state.a[i]) + " / 255 ≈ " + format(state.a[i]);
    after.textContent = "B · 选中像素 " + Math.round(255 * state.b[i]) + " / 255 ≈ " + format(state.b[i]);
    return;
  }
  if (focus === "flat") {
    title.textContent = "池化结果怎样展平";
    location.textContent = "16 × 4 × 4 → 256";
    note.textContent = "依次取出每个通道的 4 × 4 图，按行连接成一条向量。数值保持原样。";
    const i = state.channel * 16 + state.row * 4 + state.col;
    before.textContent = "池化 2 · 通道 " + (state.channel + 1) + "，第 " + (state.row + 1) + " 行、第 " + (state.col + 1) + " 列";
    after.textContent = "展平 · 第 " + (i + 1) + " 项 · A " + format(state.ta.layers[3][i]) + " / B " + format(state.tb.layers[3][i]);
    return;
  }

  const label = state.digit;
  location.textContent = "数字 " + label;
  if (focus === "linear") {
    title.textContent = "全连接怎样计算分类分数";
    note.textContent = "256 个展平值分别乘以这个数字对应的权重，逐项相加后再加偏置。下面按 A、B 贡献差的绝对值列出前五项。";
    const bias = weights.biasOut[label];
    const a = state.ta.layers[3];
    const b = state.tb.layers[3];
    before.textContent = "A · 加权和 " + format(linearDot(a, label)) + " + 偏置 (" + format(bias) + ") ≈ " + format(state.ta.logits[label]);
    after.textContent = "B · 加权和 " + format(linearDot(b, label)) + " + 偏置 (" + format(bias) + ") ≈ " + format(state.tb.logits[label]);
    $("linear-term-rows").innerHTML = strongestLinearChanges(label, a, b).map(({index, weight, delta, contribution}) =>
      '<tr><th scope="row">' + (index + 1) + '</th><td>' + format(weight) + '</td><td>' + signed(delta)
      + '</td><td>' + signed(contribution) + '</td></tr>'
    ).join("");
  } else {
    title.textContent = "Softmax 怎样换算概率";
    note.textContent = "10 个分数先减去各自样本中的最大分数，再取指数，最后除以这 10 个指数的总和。";
    before.textContent = "A · 分数 " + format(state.ta.logits[label]) + " → 概率 " + pct(state.ta.probabilities[label]);
    after.textContent = "B · 分数 " + format(state.tb.logits[label]) + " → 概率 " + pct(state.tb.probabilities[label]);
  }
}

function showCalculation() {
  const spatial = isSpatial();
  $("vector-detail").hidden = spatial;
  $("conv1-detail").hidden = state.focus !== "conv1";
  $("pool-detail").hidden = state.focus !== "pool1" && state.focus !== "pool2";
  $("conv2-detail").hidden = state.focus !== "conv2";
  if (!spatial) {
    showVectorCalculation();
    return;
  }
  $("calculation-title").textContent = stages[state.stage].name + "的单格计算";
  $("calculation-location").textContent = "通道 " + (state.channel + 1) + " · 第 " + (state.row + 1) + " 行 / 第 " + (state.col + 1) + " 列";
  switch (state.focus) {
    case "conv1": showFirstConvolution(); break;
    case "conv2": showSecondConvolution(); break;
    default: showPooling();
  }
}

function renderTrace() {
  const stage = stages[state.stage];
  showInputs(stage);
  showSelectedLayer(stage);
  showCalculation();
  overview.highlight(state);
  walkthrough.capture(state);
}

function updatePrediction() {
  state.tb = forward(state.b);
  showPrediction();
  renderTrace();
}

function selectSpatial(index, channel = state.channel) {
  const oldStage = stages[state.stage];
  const stage = stages[index];
  state.row = clamp(Math.floor(state.row * oldStage.stride / stage.stride), 0, stage.size - 1);
  state.col = clamp(Math.floor(state.col * oldStage.stride / stage.stride), 0, stage.size - 1);
  state.channel = clamp(channel, 0, stage.channels - 1);
  state.stage = index;
  if (channelSelect.options.length !== stage.channels) {
    channelSelect.replaceChildren(...Array.from({length: stage.channels}, (_, i) => new Option("通道 " + (i + 1), i)));
  }
}

function selectNode(id, {channel, digit, row, col} = {}) {
  const stage = stages.findIndex(candidate => candidate.id === id);
  if (stage >= 0) {
    selectSpatial(stage, channel);
    const size = stages[stage].size;
    if (row !== undefined) state.row = clamp(row, 0, size - 1);
    if (col !== undefined) state.col = clamp(col, 0, size - 1);
  } else if (id === "flat") selectSpatial(3);
  if (digit !== undefined) state.digit = digit;
  state.focus = id;
  renderTrace();
}

function setMode(mode) {
  state.mode = mode;
  modeButtons.forEach(btn => btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode)));
  renderTrace();
}

function selectPixel(row, col) {
  const stage = stages[state.stage];
  state.pixelRow = row;
  state.pixelCol = col;
  state.row = Math.min(stage.size - 1, Math.floor(row / stage.stride));
  state.col = Math.min(stage.size - 1, Math.floor(col / stage.stride));
}

function coords(event, canvas, size) {
  const rect = canvas.getBoundingClientRect();
  return {
    row: clamp(Math.floor((event.clientY - rect.top) * size / rect.height), 0, size - 1),
    col: clamp(Math.floor((event.clientX - rect.left) * size / rect.width), 0, size - 1)
  };
}

let stroke = null;
let pendingFrame = 0;
function deferPrediction() {
  if (pendingFrame) return;
  pendingFrame = requestAnimationFrame(() => {
    pendingFrame = 0;
    updatePrediction();
  });
}

function paint(row, col) {
  for (let r = Math.max(0, row - 1); r <= Math.min(imageSize - 1, row + 1); r++) {
    for (let c = Math.max(0, col - 1); c <= Math.min(imageSize - 1, col + 1); c++) {
      const i = r * imageSize + c;
      const center = r === row && c === col;
      state.b[i] = state.mode === "erase" ? 0 : Math.max(state.b[i], center ? 1 : .75);
    }
  }
  selectPixel(row, col);
}

function strokeTo(next) {
  const dr = next.row - stroke.row;
  const dc = next.col - stroke.col;
  const steps = Math.max(1, Math.abs(dr), Math.abs(dc));
  for (let i = 1; i <= steps; i++) {
    paint(stroke.row + Math.round(i * dr / steps), stroke.col + Math.round(i * dc / steps));
  }
  stroke = {...next, pointerId: stroke.pointerId};
  deferPrediction();
}

function finishStroke(event) {
  if (stroke?.pointerId === event.pointerId) stroke = null;
}

function stepGrid(event, row, col, size, apply) {
  const step = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[event.key];
  if (!step) return false;
  event.preventDefault();
  apply(clamp(row + step[0], 0, size - 1), clamp(col + step[1], 0, size - 1));
  return true;
}

function loadInput(image, describe, demo = "") {
  overview.stop();
  walkthrough.reset();
  stroke = null;
  state.a = Float32Array.from(image);
  state.b = state.a.slice();
  if (demo === "erase") state.b.fill(0, 0, 14 * imageSize);
  if (demo === "pixel") state.b[examplePixel.row * imageSize + examplePixel.col] = examplePixel.value;
  state.ta = forward(state.a);
  state.tb = demo ? forward(state.b) : state.ta;
  state.digit = bestClass(state.tb.probabilities);
  state.stage = 0;
  state.channel = 0;
  state.row = state.pixelRow = 10;
  state.col = state.pixelCol = 13;
  if (demo) {
    const a = state.ta.layers[0];
    const b = state.tb.layers[0];
    let best = 0;
    for (let i = 1; i < a.length; i++) {
      if (Math.abs(b[i] - a[i]) > Math.abs(b[best] - a[best])) best = i;
    }
    state.channel = Math.floor(best / (imageSize * imageSize));
    state.row = Math.floor(best / imageSize) % imageSize;
    state.col = best % imageSize;
  }
  if (demo === "pixel") {
    state.pixelRow = examplePixel.row;
    state.pixelCol = examplePixel.col;
  }
  $("input-status").textContent = describe;
  $("input-status").classList.remove("error");
  selectNode("conv1");
  setMode(demo === "pixel" ? "pixel" : "erase");
  showPrediction();
}

function loadSample() {
  const key = picker.value;
  const demo = key === "demo" ? "erase" : key === "demo-pixel" ? "pixel" : "";
  if (key === "blank") {
    loadInput(new Float32Array(imageSize * imageSize), "空白画布 · 在 B 画一个数字。");
    setMode("draw");
    return;
  }
  const sample = samples[demo ? 0 : Number(key)];
  const input = Float32Array.from(atob(sample.pixels), byte => byte.charCodeAt(0) / 255);
  const descriptions = {
    erase: "MNIST 样本 7 · 擦掉 B 的上部笔画，可重置 B 后自己尝试。",
    pixel: "MNIST 样本 7 · 只改第 9 行、第 15 列的像素。"
  };
  loadInput(input, descriptions[demo] || "MNIST 测试样本 · 标签 " + sample.label, demo);
}

function resizeImage(image) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = imageSize;
  const context = canvas.getContext("2d", {willReadFrequently: true});
  const ratio = imageSize / Math.max(image.naturalWidth, image.naturalHeight);
  const width = Math.max(1, Math.round(image.naturalWidth * ratio));
  const height = Math.max(1, Math.round(image.naturalHeight * ratio));
  const left = Math.floor((imageSize - width) / 2);
  const top = Math.floor((imageSize - height) / 2);
  context.drawImage(image, left, top, width, height);
  const pixels = context.getImageData(0, 0, imageSize, imageSize).data;
  const luminance = i => (.299 * pixels[i] + .587 * pixels[i + 1] + .114 * pixels[i + 2]) / 255;
  let borderSum = 0, borderAlpha = 0, totalSum = 0, totalAlpha = 0;
  for (let r = top; r < top + height; r++) {
    for (let c = left; c < left + width; c++) {
      const i = (r * imageSize + c) * 4;
      const a = pixels[i + 3] / 255;
      totalSum += a * luminance(i);
      totalAlpha += a;
      if (r === top || c === left || r === top + height - 1 || c === left + width - 1) {
        borderSum += a * luminance(i);
        borderAlpha += a;
      }
    }
  }
  const invert = borderAlpha > (width + height - 2) / 2 ? borderSum / borderAlpha > .55 : totalAlpha > 0 && totalSum / totalAlpha < .5;
  const values = Float32Array.from({length: imageSize ** 2}, (_, j) => {
    const i = j * 4;
    const a = pixels[i + 3] / 255;
    const v = luminance(i);
    return a * (invert ? 1 - v : v);
  });
  return {values, invert};
}

let uploadSequence = 0;
function readImage(file, sequence) {
  const url = URL.createObjectURL(file);
  const img = new Image();
  const showError = () => {
    if (sequence !== uploadSequence) return;
    $("input-status").textContent = "无法读取这张图。可尝试 PNG、JPEG 或 WebP。";
    $("input-status").classList.add("error");
  };
  img.onload = () => {
    URL.revokeObjectURL(url);
    if (sequence !== uploadSequence) return;
    try {
      const {values, invert} = resizeImage(img);
      custom.hidden = false;
      picker.value = "custom";
      const info = invert ? "灰度化、亮底反相，适配 28 × 28" : "灰度化，适配 28 × 28";
      loadInput(values, "本地图片 · " + file.name + " · " + info);
    } catch {
      showError();
    }
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    showError();
  };
  img.src = url;
}

picker.add(new Option("擦除对照 · 数字 7", "demo"));
picker.add(new Option("单像素对照 · 数字 7", "demo-pixel"));
samples.forEach((sample, i) => picker.add(new Option("MNIST " + sample.label + " · 样本 " + (i + 1), i)));
picker.add(new Option("空白画布", "blank"));
const custom = new Option("本地图片", "custom");
custom.hidden = true;
custom.disabled = true;
picker.add(custom);
picker.addEventListener("change", () => {
  uploadSequence++;
  loadSample();
});
$("upload").addEventListener("change", event => {
  const file = event.currentTarget.files[0];
  event.currentTarget.value = "";
  if (file) readImage(file, ++uploadSequence);
});
digitSelect.replaceChildren(...Array.from({length: 10}, (_, i) => new Option("数字 " + i, i)));
digitSelect.addEventListener("change", () => {
  overview.stop();
  state.digit = Number(digitSelect.value);
  renderTrace();
});
modeButtons.forEach(btn => btn.addEventListener("click", () => setMode(btn.dataset.mode)));
channelSelect.addEventListener("change", () => {
  overview.stop();
  state.channel = Number(channelSelect.value);
  renderTrace();
});
$("reset").addEventListener("click", () => {
  state.b = state.a.slice();
  updatePrediction();
  $("input-status").textContent = "已将 B 恢复为基准 A。";
  $("input-status").classList.remove("error");
});
$("baseline").addEventListener("click", () => {
  state.a = state.b.slice();
  state.ta = forward(state.a);
  updatePrediction();
  $("input-status").textContent = "已把当前 B 设为新的基准 A。";
  $("input-status").classList.remove("error");
});
$("invert").addEventListener("click", () => {
  state.b = state.b.map(value => 1 - value);
  updatePrediction();
});
$("pixel-value").addEventListener("input", event => {
  const index = state.pixelRow * imageSize + state.pixelCol;
  state.b[index] = Number(event.currentTarget.value) / 255;
  deferPrediction();
});
editor.addEventListener("pointerdown", event => {
  if (event.button !== 0 || stroke) return;
  overview.stop();
  const next = coords(event, editor, imageSize);
  if (state.mode === "pixel") {
    selectPixel(next.row, next.col);
    renderTrace();
    return;
  }
  editor.setPointerCapture(event.pointerId);
  stroke = {...next, pointerId: event.pointerId};
  strokeTo(next);
});
editor.addEventListener("pointermove", event => {
  if (stroke?.pointerId === event.pointerId) strokeTo(coords(event, editor, imageSize));
});
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) editor.addEventListener(type, finishStroke);
editor.addEventListener("keydown", event => {
  stepGrid(event, state.pixelRow, state.pixelCol, imageSize, (row, col) => {
    selectPixel(row, col);
    setMode("pixel");
  });
});
for (const canvas of mapCanvases) {
  const choose = (row, col) => {
    overview.stop();
    if (state.focus === "input") selectPixel(row, col);
    else if (state.focus === "flat") {
      state.channel = row;
      state.row = Math.floor(col / stages[3].size);
      state.col = col % stages[3].size;
    } else {
      state.row = row;
      state.col = col;
    }
    renderTrace();
  };
  canvas.addEventListener("click", event => {
    const cell = coords(event, canvas, mapSelection().size);
    choose(cell.row, cell.col);
  });
  canvas.addEventListener("keydown", event => {
    const {row, col, size} = mapSelection();
    stepGrid(event, row, col, size, choose);
  });
}
picker.value = "demo";
loadSample();
