function createFlowLayerPanel({stages, weights, describeOperation, drawMap, coords, stepGrid, colorBetween, format, signed, pct, bestClass, getExamples, onInteract, onRender, onEdit}) {
  const get = id => document.getElementById(id);
  const layer = suffix => get("layer-" + suffix);
  const paper = [246, 247, 251];
  const blue = [53, 72, 212];
  const warm = [177, 89, 31];
  const ink = [27, 33, 48];
  const sourceInk = "#ad591d";
  const outputInk = "#3c4fdd";
  const planes = [
    {canvas: get("flow-input-map"), scores: get("flow-input-scores")},
    {canvas: get("flow-output-map"), scores: get("flow-output-scores")}
  ];
  const patches = [0, 1, 2].map(i => layer("map-" + i));
  const profiles = new Map();
  const gallery = layer("examples");
  const channel = layer("channel");
  const digit = layer("digit");
  let node, data, probe, reveal;
  let galleryKey = "";
  let previousMetrics = [];

  const maxAbs = values => values.reduce((max, value) => Math.max(max, Math.abs(value)), 0);
  const strongest = values => values.reduce((best, value, i) => value > values[best] ? i : best, 0);
  const grid = (values, n, ch) => values.subarray(n * n * ch, n * n * (ch + 1));
  const point = (index, n) => ({row: Math.floor(index / n), col: index % n});
  const at = ({row, col}, n) => row * n + col;
  const where = ({row, col}) => "第 " + (row + 1) + " 行 · 第 " + (col + 1) + " 列";
  const text = (suffix, value) => { layer(suffix).textContent = value; };
  const square = size => size + " × " + size;
  const heat = (value, peak, positive = blue) => colorBetween(paper, value < 0 ? warm : positive,
    peak > 0 ? Math.pow(Math.min(1, Math.abs(value) / peak), .72) : 0);

  function options(select, count, selected, first) {
    layer(select === channel ? "channel-control" : "digit-control").hidden = count === 0;
    if (!count) return;
    if (select.options.length !== count) {
      select.replaceChildren(...Array.from({length: count}, (_, i) => new Option(String(i + first), i)));
    }
    select.value = String(selected);
  }

  function maps(count) {
    layer("maps").hidden = count === 0;
    layer("maps").dataset.count = count;
    patches.forEach((_, i) => { layer("figure-" + i).hidden = i >= count; });
    layer("times").hidden = count < 2;
    layer("times").textContent = count === 2 ? "→" : "×";
    layer("equals").hidden = count < 3;
  }

  function metrics(entries) {
    const container = layer("summary");
    if (previousMetrics.length !== entries.length) {
      previousMetrics = entries.map(() => {
        const box = document.createElement("div");
        box.className = "forward-metric";
        const label = document.createElement("span");
        const value = document.createElement("strong");
        box.append(label, value);
        return {box, label, value};
      });
      container.replaceChildren(...previousMetrics.map(item => item.box));
    }
    entries.forEach(([label, value], i) => {
      previousMetrics[i].label.textContent = label;
      previousMetrics[i].value.textContent = value;
    });
  }

  function stamp(canvas, {n, location, window, mark}) {
    const ctx = canvas.getContext("2d");
    const unit = canvas.width / n;
    const box = to => ctx.strokeRect(to.col * unit + 1.5, to.row * unit + 1.5, to.width * unit - 3, to.height * unit - 3);
    if (window) {
      ctx.fillStyle = "#eab0782b";
      ctx.fillRect(window.col * unit, window.row * unit, window.width * unit, window.height * unit);
      ctx.strokeStyle = sourceInk;
      ctx.lineWidth = 3;
      box(window);
    }
    if (location) {
      const cell = {...location, width: 1, height: 1};
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 4;
      box(cell);
      ctx.strokeStyle = mark;
      ctx.lineWidth = 2;
      box(cell);
    }
  }

  function coverUnwritten(canvas, n) {
    if (!reveal) return;
    const ctx = canvas.getContext("2d");
    const unit = canvas.width / n;
    if (reveal.until - reveal.first === n) {
      const y = Math.floor(reveal.first / n) * unit;
      ctx.fillStyle = "rgba(255, 255, 255, .48)";
      ctx.fillRect(0, 0, canvas.width, y);
      ctx.fillRect(0, y + unit, canvas.width, canvas.height - y - unit);
      ctx.fillStyle = "rgba(77, 100, 226, .13)";
      ctx.fillRect(0, y, canvas.width, unit);
    }
    ctx.fillStyle = "#e7ebf5";
    for (let i = reveal.written; i < reveal.until;) {
      const {row, col} = point(i, n);
      const columns = Math.min(n - col, reveal.until - i);
      ctx.fillRect(col * unit, row * unit, columns * unit, unit);
      i += columns;
    }
  }

  function boardLabel(index, title, shape, note) {
    const id = index ? "flow-output-" : "flow-input-";
    get(id + "label").textContent = title;
    get(id + "size").textContent = shape;
    get(id + "note").textContent = note;
  }

  function board(index, {title, shape, note, values, n, location, pick, window, image, key, drag = false}) {
    const view = planes[index];
    const {canvas, scores} = view;
    const mark = index ? outputInk : sourceInk;
    boardLabel(index, title, shape || square(n), note);
    canvas.hidden = false;
    scores.hidden = true;
    canvas.setAttribute("aria-label", title + "，" + square(n) + "。用方向键选格。");
    profiles.set(canvas, {n, location, pick, drag});
    const identity = image ? values : data.trace;
    if (!view.base) {
      view.base = document.createElement("canvas");
      view.base.width = view.base.height = canvas.width;
    }
    if (view.identity !== identity || view.key !== key) {
      view.identity = identity;
      view.key = key;
      const peak = image ? 1 : maxAbs(values);
      drawMap(view.base, n, values, value => heat(value, peak, image ? ink : blue), null, null,
        {grid: true, gridColor: "#dbe1ec"});
    }
    const ctx = canvas.getContext("2d");
    ctx.drawImage(view.base, 0, 0);
    if (index === 1) coverUnwritten(canvas, n);
    stamp(canvas, {n, location, window, mark});
  }

  function patch(index, title, values, n, location, pick, tint = blue, peak = maxAbs(values)) {
    const canvas = patches[index];
    text("label-" + index, title);
    canvas.setAttribute("aria-label", title + "，可选格。");
    profiles.set(canvas, {n, location, pick});
    drawMap(canvas, n, values, value => heat(value, peak, tint), null, location,
      {grid: true, gridColor: "#dce1ed", markerColor: index === 0 ? sourceInk : outputInk});
    if (n > 5) return;
    const ctx = canvas.getContext("2d");
    const unit = canvas.width / n;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "550 " + Math.round(unit * .34) + "px ui-monospace, monospace";
    values.forEach((value, i) => {
      const {row, col} = point(i, n);
      ctx.fillStyle = peak && Math.abs(value) / peak > .67 ? "#fff" : "#252d46";
      const label = Math.abs(value) < .005 ? "0" : value.toFixed(2).replace(/^-?0\./, prefix => prefix.replace("0", ""));
      ctx.fillText(label, (col + .5) * unit, (row + .52) * unit, unit - 4);
    });
  }

  function pickPosition(row, col, term = null) {
    if (probe.row === row && probe.col === col && probe.term === term && !reveal) return;
    onInteract(true);
    Object.assign(probe, {row, col, term});
    reveal = null;
    render();
  }

  function chooseDigit(value) {
    onInteract();
    probe.digit = value;
    reveal = null;
    render();
  }

  function chooseFeature(value) {
    onInteract(true);
    probe.feature = value;
    reveal = null;
    render();
  }

  function scores(index, values, probability) {
    const view = planes[index];
    const {canvas, scores: rows} = view;
    canvas.hidden = true;
    rows.hidden = false;
    boardLabel(index, probability ? "分类概率" : "分类分数", "10 类", "数字 " + probe.digit + " · " +
      (probability ? pct(values[probe.digit]) : format(values[probe.digit])));
    const peak = probability ? 1 : maxAbs(values) || 1;
    if (!rows.children.length) {
      rows.replaceChildren(...Array.from(values, (_, i) => {
        const button = document.createElement("button");
        button.className = "forward-score";
        button.type = "button";
        const label = document.createElement("span");
        label.textContent = i;
        const track = document.createElement("span");
        track.className = "score-track";
        track.append(document.createElement("i"));
        button.append(label, track, document.createElement("span"));
        button.addEventListener("click", () => chooseDigit(i));
        return button;
      }));
    }
    Array.from(rows.children).forEach((button, i) => {
      const value = values[i];
      const visible = index === 0 || !reveal || i < reveal.written;
      const span = button.children[1].children[0];
      const length = 100 * Math.abs(value) / peak;
      span.style.width = (visible ? length * (probability ? 1 : .5) : 0) + "%";
      span.style.left = (probability ? 0 : 50 - (value < 0 ? length / 2 : 0)) + "%";
      span.dataset.negative = String(value < 0);
      button.children[2].textContent = visible ? (probability ? pct(value) : format(value)) : "·";
      button.setAttribute("aria-pressed", String(i === probe.digit));
    });
  }

  function inputSlices(operation) {
    const group = layer("source");
    if (group.children.length !== operation.inputChannels) {
      group.replaceChildren(...operation.windows.map((_, source) => {
        const button = document.createElement("button");
        button.type = "button";
        const label = document.createElement("b");
        label.textContent = source + 1;
        button.append(label, document.createElement("span"));
        button.addEventListener("click", () => {
          onInteract();
          Object.assign(probe, {sourceChannel: source, term: null});
          reveal = null;
          render();
        });
        return button;
      }));
    }
    Array.from(group.children).forEach((button, source) => {
      const subtotal = signed(operation.windows[source].sum);
      button.children[1].textContent = subtotal;
      button.setAttribute("aria-label", "输入通道 " + (source + 1) + "，卷积和 " + subtotal);
      button.setAttribute("aria-pressed", String(source === probe.sourceChannel));
    });
  }

  function renderSpatial() {
    const {id, spatial, size} = node;
    const {row, col} = probe;
    const op = describeOperation(id, data.image, data.trace, probe.channel, row, col);
    const source = stages[spatial - 1];
    const ch = op.isPool ? probe.channel : probe.sourceChannel;
    const cells = op.windows[op.isPool ? 0 : ch].cells;
    const strength = cell => op.isPool ? cell.value : Math.abs(cell.product);
    const winner = strongest(cells.map(strength));
    const term = probe.term ?? winner;
    const cell = cells[term];
    const position = point(term, op.width);
    const top = Math.max(0, op.top);
    const left = Math.max(0, op.left);
    const window = {row: top, col: left,
      height: Math.min(op.inputSize, op.top + op.width) - top,
      width: Math.min(op.inputSize, op.left + op.width) - left};
    const pickSource = (r, c) => {
      if (!op.isPool) return pickPosition(r, c);
      const nextRow = Math.floor(r / op.width), nextCol = Math.floor(c / op.width);
      if (nextRow >= size || nextCol >= size) {
        get("flow-input-note").textContent = "选中的边缘格超出完整池化窗口。";
        return;
      }
      pickPosition(nextRow, nextCol, (r % op.width) * op.width + c % op.width);
    };
    const border = window.width < op.width || window.height < op.width ? " · 边界补零" : "";
    board(0, {title: source ? source.name + "的输出" : "输入像素", n: op.inputSize,
      shape: (source ? "通道 " + (ch + 1) + " · " : "") + square(op.inputSize),
      note: square(op.width) + " 窗口" + border, window, location: cell.inside ? cell : null,
      values: grid(op.input, op.inputSize, ch), key: spatial + ":" + ch, image: !source,
      pick: pickSource, drag: true});
    board(1, {title: op.isPool ? "池化结果" : "响应图", values: op.output, n: size,
      note: where(probe) + " · 值 " + format(op.value), location: probe, key: spatial + ":" + probe.channel,
      pick: pickPosition, drag: true});
    const pickTerm = (r, c) => pickPosition(row, col, r * op.width + c);
    maps(op.isPool ? 1 : 3);
    patch(0, square(op.width) + " 输入窗口", cells.map(item => item.value), op.width, position, pickTerm, source ? blue : ink, source ? undefined : 1);
    layer("source-control").hidden = op.inputChannels === 1 || op.isPool;
    if (op.isPool) {
      text("math-title", "取窗口中的最大值");
      text("readout", "选中 " + format(cell.value) + (cell.value === op.value ? " · 达到最大值" : " · 窗口内有更大的值"));
      metrics([["步长", op.width], ["写入的最大值", format(op.value)]]);
      return;
    }
    text("math-title", "把窗口算成一个格");
    const kernel = spatial === 0 ? weights.conv1 : weights.conv2;
    const count = op.inputChannels * 25;
    patch(1, "卷积核权重", cells.map(item => item.weight), op.width, position, pickTerm, blue,
      maxAbs(kernel.subarray(probe.channel * count, (probe.channel + 1) * count)));
    patch(2, "对应乘积", cells.map(item => item.product), op.width, position, pickTerm);
    text("readout", format(cell.value) + " × (" + format(cell.weight) + ") ≈ " + signed(cell.product));
    metrics([["加总 " + count + " 项", format(op.dot)], ["偏置", signed(op.bias)],
      ["ReLU 后写入", format(op.value)]]);
    if (op.inputChannels > 1) inputSlices(op);
  }

  function renderInput() {
    maps(0);
    text("math-title", data.side === "a" ? "当前使用原图 A" : "当前使用编辑图 B");
    text("readout", "点右图的像素添笔或擦除，切换 A / B 比较卷积响应。");
    const pixel = at(probe, 28);
    metrics([["原图像素", format(data.a[pixel])], ["编辑后", format(data.b[pixel])]]);
    board(0, {title: "原图 A", n: 28, values: data.a, image: true, key: "a", location: probe, note: where(probe), pick: pickPosition});
    board(1, {title: "编辑 B", n: 28, values: data.b, image: true, key: "b", location: probe, note: where(probe),
      pick(row, col) { pickPosition(row, col); onEdit(row, col); }});
  }

  function renderVector() {
    const {trace} = data;
    const values = trace.layers[3];
    const position = point(probe.feature, 16);
    const pick = (r, c) => chooseFeature(r * 16 + c);
    const value = values[probe.feature];
    if (node.id === "flat") {
      const ch = position.row;
      board(0, {title: "池化 2 的输出", n: 4, shape: "通道 " + (ch + 1) + " · 4 × 4",
        values: grid(values, 4, ch), key: "pool2:" + ch, location: point(position.col, 4),
        note: where(point(position.col, 4)), pick: (r, c) => pick(ch, r * 4 + c)});
      board(1, {title: "展平后的向量", n: 16, shape: "256 个值", values, key: "flat",
        location: position, note: "第 " + (probe.feature + 1) + " 个特征 · 每行一个通道", pick});
      maps(0);
      text("math-title", "按通道逐行展开");
      text("readout", "通道 " + (ch + 1) + " 内的第 " + (position.col + 1) + " 格，对应向量中的第 " + (probe.feature + 1) + " 项。");
      metrics([["所选特征的值", format(value)]]);
      return;
    }
    board(0, {title: "输入特征", n: 16, shape: "256 个值", values, key: "flat", location: position,
      note: "第 " + (probe.feature + 1) + " 个特征 · 值 " + format(value), pick});
    scores(1, trace.logits, false);
    const trained = Array.from(values, (_, i) => weights.dense[i * 10 + probe.digit]);
    const terms = trained.map((weight, i) => weight * values[i]);
    maps(2);
    patch(0, "训练权重", trained, 16, position, pick);
    patch(1, "加权贡献", terms, 16, position, pick);
    text("math-title", "这个特征怎样影响数字 " + probe.digit);
    text("readout", format(value) + " × (" + format(trained[probe.feature]) + ") ≈ " + signed(terms[probe.feature]));
    metrics([["偏置", signed(weights.biasOut[probe.digit])], ["合计分类分数", format(trace.logits[probe.digit])]]);
  }

  function renderSoftmax() {
    const {logits, probabilities} = data.trace;
    const score = logits[probe.digit];
    const maximum = Math.max(...logits);
    const normalizer = logits.reduce((sum, value) => sum + Math.exp(value - maximum), 0);
    maps(0);
    scores(0, logits, false);
    scores(1, probabilities, true);
    text("math-title", "把十个分数归一化");
    text("readout", "数字 " + probe.digit + " 的 exp(分数 − 最大分数) ÷ 十项指数之和");
    metrics([["指数", format(Math.exp(score - maximum))], ["指数之和", format(normalizer)], ["概率", pct(probabilities[probe.digit])]]);
  }

  function isConv() { return node.id === "conv1" || node.id === "conv2"; }

  function drawExamples() {
    if (!node || !isConv() || !gallery.open) return;
    const key = node.id + ":" + probe.channel;
    if (key === galleryKey) return;
    galleryKey = key;
    const {field, offset, stride, size, spatial} = node;
    const best = getExamples().map(sample => {
      const values = grid(sample.trace.layers[spatial], size, probe.channel);
      const i = strongest(values);
      return {sample, value: values[i], ...point(i, size)};
    }).filter(item => item.value > 0).sort((a, b) => b.value - a.value).slice(0, 3);
    const container = layer("example-list");
    if (!best.length) {
      container.textContent = "这 10 张内置样本在这个通道均没有正响应。";
      return;
    }
    container.replaceChildren(...best.map(({sample, value, row, col}) => {
      const figure = document.createElement("figure");
      const caption = document.createElement("figcaption");
      const canvas = document.createElement("canvas");
      caption.textContent = "数字 " + sample.label + " · " + format(value);
      canvas.width = canvas.height = 112;
      const values = Array.from({length: field ** 2}, (_, i) => {
        const y = row * stride + offset + Math.floor(i / field);
        const x = col * stride + offset + i % field;
        return y >= 0 && y < 28 && x >= 0 && x < 28 ? sample.image[y * 28 + x] : 0;
      });
      canvas.setAttribute("aria-label", "数字 " + sample.label + " 的高响应笔画");
      figure.append(caption, canvas);
      drawMap(canvas, field, values, value => heat(value, 1, ink));
      return figure;
    }));
  }

  function render() {
    const spatial = node.spatial !== undefined;
    options(channel, node.channels || 0, probe.channel, 1);
    options(digit, node.id === "linear" || node.id === "softmax" ? 10 : 0, probe.digit, 0);
    layer("peak").hidden = !spatial;
    layer("source-control").hidden = true;
    gallery.hidden = !isConv();
    if (spatial) renderSpatial();
    else if (node.id === "input") renderInput();
    else if (node.id === "softmax") renderSoftmax();
    else renderVector();
    drawExamples();
    onRender();
  }

  function positionPeak() {
    const values = grid(data.trace.layers[node.spatial], node.size, probe.channel);
    Object.assign(probe, point(strongest(values), node.size), {term: null});
  }

  function open(nextNode, nextData, selection) {
    node = nextNode;
    data = nextData;
    probe = {row: 14, col: 14, channel: 0, sourceChannel: 0, digit: bestClass(data.trace.probabilities), feature: 0, term: null};
    reveal = null;
    gallery.open = false;
    Object.assign(probe, selection);
    if (node.spatial !== undefined && (selection?.row === undefined || selection?.col === undefined)) positionPeak();
    text("title", node.name);
    text("intro", node.description);
    layer("formula").hidden = node.id === "input";
    render();
  }

  function update(nextData) {
    if (!node) return;
    data = nextData;
    reveal = null;
    // The edited image can change in place while retaining the same array.
    planes.forEach(view => { view.identity = null; });
    render();
  }

  function seek(i, progress = null) {
    if (node.spatial !== undefined) Object.assign(probe, point(i, node.size), {term: null});
    else if (node.id === "flat") probe.feature = i;
    else probe.digit = i;
    reveal = progress;
    render();
  }

  function count() {
    if (node.spatial !== undefined) return node.size ** 2;
    if (node.id === "input") return 0;
    return node.id === "flat" ? 256 : 10;
  }

  function index() {
    if (node.spatial !== undefined) return at(probe, node.size);
    return node.id === "flat" ? probe.feature : probe.digit;
  }

  function handoff(allowEdge = false) {
    const {row, col, channel: ch, digit: label, feature} = probe;
    const idx = node.spatial;
    if (idx === 0 || idx === 2) {
      const w = idx === 0 ? 2 : 3;
      const limit = stages[idx + 1].size * w;
      if (!allowEdge && (row >= limit || col >= limit)) return null;
      const r = Math.min(row, limit - 1), c = Math.min(col, limit - 1);
      return {row: Math.floor(r / w), col: Math.floor(c / w), channel: ch, term: (r % w) * w + c % w};
    }
    if (node.id === "input" || idx === 1) {
      const target = node.id === "input" ? 0 : 2;
      const {size, channels} = stages[target];
      const values = data.trace.layers[target];
      const cell = row * size + col;
      return {row, col, channel: strongest(Array.from({length: channels}, (_, c) => values[c * size ** 2 + cell])),
        sourceChannel: ch, term: 12};
    }
    if (idx === 3) return {feature: ch * 16 + row * 4 + col};
    return {feature, digit: label};
  }

  function listenGrid(canvas) {
    const pick = event => {
      const profile = profiles.get(canvas);
      if (!profile) return;
      const {row, col} = coords(event, canvas, profile.n);
      profile.pick(row, col);
    };
    canvas.addEventListener("click", pick);
    canvas.addEventListener("pointerdown", event => {
      if (event.button === 0 && profiles.get(canvas)?.drag) canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      if (event.buttons === 1 && profiles.get(canvas)?.drag) pick(event);
    });
    canvas.addEventListener("keydown", event => {
      const profile = profiles.get(canvas);
      if (!profile) return;
      const position = profile.location || {row: 0, col: 0};
      stepGrid(event, position.row, position.col, profile.n, profile.pick);
    });
  }

  [...planes.map(view => view.canvas), ...patches].forEach(listenGrid);
  channel.addEventListener("change", () => {
    onInteract();
    probe.channel = Number(channel.value);
    positionPeak();
    reveal = null;
    render();
  });
  digit.addEventListener("change", () => chooseDigit(Number(digit.value)));
  layer("peak").addEventListener("click", () => {
    onInteract(true);
    positionPeak();
    reveal = null;
    render();
  });
  gallery.addEventListener("toggle", drawExamples);
  function showAll() {
    if (!reveal) return;
    reveal = null;
    render();
  }

  return {open, update, showAll, seek, count, index, handoff, current: () => probe, image: side => planes[side].base};
}
