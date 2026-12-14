function createNetworkOverview(stages, parameters, selectNode, countDifferences) {
  const track = document.getElementById("network-track");
  const selection = document.getElementById("network-selection");
  const playButton = document.getElementById("network-play");
  const channelPanel = document.getElementById("network-channel-panel");
  const channelList = document.getElementById("network-channel-list");
  const differenceLegend = document.getElementById("network-difference-legend");
  const modeButtons = Array.from(document.querySelectorAll("[data-overview-mode]"));
  const palettes = {
    input: [[29, 43, 55], [248, 251, 251]],
    convolution: [[238, 241, 250], [60, 77, 139]],
    pooling: [[233, 246, 240], [32, 111, 102]],
    flat: [[247, 243, 231], [153, 107, 51]]
  };
  const deltaBase = [242, 245, 246];
  const increase = [20, 118, 106];
  const decrease = [115, 90, 163];

  const spatialNodes = stages.map((stage, index) => ({
    ...stage,
    kind: "spatial",
    tint: index % 2 === 0 ? "convolution" : "pooling",
    stage: index,
    shape: stage.channels + " × " + stage.size + " × " + stage.size
  }));
  const groups = [
    {label: "输入", nodes: [
      {id: "input", name: "灰度图像", kind: "input", tint: "input", size: 28, channels: 1, shape: "1 × 28 × 28", operation: "归一化"}
    ]},
    {label: "卷积块 1", nodes: spatialNodes.slice(0, 2)},
    {label: "卷积块 2", nodes: spatialNodes.slice(2)},
    {label: "分类头", nodes: [
      {id: "flat", name: "展平", kind: "flat", tint: "flat", shape: "256", operation: "一维向量"},
      {id: "linear", name: "全连接", kind: "linear", tint: "flat", shape: "256 → 10", operation: "分类分数"},
      {id: "softmax", name: "Softmax", kind: "softmax", tint: "pooling", shape: "10 类", operation: "输出概率"}
    ]}
  ];
  const nodes = [];
  const frontChannels = new Uint8Array(stages.length);
  let snapshot;
  let baseline;
  let mode = "b";
  let stripLayer = -1;
  let channelTiles = [];
  let timer = null;
  let playIndex = 0;

  function element(tag, className, text) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== undefined) item.textContent = text;
    return item;
  }

  function button(className, text, activate) {
    const item = element("button", className, text);
    item.type = "button";
    item.addEventListener("click", activate);
    item.setAttribute("aria-pressed", "false");
    return item;
  }

  function canvasFor(width, height = width) {
    const canvas = element("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.setAttribute("aria-hidden", "true");
    return canvas;
  }

  function go(id, options) {
    stop();
    selectNode(id, options);
  }

  function tensorStack(def) {
    const stack = element("span", "tensor-stack");
    stack.setAttribute("aria-hidden", "true");
    const spacing = def.channels > 8 ? 2.2 : 3.2;
    let face;
    for (let index = def.channels - 1; index >= 0; index--) {
      const layer = element("span", "tensor-plane");
      const x = (index - (def.channels - 1) / 2) * spacing;
      layer.style.setProperty("--plane-x", x + "px");
      layer.style.setProperty("--plane-y", (-0.44 * x) + "px");
      if (index === 0) {
        layer.className += " tensor-face";
        face = canvasFor(def.size);
        layer.append(face);
      }
      stack.append(layer);
    }
    return {stack, face};
  }

  function scoreTiles(def, art) {
    const list = element("div", def.kind === "linear" ? "score-nodes" : "probability-slats");
    const tiles = [];
    for (let value = 0; value < 10; value++) {
      const item = button("score-tile", undefined, () => go(def.id, {digit: value}));
      const label = element("span", "score-label", String(value));
      const mark = element("span", "score-mark");
      mark.setAttribute("aria-hidden", "true");
      item.append(label, mark);
      list.append(item);
      tiles.push({item, mark});
    }
    art.append(list);
    return tiles;
  }

  function makeNode(def) {
    const stage = element("div", "network-stage");
    stage.dataset.node = def.id;
    stage.dataset.tint = def.tint;
    stage.dataset.kind = def.kind;
    const enter = () => go(def.id, def.kind === "spatial" ? {channel: frontChannels[def.stage]} : undefined);
    const title = button("network-node-button", def.name, enter);
    const art = element("div", "network-art");
    let picture;
    let face;
    let tiles;
    if (def.kind === "linear" || def.kind === "softmax") {
      tiles = scoreTiles(def, art);
    } else {
      picture = button("network-picture", undefined, enter);
      if (def.kind === "flat") {
        face = canvasFor(1, 256);
        const strip = element("span", "flat-vector");
        strip.append(face);
        picture.append(strip);
      } else {
        const tensor = tensorStack(def);
        face = tensor.face;
        picture.append(tensor.stack);
      }
      art.append(picture);
    }
    const shape = element("div", "network-shape numerics", def.shape);
    const operation = element("p", "network-operation", def.operation);
    stage.append(art, title, shape, operation);
    nodes.push({def, stage, title, picture, face, tiles, dataView: null});
    return stage;
  }

  for (const group of groups) {
    const section = element("section", "network-group");
    const heading = element("h3", "", group.label);
    const contents = element("div", "network-stages");
    contents.dataset.count = String(group.nodes.length);
    for (const node of group.nodes) contents.append(makeNode(node));
    section.append(heading, contents);
    track.append(section);
  }
  document.getElementById("network-parameters").textContent =
    parameters.total.toLocaleString("en-US") + " 个训练参数";

  function valuesFor(def, input, trace) {
    switch (def.kind) {
      case "input": return input;
      case "spatial": return trace.layers[def.stage];
      case "flat": return trace.layers[stages.length - 1];
      case "linear": return trace.logits;
      default: return trace.probabilities;
    }
  }

  function scaleOf(values) {
    let max = 0;
    for (const value of values) max = Math.max(max, Math.abs(value));
    return max;
  }

  function dataFor(def, state) {
    const a = valuesFor(def, state.a, state.ta);
    const b = valuesFor(def, state.b, state.tb);
    if (mode === "delta") {
      const values = b.map((value, index) => value - a[index]);
      return {values, scale: scaleOf(values)};
    }
    const unitScale = def.kind === "input" || def.kind === "softmax";
    return {values: mode === "a" ? a : b, scale: unitScale ? 1 : Math.max(scaleOf(a), scaleOf(b))};
  }

  function paint(canvas, values, scale, tint) {
    const context = canvas.getContext("2d");
    const image = context.createImageData(canvas.width, canvas.height);
    const [low, high] = palettes[tint];
    for (let i = 0; i < values.length; i++) {
      const value = values[i];
      const amount = scale ? Math.min(1, Math.abs(value) / scale) : 0;
      const from = mode === "delta" ? deltaBase : low;
      const to = mode === "delta" ? (value < 0 ? decrease : increase) : high;
      for (let c = 0; c < 3; c++) image.data[i * 4 + c] = from[c] + amount * (to[c] - from[c]);
      image.data[i * 4 + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }

  function channelValues(node, index) {
    const plane = node.def.size ** 2;
    return node.dataView.values.subarray(index * plane, (index + 1) * plane);
  }

  function paintFace(node) {
    const {def, dataView} = node;
    const spatial = def.kind === "spatial";
    const channel = spatial ? frontChannels[def.stage] : 0;
    const values = spatial ? channelValues(node, channel) : dataView.values;
    paint(node.face, values, dataView.scale, def.tint);
    const detail = spatial ? " · 当前显示通道 " + (channel + 1) : "";
    node.picture.setAttribute("aria-label", def.name + " · " + def.shape + detail);
    node.picture.title = def.name + " · " + def.shape + detail;
  }

  function paintScores(node) {
    const {def, dataView} = node;
    for (const [index, {item, mark}] of node.tiles.entries()) {
      const value = dataView.values[index];
      const amount = dataView.scale ? Math.min(1, Math.abs(value) / dataView.scale) : 0;
      const tone = value < 0 ? "#735aa3" : def.kind === "linear" && mode !== "delta" ? "#9a7746" : "#14766a";
      mark.style.setProperty("--mark", tone);
      mark.style.setProperty("--amount", (100 * amount).toFixed(1) + "%");
      mark.style.setProperty("--strength", String(0.15 + 0.85 * amount));
      const text = def.kind === "softmax" ? (100 * value).toFixed(1) + "%" : value.toFixed(3);
      const label = "数字 " + index + " · " + text;
      item.setAttribute("aria-label", label);
      item.title = label;
    }
  }

  function strongestChannel(layer, def) {
    let best = 0;
    let peak = -1;
    const plane = def.size ** 2;
    for (let c = 0; c < def.channels; c++) {
      let mass = 0;
      for (let i = c * plane; i < (c + 1) * plane; i++) mass += layer[i];
      if (mass > peak) {
        best = c;
        peak = mass;
      }
    }
    return best;
  }

  function paintChannels(node) {
    if (!node.dataView) return;
    channelTiles.forEach(({canvas}, i) => {
      paint(canvas, channelValues(node, i), node.dataView.scale, node.def.tint);
    });
  }

  function showChannels(node, selected) {
    channelPanel.hidden = node.def.kind !== "spatial";
    if (channelPanel.hidden) return;
    if (stripLayer !== node.def.stage) {
      stripLayer = node.def.stage;
      channelTiles = Array.from({length: node.def.channels}, (_, c) => {
        const tile = button("channel-chip", undefined, () => go(node.def.id, {channel: c}));
        const canvas = canvasFor(node.def.size);
        tile.setAttribute("aria-label", node.def.name + " · 通道 " + (c + 1));
        tile.title = "通道 " + (c + 1);
        tile.append(canvas, element("span", "numerics", String(c + 1)));
        return {tile, canvas};
      });
      channelList.replaceChildren(...channelTiles.map(({tile}) => tile));
      paintChannels(node);
    }
    channelTiles.forEach(({tile}, c) => tile.setAttribute("aria-pressed", String(c === selected)));
  }

  function capture(state) {
    snapshot = state;
    if (baseline !== state.a) {
      baseline = state.a;
      spatialNodes.forEach(def => {
        frontChannels[def.stage] = strongestChannel(state.ta.layers[def.stage], def);
      });
    }
    const focus = nodes.find(node => node.def.id === state.focus);
    if (focus?.def.kind === "spatial") frontChannels[focus.def.stage] = state.channel;
    for (const node of nodes) {
      node.dataView = dataFor(node.def, state);
      if (node.tiles) paintScores(node);
      else paintFace(node);
    }
    if (focus?.def.stage === stripLayer) paintChannels(focus);
  }

  function highlight(state) {
    const focus = nodes.find(node => node.def.id === state.focus);
    if (!focus) return;
    for (const node of nodes) {
      const active = node === focus;
      node.stage.dataset.active = String(active);
      node.title.setAttribute("aria-pressed", String(active));
      node.picture?.setAttribute("aria-pressed", String(active));
      node.tiles?.forEach(({item}, digit) => item.setAttribute("aria-pressed", String(active && state.digit === digit)));
    }
    if (focus.def.kind === "spatial" && frontChannels[focus.def.stage] !== state.channel) {
      frontChannels[focus.def.stage] = state.channel;
      if (focus.dataView) paintFace(focus);
    }
    showChannels(focus, state.channel);
    const a = valuesFor(focus.def, state.a, state.ta);
    const b = valuesFor(focus.def, state.b, state.tb);
    const position = focus.def.kind === "spatial" ? " · 通道 " + (state.channel + 1)
      : focus.tiles ? " · 数字 " + state.digit : "";
    const changed = countDifferences(a, b);
    selection.textContent = focus.def.name + position + " · " + changed.toLocaleString("en-US") + " 项变化";
  }

  function setMode(next) {
    mode = next;
    differenceLegend.hidden = mode !== "delta";
    modeButtons.forEach(item => item.setAttribute("aria-pressed", String(item.dataset.overviewMode === mode)));
    if (snapshot) capture(snapshot);
  }

  function stop() {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    playButton.setAttribute("aria-pressed", "false");
    playButton.textContent = "逐层播放";
  }

  function advance() {
    const node = nodes[playIndex++];
    if (!node) {
      stop();
      return;
    }
    const channel = node.def.kind === "spatial" ? frontChannels[node.def.stage] : undefined;
    selectNode(node.def.id, {channel});
    timer = setTimeout(advance, 950);
  }

  playButton.addEventListener("click", () => {
    if (timer !== null) {
      stop();
      return;
    }
    playIndex = 0;
    playButton.setAttribute("aria-pressed", "true");
    playButton.textContent = "停止播放";
    advance();
  });
  modeButtons.forEach(item => item.addEventListener("click", () => setMode(item.dataset.overviewMode)));
  setMode("b");

  return {capture, highlight, stop};
}
