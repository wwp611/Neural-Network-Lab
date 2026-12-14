function createFlowTopology({nodes, totalParameters, drawMap, colorBetween, format, pct, bestClass, onSelect}) {
  const get = id => document.getElementById(id);
  const track = get("flow-labels");
  const diagram = get("flow-overview-model");
  const links = get("flow-overview-links");
  const ctx = links.getContext("2d");
  const tiles = [];
  const columns = [];
  const names = {input: "灰度像素", flat: "按通道排列", linear: "加权求和", softmax: "Softmax"};
  const backgrounds = [247, 248, 253];
  const color = {input: [29, 34, 51], feature: [52, 70, 206], flat: [68, 83, 186]};
  let paintedTrace, paintedImage;
  let selectionKey;
  let route = null;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(className, label, select) {
    const node = element("button", className, label);
    node.type = "button";
    node.setAttribute("aria-controls", "flow-layer-panel");
    node.addEventListener("click", select);
    return node;
  }

  function featureMap(node, index, channel, n) {
    const spatial = node.spatial !== undefined;
    const activate = () => onSelect(index, spatial ? {channel} : undefined);
    const item = button("forward-feature", undefined, activate);
    const canvas = element("canvas", "forward-thumbnail");
    canvas.width = node.id === "flat" ? 1 : n;
    canvas.height = node.id === "flat" ? 256 : n;
    canvas.setAttribute("aria-hidden", "true");
    item.append(canvas);
    if (spatial) item.append(element("span", "forward-channel-number", String(channel + 1)));
    const label = spatial ? node.name + " · 通道 " + (channel + 1) : node.name + " · " + node.shape;
    item.setAttribute("aria-label", label);
    item.title = label;
    return {item, canvas};
  }

  function digitTile(index, digit) {
    const item = button("forward-overview-score", undefined, () => onSelect(index, {digit}));
    const gauge = element("span", "forward-gauge");
    const fill = element("i");
    gauge.append(fill);
    item.append(element("span", "forward-overview-digit", digit), gauge);
    return {item, fill};
  }

  nodes.forEach((node, index) => {
    const column = element("div", "forward-column");
    column.dataset.node = node.id;
    const name = button("forward-layer-name", node.id === "softmax" ? "输出概率" : node.name, () => onSelect(index));
    const shape = element("span", "forward-layer-shape", node.shape);
    const head = element("div", "forward-layer-heading");
    head.append(name, shape);

    const body = element("div", "forward-topology-body");
    const grid = element("div", "forward-topology-grid");
    const layer = index < 6
      ? Array.from({length: node.channels || 1}, (_, channel) => featureMap(node, index, channel, node.size || 28))
      : Array.from({length: 10}, (_, digit) => digitTile(index, digit));
    grid.append(...layer.map(({item}) => item));
    body.append(grid);
    column.append(head, body, element("span", "forward-layer-operation", node.operation || names[node.id]));
    if (index < nodes.length - 1) {
      const arrow = element("span", "forward-stage-arrow");
      arrow.setAttribute("aria-hidden", "true");
      column.append(arrow);
    }
    track.append(column);
    tiles.push(layer);
    columns.push({column, name});
  });

  get("flow-overview-parameters").textContent = totalParameters.toLocaleString("en-US") + " 个训练参数";

  function paint({image, trace}) {
    if (paintedTrace === trace && paintedImage === image) return;
    paintedTrace = trace;
    paintedImage = image;
    const predicted = bestClass(trace.probabilities);
    nodes.forEach((node, index) => {
      if (index >= 6) {
        const probabilities = node.id === "softmax";
        const values = probabilities ? trace.probabilities : trace.logits;
        const maximum = probabilities ? 1 : Math.max(...values.map(Math.abs)) || 1;
        tiles[index].forEach(({item, fill}, digit) => {
          const value = values[digit];
          const label = node.name + " · 数字 " + digit + " · " + (probabilities ? pct(value) : format(value));
          item.setAttribute("aria-label", label);
          item.title = label;
          item.dataset.predicted = String(probabilities && digit === predicted);
          const width = Math.abs(value) * (probabilities ? 100 : 50) / maximum;
          fill.style.width = width + "%";
          fill.style.left = (probabilities ? 0 : 50 - (value < 0 ? width : 0)) + "%";
          fill.dataset.negative = String(value < 0);
        });
        return;
      }
      const values = node.spatial !== undefined ? trace.layers[node.spatial] : node.id === "flat" ? trace.layers[3] : image;
      const maximum = node.id === "input" ? 1 : Math.max(...values) || 1;
      const hue = color[node.id] || color.feature;
      const heat = value => colorBetween(backgrounds, hue, Math.pow(value / maximum, .65));
      if (node.id === "flat") {
        const strip = tiles[index][0].canvas.getContext("2d");
        values.forEach((value, position) => {
          strip.fillStyle = heat(value);
          strip.fillRect(0, position, 1, 1);
        });
        return;
      }
      tiles[index].forEach(({canvas}, channel) => {
        const n = canvas.width;
        const plane = n * n;
        drawMap(canvas, n, values.subarray(channel * plane, (channel + 1) * plane), heat);
      });
    });
  }

  function redraw() {
    const frame = diagram.getBoundingClientRect();
    if (!frame.width || !frame.height) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.round(frame.width * ratio);
    const height = Math.round(frame.height * ratio);
    if (links.width !== width || links.height !== height) {
      links.width = width;
      links.height = height;
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, frame.width, frame.height);
    if (!route) return;
    const target = route.target.getBoundingClientRect();
    const endX = target.left - frame.left + 1;
    const endY = target.top + target.height / 2 - frame.top;
    route.sources.forEach(source => {
      const start = source.getBoundingClientRect();
      const fromX = start.right - frame.left - 1;
      const fromY = start.top + start.height / 2 - frame.top;
      const midpoint = (fromX + endX) / 2;
      const primary = source === route.primary;
      ctx.beginPath();
      ctx.moveTo(fromX, fromY);
      ctx.bezierCurveTo(midpoint, fromY, midpoint, endY, endX, endY);
      ctx.strokeStyle = primary ? "#b88e66" : "#b4bfee";
      ctx.lineWidth = primary ? 1.45 : 1;
      ctx.stroke();
    });
  }

  function highlight(index, probe) {
    const node = nodes[index];
    const position = node.spatial !== undefined ? probe.channel : index >= 6 ? probe.digit : 0;
    const target = tiles[index][position].item;
    const sourceIndex = node.spatial !== undefined ? node.spatial % 2 ? probe.channel : probe.sourceChannel
      : node.id === "flat" ? Math.floor(probe.feature / 16) : node.id === "softmax" ? probe.digit : 0;
    const allInputs = node.id === "conv2" || node.id === "softmax";
    const previous = index > 0 ? tiles[index - 1] : [];
    const primary = previous[sourceIndex]?.item;
    const sources = allInputs ? previous.map(({item}) => item) : primary ? [primary] : [];
    const key = index + ":" + position + ":" + sourceIndex;
    if (key === selectionKey) return;
    selectionKey = key;

    columns.forEach(({column, name}, i) => {
      column.dataset.active = String(i === index);
      column.dataset.feeds = String(i === index - 1);
      if (i === index) name.setAttribute("aria-current", "step");
      else name.removeAttribute("aria-current");
    });
    tiles.flat().forEach(({item}) => {
      item.setAttribute("aria-pressed", String(item === target));
      item.dataset.source = String(item === primary);
    });
    route = sources.length ? {target, sources, primary} : null;
    redraw();
  }

  if (typeof ResizeObserver === "function") new ResizeObserver(redraw).observe(diagram);
  let progressKey = "";
  function progress(index, probe, run) {
    const scope = run?.kind || "idle";
    const key = index + ":" + scope;
    const node = nodes[index];
    const current = columns[index].column;
    if (progressKey !== key) {
      progressKey = key;
      columns.forEach(({column}, i) => {
        column.dataset.phase = i > index && scope === "full" ? "waiting"
          : i === index && run ? "writing" : "ready";
        column.dataset.reader = String(i === index - 1 && node.spatial !== undefined);
      });
      if (scope === "full") {
        const viewport = diagram.parentElement;
        if (viewport && viewport.scrollWidth > viewport.clientWidth) {
          const x = current.offsetLeft + current.offsetWidth / 2 - viewport.clientWidth / 2;
          viewport.scrollTo({left: Math.max(0, x), behavior: "instant"});
        }
      }
    }
    if (node.spatial !== undefined) {
      const input = columns[index - 1].column;
      const w = [5, 2, 5, 3][node.spatial];
      const n = nodes[index - 1].size || 28;
      const stride = node.spatial % 2 === 0 ? 1 : w;
      const offset = stride === 1 ? -2 : 0;
      input.style.setProperty("--read-x", 100 * (probe.col * stride + offset) / n + "%");
      input.style.setProperty("--read-y", 100 * (probe.row * stride + offset) / n + "%");
      input.style.setProperty("--read-width", 100 * w / n + "%");
      current.style.setProperty("--write-x", 100 * (probe.col + .5) / node.size + "%");
      current.style.setProperty("--write-y", 100 * (probe.row + .5) / node.size + "%");
      if (!run) return;
      const nOut = node.size;
      const x = (run.written % nOut) / nOut * 100;
      const y = Math.floor(run.written / nOut) / nOut * 100;
      const bottom = (run.last + 1) / (nOut * nOut) * 100;
      const rowEnd = Math.min(bottom, y + 100 / nOut);
      // Mask exactly the unwritten suffix, including a partly completed row.
      current.style.setProperty("--unwritten", run.written > run.last ? "inset(100%)" :
        'polygon(' + x + '% ' + y + '%, 100% ' + y + '%, 100% ' + bottom +
        '%, 0 ' + bottom + '%, 0 ' + rowEnd + '%, ' + x + '% ' + rowEnd + '%)');
    } else if (node.id === "flat" && run) {
      current.style.setProperty("--unwritten", "inset(" + (run.written / 256 * 100) + "% 0 0)");
    } else if (index >= 6) {
      tiles[index].forEach(({item}, i) => { item.dataset.pending = String(Boolean(run && i >= run.written)); });
    }
  }

  return {paint, highlight, redraw, progress};
}
