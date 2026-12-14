function createDenseGraph({get, net, names, model, colorBetween, drawMap, num, probability, bestClass, onSelect, onPixel}) {
  const wrapper = get("graph"), scroll = get("scroll");
  const links = get("links"), image = get("image"), vector = get("vector");
  const ctx = links.getContext("2d");
  const items = [[], [], [], [], []];
  const bg = [241, 244, 252], strong = [56, 73, 214], negative = [183, 91, 35];
  let trace, layer, unit, term, pixel, progressive, connections = [];
  let fold, phase, lastLayer, lastTrace;
  const label = (l, j) => l < 3 ? names[l] + " · 神经元 " + (j + 1) : names[l] + " · 数字 " + j;
  const maxAbs = x => x.reduce((m,v) => Math.max(m, Math.abs(v)), 0) || 1;

  for (let l = 1; l <= 4; l++) {
    get("title-" + l).addEventListener("click", () => onSelect(l));
    for (let j = 0; j < (l >= 3 ? 10 : 16); j++) {
      const btn = document.createElement("button");
      const mark = document.createElement("span");
      const value = document.createElement("span");
      btn.type = "button";
      btn.className = l === 4 ? "dense-prob" : "dense-neuron";
      mark.className = l === 4 ? "dense-bar" : "dense-dot";
      value.className = "dense-number";
      if (l === 4) {
        const digit = document.createElement("span");
        digit.textContent = j;
        btn.append(digit);
      } else if (l === 3) {
        mark.textContent = j;
      } else {
        value.textContent = j + 1;
      }
      btn.append(mark, value);
      btn.addEventListener("click", () => onSelect(l, j));
      btn.addEventListener("keydown", event => {
        if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
        event.preventDefault();
        const target = items[l][j + (event.key === "ArrowUp" ? -1 : 1)];
        if (target) { target.btn.focus(); target.btn.click(); }
      });
      get("nodes-" + l).append(btn);
      items[l].push({btn, mark, value});
    }
  }
  for (const id of ["image-title", "vector-title"]) get(id).addEventListener("click", () => onPixel(pixel));
  image.addEventListener("click", event => {
    const rect = image.getBoundingClientRect();
    const at = x => Math.max(0, Math.min(27, Math.floor(28 * x)));
    onPixel(28 * at((event.clientY - rect.top) / rect.height) + at((event.clientX - rect.left) / rect.width));
  });
  vector.addEventListener("click", event => {
    const rect = vector.getBoundingClientRect();
    onPixel(Math.min(783, Math.max(0, Math.floor((event.clientY - rect.top) * 784 / rect.height))));
  });
  for (const canvas of [image, vector]) {
    canvas.addEventListener("keydown", event => {
      const step = canvas === image ? 28 : 1;
      const amount = {ArrowUp: -step, ArrowDown: step, ArrowLeft: -1, ArrowRight: 1}[event.key];
      if (amount) { event.preventDefault(); onPixel(Math.max(0, Math.min(783, pixel + amount))); }
    });
  }

  function paintInputs() {
    const selected = layer < 2;
    const gray = value => colorBetween([249, 250, 254], [27, 34, 55], value);
    drawMap(image, 28, trace.layers[0], gray, null, selected ? {row: Math.floor(pixel / 28), col: pixel % 28} : null,
      {grid: true, gridColor: "#e4e8f2", markerColor: "#d38021"});
    const strip = vector.getContext("2d");
    trace.layers[0].forEach((v, i) => {
      strip.fillStyle = colorBetween(bg, strong, v);
      strip.fillRect(0, i, vector.width, 1);
    });
    if (selected) {
      strip.fillStyle = "#cc7624";
      strip.fillRect(0, pixel - 2, vector.width, 5);
    }
  }

  function render(next, l, j, source, index, scanning) {
    trace = next;
    layer = l;
    unit = j;
    term = source;
    pixel = index;
    progressive = scanning;
    phase = null;
    paintInputs();
    const winner = bestClass(trace.layers[4]);
    for (let k = 1; k <= 4; k++) {
      const values = trace.layers[k];
      const max = maxAbs(values);
      get("column-" + k).dataset.active = String(layer === k);
      items[k].forEach(({btn, mark, value}, i) => {
        const active = layer === k && i === unit;
        const waiting = scanning && (k > layer || (k === layer && layer !== 4 && i > unit));
        const feeding = k === layer - 1 && (layer < 4 ? i === term : i === unit);
        btn.setAttribute("aria-pressed", String(active));
        btn.dataset.feeding = String(feeding);
        btn.dataset.waiting = String(waiting);
        if (lastTrace !== trace) {
          const v = values[i];
          const amount = Math.pow(Math.abs(v) / max, .76);
          const info = label(k, i) + " · " + (k === 4 ? probability(v) : num(v));
          btn.title = info;
          btn.setAttribute("aria-label", info);
          if (k === 4) {
            value.textContent = probability(v);
            btn.dataset.winner = String(i === winner);
            mark.style.setProperty("--prob", 100 * v + "%");
          } else {
            mark.style.backgroundColor = colorBetween(bg, v < 0 ? negative : strong, amount);
            mark.style.color = amount > .57 ? "white" : "#303949";
            mark.style.borderColor = colorBetween([187, 195, 220], v < 0 ? negative : strong, amount);
          }
        }
      });
    }
    lastTrace = trace;
    get("image-column").dataset.active = get("vector-column").dataset.active = String(l === 0);
    const note = l === 0 ? "每行 28 个像素依次排入向量，当前选中第 " + (pixel + 1) + " 项。"
      : l === 4 ? "所有 10 个分类分数共同决定每个数字的概率。"
      : (l === 1 ? "隐藏层 1 的每个神经元接收全部 784 个像素。" : names[l] + " 的每个神经元接收上层全部 16 个激活值。")
        + "图中突出显示贡献较大的连接，计算时全部计入。";
    get("graph-note").textContent = note;
    if (lastLayer !== l && scroll.scrollWidth > scroll.clientWidth) {
      const target = l < 2 ? get("image-column") : get("column-" + l);
      scroll.scrollTo({left: Math.max(0, target.offsetLeft + (target.offsetWidth - scroll.clientWidth) / 2), behavior: "instant"});
    }
    lastLayer = l;
    layout();
  }

  function layout() {
    if (!trace) return;
    const rect = wrapper.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.round(rect.width * ratio), height = Math.round(rect.height * ratio);
    if (links.width !== width || links.height !== height) {
      links.width = width;
      links.height = height;
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    function box(node) {
      const b = node.getBoundingClientRect();
      return {x: b.left - rect.left, end: b.right - rect.left, y: b.top - rect.top, h: b.height};
    }
    const input = box(image), strip = box(vector);
    const nodes = items.map(row => row.map(({mark}) => {
      const b = box(mark);
      return {x: b.x, end: b.end, y: b.y + b.h / 2};
    }));
    fold = {input, strip};
    connections = [];
    for (let l = 1; l <= 3; l++) {
      const values = trace.layers[l - 1];
      for (let dst = 0; dst < nodes[l].length; dst++) {
        const active = l === layer && dst === unit;
        const pending = progressive && (l > layer || (l === layer && dst > unit));
        const edges = [];
        for (let src = 0; src < values.length; src++) {
          const impact = values[src] * net.weight(l, src, dst);
          if (impact !== 0 || (active && term === src)) edges.push({src, impact});
        }
        edges.sort((a,b) => Math.abs(b.impact) - Math.abs(a.impact));
        const max = Math.abs(edges[0]?.impact) || 1;
        edges.forEach(({src, impact}, rank) => {
          const selected = active && src === term;
          const outgoing = !progressive && l === layer + 1 && (layer ? src === unit : src === pixel);
          const limit = active ? 16 : l === 1 ? 2 : 3;
          if (rank >= limit && !selected && !outgoing) return;
          const start = l === 1 ? {end: strip.end, y: strip.y + strip.h * (src + .5) / 784} : nodes[l - 1][src];
          const end = nodes[l][dst];
          const power = Math.abs(impact) / max;
          const emphasized = !pending && (active || outgoing);
          const line = {
            x1: start.end, y1: start.y, x2: end.x, y2: end.y,
            power, selected, emphasized, pulse: active && impact !== 0,
            alpha: pending ? .045 : selected ? .96 : emphasized ? .18 + .67 * power : .045 + .105 * power,
            color: !emphasized ? "#7384b4" : impact === 0 ? "#929cbb" : impact > 0 ? "#4058d9" : "#ba641e"
          };
          connections.push(line);
        });
      }
    }
    connections.sort((a,b) => a.alpha - b.alpha);
    draw(phase);
  }

  function draw(t) {
    if (!fold) return;
    phase = t;
    const {input, strip} = fold;
    ctx.clearRect(0, 0, links.width, links.height);
    const inputY = input.y + (Math.floor(pixel / 28) + .5) * input.h / 28;
    const outputY = strip.y + (pixel + .5) * strip.h / 784;
    ctx.beginPath();
    ctx.moveTo(input.end, input.y);
    ctx.lineTo(strip.x, strip.y);
    ctx.lineTo(strip.x, strip.y + strip.h);
    ctx.lineTo(input.end, input.y + input.h);
    ctx.fillStyle = "#e7ecf9";
    ctx.fill();
    if (layer < 2) {
      ctx.beginPath();
      ctx.moveTo(input.end, inputY);
      ctx.lineTo(strip.x, outputY);
      ctx.strokeStyle = "#838eaa";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
    if (layer === 0 && t !== null) {
      const row = Math.floor(t * 28);
      ctx.beginPath();
      ctx.moveTo(input.end, input.y + input.h * (row + .5) / 28);
      ctx.lineTo(strip.x, strip.y + strip.h * t);
      ctx.strokeStyle = "#4257cf";
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
    for (const edge of connections) {
      const {x1,y1,x2,y2,power,alpha,color,selected,emphasized,pulse} = edge;
      const mid = (x1 + x2) / 2;
      ctx.globalAlpha = alpha;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.bezierCurveTo(mid, y1, mid, y2, x2, y2);
      ctx.lineWidth = selected ? 2.4 : emphasized ? .7 + 1.35 * power : .9;
      ctx.strokeStyle = color;
      ctx.stroke();
      if (pulse && t !== null) {
        const s = 1 - t;
        const x = s ** 3 * x1 + 3 * s * t * mid + t ** 3 * x2;
        const y = y1 + (y2 - y1) * t * t * (3 - 2 * t);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, 1.5 + power * 1.3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
  }

  if (typeof ResizeObserver === "function") new ResizeObserver(layout).observe(wrapper);
  return {render, draw};
}
