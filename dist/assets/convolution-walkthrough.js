function createConvolutionWalkthrough({stages, playback, describeOperation, drawMap, coords, stepGrid, format, signed, colorBetween, choose, showModel}) {
  const get = id => document.getElementById("walk-" + id);
  const stageButtons = Array.from(document.querySelectorAll("[data-walk-stage]"));
  const sequence = ["conv1", "pool1", "conv2"];
  const inputCanvas = get("input-map");
  const outputCanvas = get("output-map");
  const side = get("side");
  const channel = get("output-channel");
  const scanButton = get("scan");
  const section = document.getElementById("convolution-walkthrough");
  const formulaButton = get("formula-toggle");
  const paper = [245, 249, 247];
  const teal = [33, 117, 105];
  const violet = [114, 86, 156];
  let data;
  let current = {id: "conv1", channel: 0, row: 0, col: 0};
  let sourceChannel = 0;
  let chosenTerm = null;
  let handoff = null;
  let timer = null;
  let cellEnd = 0;
  let scanning = false;
  let pausedRemaining = null;
  let selecting = false;
  let guided = true;
  let formulaOpen = false;

  const text = (id, value) => { get(id).textContent = value; };
  const location = (row, col) => "第 " + (row + 1) + " 行、第 " + (col + 1) + " 列";
  const activeImage = () => !guided && side.value === "b" ? [data.b, data.tb] : [data.a, data.ta];

  function view() {
    return describeOperation(current.id, ...activeImage(), current.channel, current.row, current.col);
  }

  function sliceIndex() {
    return current.id === "conv2" ? sourceChannel : 0;
  }

  function stopScan() {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    scanning = false;
    pausedRemaining = null;
    scanButton.setAttribute("aria-pressed", "false");
    scanButton.textContent = "扫一行";
  }

  function choosePosition(id, position = {}) {
    selecting = true;
    try {
      choose(id, position);
    } finally {
      selecting = false;
    }
  }

  function reset() {
    stopScan();
    sourceChannel = 0;
    chosenTerm = null;
    handoff = null;
  }

  function setFormula(open) {
    formulaOpen = open;
    section.dataset.formula = open ? "open" : "closed";
    formulaButton.setAttribute("aria-expanded", String(open));
    formulaButton.textContent = open ? "收起算式" : "展开算式";
  }

  function setPresentation(nextGuided, visible) {
    if (guided !== nextGuided) setFormula(false);
    guided = nextGuided;
    if (!visible) stopScan();
    render();
  }

  function visit(id) {
    if (id === current.id) return;
    if (guided) setFormula(false);
    const from = current;
    reset();
    if (id === "pool1" && from.id === "conv1") {
      handoff = from;
      chosenTerm = (from.row % 2) * 2 + from.col % 2;
      choosePosition(id, {channel: from.channel, row: Math.floor(from.row / 2), col: Math.floor(from.col / 2)});
    } else if (id === "conv2" && from.id === "pool1") {
      handoff = from;
      sourceChannel = from.channel;
      chosenTerm = 12;
      const layer = activeImage()[1].layers[2];
      const {size, channels} = stages[2];
      const plane = size ** 2;
      const position = from.row * size + from.col;
      let best = 0;
      for (let c = 1; c < channels; c++) {
        if (layer[c * plane + position] > layer[best * plane + position]) best = c;
      }
      choosePosition(id, {channel: best, row: from.row, col: from.col});
    } else {
      choosePosition(id);
    }
  }

  function standout(cells, isPool) {
    const field = isPool ? "value" : "product";
    let best = 0;
    for (let i = 1; i < cells.length; i++) {
      if (Math.abs(cells[i][field]) > Math.abs(cells[best][field])) best = i;
    }
    return best;
  }

  function getTermIndex(operation) {
    const {cells} = operation.windows[sliceIndex()];
    return chosenTerm ?? standout(cells, operation.isPool);
  }

  function color(value, range, palette = teal) {
    return colorBetween(paper, value < 0 ? violet : palette, range > 0 ? Math.min(1, Math.abs(value) / range) : 0);
  }

  function clipWindow(operation) {
    const row = Math.max(0, operation.top);
    const col = Math.max(0, operation.left);
    return {
      row, col,
      height: Math.min(operation.inputSize, operation.top + operation.width) - row,
      width: Math.min(operation.inputSize, operation.left + operation.width) - col
    };
  }

  function shortNumber(value) {
    if (Math.abs(value) < .005) return value === 0 ? "0" : format(value);
    return value.toFixed(2);
  }

  function fillMatrix(id, field, cells, width, active, poolValue) {
    const matrix = get(id);
    matrix.style.setProperty("--columns", String(width));
    if (matrix.children.length !== cells.length) {
      const buttons = cells.map((_, i) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "walk-cell numerics";
        button.addEventListener("click", () => {
          stopScan();
          chosenTerm = i;
          render();
        });
        button.addEventListener("keydown", event => {
          stepGrid(event, Math.floor(i / width), i % width, width, (row, col) => {
            stopScan();
            chosenTerm = row * width + col;
            render();
            matrix.children[chosenTerm].focus();
          });
        });
        return button;
      });
      matrix.replaceChildren(...buttons);
    }
    const range = Math.max(...cells.map(cell => Math.abs(cell[field])));
    const normal = field === "value" && current.id === "conv1" ? [49, 62, 72] : teal;
    cells.forEach((cell, i) => {
      const control = matrix.children[i];
      const value = cell[field];
      const shade = range ? Math.abs(value) / range : 0;
      control.textContent = shortNumber(value);
      control.style.setProperty("--cell-fill", color(value, range, normal));
      control.style.setProperty("--cell-ink", shade > .66 ? "#ffffff" : "#182e34");
      control.setAttribute("aria-pressed", String(i === active));
      control.setAttribute("aria-label", "窗口内第 " + (Math.floor(i / width) + 1) + " 行第 " + (i % width + 1) + " 列，" + format(value));
      control.title = (field === "value" && !cell.inside ? "边界外补零" : field === "weight" ? "卷积核权重" : location(cell.row, cell.col))
        + " · " + format(value);
      control.tabIndex = i === active ? 0 : -1;
      control.dataset.padded = String(field !== "weight" && !cell.inside);
      control.dataset.maximum = String(poolValue !== undefined && value === poolValue);
    });
  }

  function mapRange(pixels) {
    return pixels.reduce((max, value) => Math.max(max, value), 0);
  }

  function paintMaps(operation, term) {
    const inputChannel = operation.isPool ? current.channel : sliceIndex();
    const plane = operation.inputSize ** 2;
    const input = operation.input.subarray(inputChannel * plane, (inputChannel + 1) * plane);
    const inputRange = current.id === "conv1" ? 1 : mapRange(input);
    const inputColor = current.id === "conv1" ? [42, 56, 65] : teal;
    drawMap(inputCanvas, operation.inputSize, input, value => color(value, inputRange, inputColor),
      clipWindow(operation), term.inside ? term : null, {grid: true, outlineColor: "#b06b24", markerColor: "#b06b24"});
    const outputRange = mapRange(operation.output);
    drawMap(outputCanvas, operation.size, operation.output, (value, row, col) =>
      (scanning || pausedRemaining !== null) && row === current.row && col > current.col ? "#f5f8f7" : color(value, outputRange),
      null, current, {grid: true, markerColor: "#176d61"});
  }

  function showChannelSums(operation) {
    const panel = get("dots-panel");
    panel.hidden = current.id !== "conv2";
    if (panel.hidden) return;
    const group = get("dots");
    if (group.children.length !== operation.windows.length) {
      group.replaceChildren(...operation.windows.map((_, i) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "walk-channel numerics";
        button.addEventListener("click", () => {
          stopScan();
          sourceChannel = i;
          chosenTerm = null;
          render();
        });
        return button;
      }));
    }
    operation.windows.forEach(({sum}, i) => {
      const button = group.children[i];
      button.textContent = "通道 " + (i + 1) + " · " + signed(sum);
      button.setAttribute("aria-pressed", String(i === sourceChannel));
    });
  }

  function showEquation(operation) {
    const parts = operation.isPool
      ? [["窗口最大值", operation.value], ["填入池化图", operation.value]]
      : [[operation.inputChannels * 25 + " 项求和", operation.dot],
        ["加偏置 " + signed(operation.bias), operation.beforeRelu], ["ReLU · 负值取 0", operation.value]];
    const items = parts.map(([label, value]) => {
      const item = document.createElement("div");
      const caption = document.createElement("small");
      const result = document.createElement("strong");
      caption.textContent = label;
      result.textContent = format(value);
      result.className = "numerics";
      item.append(caption, result);
      return item;
    });
    get("equation").replaceChildren(...items);
  }

  function showHandoff(operation) {
    const nextButton = get("next");
    if (current.id === "conv1") {
      text("link", guided
        ? "卷积核每移到一个新位置，就在右图填入一个响应值。"
        : "同一个核在每个位置重复这次计算。右图每格表示该位置的局部图像对当前卷积核的响应。");
      nextButton.textContent = "把这一格送入池化";
    } else if (current.id === "pool1") {
      const previous = handoff && operation.windows[0].cells.find(cell => cell.row === handoff.row && cell.col === handoff.col);
      text("link", previous
        ? "上一步选中的格子是 " + format(previous.value) + "。这组四格的最大值 " + format(operation.value) + " 被填入右侧的池化格。"
        : "每四格取一个最大值，28 × 28 变成 14 × 14。池化图接着作为卷积 2 的输入。");
      nextButton.textContent = "追到卷积 2";
    } else {
      const previous = handoff && operation.windows[handoff.channel].cells.find(cell => cell.row === handoff.row && cell.col === handoff.col);
      text("link", previous
        ? "上一阶段的池化值 " + format(previous.value) + " 进入了输入通道 " + (handoff.channel + 1) + "。它乘以对应权重 " + format(previous.weight)
          + "，贡献 " + signed(previous.product) + "，和其余项一起决定右图这一格。"
        : "右图一格综合了 8 张输入图在同一区域内的响应。每张图有 25 项，一起参与这个卷积核的求和。");
      nextButton.textContent = guided ? "看完整模型" : "回到卷积 1";
    }
  }

  function showControls(operation) {
    text("channel-label", operation.isPool ? "池化通道" : "卷积核");
    const count = stages.find(stage => stage.id === current.id).channels;
    if (channel.options.length !== count) {
      channel.replaceChildren(...Array.from({length: count}, (_, i) => new Option(String(i + 1), i)));
    }
    channel.value = String(current.channel);
    stageButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.walkStage === current.id)));
    get("back").disabled = current.col === 0;
    get("forward").disabled = current.col === operation.size - 1;
    text("hint", scanning
      ? "窗口向右移动，刚算出的值依次填进右图这一行。"
      : guided
        ? "点右图可以换一个格子。"
        : "点右图定位一格的计算。橙框是读取的窗口，颜色越深数值越大。");
  }

  function render() {
    if (!data?.ta || !data?.tb) return;
    const operation = view();
    const cells = operation.windows[sliceIndex()].cells;
    const active = getTermIndex(operation);
    const term = cells[active];
    const pool = operation.isPool;
    section.dataset.step = current.id;
    if (guided) {
      text("title", {
        conv1: "5 × 5 怎样变成一格",
        pool1: "四格里留下哪个值",
        conv2: "池化值怎样进入下一次卷积"
      }[current.id]);
    } else {
      text("title", "跟着一格看卷积");
    }

    const titles = {
      conv1: ["原图像素", "卷积 1 的特征图"],
      pool1: ["卷积 1 的特征图", "池化后的特征图"],
      conv2: ["池化后的特征图", "卷积 2 的特征图"]
    }[current.id];
    text("input-title", titles[0]);
    text("input-shape", operation.inputSize + " × " + operation.inputSize);
    text("output-title", titles[1]);
    text("output-shape", operation.size + " × " + operation.size);
    text("output-position", location(current.row, current.col));
    text("output-value", format(operation.value));
    text("input-position", term.inside ? location(term.row, term.col) : "边界外 · 补 0");
    text("math-title", pool ? "四格取最大值" : guided ? "对应位置相乘，再把乘积相加" : "逐格相乘，求和得到一个输出格");
    text("patch-caption", pool ? "2 × 2 窗口" : "5 × 5 局部窗口");
    get("products").dataset.pool = String(pool);
    for (const id of ["times", "equals", "kernel-box", "term-box"]) get(id).hidden = pool;
    fillMatrix("patch", "value", cells, operation.width, active, pool ? operation.value : undefined);
    if (!pool) {
      fillMatrix("kernel", "weight", cells, operation.width, active);
      fillMatrix("terms", "product", cells, operation.width, active);
    }
    text("term", pool
      ? "选中值 " + format(term.value) + (term.value === operation.value ? " 是窗口最大值" : "，窗口最大值为 " + format(operation.value))
      : (term.inside ? "选中格 " : "边界补零 ") + format(term.value) + " × (" + format(term.weight) + ") ≈ " + signed(term.product));
    paintMaps(operation, term);
    showChannelSums(operation);
    showEquation(operation);
    showHandoff(operation);
    showControls(operation);
  }

  function capture(state) {
    data = state;
    if (sequence.includes(state.focus)) {
      const moved = state.focus !== current.id || state.row !== current.row || state.col !== current.col || state.channel !== current.channel;
      if (moved && !selecting) {
        stopScan();
        chosenTerm = null;
        handoff = null;
        if (state.focus !== current.id) sourceChannel = 0;
      }
      current = {id: state.focus, channel: state.channel, row: state.row, col: state.col};
    } else if (!selecting && (scanning || pausedRemaining !== null)) {
      stopScan();
    }
    render();
  }

  function moveTo(row, col, term = null) {
    stopScan();
    handoff = null;
    chosenTerm = term;
    choosePosition(current.id, {...current, row, col});
  }

  function pickInput(row, col) {
    if (current.id === "pool1") {
      moveTo(Math.floor(row / 2), Math.floor(col / 2), (row % 2) * 2 + col % 2);
    } else {
      moveTo(row, col, 12);
    }
  }

  function scheduleScan() {
    if (timer !== null) clearTimeout(timer);
    const remaining = Math.max(0, cellEnd - playback.time()) / playback.rate;
    timer = setTimeout(() => {
      timer = null;
      if (current.col === view().size - 1) {
        stopScan();
        render();
        return;
      }
      scanStep(current.col + 1);
    }, remaining);
  }

  function scanStep(col) {
    choosePosition(current.id, {...current, col});
    cellEnd = playback.time() + playback.cellDuration;
    scheduleScan();
  }

  playback.onChange(() => {
    if (scanning) scheduleScan();
  });

  stageButtons.forEach(button => button.addEventListener("click", () => visit(button.dataset.walkStage)));
  function selectImage(variant, position) {
    side.value = variant;
    stopScan();
    if (position && sequence.includes(position.id)) {
      sourceChannel = position.sourceChannel;
      chosenTerm = position.term;
      handoff = null;
      setFormula(true);
    }
    render();
  }

  side.addEventListener("change", () => selectImage(side.value));
  channel.addEventListener("change", () => {
    stopScan();
    if (current.id !== "conv2") handoff = null;
    choosePosition(current.id, {...current, channel: Number(channel.value)});
  });
  inputCanvas.addEventListener("click", event => {
    const {row, col} = coords(event, inputCanvas, view().inputSize);
    pickInput(row, col);
  });
  outputCanvas.addEventListener("click", event => {
    const {row, col} = coords(event, outputCanvas, view().size);
    moveTo(row, col);
  });
  inputCanvas.addEventListener("keydown", event => {
    const operation = view();
    const cell = operation.windows[sliceIndex()].cells[getTermIndex(operation)];
    stepGrid(event, cell.row, cell.col, operation.inputSize, pickInput);
  });
  outputCanvas.addEventListener("keydown", event => stepGrid(event, current.row, current.col, view().size, moveTo));
  get("back").addEventListener("click", () => moveTo(current.row, Math.max(0, current.col - 1)));
  get("forward").addEventListener("click", () => moveTo(current.row, Math.min(view().size - 1, current.col + 1)));
  formulaButton.addEventListener("click", () => setFormula(!formulaOpen));
  get("next").addEventListener("click", () => {
    if (guided && current.id === "conv2") {
      showModel();
      return;
    }
    visit(sequence[(sequence.indexOf(current.id) + 1) % sequence.length]);
    if (guided) {
      section.scrollIntoView({block: "start"});
      get("title").focus({preventScroll: true});
    }
  });
  function pauseScan() {
    if (!scanning) return;
    pausedRemaining = Math.max(0, cellEnd - playback.time());
    if (timer !== null) clearTimeout(timer);
    timer = null;
    scanning = false;
    scanButton.setAttribute("aria-pressed", "false");
    scanButton.textContent = "继续扫描";
    render();
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pauseScan();
  });
  scanButton.addEventListener("click", () => {
    if (scanning) return pauseScan();
    scanning = true;
    handoff = null;
    chosenTerm = null;
    scanButton.setAttribute("aria-pressed", "true");
    scanButton.textContent = "暂停扫描";
    if (pausedRemaining === null) {
      scanStep(0);
    } else {
      cellEnd = playback.time() + pausedRemaining;
      pausedRemaining = null;
      render();
      scheduleScan();
    }
  });

  setFormula(false);
  return {capture, reset, setPresentation, selectImage};
}
