function createNetworkFlow({stages, bestClass, pct, totalParameters, playback, editPixel, inspect, layerTools}) {
  const get = id => document.getElementById(id);
  const replay = get("flow-play");
  const sweep = get("flow-scan-row");
  const player = get("flow-player");
  const scrub = get("flow-seek");
  const profile = get("flow-profile");
  const scopes = ["row", "layer", "full"];
  const pace = get("flow-pace");
  let scope = "row";
  let profileCache;
  let anchored = false;
  const before = get("flow-previous-cell");
  const after = get("flow-next-cell");
  const next = get("layer-next");
  const flight = get("flow-transfer");
  const sides = Array.from(document.querySelectorAll("[data-flow-side]"));
  const reduced = Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
  const descriptions = [
    "同一个 5 × 5 卷积核逐格移动，捕捉输入图中的局部笔画。",
    "每次读取 2 × 2 个响应，留下最大值，特征图的边长减半。",
    "读入池化后的 8 张图。在同一位置，把 8 个通道的卷积结果相加。",
    "用 3 × 3 窗口取最大值。特征图的边长从 14 缩到 4。"
  ];
  const nodes = [
    {id: "input", name: "输入", shape: "1 × 28 × 28", description: "将手写图像转换成 28 × 28 个灰度值。"},
    ...stages.map((stage, spatial) => ({...stage, spatial,
      shape: stage.channels + " × " + stage.size + " × " + stage.size, description: descriptions[spatial]})),
    {id: "flat", name: "展平", shape: "256 个值", description: "16 张 4 × 4 特征图展开成一个向量，数值保持对应。"},
    {id: "linear", name: "全连接", shape: "10 个分数", description: "每个数字用自己的一组训练权重，对 256 个特征加权求和。"},
    {id: "softmax", name: "输出", shape: "10 个概率", description: "把十个分类分数换成总和为 100% 的概率。"}
  ];
  const durations = [0, 3800, 1900, 3500, 1550, 1400, 1660, 1270];
  let model, inputReference;
  let side = "a";
  let selected = 1;
  let visible = false;
  let run = null;
  let frame = null;
  let transfer = null;
  const topology = createFlowTopology({
    nodes, totalParameters, bestClass, pct,
    drawMap: layerTools.drawMap, colorBetween: layerTools.colorBetween, format: layerTools.format,
    onSelect(index, position) {
      if (!model) return;
      resetInteraction();
      select(index, position);
      focusSection("layer-title");
    }
  });

  const panel = createFlowLayerPanel({
    stages, bestClass, pct, ...layerTools,
    onInteract: resetInteraction,
    onRender() {
      updateControls();
      const probe = panel.current();
      topology.paint(data());
      topology.highlight(selected, probe);
    },
    onEdit(row, col) {
      side = "b";
      editPixel(row, col);
    }
  });

  function data() {
    return {...model, side, image: model[side], trace: side === "a" ? model.ta : model.tb};
  }

  function focusSection(id) {
    const heading = get(id);
    heading.focus({preventScroll: true});
    heading.scrollIntoView({block: "start", behavior: reduced ? "instant" : "smooth"});
  }

  function resetInteraction(atCell = false) {
    stop();
    if (scope === "full") scope = "row";
    anchored = atCell;
  }

  function mode() {
    return scope === "row" && nodes[selected].spatial === undefined ? "layer" : scope;
  }

  function bounds(kind) {
    const size = nodes[selected].size;
    const first = kind === "row" ? Math.floor(panel.index() / size) * size : 0;
    return {first, last: kind === "row" ? first + size - 1 : panel.count() - 1};
  }

  // Each bin represents an actual response, with max pooling only for a dense timeline.
  function profileValues(first, last) {
    const {trace} = data();
    const node = nodes[selected];
    const channel = panel.current().channel;
    const key = [selected, channel, first, last].join(":");
    if (profileCache?.trace === trace && profileCache.key === key) return profileCache;
    const spatial = node.spatial !== undefined;
    const values = spatial ? trace.layers[node.spatial] : selected === 5 ? trace.layers[3]
      : selected === 6 ? trace.logits : trace.probabilities;
    const offset = first + (spatial ? channel * node.size ** 2 : 0);
    const length = last - first + 1;
    const bins = new Array(Math.min(240, length)).fill(0);
    let peak = 0, strongest = first;
    for (let i = 0; i < length; i++) {
      const value = values[offset + i];
      const bin = Math.floor(i * bins.length / length);
      if (Math.abs(value) > Math.abs(bins[bin])) bins[bin] = value;
      if (Math.abs(value) > peak) {
        peak = Math.abs(value);
        strongest = i + first;
      }
    }
    profileCache = {trace, key, bins, peak, strongest};
    return profileCache;
  }

  function timeline(range) {
    const {first, last} = range;
    const index = panel.index();
    const length = last - first + 1;
    const value = index - first + 1;
    const ratio = (value - 1) / Math.max(1, length - 1);
    const probe = panel.current();
    const {bins, peak} = profileValues(first, last);
    const title = mode() === "row" ? "第 " + (probe.row + 1) + " 行" : nodes[selected].name;
    get("flow-position").textContent = title;
    get("flow-counter").textContent = value + " / " + length;
    scrub.max = String(length);
    scrub.value = String(value);
    scrub.setAttribute("aria-valuetext", title + "，第 " + value + (selected >= 6 ? " 类" : " 格"));
    scrub.style.setProperty("--filled", (ratio * 100) + "%");
    profile.parentElement.title = selected === 6 ? "高度表示分数的绝对值，棕色为负" : "柱高表示响应强弱，拖动定位到对应格子";
    const ctx = profile.getContext("2d");
    const step = profile.width / Math.max(1, bins.length - 1);
    ctx.clearRect(0, 0, profile.width, profile.height);
    bins.forEach((bin, i) => {
      const height = 4 + (profile.height - 4) * Math.abs(bin) / (peak || 1);
      const played = i <= Math.floor((value - 1) * bins.length / length);
      ctx.fillStyle = bin < 0 ? (played ? "#bc763f" : "#e4c7b4") : (played ? "#8997ef" : "#d6dcf1");
      const gap = Math.min(5, step * .12);
      ctx.fillRect(step * (i - .5) + gap, profile.height - height, step - gap * 2, height);
    });
  }

  function updateControls() {
    if (!model || !panel.current()) return;
    const kind = mode();
    const playing = Boolean(run && !run.paused);
    const full = run?.kind === "full";
    const spatial = nodes[selected].spatial !== undefined;
    const hasCells = panel.count() > 0;
    get("cnn-flow").dataset.view = kind;
    player.hidden = !hasCells;
    get("scope-row").hidden = !spatial;
    scopes.forEach(name => get("scope-" + name).setAttribute("aria-pressed", String(kind === name)));
    if (hasCells) {
      const range = run || bounds(kind);
      before.disabled = panel.index() <= range.first;
      after.disabled = panel.index() >= range.last;
      timeline(range);
    }
    const focused = run?.focus && run.written > run.focus.first && run.written <= run.focus.last + 1;
    pace.textContent = kind !== "full" ? playback.pace() : focused ? "慢放 · " + playback.pace() : "整网概览";
    pace.dataset.focus = String(Boolean(focused));
    replay.textContent = full ? (playing ? "暂停播放" : "继续播放") : "播放整网";
    replay.setAttribute("aria-pressed", String(full && playing));
    sweep.textContent = playing ? "暂停" : run ? "继续" : "播放";
    sweep.setAttribute("aria-pressed", String(playing));
    const hasNext = selected < nodes.length - 1;
    const reachable = hasNext && panel.handoff();
    next.hidden = !hasNext;
    next.disabled = !reachable;
    if (hasNext) next.textContent = reachable ? "追到" + nodes[selected + 1].name : "边缘格未被池化读取";
    const written = run ? Math.max(0, run.written - run.first) : 0;
    get("flow-progress").textContent = run ? "已写入 " + written + " / " + (run.last + 1 - run.first) + (selected >= 6 ? " 类" : " 格") : "";
    get("flow-overview-hint").textContent = full
      ? (focused ? "正在慢放最强响应附近的 5 格。" : "整网概览会在卷积层的强响应处自动慢放。")
      : "点击特征图，查看这个通道的计算。";
    get("flow-player-hint").textContent = !hasCells ? "点击右侧像素修改图像，切换 A、B 对比结果。"
      : (selected === 6 ? "柱高表示分数的绝对值，棕色为负。" : selected === 7 ? "柱高表示概率。" : "柱子越高，响应越强。")
        + "拖动定位，空格暂停或继续，左右方向键逐格查看。";
    topology.progress(selected, panel.current(), run);
  }

  function prediction() {
    const {probabilities} = data().trace;
    const digit = bestClass(probabilities);
    get("flow-digit").textContent = digit;
    get("flow-confidence").textContent = pct(probabilities[digit]);
    sides.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.flowSide === side)));
  }

  function select(index, position) {
    if (!model) return;
    selected = index;
    panel.open(nodes[selected], data(), position);
  }

  function endTransfer() {
    if (transfer) transfer.cancel();
    transfer = null;
    flight.hidden = true;
  }

  function advance(position) {
    const fromSide = selected === 0 && side === "a" ? 0 : 1;
    const from = get(fromSide ? "flow-output-map" : "flow-input-map");
    const bitmap = panel.image(fromSide);
    const fromBox = from.getBoundingClientRect();
    const applyMotion = visible && !reduced && typeof flight.animate === "function"
      && !from.hidden && bitmap && fromBox.width;
    endTransfer();
    if (applyMotion) flight.getContext("2d").drawImage(bitmap, 0, 0, flight.width, flight.height);
    select(selected + 1, position);
    const to = get("flow-input-map");
    if (!applyMotion || to.hidden) return false;
    const toBox = to.getBoundingClientRect();
    if (!toBox.width) return false;
    Object.assign(flight.style, {left: fromBox.left + "px", top: fromBox.top + "px",
      width: fromBox.width + "px", height: fromBox.height + "px"});
    flight.hidden = false;
    const destination = "translate(" + (toBox.left - fromBox.left) + "px, " + (toBox.top - fromBox.top)
      + "px) scale(" + toBox.width / fromBox.width + ")";
    transfer = flight.animate([
      {transform: "translate(0, 0)", opacity: .93, offset: 0},
      {transform: destination, opacity: .9, offset: .88},
      {transform: destination, opacity: 0, offset: 1}
    ], {duration: 590, easing: "ease-in-out", fill: "forwards"});
    transfer.playbackRate = playback.rate;
    transfer.onfinish = () => { flight.hidden = true; transfer = null; };
    return true;
  }

  function cancelFrame() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
  }

  function stop() {
    anchored = false;
    cancelFrame();
    endTransfer();
    run = null;
  }

  function request() {
    if (visible && run && !run.paused && frame === null) frame = requestAnimationFrame(tick);
  }

  // Only the overview compresses time. Near the strongest positive convolution
  // response it uses the exact same dwell per cell as a row or layer replay.
  function timing(kind, first, last) {
    const count = last + 1 - first;
    const unit = kind === "full" ? durations[selected] / count : playback.cellDuration;
    let focus = null;
    if (kind === "full" && (selected === 1 || selected === 3)) {
      const {strongest, peak} = profileValues(first, last);
      if (peak > 0) {
        const size = nodes[selected].size;
        const rowStart = Math.floor(strongest / size) * size;
        const start = Math.max(rowStart, Math.min(rowStart + size - 5, strongest - 2));
        focus = {first: start, last: start + 4};
      }
    }
    const delta = playback.cellDuration - unit;
    function timeAt(index) {
      const slowCells = focus ? Math.max(0, Math.min(5, index - focus.first)) : 0;
      return (index - first) * unit + slowCells * delta;
    }
    function indexAt(time) {
      let i;
      if (focus && time >= timeAt(focus.first)) {
        i = time < timeAt(focus.last + 1)
          ? focus.first + Math.floor((time - timeAt(focus.first)) / playback.cellDuration + 1e-8)
          : first + Math.floor((time - 5 * delta) / unit + 1e-8);
      } else i = first + Math.floor(time / unit + 1e-8);
      return Math.max(first, Math.min(last, i));
    }
    return {focus, timeAt, indexAt, duration: timeAt(last + 1)};
  }

  function begin(kind, delay = 0, from = null, paused = false) {
    const {first, last} = bounds(kind);
    const clock = timing(kind, first, last);
    const i = from ?? first;
    run = {kind, first, last, ...clock, start: null, elapsed: clock.timeAt(i), delay,
      written: from === null ? first : i + 1, paused};
    panel.seek(i, {first, written: run.written, until: last + 1});
    request();
  }

  function tick(now) {
    frame = null;
    if (!run || run.paused || !visible) return;
    const playbackTime = playback.time(now);
    if (run.start === null) run.start = playbackTime - run.elapsed;
    run.elapsed = Math.max(run.elapsed, playbackTime - run.start);
    if (run.elapsed < run.delay) {
      request();
      return;
    }
    const time = run.elapsed - run.delay;
    const written = run.indexAt(time) + 1;
    if (written !== run.written) {
      run.written = written;
      panel.seek(written - 1, {first: run.first, written, until: run.last + 1});
    }
    if (time >= run.duration + (run.kind === "full" ? 490 : 0)) {
      if (run.kind === "full" && selected < nodes.length - 1) {
        run = null;
        const moved = advance(panel.handoff(true));
        begin("full", moved ? 560 : 0);
      } else {
        const finishedNetwork = run.kind === "full";
        stop();
        if (finishedNetwork) panel.seek(bestClass(data().trace.probabilities));
        else panel.showAll();
      }
      return;
    }
    request();
  }

  function fitPlayback(kind) {
    if (!window.innerHeight) return;
    const overview = kind === "full" && window.innerWidth > 925;
    const top = (overview ? get("flow-labels") : player).getBoundingClientRect().top;
    const bottom = get("flow-board").getBoundingClientRect().bottom;
    const room = window.innerHeight;
    // Scroll once when playback starts, never while the reader is scrubbing or inspecting.
    const shift = top < 0 ? top - 6 : Math.min(top - 6, Math.max(0, bottom + 18 - room));
    if (Math.abs(shift) > 8) window.scrollBy({top: shift, behavior: reduced ? "instant" : "smooth"});
  }

  function toggle(kind) {
    if (!model) return;
    if (run?.kind === kind) {
      run.paused = !run.paused;
      run.start = null;
      if (run.paused) {
        cancelFrame();
        transfer?.pause();
      } else {
        transfer?.play();
        if (!transfer) fitPlayback(kind);
        request();
      }
      updateControls();
      return;
    }
    const from = anchored && kind !== "full" && panel.index() < bounds(kind).last ? panel.index() : null;
    stop();
    scope = kind;
    if (kind === "full") select(1, selected === 1 ? {channel: panel.current().channel} : undefined);
    begin(kind, 0, from);
    fitPlayback(kind);
  }

  function seekTo(i) {
    const kind = mode();
    const range = run || bounds(kind);
    stop();
    begin(kind, 0, Math.max(range.first, Math.min(range.last, i)), true);
  }

  function step(amount) {
    seekTo(panel.index() + amount);
  }

  function setScope(kind) {
    if (kind === mode()) return;
    const at = panel.index();
    const hadRun = Boolean(run) || anchored;
    stop();
    scope = kind;
    if (hadRun) begin(kind, 0, at, true);
    else updateControls();
  }

  function capture(nextModel) {
    resetInteraction();
    model = nextModel;
    if (inputReference !== model.a) {
      inputReference = model.a;
      select(selected);
    } else {
      panel.update(data());
    }
    prediction();
  }

  function setVisible(show) {
    visible = show;
    if (visible) {
      topology.redraw();
      request();
    } else {
      cancelFrame();
      endTransfer();
      if (run) run.start = null;
    }
  }

  get("flow-back-to-model").addEventListener("click", () => focusSection("flow-overview-title"));
  playback.onChange(() => {
    transfer?.updatePlaybackRate(playback.rate);
    updateControls();
  });
  scopes.forEach(kind => get("scope-" + kind).addEventListener("click", () => setScope(kind)));
  scrub.addEventListener("pointerdown", () => {
    if (run && !run.paused) toggle(run.kind);
  });
  scrub.addEventListener("input", () => seekTo((run || bounds(mode())).first + Number(scrub.value) - 1));
  window.addEventListener("keydown", event => {
    if (!visible || !model || !panel.count() || event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target;
    if (target.matches("select, textarea, [contenteditable], input:not([type=range]), summary, a")) return;
    if (event.code === "Space") {
      if (target.matches("button") && target !== sweep && target !== before && target !== after) return;
      event.preventDefault();
      if (!event.repeat) toggle(mode());
    } else if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && !target.matches("canvas, input")) {
      event.preventDefault();
      step(event.key === "ArrowLeft" ? -1 : 1);
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && run && !run.paused) toggle(run.kind);
  });
  replay.addEventListener("click", () => toggle("full"));
  sweep.addEventListener("click", () => toggle(mode()));
  before.addEventListener("click", () => step(-1));
  after.addEventListener("click", () => step(1));
  next.addEventListener("click", () => {
    const position = panel.handoff();
    if (!position || selected === nodes.length - 1) return;
    resetInteraction();
    advance(position);
  });
  get("layer-formula").addEventListener("click", () => {
    resetInteraction();
    panel.showAll();
    const {id} = nodes[selected];
    inspect(id, {...panel.current(), id}, side);
    updateControls();
  });
  function setSide(value) {
    resetInteraction();
    side = value;
    panel.update(data());
    prediction();
  }
  sides.forEach(button => button.addEventListener("click", () => setSide(button.dataset.flowSide)));
  return {capture, setVisible, setSide, getSide: () => side};
}
