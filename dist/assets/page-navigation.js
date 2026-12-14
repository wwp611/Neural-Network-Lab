function createCnnPageNavigation(onChange) {
  const get = id => document.getElementById(id);
  const root = get("cnn-app");
  const pageButtons = Array.from(document.querySelectorAll("[data-cnn-page]"));
  const paneButtons = Array.from(document.querySelectorAll("[data-lab-pane]"));
  const hashes = {
    input: "#experiment",
    trace: "#experiment-trace",
    model: "#experiment-model",
    values: "#experiment-values"
  };
  const links = {
    "#experiment": "input",
    "#experiment-trace": "trace",
    "#experiment-model": "model",
    "#experiment-values": "values",
    "#input-title": "input",
    "#prediction-title": "input",
    "#network-title": "model",
    "#network-track": "model",
    "#feature-title": "values",
    "#calculation": "values"
  };
  let pane = "input";

  function show(page, nextPane = pane, updateAddress = true) {
    const dense = page === "dnn";
    const particles = page === "particles";
    const images = page === "diffusion";
    const animals = page === "animals";
    const diffusion = particles || images || animals;
    const guided = page === "guide";
    const lab = page === "lab";
    if (lab) pane = nextPane;
    const canWalk = guided || (lab && pane === "trace");
    const input = lab && pane === "input";
    const values = lab && pane === "values";
    root.dataset.page = diffusion ? "diffusion" : page;
    root.dataset.pane = pane;

    get("cnn-flow").hidden = page !== "flow";
    get("dnn-flow").hidden = !dense;
    get("cnn-views").hidden = dense || diffusion;
    get("particle-lab").hidden = !particles;
    get("image-lab").hidden = !images;
    get("animal-lab").hidden = !animals;
    get("im-animals").setAttribute("aria-pressed",String(animals));
    root.querySelector("footer").hidden = animals;
    get("im-switch").hidden = !diffusion;
    get("im-tab").setAttribute("aria-pressed",String(images));
    get("im-particles").setAttribute("aria-pressed",String(particles));
    get("im-credit").hidden = !images;
    get("diffusion-credit").hidden = !particles;
    get("sample-credit").hidden = particles;
    get("cnn-credit").hidden = particles;
    get("dense-credit").hidden = !dense;
    get("model-title").textContent = diffusion ? "Diffusion 扩散模型" : dense ? "DNN 前向传播" : "CNN 前向传播";
    document.title = get("model-title").textContent;
    get("model-tagline").textContent = animals ? "从同一份噪声出发，看类别如何改变生成结果。" : images ? "看预训练模型 MonoDiffuse 如何生成手写数字。" : particles ? "观察 2,000 个随机点如何逐步形成图案。" : dense ? "每个神经元如何读入上一层的全部数值。" : "从手写数字的像素，到每一层的特征图。";
    const current = diffusion ? "diffusion" : dense ? "dnn" : "cnn";
    for (const id of ["cnn", "dnn", "diffusion"]) {
      if (id === current) get("model-" + id).setAttribute("aria-current", "page");
      else get("model-" + id).removeAttribute("aria-current");
    }
    get("lab-navigation").hidden = !lab;
    const tools = get("lab-tools");
    const toolSlot = get(dense ? "dense-input-tools" : page === "flow" ? "flow-input-tools" : "lab-tools-home");
    if (tools.parentElement !== toolSlot) toolSlot.append(tools);
    tools.hidden = !input && !dense && page !== "flow";
    get("convolution-walkthrough").hidden = !canWalk;
    get("lab-model").hidden = !lab || pane !== "model";
    get("lab-panels").hidden = !input && !values;
    get("lab-input").hidden = !input;
    get("lab-prediction").hidden = !input;
    get("lab-values").hidden = !values;
    get("calculation").hidden = !values;

    pageButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.cnnPage === page)));
    paneButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.labPane === pane)));
    if (updateAddress) {
      const hash = animals ? "#diffusion" : particles ? "#diffusion-particles" : images ? "#diffusion-digits" : dense ? "#dnn" : lab ? hashes[pane] : guided ? "#convolution-walkthrough" : "";
      const path = window.location.pathname + window.location.search;
      window.history.replaceState(window.history.state, "", path + hash);
    }
    onChange(page, canWalk);
  }

  function followLink() {
    const hash = window.location.hash;
    const target = links[hash];
    show(hash === "#diffusion-particles" ? "particles" : hash === "#diffusion-digits" ? "diffusion" : hash === "#diffusion" || hash === "#diffusion-animals" ? "animals" : hash === "#dnn" ? "dnn" : target ? "lab" : hash === "#convolution-walkthrough" || hash === "#walk-title" ? "guide" : "flow", target, false);
  }

  for (const [id, page] of [["model-cnn", "flow"], ["model-dnn", "dnn"], ["model-diffusion", "animals"]]) {
    get(id).addEventListener("click", event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      show(page);
    });
  }
  get("im-animals").addEventListener("click", () => show("animals"));
  get("im-tab").addEventListener("click", () => show("diffusion"));
  get("im-particles").addEventListener("click", () => show("particles"));
  get("dense-draw").addEventListener("click", () => show("lab", "input"));

  function openModel() {
    show("lab", "model");
    get("network-title").scrollIntoView({block: "start"});
  }

  pageButtons.forEach(button => button.addEventListener("click", () => show(button.dataset.cnnPage)));
  paneButtons.forEach(button => button.addEventListener("click", () => show("lab", button.dataset.labPane)));
  function inspect(id, imageSide = "a") {
    const supportsTrace = ["conv1", "pool1", "conv2"].includes(id);
    const guided = supportsTrace && imageSide === "a";
    show(guided ? "guide" : "lab", supportsTrace ? "trace" : "values");
    get(supportsTrace ? "walk-title" : "feature-title").scrollIntoView({block: "start"});
  }

  get("model-inspect").addEventListener("click", () => inspect());
  window.addEventListener("hashchange", followLink);
  followLink();
  return {openModel, inspect, show};
}
