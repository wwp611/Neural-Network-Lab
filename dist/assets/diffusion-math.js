// All positions are in model coordinates with +y pointing up.
const particleMath = (() => {
  const count = 2000, steps = 80;
  const theta = t => Math.PI / 2 * (t / steps) * (.2 + .8 * t / steps);

  function generator(seed) {
    let state = seed | 0;
    function sample() {
      state = (state + 0x6D2B79F5) | 0;
      let z = Math.imul(state ^ state >>> 15, 1 | state);
      z = (z + Math.imul(z ^ z >>> 7, 61 | z)) ^ z;
      return ((z ^ z >>> 14) >>> 0) / 4294967296;
    }
    const gaussian = () => Math.sqrt(-2 * Math.log(1 - sample())) * Math.cos(2 * Math.PI * sample());
    return {sample, gaussian};
  }

  function cleanSample(shape, random, centers) {
    const u = random.sample(), sign = random.sample() < .5 ? -1 : 1;
    const t = 2 * Math.PI * u;
    let x, y;
    if (shape === "spiral") {
      const r = .12 + 1.99 * u;
      x = r * Math.cos(t + .35) * sign;
      y = r * Math.sin(t + .35) * sign;
    } else if (shape === "moons") {
      x = (1.39 * Math.cos(t / 2) - .69) * sign;
      y = (1.39 * Math.sin(t / 2) - .35) * sign;
    } else if (shape === "rings") {
      const r = 1.38 + .54 * sign;
      x = r * Math.cos(t);
      y = r * Math.sin(t);
    } else if (shape === "heart") {
      x = 1.95 * Math.sin(t) ** 3;
      y = .122 * (13 * Math.cos(t) - 5 * Math.cos(2*t) - 2 * Math.cos(3*t) - Math.cos(4*t) + 1.5);
    } else {
      [x,y] = centers[Math.floor(u * centers.length)];
    }
    return [x + .038 * random.gaussian(), y + .038 * random.gaussian()];
  }

  function target(shape, seed, centers, size = count) {
    const random = generator(seed ^ 0x5482d5);
    const points = new Float32Array(2 * size);
    for (let i = 0; i < size; i++) points.set(cleanSample(shape, random, centers), 2 * i);
    return points;
  }

  // Dense weights are input-major, exactly as stored by training/train_diffusion.py.
  function neural(data, checkpoint) {
    const raw = Uint8Array.from(atob(data.weights[checkpoint]), c => c.charCodeAt(0));
    const view = new DataView(raw.buffer);
    const parameters = Float64Array.from({length: raw.length / 4}, (_, i) => view.getFloat32(4 * i, true));
    let offset = 0;
    function take(size) {
      const part = parameters.subarray(offset, offset + size);
      offset += size;
      return part;
    }
    const [n, width, width2, out] = data.dims;
    const w1 = take(n * width), b1 = take(width), w2 = take(width * width2), b2 = take(width2);
    const w3 = take(width2 * out), b3 = take(out);
    if (offset !== parameters.length || n !== 32 || width !== 40 || width2 !== 40 || out !== 2) {
      throw new Error("Unexpected diffusion parameter dimensions");
    }
    const f = new Float64Array(n), h = new Float64Array(width), g = new Float64Array(width2);
    const v = new Float64Array(2), envelope = new Float64Array(data.freq.length);
    let angle = -1;
    function predict(x, y, a) {
      if (angle !== a) {
        angle = a;
        const s = Math.sin(a);
        f[2] = s; f[3] = Math.cos(a);
        f[4] = Math.sin(4*a); f[5] = Math.cos(4*a);
        f[6] = Math.cos(8*a); f[7] = Math.log(s + .025) / 2;
        for (let i = 0; i < envelope.length; i++) envelope[i] = 1 / (1 + (data.freq[i] * s) ** 2);
      }
      f[0] = x; f[1] = y;
      for (let i = 0, j = 8; i < envelope.length; i++) {
        const k = data.freq[i], scale = envelope[i];
        f[j++] = Math.sin(k*x) * scale; f[j++] = Math.sin(k*y) * scale;
        f[j++] = Math.cos(k*x) * scale; f[j++] = Math.cos(k*y) * scale;
      }
      for (let j = 0; j < 40; j++) {
        let sum = b1[j];
        for (let i = 0; i < 32; i++) sum += f[i] * w1[i*40+j];
        h[j] = Math.tanh(sum);
      }
      let vx = b3[0], vy = b3[1];
      for (let j = 0; j < 40; j++) {
        let sum = b2[j];
        for (let i = 0; i < 40; i++) sum += h[i] * w2[i*40+j];
        g[j] = Math.tanh(sum);
        vx += g[j] * w3[2*j];
        vy += g[j] * w3[2*j+1];
      }
      v[0] = vx; v[1] = vy;
      return v;
    }
    return {predict, layers: [f, h, g, v], size: offset};
  }

  // For a drawing use the exact conditional mean of a mixture of isotropic Gaussians.
  // This estimator has no trained neural weights. Stable log weights keep distant queries finite.
  function drawn(centers) {
    const v = new Float64Array(2), logw = new Float64Array(centers.length);
    const variance = .038 ** 2;
    const px = Float64Array.from(centers, p => p[0]), py = Float64Array.from(centers, p => p[1]);
    function predict(x, y, a) {
      const s = Math.sin(a), c = Math.cos(a), varT = s*s + variance*c*c;
      let top = -Infinity;
      for (let i = 0; i < px.length; i++) {
        const dx = x - c * px[i], dy = y - c * py[i];
        logw[i] = -.5 * (dx*dx + dy*dy) / varT;
        top = Math.max(top, logw[i]);
      }
      let total = 0, mx = 0, my = 0;
      for (let i = 0; i < px.length; i++) {
        const w = Math.exp(logw[i] - top);
        mx += px[i]*w; my += py[i]*w; total += w;
      }
      v[0] = s * (c * (1 - variance) * x - mx / total) / varT;
      v[1] = s * (c * (1 - variance) * y - my / total) / varT;
      return v;
    }
    return {predict};
  }

  function simulate({shape, seed, data, checkpoint, centers, forward}, report) {
    const random = generator(seed);
    const stride = 2 * count;
    const frames = new Float32Array(stride * (steps + 1));
    const noise = Float32Array.from({length: stride}, random.gaussian);
    frames.set(noise, steps * stride);
    if (forward) {
      const source = target(shape, seed, centers);
      for (let t = 0; t < steps; t++) {
        const s = Math.sin(theta(t)), c = Math.cos(theta(t));
        for (let i = 0; i < stride; i++) frames[t * stride + i] = c * source[i] + s * noise[i];
      }
      return frames;
    }
    const model = data ? neural(data, checkpoint) : drawn(centers);
    for (let t = steps; t >= 1; t--) {
      const a = theta(t), delta = theta(t-1) - a;
      const s = Math.sin(delta), c = Math.cos(delta);
      for (let j = t * stride; j < (t+1) * stride; j+=2) {
        const x = frames[j], y = frames[j+1], v = model.predict(x, y, a);
        frames[j-stride] = c*x + s*v[0];
        frames[j-stride+1] = c*y + s*v[1];
      }
      if (report && t % 10 === 1) report(steps - t + 1);
    }
    return frames;
  }
  return {count, steps, theta, target, neural, drawn, simulate};
})();
