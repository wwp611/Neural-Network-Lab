importScripts("diffusion-math.js?v=1");
self.onmessage = ({data}) => {
  const frames = particleMath.simulate(data, progress => self.postMessage({progress}));
  self.postMessage({frames}, [frames.buffer]);
};
