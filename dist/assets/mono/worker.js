importScripts("network.js?v=1");
// Restart requests at the next denoising step instead of queuing obsolete runs.
let token=0, loading;
async function network() {
  const [bin,idx]=await Promise.all([fetch("mnist_conditional_fp32.onnx"),fetch("parameters.json")]);
  if (!bin.ok || !idx.ok) throw Error("Model request failed");
  const [bytes,index]=await Promise.all([bin.arrayBuffer(),idx.json()]);
  if (self.crypto?.subtle) {
    const hash=await crypto.subtle.digest("SHA-256",bytes);
    const hex=Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,"0")).join("");
    if (hex!=="8562896336d9e02e88e7fcd04d583db8327baaab59240e3e3b73a54fd664dd81") throw Error("Unexpected model hash");
  }
  return mono.create(bytes,index);
}
self.onmessage=async({data})=>{
  const {id,options}=data;
  token=id;
  if (!options) return;
  try {
    loading ||= network();
    const predict=await loading;
    let x=mono.initial(options);
    for (let k=0;k<mono.steps;k++) {
      if (token!==id) return;
      const frame=mono.advance(predict,x,options,k);
      x=frame.next;
      postMessage({id,k,frame},frame.layers.map(layer=>layer.buffer));
      if (k%3===2) await new Promise(resolve=>setTimeout(resolve,0));
    }
  } catch (e) {
    loading=null;
    postMessage({id,error:String(e)});
  }
};
