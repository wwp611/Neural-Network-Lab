// FP32 MonoDiffuse MNIST. Fixed graph from elixpo/monodiffuse, revision d5df011.
// parameters.json indexes raw_data offsets in the unmodified ONNX file. The
// implementation uses CHW tensors and a single sample to expose all six stages.
const mono = (() => {
  const n = 784, steps = 36;
  const sizes = [28,14,7,7,14,28], channels = [16,32,64,64,32,16];
  const schedule = new Float32Array(1000);
  for (let t=0; t<1000; t++) {
    const beta = Math.fround(.0001 + .0199*t/999);
    schedule[t] = (t ? schedule[t-1] : 1) * Math.fround(1-beta);
  }
  function create(bytes,index) {
    if (bytes.byteLength !== 906393 || Object.keys(index).length !== 70) throw Error("Invalid MonoDiffuse file");
    const params = {};
    for (const [name,[start,len]] of Object.entries(index)) {
      params[name] = new Float32Array(bytes.slice(start,start+len));
    }
    function linear(input,key) {
      const w=params[key+".weight"], y=params[key+".bias"].slice();
      for (let i=0,p=0; i<y.length; i++) {
        let a=y[i];
        for (let j=0;j<input.length;j++) a+=input[j]*w[p++];
        y[i]=a;
      }
      return y;
    }
    const silu = x => x/(1+Math.exp(-x));
    function condition(t,label) {
      const enc = new Float32Array(64);
      for (let i=0;i<32;i++) {
        const a=Math.fround(params.freq[i]*t);
        enc[i]=Math.sin(a); enc[i+32]=Math.cos(a);
      }
      const y=linear(linear(enc,"time_mlp.1").map(silu),"time_mlp.3");
      for (let i=0;i<64;i++) y[i]+=params["label_embedding.weight"][64*label+i];
      return y;
    }
    function normAct(x,key) {
      const w=params[key+".weight"], b=params[key+".bias"];
      const y=new Float32Array(x.length), group=x.length/8, area=x.length/b.length;
      for (let k=0;k<8;k++) {
        let mean=0,variance=0;
        const start=k*group, end=start+group;
        for (let j=start;j<end;j++) mean+=x[j];
        mean/=group;
        for (let j=start;j<end;j++) variance+=(x[j]-mean)**2;
        const inv=1/Math.sqrt(variance/group+1e-5);
        for (let p=start;p<end;p+=area) {
          const ch=p/area, factor=inv*w[ch], bias=b[ch];
          for (let j=p;j<p+area;j++) y[j]=silu((x[j]-mean)*factor+bias);
        }
      }
      return y;
    }
    function conv(x,s,key) {
      const w=params[key+".weight"], b=params[key+".bias"];
      const area=s*s, ic=x.length/area, y=new Float32Array(b.length*area);
      const point=w.length===b.length*ic, row=s+2, plane=row*row;
      const pad=point ? null : new Float32Array(plane*ic);
      if (!point) {
        for (let c=0;c<ic;c++) for (let i=0;i<s;i++) {
          const src=c*area+i*s;
          pad.set(x.subarray(src,src+s),c*plane+(i+1)*row+1);
        }
      }
      for (let o=0,k=0;o<b.length;o++) {
        const out=o*area;
        y.fill(b[o],out,out+area);
        for (let c=0;c<ic;c++) {
          if (point) {
            const a=w[k++], input=c*area;
            for (let i=0;i<area;i++) y[out+i]+=a*x[input+i];
          } else {
            const a=w[k++],d=w[k++],e=w[k++],f=w[k++],g=w[k++],h=w[k++],l=w[k++],m=w[k++],q=w[k++];
            let u=c*plane, j=out;
            for (let i=0;i<s;i++,u+=2) {
              for (let z=0;z<s;z++,u++,j++) {
                y[j]+=a*pad[u]+d*pad[u+1]+e*pad[u+2]+f*pad[u+row]+g*pad[u+row+1]+h*pad[u+row+2]
                      +l*pad[u+row*2]+m*pad[u+row*2+1]+q*pad[u+row*2+2];
              }
            }
          }
        }
      }
      return y;
    }
    function pool(x,s) {
      const y=new Float32Array(x.length/4);
      for (let i=0,k=0;i<x.length;i+=2*s) for (let j=i;j<i+s;j+=2)
        y[k++]=.25*(x[j]+x[j+1]+x[j+s]+x[j+s+1]);
      return y;
    }
    function expand(x,s,skip) {
      const y=new Float32Array(4*x.length+skip.length);
      for (let i=0;i<x.length;i++) {
        const p=Math.floor(i/s)*s*4+(i%s)*2;
        y[p]=y[p+1]=y[p+2*s]=y[p+2*s+1]=x[i];
      }
      y.set(skip,4*x.length);
      return y;
    }
    function block(x,s,key,time) {
      const h=conv(normAct(x,key+".norm1"),s,key+".conv1");
      const b=linear(time,key+".time"), a=s*s;
      for (let i=0;i<b.length;i++) for (let j=0;j<a;j++) h[i*a+j]+=b[i];
      const y=conv(normAct(h,key+".norm2"),s,key+".conv2");
      const skip=x.length===y.length ? x : conv(x,s,key+".skip");
      for (let i=0;i<y.length;i++) y[i]+=skip[i];
      return y;
    }
    function predict(x,t,label) {
      const emb=condition(t,label);
      const a=conv(x,28,"input");
      const b=block(pool(a,28),14,"down1",emb);
      const c=block(pool(b,14),7,"down2",emb);
      const d=block(c,7,"middle",emb);
      const e=block(expand(d,7,b),14,"up1",emb);
      const f=block(expand(e,14,a),28,"up2",emb);
      const noise=conv(normAct(f,"output_norm"),28,"output");
      return {noise,layers:[a,b,c,d,e,f]};
    }
    return predict;
  }
  function randomNoise(seed) {
    let z=seed|0;
    const uniform=()=>{
      z=(z+0x6D2B79F5)|0;
      let r=Math.imul(z^z>>>15,1|z);
      r=(r+Math.imul(r^r>>>7,61|r))^r;
      return ((r^r>>>14)>>>0)/4294967296;
    };
    return Float32Array.from({length:n},()=>Math.sqrt(-2*Math.log(1-uniform()))*Math.cos(2*Math.PI*uniform()));
  }
  function initial({seed,source,start}) {
    const gaussian=randomNoise(seed);
    if (!source) return gaussian;
    const c=Math.sqrt(schedule[start]),s=Math.sqrt(1-schedule[start]);
    return gaussian.map((v,i)=>c*(2*source[i]-1)+s*v);
  }
  function time(start,k) { return Math.floor(start*(steps-1-k)/(steps-1)); }
  function advance(predict,x,{start,label},k) {
    const t=time(start,k);
    const {noise,layers}=predict(x,t,label);
    const c=Math.sqrt(schedule[t]), s=Math.sqrt(1-schedule[t]);
    const clean=new Float32Array(n), next=new Float32Array(n);
    const last=k===steps-1, nextT=last ? -1 : time(start,k+1);
    const cc=last ? 1 : Math.sqrt(schedule[nextT]), ss=last ? 0 : Math.sqrt(1-schedule[nextT]);
    for (let i=0;i<n;i++) {
      const estimate=(x[i]-s*noise[i])/c;
      clean[i]=estimate;
      next[i]=last ? Math.max(-1,Math.min(1,estimate)) : cc*estimate+ss*noise[i];
    }
    if (!next.every(Number.isFinite)) throw Error("Invalid model output");
    return {t,nextT,x,noise,clean,next,layers};
  }
  return {steps,sizes,channels,initial,advance,time,create,schedule};
})();
