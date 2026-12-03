import fs from "fs";
import { W2VFbank } from "/home/user/sandbox/asr/js/fbank_w2v.js";
const t = JSON.parse(fs.readFileSync("/tmp/stage/fbank.json")); const fb = new W2VFbank(t);
const refs = JSON.parse(fs.readFileSync("/tmp/stage/fbank_ref.json"));
function readWav(p){const b=fs.readFileSync(p);const n=(b.length-44)>>1;const o=new Float32Array(n);for(let i=0;i<n;i++)o[i]=b.readInt16LE(44+2*i)/32768;return o;}
for (const r of refs.slice(0,2)) {
  const w = readWav("/tmp/stage/"+r.file); const t0=Date.now(); const {data, frames} = fb.features(w);
  const bin = Buffer.from(r.feat, "base64"); const ref = new Float32Array(bin.buffer, bin.byteOffset, bin.length/4);
  let mx=0; for (let i=0;i<ref.length;i++) mx=Math.max(mx,Math.abs(ref[i]-data[i]));
  console.log(r.file, "frames", frames, "ref", r.shape, "len", data.length, ref.length, "maxdiff", mx, "ms", Date.now()-t0);
}
