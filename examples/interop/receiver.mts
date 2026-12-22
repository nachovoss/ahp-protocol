/**
 * Independent draft-3 callee for interoperability tests (Node >= 24).
 * Each stdin line is one complete clean 8 kHz mono PCM16LE burst in base64.
 * Implements only profile 0 with ChaCha20, no PSK. It rejects RS errors.
 * Never use this fixture as an authenticated production service.
 */
import {createPublicKey, createHash, generateKeyPairSync, diffieHellman,
        hkdfSync, createCipheriv, createDecipheriv} from "node:crypto";
import {crc32, inflateSync} from "node:zlib";
import {createInterface} from "node:readline";
import assert from "node:assert/strict";

const cat = Buffer.concat;
const byte = (...xs: number[]) => Buffer.from(xs);
function word(x: number) {
  const b = Buffer.alloc(2);
  b.writeUInt16BE(x);
  return b;
}
function mul(a: number, b: number) {
  let r = 0;
  while (b) {
    if (b & 1) r ^= a;
    a = (a << 1) ^ ((a & 128) ? 0x11d : 0);
    b >>= 1;
  }
  return r;
}
function rs(input: Buffer, parity: number) {
  let poly = [1];
  for (let i=0; i<parity; i++) {
    const next = [...poly, 0];
    poly.forEach((v, j) => next[j+1] ^= mul(v, 1 << i));
    poly = next;
  }
  const work = cat([input, Buffer.alloc(parity)]);
  for (let i=0; i<input.length; i++) {
    const v = work[i];
    for (let j=1; j<=parity; j++) work[i+j] ^= mul(v, poly[j]);
  }
  return cat([input, work.subarray(input.length)]);
}
function frame(kind: number, i: number, n: number, data: Buffer) {
  const head = cat([byte(164,kind), word(i), word(n), word(data.length)]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(cat([head,data])));
  return cat([head,crc,data]);
}

const pi = Math.PI;
function tukey(i: number, n: number) {
  const t = Math.min(i,n-1-i)/(.075*(n-1));
  return t >= 1 ? 1 : .5-.5*Math.cos(pi*t);
}
function pcm(n: number, sample: (i: number)=>number) {
  const out = Buffer.alloc(2*n);
  for (let i=0; i<n; i++) out.writeInt16LE(Math.round(32767*sample(i)),i*2);
  return out;
}
function modulate(data: Buffer) {
  const code = cat([rs(word(data.length),4),rs(data,6)]);
  const lead = pcm(320,i => {
    const t=i/8000;
    return .75*Math.sin(2*pi*(500*t+28750*t*t))*tukey(i,320);
  });
  const body = pcm(code.length*144,j => {
    const phase = j%72;
    const nib = (code[Math.floor(j/144)] >> (j%144<72 ? 4 : 0)) & 15;
    return phase>=64 ? 0 : .72*Math.sin(2*pi*(5+nib)*phase/64)*tukey(phase,64);
  });
  return cat([Buffer.alloc(64),lead,Buffer.alloc(128),body,Buffer.alloc(256)]);
}
function power(data: Buffer, pos: number, n: number, bin: number) {
  let x=0, y=0;
  for (let j=0; j<n; j++) {
    const s=data.readInt16LE((pos+j)*2)/32768;
    x += s*Math.cos(2*pi*bin*j/n);
    y += s*Math.sin(2*pi*bin*j/n);
  }
  return x*x+y*y;
}
function demodulate(data: Buffer) {
  const size=(data.length/2 - 544)/144;
  assert(Number.isInteger(size) && size>=24 && size<=255);
  const bytes=Buffer.alloc(size);
  for (let j=0; j<2*size; j++) {
    const bins=Array.from({length:16},(_,k)=>power(data,416+j*72,64,5+k));
    bytes[j>>1] |= bins.indexOf(Math.max(...bins)) << (j%2 ? 0 : 4);
  }
  const packet=bytes.subarray(6,-6);
  assert(bytes.subarray(0,6).equals(rs(word(packet.length),4)));
  assert(bytes.subarray(6).equals(rs(packet,6)));
  const kind=packet[1], i=packet.readUInt16BE(2), n=packet.readUInt16BE(4);
  const body=packet.subarray(12);
  assert(frame(kind,i,n,body).equals(packet));
  return {kind,i,n,body};
}

const keys=generateKeyPairSync("x25519");
const pub=keys.publicKey.export({format:"der",type:"spki"}).subarray(-32);
let tx: Buffer, rx: Buffer, aad: Buffer;
let flags=0, count=0, counter=0, received: Buffer|undefined;
const chunks: Buffer[]=[];
function open(data: Buffer, context: Buffer) {
  const d=createDecipheriv("chacha20-poly1305",rx,data.subarray(0,12),{authTagLength:16});
  d.setAAD(context,{plaintextLength:data.length-28});
  d.setAuthTag(data.subarray(-16));
  return cat([d.update(data.subarray(12,-16)),d.final()]);
}
function control(kind: number, i: number) {
  const nonce=Buffer.alloc(12);
  nonce.writeUInt32BE(counter++,8);
  const enc=createCipheriv("chacha20-poly1305",tx,nonce,{authTagLength:16});
  enc.setAAD(cat([aad,byte(kind),word(i),word(count)]),{plaintextLength:0});
  enc.final();
  return frame(kind,i,count,cat([nonce,enc.getAuthTag()]));
}
function answer(data: Buffer) {
  if (data.length===2560) {
    for(const bin of [30,42]) assert(power(data,448,128,bin)>100);
    return pcm(1280,i => {
      const t=i-320;
      if(t<0 || t>=640) return 0;
      const gain=.5-.5*Math.cos(pi*Math.min(40,t,639-t)/40);
      return gain*.35*(Math.sin(2*pi*34*t/128)+Math.sin(2*pi*46*t/128));
    });
  }
  const {kind,i,n,body}=demodulate(data);
  if(kind===4) {
    assert(i===0 && n===2 && body.length===40 && body[0]===3 && (body[1]&1) && body[3]===0 && body[5]===6);
    const peer=body.subarray(8);
    const publicKey=createPublicKey({type:"spki",format:"der",
        key:cat([Buffer.from("302a300506032b656e032100","hex"),peer])});
    const secret=diffieHellman({privateKey:keys.privateKey,publicKey});
    const derive=(dir:string)=>Buffer.from(hkdfSync("sha256",secret,cat([peer,pub]),"ahp-v1-"+dir,32));
    rx=derive("i2r"); tx=derive("r2i"); flags=body[4];
    const reply=cat([byte(3,1,0),body.subarray(3,8),pub]);
    aad=cat([Buffer.from("AHP/3"),createHash("sha256").update(cat([body,reply])).digest()]);
    return modulate(frame(4,1,2,reply));
  }
  if(kind===1) {
    assert(i<=chunks.length && i<n && n<=4096 && (!count || n===count));
    count=n;
    if(i===chunks.length) chunks.push(body);
    else assert(chunks[i].equals(body));
    return modulate(control(2,i));
  }
  assert(kind===5 && i===n && count===n && chunks.length===n);
  assert.equal(open(body,cat([aad,byte(5),word(n),word(n)])).length,0);
  const plain=open(cat(chunks),cat([aad,Buffer.from("D")]));
  received=flags ? inflateSync(plain,{maxOutputLength:1<<20}) : plain;
  return modulate(control(6,n));
}
for await (const line of createInterface({input:process.stdin})) {
  const reply=answer(Buffer.from(line,"base64"));
  console.log(JSON.stringify({pcm:reply.toString("base64"),cbor:received?.toString("hex")}));
}
