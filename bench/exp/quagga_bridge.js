#!/usr/bin/env node
// E12: Quagga2 를 Python 에서 부르는 다리. Node 프로세스 하나를 계속 띄워 두고, 줄 단위 JSON 요청을 받아 decodeSingle 한 번을 돌린 결과를 줄 하나로 돌려준다.
//   요청  {"id": n, "path": "/dev/shm/....png", "size": <긴 변>, "multiple": true|false}
//   응답  {"id": n, "ok": true, "node_ms": <decodeSingle 전후 벽시계 ms>, "cpu_ms": <이 요청 동안 이 프로세스가 쓴 CPU ms>, "codes": [{"text", "format", "box": [[x,y]*4] 또는 null, "line": ...}]}
//   첫 줄(시작 알림) {"ready": true, "node": "v24...", "quagga": "1.14.1"}
// 설정(계획서 2-2, 결과를 보기 전에 정함): decoder.readers = ['code_128_reader'], numOfWorkers: 0, locate: true, inputStream.size = 입력 이미지의 긴 변(기본 800 은 큰 영상을 줄이고 작은 것을 키우므로 쓰지 않는다).
//   locator 의 halfSample, patchSize 와 그 밖의 값은 Quagga2 기본값이다. multiple 은 요청마다 받는다(Python 쪽 설정, results/e12/setup_12a.md 참고).
// 키·사용자 정보는 다루지 않는다. 입력은 Python 이 쓴 PNG 경로뿐이다.
'use strict';
const path = require('path');
const os = require('os');
const readline = require('readline');

const QDIR = process.env.QUAGGA_DIR || path.join(os.homedir(), 'opt', 'quagga2');
const Quagga = (m => m.default || m)(require(path.join(QDIR, 'node_modules', '@ericblade', 'quagga2')));
const qver = require(path.join(QDIR, 'node_modules', '@ericblade', 'quagga2', 'package.json')).version;

const TIMEOUT_MS = 30000;

function decode(req) {
  return new Promise((resolve) => {
    let done = false;
    const finish = (obj) => { if (!done) { done = true; clearTimeout(tm); resolve(obj); } };
    const tm = setTimeout(() => finish({ error: 'timeout' }), TIMEOUT_MS);
    try {
      Quagga.decodeSingle({
        src: req.path,
        numOfWorkers: 0,
        locate: true,
        inputStream: { size: req.size },
        decoder: { readers: ['code_128_reader'], multiple: !!req.multiple },
      }, (result) => finish({ result }));
    } catch (e) {
      finish({ error: String(e && e.message || e) });
    }
  });
}

function toCodes(result) {
  const arr = Array.isArray(result) ? result : (result ? [result] : []);
  const out = [];
  for (const r of arr) {
    if (!r || !r.codeResult || !r.codeResult.code) continue;
    const box = Array.isArray(r.box) ? r.box.map(p => [Number(p[0] !== undefined ? p[0] : p.x), Number(p[1] !== undefined ? p[1] : p.y)]) : null;
    const line = Array.isArray(r.line) ? r.line.map(p => [Number(p.x), Number(p.y)]) : null;
    out.push({ text: String(r.codeResult.code), format: String(r.codeResult.format || 'code_128'), box, line });
  }
  return out;
}

const rl = readline.createInterface({ input: process.stdin, terminal: false });
process.stdout.write(JSON.stringify({ ready: true, node: process.version, quagga: qver }) + '\n');

let chain = Promise.resolve();
rl.on('line', (line) => {
  chain = chain.then(async () => {
    let req;
    try { req = JSON.parse(line); } catch (e) { process.stdout.write(JSON.stringify({ ok: false, error: 'bad json' }) + '\n'); return; }
    if (req.quit) { process.exit(0); }
    const c0 = process.cpuUsage();
    const t0 = process.hrtime.bigint();
    const r = await decode(req);
    const ms = Number(process.hrtime.bigint() - t0) / 1e6;
    const cu = process.cpuUsage(c0);
    if (r.error) { process.stdout.write(JSON.stringify({ id: req.id, ok: false, error: r.error, node_ms: ms }) + '\n'); return; }
    process.stdout.write(JSON.stringify({ id: req.id, ok: true, node_ms: ms, cpu_ms: (cu.user + cu.system) / 1000, codes: toCodes(r.result) }) + '\n');
  });
});
rl.on('close', () => process.exit(0));
