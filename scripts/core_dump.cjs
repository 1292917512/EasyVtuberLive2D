// Official Live2D Cubism Core / PurismCore .moc3 binary consistency & pose vertex evaluator.
// Usage: node core_dump.cjs <model.moc3> <poses.json> <out.json>
const fs = require('fs');
const path = require('path');

const CORE = process.env.CUBISM_CORE || path.join(__dirname, '_vendor', 'cubism', 'live2dcubismcore.min.js');
if (!fs.existsSync(CORE)) {
  console.error('CUBISM_CORE not found at ' + CORE);
  process.exit(3);
}

eval(
  fs.readFileSync(CORE, 'utf8') +
  '\n;global.Live2DCubismCore = (typeof Live2DCubismCore !== "undefined") ? Live2DCubismCore : PurismCore;'
);
const C = global.Live2DCubismCore;
const [mocPath, posesPath, outPath] = process.argv.slice(2);

setTimeout(() => {
  const buf = fs.readFileSync(mocPath);
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const v = C.Version.csmGetVersion();
  const info = {
    core_version: `${(v >>> 24) & 255}.${(v >>> 16) & 255}.${v & 65535}`,
    moc_header_version: buf[4],
    consistency: null,
  };
  try {
    if (C.Moc.hasMocConsistency) {
      info.consistency = C.Moc.hasMocConsistency(ab) ? 1 : 0;
    } else if (C.Moc.prototype && C.Moc.prototype.hasMocConsistency) {
      info.consistency = C.Moc.prototype.hasMocConsistency.call({}, ab) ? 1 : 0;
    }
  } catch (e) {
    info.consistency = 'error: ' + e.message;
  }

  if(C.Memory?.initializeAmountOfMemory) C.Memory.initializeAmountOfMemory(128*1024*1024);
  const moc = C.Moc.fromArrayBuffer(ab);
  if (!moc) {
    fs.writeFileSync(outPath, JSON.stringify({ info: Object.assign(info, { loaded: false }), meta: [], frames: [] }));
    process.exit(2);
  }
  info.moc_version = C.Version.csmGetMocVersion(moc, ab);
  const m = C.Model.fromMoc(moc);
  const d = m.drawables, P = m.parameters, ci = m.canvasinfo;
  info.loaded = true;
  info.canvas = { w: ci.CanvasWidth, h: ci.CanvasHeight, ox: ci.CanvasOriginX, oy: ci.CanvasOriginY, ppu: ci.PixelsPerUnit };

  const meta = [];
  for (let i = 0; i < d.count; i++) {
    meta.push({
      id: d.ids[i],
      tex: d.textureIndices[i],
      uv: Array.from(d.vertexUvs[i]),
      idx: Array.from(d.indices[i]),
      masks: Array.from(d.masks[i] || []),
      flags: d.constantFlags[i],
    });
  }

  const poses = JSON.parse(fs.readFileSync(posesPath, 'utf8'));
  const pid = Array.from(P.ids);
  info.params=pid;
  info.engine = typeof Live2DCubismCore !== 'undefined' && !/PurismCore/i.test(fs.readFileSync(CORE,'utf8').slice(0,2048)) ? 'cubism' : 'other';
  const frames = [];
  for (const pose of poses) {
    for (let j = 0; j < P.count; j++) P.values[j] = P.defaultValues[j];
    for (const [k, val] of Object.entries(pose)) {
      const j = pid.indexOf(k);
      if (j >= 0) P.values[j] = val;
    }
    m.update();
    const RO = d.renderOrders || m.renderOrders;
    const dr = [];
    for (let i = 0; i < d.count; i++) {
      dr.push({
        op: d.opacities[i],
        ro: RO[i],
        pos: Array.from(d.vertexPositions[i]),
      });
    }
    frames.push({ pose, dr });
    if (d.resetDynamicFlags) d.resetDynamicFlags();
  }
  const fd = fs.openSync(outPath, 'w');
  try {
    fs.writeFileSync(fd, JSON.stringify({ info, meta }).slice(0, -1) + ',"frames":[');
    for (let i = 0; i < frames.length; ++i) {
      fs.writeFileSync(fd, (i ? ',' : '') + JSON.stringify(frames[i]));
    }
    fs.writeFileSync(fd, ']}');
  } finally {
    fs.closeSync(fd);
  }
}, 50);
