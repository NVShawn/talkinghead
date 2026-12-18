// For a registered photo kp_s is constant, so kp_d identifies the input to the neural renderer.
// Sample actual speech poses rather than every Nth frame (which can miss short consonants).
const D = 63;
const lips = new Set([6, 12, 14, 17, 19, 20]); // same expression channels as MotionStitch
const metric = Float32Array.from({length: D}, (_, c) => lips.has(Math.floor(c / 3)) ? 4 : 1);

// Either choose new layers by farthest-point sampling, or match against a previous clip's bank.
// Retain just the three nearest neighbours per output frame, not the full frame x pose matrix.
export function planPoses(kp, {limit = 32, bank = null} = {}) {
  const n = kp.length / D;
  if (!Number.isInteger(n) || n < 1 || !Number.isInteger(limit) || limit < 1) throw Error('invalid pose dimensions');
  const candidates = bank ?? kp, count = bank ? bank.length / D : Math.min(n, limit);
  if (!Number.isInteger(count) || count < 1) throw Error('invalid pose bank');
  const anchors = [], layers = new Uint32Array(3*n), weights = new Float32Array(3*n);
  const dist = new Float64Array(3*n).fill(Infinity);
  let next = 0;
  for (let z = 0; z < count; z++) {
    const a = bank ? z : next;
    anchors.push(a);
    let farthest = 0;
    for (let i = 0; i < n; i++) {
      let d = 0;
      for (let j = 0; j < D; j++) {
        const delta = kp[D*i+j] - candidates[D*a+j];
        d += metric[j] * delta * delta;
      }
      const p = 3*i;
      for (let k = p; k < p+3; k++) {
        if (d >= dist[k]) continue;
        for (let l = p+2; l > k; l--) { dist[l] = dist[l-1]; layers[l] = layers[l-1]; }
        dist[k] = d; layers[k] = z; break;
      }
      if (dist[p] > farthest) { farthest = dist[p]; next = i; }
    }
    if (!bank && !farthest) break; // identical poses: one neural evaluation is exact
  }
  for (let p = 0; p < 3*n; p += 3) {
    if (dist[p] === 0) { weights[p] = 1; continue; }
    // Inverse fourth power emphasizes the nearest pose without hard switches between frames.
    let sum = 0;
    for (let j = 0; j < 3; j++) { weights[p+j] = (dist[p]/dist[p+j]) ** 2; sum += weights[p+j]; }
    for (let j = 0; j < 3; j++) weights[p+j] /= sum;
  }
  if (!bank) {
    bank = new Float32Array(anchors.length * D);
    anchors.forEach((a,z) => bank.set(kp.subarray(D*a,D*(a+1)),D*z));
  }
  return {anchors, layers, weights, bank};
}
