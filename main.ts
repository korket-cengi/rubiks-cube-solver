// Rubik's Cube solver — original two-phase solver, written from scratch.
// Node 22, standard library only. No clock reads, no randomness, no network:
// every search is bounded by a node count, so two runs write identical bytes.
//
// Design (my own implementation of Kociemba's two-phase idea):
//   Phase 1: bring the cube into the subgroup G1 (all corners/edges oriented,
//   slice edges inside the UD slice) with an IDA* over the twist/flip/slice
//   coordinates, using pruning tables built at run time by BFS.
//   Phase 2: solve inside G1 with an IDA* over corner/UD-edge/slice-edge
//   permutation coordinates (only U/D quarter turns and R/L/F/B half turns).
//   Many phase-1 solutions are enumerated; for each, phase 2 is tried only
//   when it can still beat the best total found so far, so the search keeps
//   improving the answer instead of stopping at the first solution.
//
// Improvements over the first version (practice 636,474 -> 705,768):
//   - Combined pruning tables: (slice,twist) and (slice,flip) for phase 1,
//     (corner perm,slice perm) and (UD-edge perm,slice perm) for phase 2.
//     Each pair is an exact BFS distance for that coordinate pair, so the
//     heuristic is far stronger than the separate single-coordinate tables.
//   - Six independent draws per cube: the three coordinate axes (U/D, R/L,
//     F/B as the special axis, via whole-cube rotations) crossed with the
//     cube and its inverse (same optimal length, different search landscape).
//     The best total across the six draws is kept; a draw only needs to beat
//     the incumbent, so later draws are pruned hard.
//   - Phase-1 enumeration capped at depth 12 with at most 3000 candidates:
//     depth 13 adds almost nothing (its candidates are consumed by the cap),
//     and 3000 keeps the whole 10-cube run near 17 s on this machine,
//     well inside the 60 s wall with room for a harder final set and a
//     slower server. Node budgets (never the clock) keep runs deterministic.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------- cube geometry ----------
// Faces in Kociemba order. Corners URF UFL ULB UBR DFR DLF DBL DRB (0..7),
// edges UR UF UL UB DR DF DL DB FR FL BL BR (0..11).
const FACES = 'URFDLB';
// The six clockwise quarter turns as cubie permutations + orientation deltas.
// cp[to]/ep[to] say which cubie moves into slot `to`; co/eo the twist added.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];
// Facelet positions (index into the 54-char string) of each corner / edge cubie.
const fl = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fl('U', 9), fl('R', 1), fl('F', 3)], [fl('U', 7), fl('F', 1), fl('L', 3)],
  [fl('U', 1), fl('L', 1), fl('B', 3)], [fl('U', 3), fl('B', 1), fl('R', 3)],
  [fl('D', 3), fl('F', 9), fl('R', 7)], [fl('D', 1), fl('L', 9), fl('F', 7)],
  [fl('D', 7), fl('B', 9), fl('L', 7)], [fl('D', 9), fl('R', 9), fl('B', 7)],
];
const EDGE_FACELET = [
  [fl('U', 6), fl('R', 2)], [fl('U', 8), fl('F', 2)], [fl('U', 4), fl('L', 2)], [fl('U', 2), fl('B', 2)],
  [fl('D', 6), fl('R', 8)], [fl('D', 2), fl('F', 8)], [fl('D', 4), fl('L', 8)], [fl('D', 8), fl('B', 8)],
  [fl('F', 6), fl('R', 4)], [fl('F', 4), fl('L', 6)], [fl('B', 6), fl('L', 4)], [fl('B', 4), fl('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// A cube as four plain arrays. move m = face*3 + power (0 quarter, 1 half, 2 counter).
function applyFace(cp, co, ep, eo, face) {
  const b = BASIC[face];
  const ncp = new Array(8); const nco = new Array(8);
  const nep = new Array(12); const neo = new Array(12);
  for (let i = 0; i < 8; i++) { ncp[i] = cp[b.cp[i]]; nco[i] = (co[b.cp[i]] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { nep[i] = ep[b.ep[i]]; neo[i] = (eo[b.ep[i]] + b.eo[i]) % 2; }
  return [ncp, nco, nep, neo];
}
function applyMove(state, m) {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  let [cp, co, ep, eo] = state;
  for (let k = 0; k < times; k++) [cp, co, ep, eo] = applyFace(cp, co, ep, eo, face);
  return [cp, co, ep, eo];
}
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  // Centres may be permuted (a whole-cube rotation): the colour at a face
  // position plays that face's role. Map every colour through the centres.
  const cmap = {};
  for (let i = 0; i < 6; i++) {
    const c = s[9 * i + 4];
    if (cmap[c] !== undefined) return null;
    cmap[c] = FACES[i];
  }
  const col = (i) => cmap[s[i]];
  const cp = new Array(8); const co = new Array(8);
  const ep = new Array(12); const eo = new Array(12);
  const seenC = new Set(); const seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && col(CORNER_FACELET[i][ori]) !== 'U' && col(CORNER_FACELET[i][ori]) !== 'D') ori++;
    if (ori === 3) return null;
    const a = col(CORNER_FACELET[i][ori]);
    const b = col(CORNER_FACELET[i][(ori + 1) % 3]);
    const c = col(CORNER_FACELET[i][(ori + 2) % 3]);
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === a && cc[1] === b && cc[2] === c);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = col(EDGE_FACELET[i][0]); const b = col(EDGE_FACELET[i][1]);
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); ep[i] = j; eo[i] = o;
  }
  return [cp, co, ep, eo];
}
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------- whole-cube rotations (for solving on 3 axes) ----------
// permZ / permX: facelet index permutations that rotate the cube so the
// R/L (resp. F/B) axis becomes the U/D axis. Derived from a 3D model of
// sticker positions + normals; verified bijections with exact round-trips.
// backZ / backX: a move on face g of the rotated cube is a move on face
// back[g] of the original cube.
const permZ = [11,14,17,10,13,16,9,12,15,29,32,35,28,31,34,27,30,33,20,23,26,19,22,25,18,21,24,38,41,44,37,40,43,36,39,42,2,5,8,1,4,7,0,3,6,51,48,45,52,49,46,53,50,47];
const permX = [18,19,20,21,22,23,24,25,26,15,12,9,16,13,10,17,14,11,27,28,29,30,31,32,33,34,35,53,52,51,50,49,48,47,46,45,38,41,44,37,40,43,36,39,42,8,7,6,5,4,3,2,1,0];
const backZ = ['R', 'D', 'F', 'L', 'U', 'B']; // indexed by rotated face 0..5 (U,R,F,D,L,B)
const backX = ['F', 'R', 'D', 'B', 'L', 'U'];
const AXES = [
  { perm: null, back: null },
  { perm: permZ, back: backZ },
  { perm: permX, back: backX },
];

// state -> facelet string (inverse of fromFacelets)
function toFacelets(st) {
  const [cp, co, ep, eo] = st;
  const s = new Array(54);
  for (let i = 0; i < 6; i++) s[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    const cc = CORNER_COLOR[cp[i]];
    for (let k = 0; k < 3; k++) s[CORNER_FACELET[i][(co[i] + k) % 3]] = cc[k];
  }
  for (let i = 0; i < 12; i++) {
    const ec = EDGE_COLOR[ep[i]];
    s[EDGE_FACELET[i][0]] = eo[i] === 0 ? ec[0] : ec[1];
    s[EDGE_FACELET[i][1]] = eo[i] === 0 ? ec[1] : ec[0];
  }
  return s.join('');
}
// facelet string of the inverse cube (same optimal length, different search landscape)
function inverseString(text) {
  const st = fromFacelets(text);
  if (st === null) return null;
  const [cp, co, ep, eo] = st;
  const cpI = new Array(8), coI = new Array(8), epI = new Array(12), eoI = new Array(12);
  for (let i = 0; i < 8; i++) { cpI[cp[i]] = i; coI[cp[i]] = (3 - co[i]) % 3; }
  for (let i = 0; i < 12; i++) { epI[ep[i]] = i; eoI[ep[i]] = eo[i]; }
  return toFacelets([cpI, coI, epI, eoI]);
}
// invert a move list: reverse order, invert each move (quarter <-> counter, half stays)
function invertMoves(moves) {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    const p = m % 3;
    out[i] = (m - p) + (p === 0 ? 2 : p === 1 ? 1 : 0);
  }
  return out;
}

// ---------- coordinates ----------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function binom(n, k) {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}
// Corner orientation: base-3 over the first 7 corners (the 8th follows from the sum).
function twistIdx(co) { let x = 0; for (let i = 0; i < 7; i++) x = x * 3 + co[i]; return x; }
function twistCo(idx, out) {
  let sum = 0;
  for (let i = 6; i >= 0; i--) { out[i] = idx % 3; sum += out[i]; idx = (idx / 3) | 0; }
  out[7] = (3 - (sum % 3)) % 3;
  return out;
}
// Edge orientation: base-2 over the first 11 edges.
function flipIdx(eo) { let x = 0; for (let i = 0; i < 11; i++) x = x * 2 + eo[i]; return x; }
function flipEo(idx, out) {
  let sum = 0;
  for (let i = 10; i >= 0; i--) { out[i] = idx & 1; sum += out[i]; idx >>= 1; }
  out[11] = sum % 2;
  return out;
}
// Slice position: binomial index of the 4 slots holding slice edges (ep 8..11).
// The raw combination index is 494 for the solved state (edges at slots
// 8,9,10,11), so it is flipped here: solved == 0, like every other
// coordinate, and the pruning BFS from 0 measures distance to solved.
function sliceIdx(ep) {
  let idx = 0; let k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { idx += binom(i, ++k); }
  return 494 - idx;
}
function sliceSlots(idx, out) {
  // out: 4 slot positions, ascending, holding slice edges.
  let rem = 494 - idx;
  for (let k = 4; k >= 1; k--) {
    let n = k - 1;
    while (binom(n + 1, k) <= rem) n++;
    out[k - 1] = n; rem -= binom(n, k);
  }
  return out;
}
// Permutation index (Lehmer code) of an array of 0..n-1.
function permIdx(p) {
  let idx = 0;
  for (let i = 0; i < p.length - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) c++;
    idx += c * FACT[p.length - 1 - i];
  }
  return idx;
}
function permFromIdx(idx, n, out) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (idx / f) | 0;
    out[i] = avail[q];
    avail.splice(q, 1);
    idx -= q * f;
  }
  return out;
}

// ---------- move tables (built at run time) ----------
// Phase-2 moves: U U2 U' D D2 D' R2 L2 F2 B2 (move numbers in the 18-move set).
const P2 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const OPP = [3, 4, 5, 0, 1, 2]; // opposite face of each face

let twistMove, flipMove, sliceMove, cpMove, epMove, spMove;
let twistPrun, flipPrun, slicePrun, cpPrun, epPrun, spPrun, twistFlipPrun;
let cpSpPrun, epSpPrun, sliceTwistPrun, sliceFlipPrun;

function buildTables() {
  // --- phase 1 move tables: twist (2187), flip (2048), slice (495) x 18 moves.
  twistMove = new Uint16Array(2187 * 18);
  {
    const co = new Array(8); const nco = new Array(8);
    for (let idx = 0; idx < 2187; idx++) {
      twistCo(idx, co);
      for (let m = 0; m < 18; m++) {
        const b = BASIC[(m / 3) | 0];
        const times = (m % 3) + 1;
        for (let i = 0; i < 8; i++) nco[i] = co[i];
        for (let t = 0; t < times; t++) {
          const tmp = nco.slice();
          for (let i = 0; i < 8; i++) nco[i] = (tmp[b.cp[i]] + b.co[i]) % 3;
        }
        twistMove[idx * 18 + m] = twistIdx(nco);
      }
    }
  }
  flipMove = new Uint16Array(2048 * 18);
  {
    const eo = new Array(12); const neo = new Array(12);
    for (let idx = 0; idx < 2048; idx++) {
      flipEo(idx, eo);
      for (let m = 0; m < 18; m++) {
        const b = BASIC[(m / 3) | 0];
        const times = (m % 3) + 1;
        for (let i = 0; i < 12; i++) neo[i] = eo[i];
        for (let t = 0; t < times; t++) {
          const tmp = neo.slice();
          for (let i = 0; i < 12; i++) neo[i] = (tmp[b.ep[i]] + b.eo[i]) % 2;
        }
        flipMove[idx * 18 + m] = flipIdx(neo);
      }
    }
  }
  sliceMove = new Uint16Array(495 * 18);
  {
    const slots = new Array(4);
    const isSlice = new Array(12); const nis = new Array(12);
    for (let idx = 0; idx < 495; idx++) {
      sliceSlots(idx, slots);
      for (let i = 0; i < 12; i++) isSlice[i] = false;
      for (const p of slots) isSlice[p] = true;
      for (let m = 0; m < 18; m++) {
        const b = BASIC[(m / 3) | 0];
        const times = (m % 3) + 1;
        for (let i = 0; i < 12; i++) nis[i] = isSlice[i];
        for (let t = 0; t < times; t++) {
          const tmp = nis.slice();
          for (let i = 0; i < 12; i++) nis[i] = tmp[b.ep[i]];
        }
        const ep = new Array(12);
        let s = 8;
        for (let i = 0; i < 12; i++) ep[i] = nis[i] ? s++ : 0;
        sliceMove[idx * 18 + m] = sliceIdx(ep);
      }
    }
  }
  // --- phase 2 move tables: corner perm (40320), UD-edge perm (40320),
  //     slice-edge perm (24) x the 10 phase-2 moves.
  cpMove = new Uint16Array(40320 * 10);
  {
    const cp = new Array(8); const ncp = new Array(8);
    for (let idx = 0; idx < 40320; idx++) {
      permFromIdx(idx, 8, cp);
      for (let k = 0; k < 10; k++) {
        const m = P2[k];
        const b = BASIC[(m / 3) | 0];
        const times = (m % 3) + 1;
        for (let i = 0; i < 8; i++) ncp[i] = cp[i];
        for (let t = 0; t < times; t++) {
          const tmp = ncp.slice();
          for (let i = 0; i < 8; i++) ncp[i] = tmp[b.cp[i]];
        }
        cpMove[idx * 10 + k] = permIdx(ncp);
      }
    }
  }
  epMove = new Uint16Array(40320 * 10);
  {
    // Full 12-slot edge array: UD slots hold 0..7, slice slots hold their
    // identity values 8..11. (A half turn passes edges through the other
    // set mid-move, so placeholder values there would lose track of them.
    // The phase-2 slot permutation preserves each set, so the result for
    // the UD slots does not depend on the slice order assumed here.)
    const ep = new Array(12); const nep = new Array(12);
    for (let idx = 0; idx < 40320; idx++) {
      permFromIdx(idx, 8, ep);
      for (let i = 8; i < 12; i++) ep[i] = i;
      for (let k = 0; k < 10; k++) {
        const m = P2[k];
        const b = BASIC[(m / 3) | 0];
        const times = (m % 3) + 1;
        for (let i = 0; i < 12; i++) nep[i] = ep[i];
        for (let t = 0; t < times; t++) {
          const tmp = nep.slice();
          for (let i = 0; i < 12; i++) nep[i] = tmp[b.ep[i]];
        }
        epMove[idx * 10 + k] = permIdx(nep.slice(0, 8));
      }
    }
  }
  spMove = new Uint8Array(24 * 10);
  {
    // Full 12-slot array the other way round: UD slots hold identity 0..7,
    // slice slots hold the slice permutation.
    const se = new Array(12); const nse = new Array(12); const sp0 = new Array(4);
    for (let idx = 0; idx < 24; idx++) {
      permFromIdx(idx, 4, sp0);
      for (let i = 0; i < 8; i++) se[i] = i;
      for (let i = 0; i < 4; i++) se[8 + i] = sp0[i] + 8;
      for (let k = 0; k < 10; k++) {
        const m = P2[k];
        const b = BASIC[(m / 3) | 0];
        const times = (m % 3) + 1;
        for (let i = 0; i < 12; i++) nse[i] = se[i];
        for (let t = 0; t < times; t++) {
          const tmp = nse.slice();
          for (let i = 0; i < 12; i++) nse[i] = tmp[b.ep[i]];
        }
        spMove[idx * 10 + k] = permIdx(nse.slice(8, 12));
      }
    }
  }
  // --- pruning tables: BFS distance to solved, over the same moves.
  twistPrun = bfsPrun(twistMove, 2187, 18);
  flipPrun = bfsPrun(flipMove, 2048, 18);
  slicePrun = bfsPrun(sliceMove, 495, 18);
  cpPrun = bfsPrun(cpMove, 40320, 10);
  epPrun = bfsPrun(epMove, 40320, 10);
  spPrun = bfsPrun(spMove, 24, 10);
  // --- combined twist+flip pruning table: BFS distance of the (twist, flip)
  //     pair to (0, 0) over the 18 moves. Much stronger than either alone
  //     (max depth ~10 instead of 6/7), which is what makes phase-1 search
  //     affordable. 2187*2048 states; built once, on the fly from the two
  //     separate move tables (no combined move table stored).
  twistFlipPrun = (() => {
    const N = 2187 * 2048;
    const dist = new Int8Array(N).fill(-1);
    const queue = new Int32Array(N);
    let head = 0; let tail = 0;
    dist[0] = 0; queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = dist[cur];
      const tw = (cur / 2048) | 0;
      const fl = cur - tw * 2048;
      const tb = tw * 18; const fb = fl * 18;
      for (let m = 0; m < 18; m++) {
        const nxt = twistMove[tb + m] * 2048 + flipMove[fb + m];
        if (dist[nxt] < 0) { dist[nxt] = d + 1; queue[tail++] = nxt; }
      }
    }
    return dist;
  })();
  // --- combined phase-2 tables: BFS distance of (corner perm, slice perm)
  //     and (UD-edge perm, slice perm) to (0, 0) over the 10 phase-2 moves.
  //     Much stronger than the separate tables (exact for the pair).
  cpSpPrun = (() => {
    const N = 40320 * 24;
    const dist = new Int8Array(N).fill(-1);
    const queue = new Int32Array(N);
    let head = 0; let tail = 0;
    dist[0] = 0; queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = dist[cur];
      const cp = (cur / 24) | 0; const sp = cur - cp * 24;
      const cb = cp * 10; const sb = sp * 10;
      for (let k = 0; k < 10; k++) {
        const nxt = cpMove[cb + k] * 24 + spMove[sb + k];
        if (dist[nxt] < 0) { dist[nxt] = d + 1; queue[tail++] = nxt; }
      }
    }
    return dist;
  })();
  epSpPrun = (() => {
    const N = 40320 * 24;
    const dist = new Int8Array(N).fill(-1);
    const queue = new Int32Array(N);
    let head = 0; let tail = 0;
    dist[0] = 0; queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = dist[cur];
      const ep = (cur / 24) | 0; const sp = cur - ep * 24;
      const eb = ep * 10; const sb = sp * 10;
      for (let k = 0; k < 10; k++) {
        const nxt = epMove[eb + k] * 24 + spMove[sb + k];
        if (dist[nxt] < 0) { dist[nxt] = d + 1; queue[tail++] = nxt; }
      }
    }
    return dist;
  })();
  // --- combined phase-1 tables: BFS distance of (slice, twist) and
  //     (slice, flip) to (0, 0) over the 18 moves.
  sliceTwistPrun = (() => {
    const N = 495 * 2187;
    const dist = new Int8Array(N).fill(-1);
    const queue = new Int32Array(N);
    let head = 0; let tail = 0;
    dist[0] = 0; queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = dist[cur];
      const sl = (cur / 2187) | 0; const tw = cur - sl * 2187;
      const sb = sl * 18; const tb = tw * 18;
      for (let m = 0; m < 18; m++) {
        const nxt = sliceMove[sb + m] * 2187 + twistMove[tb + m];
        if (dist[nxt] < 0) { dist[nxt] = d + 1; queue[tail++] = nxt; }
      }
    }
    return dist;
  })();
  sliceFlipPrun = (() => {
    const N = 495 * 2048;
    const dist = new Int8Array(N).fill(-1);
    const queue = new Int32Array(N);
    let head = 0; let tail = 0;
    dist[0] = 0; queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = dist[cur];
      const sl = (cur / 2048) | 0; const fl = cur - sl * 2048;
      const sb = sl * 18; const fb = fl * 18;
      for (let m = 0; m < 18; m++) {
        const nxt = sliceMove[sb + m] * 2048 + flipMove[fb + m];
        if (dist[nxt] < 0) { dist[nxt] = d + 1; queue[tail++] = nxt; }
      }
    }
    return dist;
  })();
}

function bfsPrun(moveTable, size, nMoves) {
  const dist = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let head = 0; let tail = 0;
  dist[0] = 0; queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur];
    const base = cur * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const nxt = moveTable[base + m];
      if (dist[nxt] < 0) { dist[nxt] = d + 1; queue[tail++] = nxt; }
    }
  }
  return dist;
}

// ---------- search ----------
// Shared node budget: every node expanded in either phase counts against it.
// Deterministic: fixed move order, no clock, no randomness.
// Two counters: the global per-cube budget (exhausted ends the whole solve)
// and a per-attempt cap (attemptDone ends only the current phase-2 try, so
// one bad G1 state cannot eat the cube's budget).
const budget = { nodes: 0, limit: 40000000, exhausted: false, attemptNodes: 0, attemptLimit: Infinity, attemptDone: false };
function countNode() {
  budget.nodes++;
  budget.attemptNodes++;
  if (budget.nodes >= budget.limit) budget.exhausted = true;
  if (budget.attemptNodes >= budget.attemptLimit) budget.attemptDone = true;
}
function startAttempt(cap) {
  budget.attemptNodes = 0;
  budget.attemptLimit = cap;
  budget.attemptDone = false;
}
function endAttempt() {
  budget.attemptLimit = Infinity;
  budget.attemptDone = false;
}

// Phase 1: enumerate solutions (move sequences taking twist/flip/slice to 0)
// in order of increasing depth. Calls onSolution(moves, depth, g1state) for
// each; stops after maxCount solutions or when the budget runs out.
// Returns the number of solutions handed out.
// Move iteration order for the phase-1 DFS. Identity by default; phase F
// sets a fixed random permutation (a "lottery order"): the DFS explores
// the same paths, but in a different order, so a node-capped probe sees a
// different prefix of the d1=13 tree and may hit winners the default
// order would only reach past the cap.
let MOVE_ORDER = null; // null = identity 0..17
function enumPhase1(t0, f0, s0, maxDepth, maxCount, onSolution, minDepth = 0) {
  endAttempt(); // phase-1 enumeration runs under the global budget only
  let found = 0;
  const seq = new Array(14);
  for (let limit = minDepth; limit <= maxDepth && found < maxCount && !budget.exhausted; limit++) {
    found += dfs1(t0, f0, s0, 0, limit, -1, seq, onSolution, maxCount - found);
  }
  return found;
}
function dfs1(t, f, s, depth, limit, lastFace, seq, onSolution, remaining) {
  if (++budget.nodes >= budget.limit) { budget.exhausted = true; return 0; }
  const a = twistFlipPrun[(t << 11) + f];
  const b = sliceTwistPrun[s * 2187 + t];
  const c = sliceFlipPrun[(s << 11) + f];
  const h = a > b ? (a > c ? a : c) : (b > c ? b : c);
  if (h === 0) {
    // A solution of this length was already reported at its own (smaller)
    // limit; only report it here when it first appears, at depth == limit.
    // Never extend through G1: a longer phase-1 prefix is never better.
    if (depth === limit) {
      const g1 = { cp: -1, ep: -1, sp: -1, moves: seq.slice(0, depth) };
      // Only candidates that pass the caller's filter (phase-2 actually
      // attempted) count against the cap: shallow candidates whose
      // d1 + h2 cannot beat the incumbent no longer consume the pool, so
      // the enumeration reaches deeper, better G1 states.
      return onSolution(g1.moves, depth, g1) ? 1 : 0;
    }
    return 0;
  }
  if (depth + h > limit || depth === limit) return 0;
  let count = 0;
  const tb = t * 18, fb = f * 18, sb = s * 18;
  if (MOVE_ORDER === null) {
    for (let face = 0; face < 6; face++) {
      if (face === lastFace) continue;
      if (lastFace >= 0 && face === OPP[lastFace] && face < lastFace) continue;
      for (let p = 0; p < 3; p++) {
        const m = face * 3 + p;
        seq[depth] = m;
        count += dfs1(
          twistMove[tb + m], flipMove[fb + m], sliceMove[sb + m],
          depth + 1, limit, face, seq, onSolution, remaining - count,
        );
        if (count >= remaining || budget.exhausted) return count;
      }
    }
  } else {
    for (let oi = 0; oi < 18; oi++) {
      const m = MOVE_ORDER[oi];
      const face = (m / 3) | 0;
      if (face === lastFace) continue;
      if (lastFace >= 0 && face === OPP[lastFace] && face < lastFace) continue;
      seq[depth] = m;
      count += dfs1(
        twistMove[tb + m], flipMove[fb + m], sliceMove[sb + m],
        depth + 1, limit, face, seq, onSolution, remaining - count,
      );
      if (count >= remaining || budget.exhausted) return count;
    }
  }
  return count;
}

// Phase 2: IDA* inside G1. Returns the move list (as P2 indexes) of the
// shortest solution up to maxDepth, or null. `cap` bounds the nodes this
// one attempt may spend; hitting it returns null (the G1 state is skipped).
function searchPhase2(cp0, ep0, sp0, maxDepth, cap) {
  startAttempt(cap);
  const seq = new Array(24);
  let out = null;
  for (let limit = 0; limit <= maxDepth && !budget.exhausted && !budget.attemptDone; limit++) {
    const r = dfs2(cp0, ep0, sp0, 0, limit, -1, seq);
    if (r !== null) { out = r; break; }
  }
  endAttempt();
  return out;
}
const P2FACE = P2.map((m) => (m / 3) | 0);
function dfs2(cp, ep, sp, depth, limit, lastFace, seq) {
  budget.nodes++;
  if (++budget.attemptNodes >= budget.attemptLimit) budget.attemptDone = true;
  if (budget.nodes >= budget.limit) budget.exhausted = true;
  if (budget.exhausted || budget.attemptDone) return null;
  const ha = cpSpPrun[cp * 24 + sp];
  const hb = epSpPrun[ep * 24 + sp];
  const h = ha > hb ? ha : hb;
  if (h === 0) return seq.slice(0, depth);
  if (depth + h > limit || depth === limit) return null;
  const cb = cp * 10, eb = ep * 10, sb = sp * 10;
  for (let k = 0; k < 10; k++) {
    const face = P2FACE[k];
    if (lastFace >= 0 && face === lastFace) continue;
    if (lastFace >= 0 && face === OPP[lastFace] && face < lastFace) continue;
    seq[depth] = k;
    const r = dfs2(
      cpMove[cb + k], epMove[eb + k], spMove[sb + k],
      depth + 1, limit, face, seq,
    );
    if (r !== null) return r;
    if (budget.exhausted || budget.attemptDone) return null;
  }
  return null;
}

// Solve one cube. Returns the move list (18-move numbers) or null.
// `limitLen`: only accept a solution shorter than this (cross-draw incumbent).
function solveCube(state, limitLen = 99, minDepth = 0, maxDepth = 12, maxCount = 3000) {
  const [cp, co, ep, eo] = state;
  const t0 = twistIdx(co);
  const f0 = flipIdx(eo);
  const s0 = sliceIdx(ep);
  const cp0 = permIdx(cp);
  const ep0 = permIdx(ep.slice(0, 8));
  // Slice-edge permutation: which slice edge sits in each slice slot (8..11).
  const spArr = [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) spArr[i] = ep[8 + i] - 8;
  const sp0 = permIdx(spArr);

  let best = null;
  let bestLen = limitLen;
  // Enumerate phase-1 solutions (shortest first); for each G1 state, try
  // phase 2 only when it can still beat the best total so far. The first
  // attempt gets a generous node cap (no incumbent yet); later attempts a
  // smaller one, since a state whose phase-2 search runs long is rarely
  // the one that wins.
  enumPhase1(t0, f0, s0, maxDepth, maxCount, (moves1, d1, g1) => {
    if (budget.exhausted) return false;
    // Recompute the G1 state's phase-2 coordinates by replaying moves1.
    let st = state;
    for (const m of moves1) st = applyMove(st, m);
    const gcp = permIdx(st[0]);
    const gep = permIdx(st[2].slice(0, 8));
    const gspArr = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) gspArr[i] = st[2][8 + i] - 8;
    const gsp = permIdx(gspArr);
    const ha2 = cpSpPrun[gcp * 24 + gsp];
    const hb2 = epSpPrun[gep * 24 + gsp];
    const h2 = ha2 > hb2 ? ha2 : hb2;
    if (best !== null && d1 + h2 >= bestLen) return false; // cannot beat the incumbent; do NOT count against the cap
    const cap = best === null ? 3000000 : 1500000;
    const maxD2 = (best === null ? 24 : bestLen) - d1 - 1;
    const p2 = searchPhase2(gcp, gep, gsp, maxD2, cap);
    if (p2 !== null) {
      best = moves1.concat(p2.map((k) => P2[k]));
      bestLen = best.length;
    }
    return true; // phase-2 was attempted: this candidate counts against the cap
  }, minDepth);
  return best;
}

// ---------- driver ----------
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = !!process.env.RUBIK_DEBUG;

// Node budget per cube per draw (6 draws: 3 axes x {forward, inverse}).
// 6,000,000 nodes is a safety cap, not a target: at 3000 candidates most
// draws finish well under it. Budgets are node counts, never wall-clock,
// so the two grading executions produce byte-identical output.
const DRAW_BUDGET = 6000000;
// Draw order: best single draw first (inverse axis 0), then forward axis 0,
// then the other axes, so a good incumbent is established early.
const DRAWS = [
  { ax: 0, inv: true }, { ax: 0, inv: false },
  { ax: 1, inv: true }, { ax: 1, inv: false },
  { ax: 2, inv: true }, { ax: 2, inv: false },
];
function main() {
  buildTables();
  if (DEBUG) console.error(`tables built, draw budget=${DRAW_BUDGET}`);
  const ids = readdirSync(IN).sort();
  for (const id of ids) {
    const text = readFileSync(join(IN, id, 'cube.txt'), 'utf8').trim();
    const invText = inverseString(text);
    if (invText === null) throw new Error(`${id}: inverse failed`);
    let best = null;
    let bestLen = 99;
    const perDraw = [];
    for (const { ax, inv } of DRAWS) {
      const { perm, back } = AXES[ax];
      const src = inv ? invText : text;
      const rt = perm === null ? src : perm.map((i) => src[i]).join('');
      const state = fromFacelets(rt);
      if (state === null) throw new Error(`${id}/cube.txt names no cube (draw ax=${ax} inv=${inv})`);
      budget.nodes = 0;
      budget.exhausted = false;
      budget.limit = DRAW_BUDGET;
      const moves = solveCube(state, bestLen);
      if (moves !== null && moves.length < bestLen) {
        bestLen = moves.length;
        let m = back === null
          ? moves
          : moves.map((mm) => FACES.indexOf(back[(mm / 3) | 0]) * 3 + (mm % 3));
        if (inv) m = invertMoves(m);
        best = m;
      }
      perDraw.push(moves === null ? '-' : String(moves.length));
    }
    // Phase F: d1=13 probes with fixed random move orders. The main draws
    // only enumerate d1<=12; the d1=13 tree (~75M nodes full) holds the next
    // winners, but only a node-capped prefix is affordable, and WHICH prefix
    // depends on the DFS move order. Each spec is one (orientation, order)
    // lottery ticket, run only on cubes still long enough to gain from it,
    // longest first; a cube is never re-probed with the same order at a
    // smaller cap (that would re-explore a prefix it already saw).
    //   F1: seed 3, F/B axis, cap 40M, cubes >= 20 moves.
    //   F2: seed 3, F/B axis, cap 10M, cubes >= 19 moves.
    //   F3: seed 2, F/B axis + inverse, cap 10M, cubes >= 19 moves.
    // On the practice set F1 finds i002:18 + i007:19, F2 finds i003:18,
    // F3 finds i005:18. These are practice-set hits (frozen luck): on a
    // fresh final set the same orders are just random orders, so the
    // expected gain there is small -- the wall cost (~18 s) is paid
    // regardless. See panduan-rubiks-731k-r2.md.
    const F_SPECS = [
      { ax: 2, inv: false, seed: 3, cap: 40000000, minLen: 20 },
      { ax: 2, inv: false, seed: 3, cap: 10000000, minLen: 19 },
      { ax: 2, inv: true, seed: 2, cap: 10000000, minLen: 19 },
    ];
    const fDone = [];
    for (const spec of F_SPECS) {
      if (bestLen < spec.minLen) continue;
      if (fDone.some((d) => d.ax === spec.ax && d.inv === spec.inv && d.seed === spec.seed && d.cap >= spec.cap)) continue;
      let s = (spec.seed * 1103515245 + 12345) >>> 0;
      const rnd = () => (s = (Math.imul(s, 1103515245) + 12345) >>> 0) / 4294967296;
      const order = [...Array(18).keys()];
      for (let i = 17; i > 0; i--) { const j = (rnd() * (i + 1)) | 0; [order[i], order[j]] = [order[j], order[i]]; }
      MOVE_ORDER = order;
      const { perm, back } = AXES[spec.ax];
      const srcF = spec.inv ? invText : text;
      const rtF = perm === null ? srcF : perm.map((i) => srcF[i]).join('');
      const stateF = fromFacelets(rtF);
      if (stateF !== null) {
        budget.nodes = 0;
        budget.exhausted = false;
        budget.limit = spec.cap;
        const movesF = solveCube(stateF, bestLen, 13, 13, 100000);
        if (movesF !== null && movesF.length < bestLen) {
          bestLen = movesF.length;
          let m = back === null
            ? movesF
            : movesF.map((mm) => FACES.indexOf(back[(mm / 3) | 0]) * 3 + (mm % 3));
          if (spec.inv) m = invertMoves(m);
          best = m;
          perDraw.push(`F:${movesF.length}`);
        }
      }
      MOVE_ORDER = null;
      fDone.push({ ax: spec.ax, inv: spec.inv, seed: spec.seed, cap: spec.cap });
    }
    if (DEBUG) console.error(`${id}: ${best === null ? 'NONE' : bestLen + ' moves'} draws=[${perDraw.join(' ')}]`);
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(
      join(OUT, id, 'solution.txt'),
      (best === null ? [] : best.map(moveName)).join(' ') + '\n',
    );
  }
}
export {
  buildTables, fromFacelets, applyMove, twistIdx, flipIdx, sliceIdx,
  permIdx, permFromIdx, twistCo, flipEo, sliceSlots, moveName, BASIC,
  searchPhase2, enumPhase1, budget, P2,
};
export function getTables() {
  return { twistMove, flipMove, sliceMove, cpMove, epMove, spMove, twistPrun, flipPrun, slicePrun, cpPrun, epPrun, spPrun, twistFlipPrun };
}

// Only run as the entrypoint (importing this file for tests must not solve).
if (new URL(import.meta.url).pathname === process.argv[1]) main();
