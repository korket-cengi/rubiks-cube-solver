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
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8); const co = new Array(8);
  const ep = new Array(12); const eo = new Array(12);
  const seenC = new Set(); const seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELET[i][ori]];
    const b = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === a && cc[1] === b && cc[2] === c);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]]; const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); ep[i] = j; eo[i] = o;
  }
  return [cp, co, ep, eo];
}
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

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
function enumPhase1(t0, f0, s0, maxDepth, maxCount, onSolution) {
  endAttempt(); // phase-1 enumeration runs under the global budget only
  let found = 0;
  const seq = new Array(14);
  for (let limit = 0; limit <= maxDepth && found < maxCount && !budget.exhausted; limit++) {
    found += dfs1(t0, f0, s0, 0, limit, -1, seq, onSolution, maxCount - found);
  }
  return found;
}
function dfs1(t, f, s, depth, limit, lastFace, seq, onSolution, remaining) {
  countNode();
  if (budget.exhausted || budget.attemptDone) return 0;
  const h = Math.max(twistFlipPrun[t * 2048 + f], slicePrun[s]);
  if (h === 0) {
    // A solution of this length was already reported at its own (smaller)
    // limit; only report it here when it first appears, at depth == limit.
    // Never extend through G1: a longer phase-1 prefix is never better.
    if (depth === limit) {
      const g1 = { cp: -1, ep: -1, sp: -1, moves: seq.slice(0, depth) };
      onSolution(g1.moves, depth, g1);
      return 1;
    }
    return 0;
  }
  if (depth + h > limit || depth === limit) return 0;
  let count = 0;
  for (let face = 0; face < 6; face++) {
    if (face === lastFace) continue;
    if (lastFace >= 0 && face === OPP[lastFace] && face < lastFace) continue;
    for (let p = 0; p < 3; p++) {
      const m = face * 3 + p;
      seq[depth] = m;
      count += dfs1(
        twistMove[t * 18 + m], flipMove[f * 18 + m], sliceMove[s * 18 + m],
        depth + 1, limit, face, seq, onSolution, remaining - count,
      );
      if (count >= remaining || budget.exhausted || budget.attemptDone) return count;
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
function dfs2(cp, ep, sp, depth, limit, lastFace, seq) {
  countNode();
  if (budget.exhausted || budget.attemptDone) return null;
  const h = Math.max(cpPrun[cp], epPrun[ep], spPrun[sp]);
  if (h === 0) return seq.slice(0, depth);
  if (depth + h > limit || depth === limit) return null;
  for (let k = 0; k < 10; k++) {
    const face = (P2[k] / 3) | 0;
    if (lastFace >= 0 && face === lastFace) continue;
    if (lastFace >= 0 && face === OPP[lastFace] && face < lastFace) continue;
    seq[depth] = k;
    const r = dfs2(
      cpMove[cp * 10 + k], epMove[ep * 10 + k], spMove[sp * 10 + k],
      depth + 1, limit, face, seq,
    );
    if (r !== null) return r;
    if (budget.exhausted || budget.attemptDone) return null;
  }
  return null;
}

// Solve one cube. Returns the move list (18-move numbers) or null.
function solveCube(state) {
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
  let bestLen = 99;
  // Enumerate phase-1 solutions (shortest first); for each G1 state, try
  // phase 2 only when it can still beat the best total so far. The first
  // attempt gets a generous node cap (no incumbent yet); later attempts a
  // smaller one, since a state whose phase-2 search runs long is rarely
  // the one that wins.
  enumPhase1(t0, f0, s0, 13, 1200, (moves1, d1, g1) => {
    if (budget.exhausted) return;
    // Recompute the G1 state's phase-2 coordinates by replaying moves1.
    let st = state;
    for (const m of moves1) st = applyMove(st, m);
    const gcp = permIdx(st[0]);
    const gep = permIdx(st[2].slice(0, 8));
    const gspArr = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) gspArr[i] = st[2][8 + i] - 8;
    const gsp = permIdx(gspArr);
    const h2 = Math.max(cpPrun[gcp], epPrun[gep], spPrun[gsp]);
    if (best !== null && d1 + h2 >= bestLen) return; // cannot beat the incumbent
    const cap = best === null ? 1500000 : 800000;
    const maxD2 = (best === null ? 24 : bestLen) - d1 - 1;
    const p2 = searchPhase2(gcp, gep, gsp, maxD2, cap);
    if (p2 !== null) {
      best = moves1.concat(p2.map((k) => P2[k]));
      bestLen = best.length;
    }
  });
  return best;
}

// ---------- driver ----------
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = !!process.env.RUBIK_DEBUG;

function main() {
  buildTables();
  if (DEBUG) console.error(`tables built, budget=${budget.limit}`);
  const ids = readdirSync(IN).sort();
  for (const id of ids) {
    budget.nodes = 0;
    budget.exhausted = false;
    const text = readFileSync(join(IN, id, 'cube.txt'), 'utf8').trim();
    const state = fromFacelets(text);
    if (state === null) throw new Error(`${id}/cube.txt names no cube`);
    const moves = solveCube(state);
    if (DEBUG) console.error(`${id}: ${moves === null ? 'NONE' : moves.length + ' moves'} nodes=${budget.nodes}`);
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(
      join(OUT, id, 'solution.txt'),
      (moves === null ? [] : moves.map(moveName)).join(' ') + '\n',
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
