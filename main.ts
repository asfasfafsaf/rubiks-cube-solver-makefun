// Rubik's Cube solver for make.fun "Build the best Rubik's Cube solver".
// Two-phase algorithm (Kociemba) implemented from scratch:
//   cubie model -> coordinates (twist / flip / slice for phase 1,
//   corner-perm / edge-perm / slice-perm for phase 2) -> move tables and
//   BFS pruning tables built at run time -> IDA* search, then a
//   length-capped improvement search under a fixed node budget.
// The search never reads the clock: every cut is a node count, so two
// runs on the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cubies
// Corners: 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB.
// Edges:   0 UR, 1 UF, 2 UL, 3 UB, 4 DR, 5 DF, 6 DL, 7 DB,
//          8 FR, 9 FL, 10 BL, 11 BR.
// A state lists, per position, which cubie sits there plus its twist/flip.
// Move m = face * 3 + p, faces in the order U R F D L B; p = 0 is a
// clockwise quarter turn, 1 a half turn, 2 a counter-clockwise quarter.
type Cubie = { cp: number[]; co: number[]; ep: number[]; eo: number[] };

// The six clockwise quarter turns as cubie permutations (the physics of
// the cube; half and counter turns are composed from these at start-up).
const QUARTER: Cubie[] = [
  // U
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // R
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2],
    ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // F
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0],
    ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  // D
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // L
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0],
    ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // B
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1],
    ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

/** State s after move m: position i receives the cubie m sends there. */
function applyMove(s: Cubie, m: Cubie): Cubie {
  const cp = new Array<number>(8), co = new Array<number>(8);
  const ep = new Array<number>(12), eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) { const j = m.cp[i]; cp[i] = s.cp[j]; co[i] = (s.co[j] + m.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = m.ep[i]; ep[i] = s.ep[j]; eo[i] = (s.eo[j] + m.eo[i]) & 1; }
  return { cp, co, ep, eo };
}

const MOVES: Cubie[] = (() => {
  const out: Cubie[] = [];
  for (let f = 0; f < 6; f++) {
    const q = QUARTER[f];
    const h = applyMove(q, q);
    const c = applyMove(h, q);
    out.push(q, h, c);
  }
  return out;
})();

const MOVE_NAME: string[] = (() => {
  const faces = 'URFDLB', out: string[] = [];
  for (let f = 0; f < 6; f++) for (let p = 0; p < 3; p++) out.push(faces[f] + ['', '2', "'"][p]);
  return out;
})();

// ------------------------------------------------------- facelet parsing
// Facelet indices (0-based) of each cubie's stickers, in colour order.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s: string): Cubie {
  const cp = new Array<number>(8), co = new Array<number>(8);
  const ep = new Array<number>(12), eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELET[i];
    let ori = 0;
    while (s[fl[ori]] !== 'U' && s[fl[ori]] !== 'D') ori++;
    const name = s[fl[ori]] + s[fl[(ori + 1) % 3]] + s[fl[(ori + 2) % 3]];
    cp[i] = CORNER_COLOR.indexOf(name);
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELET[i];
    let j = EDGE_COLOR.indexOf(s[fl[0]] + s[fl[1]]);
    if (j >= 0) { ep[i] = j; eo[i] = 0; }
    else { ep[i] = EDGE_COLOR.indexOf(s[fl[1]] + s[fl[0]]); eo[i] = 1; }
  }
  return { cp, co, ep, eo };
}

// ------------------------------------------------------------ coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
/** Binomials C[n][k] for n <= 12, k <= 4 (0 when n < k). */
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push([]);
  for (let k = 0; k <= 4; k++) {
    let v = 1;
    if (k > n) v = 0;
    else { for (let i = 0; i < k; i++) v = (v * (n - i)) / (i + 1); }
    BINOM[n].push(v);
  }
}

function twistCoord(co: number[]): number {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + co[i];
  return v;
}
function flipCoord(eo: number[]): number {
  let v = 0;
  for (let i = 0; i < 11; i++) v = v * 2 + eo[i];
  return v;
}
/** Which 4 of the 12 edge positions hold the slice cubies (8..11),
 *  numbered so the solved cube (slice cubies home) is coordinate 0. */
function sliceRank(ep: number[]): number {
  let v = 0, k = 0;
  for (let pos = 0; pos < 12; pos++) if (ep[pos] >= 8) { k++; v += BINOM[pos][k]; }
  return v;
}
const SLICE_MAX = 494; // sliceRank of the solved cube: C(8,1)+C(9,2)+C(10,3)+C(11,4)
function sliceCoord(ep: number[]): number {
  return SLICE_MAX - sliceRank(ep);
}
function permCoord(p: number[]): number {
  const n = p.length;
  let v = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    v += c * FACT[n - 1 - i];
  }
  return v;
}
function permUnrank(v: number, n: number): number[] {
  const free = Array.from({ length: n }, (_, i) => i);
  const p = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const c = Math.floor(v / FACT[n - 1 - i]);
    v -= c * FACT[n - 1 - i];
    p[i] = free.splice(c, 1)[0];
  }
  return p;
}

// ------------------------------------------------------------ move tables
// Tables are [coord * 18 + move] -> new coord, built once from
// representative cubie states for each coordinate value.
const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495;
const N_CPERM = 40320, N_EPERM = 40320, N_SPERM = 24;
/** The ten moves that keep the cube inside phase 2's subgroup. */
const P2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];

function buildTables() {
  const twistMove = new Int32Array(N_TWIST * 18);
  for (let t = 0; t < N_TWIST; t++) {
    const co = new Array<number>(8).fill(0);
    let x = t, sum = 0;
    for (let i = 6; i >= 0; i--) { co[i] = x % 3; x = (x / 3) | 0; sum += co[i]; }
    co[7] = (3 - (sum % 3)) % 3;
    const rep: Cubie = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co, ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: new Array(12).fill(0) };
    for (let m = 0; m < 18; m++) twistMove[t * 18 + m] = twistCoord(applyMove(rep, MOVES[m]).co);
  }
  const flipMove = new Int32Array(N_FLIP * 18);
  for (let t = 0; t < N_FLIP; t++) {
    const eo = new Array<number>(12).fill(0);
    let x = t, sum = 0;
    for (let i = 10; i >= 0; i--) { eo[i] = x & 1; x >>= 1; sum += eo[i]; }
    eo[11] = sum & 1;
    const rep: Cubie = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo };
    for (let m = 0; m < 18; m++) flipMove[t * 18 + m] = flipCoord(applyMove(rep, MOVES[m]).eo);
  }
  const sliceMove = new Int32Array(N_SLICE * 18);
  for (let t = 0; t < N_SLICE; t++) {
    // Colex unranking of the rank behind coordinate t (see sliceCoord):
    // positions a1<a2<a3<a4 of the slice cubies.
    const a = [0, 0, 0, 0];
    let x = SLICE_MAX - t;
    for (let k = 4; k >= 1; k--) {
      let n = k - 1;
      while (BINOM[n + 1][k] <= x) n++;
      a[k - 1] = n;
      x -= BINOM[n][k];
    }
    const ep = new Array<number>(12);
    let ud = 0, sl = 0;
    for (let pos = 0; pos < 12; pos++) ep[pos] = a.includes(pos) ? 8 + sl++ : ud++;
    const rep: Cubie = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep, eo: new Array(12).fill(0) };
    for (let m = 0; m < 18; m++) sliceMove[t * 18 + m] = sliceCoord(applyMove(rep, MOVES[m]).ep);
  }
  const cpermMove = new Int32Array(N_CPERM * 18);
  for (let t = 0; t < N_CPERM; t++) {
    const rep: Cubie = { cp: permUnrank(t, 8), co: new Array(8).fill(0), ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: new Array(12).fill(0) };
    for (let m = 0; m < 18; m++) cpermMove[t * 18 + m] = permCoord(applyMove(rep, MOVES[m]).cp);
  }
  const epermMove = new Int32Array(N_EPERM * 18);
  const spermMove = new Int32Array(N_SPERM * 18);
  for (let t = 0; t < N_EPERM; t++) {
    const rep: Cubie = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep: [...permUnrank(t, 8), 8, 9, 10, 11], eo: new Array(12).fill(0) };
    for (const m of P2_MOVES) epermMove[t * 18 + m] = permCoord(applyMove(rep, MOVES[m]).ep.slice(0, 8));
  }
  for (let t = 0; t < N_SPERM; t++) {
    const rep: Cubie = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep: [0, 1, 2, 3, 4, 5, 6, 7, ...permUnrank(t, 4).map((v) => v + 8)], eo: new Array(12).fill(0) };
    for (const m of P2_MOVES) spermMove[t * 18 + m] = permCoord(applyMove(rep, MOVES[m]).ep.slice(8).map((v) => v - 8));
  }
  return { twistMove, flipMove, sliceMove, cpermMove, epermMove, spermMove };
}

// ---------------------------------------------------------- pruning tables
/** Breadth-first distances from state 0 over a coordinate graph. */
function bfs(size: number, step: (state: number, emit: (next: number) => void) => void): Uint8Array {
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const s = queue[head++];
    const d = dist[s] + 1;
    step(s, (n) => { if (dist[n] === 255) { dist[n] = d; queue[tail++] = n; } });
  }
  return dist;
}

function buildPruning(T: ReturnType<typeof buildTables>) {
  const twistSlice = bfs(N_TWIST * N_SLICE, (s, emit) => {
    const tw = (s / N_SLICE) | 0, sl = s % N_SLICE;
    for (let m = 0; m < 18; m++) emit(T.twistMove[tw * 18 + m] * N_SLICE + T.sliceMove[sl * 18 + m]);
  });
  const flipSlice = bfs(N_FLIP * N_SLICE, (s, emit) => {
    const fl = (s / N_SLICE) | 0, sl = s % N_SLICE;
    for (let m = 0; m < 18; m++) emit(T.flipMove[fl * 18 + m] * N_SLICE + T.sliceMove[sl * 18 + m]);
  });
  const cpermSlice = bfs(N_CPERM * N_SPERM, (s, emit) => {
    const cp = (s / N_SPERM) | 0, sp = s % N_SPERM;
    for (const m of P2_MOVES) emit(T.cpermMove[cp * 18 + m] * N_SPERM + T.spermMove[sp * 18 + m]);
  });
  const epermSlice = bfs(N_EPERM * N_SPERM, (s, emit) => {
    const ep = (s / N_SPERM) | 0, sp = s % N_SPERM;
    for (const m of P2_MOVES) emit(T.epermMove[ep * 18 + m] * N_SPERM + T.spermMove[sp * 18 + m]);
  });
  return { twistSlice, flipSlice, cpermSlice, epermSlice };
}

// ----------------------------------------------------------------- search
const T = buildTables();
const P = buildPruning(T);

/** Shared deterministic work budget for one cube's improvement search. */
const budget = { used: 0, limit: 0 };
/** Total DFS nodes ever expanded; lets solveCube cap one cube's work
 *  across all its axis/inverse variants (still a pure work count, so
 *  runs stay deterministic). */
const work = { n: 0, limit: Number.MAX_SAFE_INTEGER };

const path1 = new Int32Array(32);
const path2 = new Int32Array(32);

/** Canonical move filter: no face twice running; opposite faces only in
 *  the order U before D, R before L, F before B (they commute). */
function allowed(m: number, prev: number): boolean {
  if (prev < 0) return true;
  const f = (m / 3) | 0, pf = (prev / 3) | 0;
  return f !== pf && f !== pf - 3;
}

function h1(tw: number, fl: number, sl: number): number {
  const a = P.twistSlice[tw * N_SLICE + sl];
  const b = P.flipSlice[fl * N_SLICE + sl];
  return a > b ? a : b;
}
function h2(cp: number, ep: number, sp: number): number {
  const a = P.cpermSlice[cp * N_SPERM + sp];
  const b = P.epermSlice[ep * N_SPERM + sp];
  return a > b ? a : b;
}

/** Phase-1 DFS to exactly `bound` moves; calls cb(path length) whenever
 *  the coordinates reach the subgroup at that depth. Returns false when
 *  the node budget ran out mid-search. */
function dfs1(tw: number, fl: number, sl: number, depth: number, bound: number, prev: number, cb: (len: number) => boolean): boolean {
  if (budget.used >= budget.limit || work.n >= work.limit) return false;
  budget.used++; work.n++;
  if (depth === bound) return tw === 0 && fl === 0 && sl === 0 ? cb(depth) : true;
  if (tw === 0 && fl === 0 && sl === 0) return true; // solved earlier: another branch's job
  const rem = bound - depth;
  if (h1(tw, fl, sl) > rem) return true;
  for (let m = 0; m < 18; m++) {
    if (!allowed(m, prev)) continue;
    path1[depth] = m;
    const ok = dfs1(T.twistMove[tw * 18 + m], T.flipMove[fl * 18 + m], T.sliceMove[sl * 18 + m], depth + 1, bound, m, cb);
    if (!ok) return false;
  }
  return true;
}

/** Phase-2 DFS: find any solution of length <= bound. On success the
 *  moves sit in path2[0..len) and the length is returned; else -1.
 *  Returns -2 when the node budget ran out. */
function dfs2(cp: number, ep: number, sp: number, depth: number, bound: number, prev: number): number {
  if (budget.used >= budget.limit || work.n >= work.limit) return -2;
  budget.used++; work.n++;
  if (cp === 0 && ep === 0 && sp === 0) return depth;
  const rem = bound - depth;
  if (rem === 0 || h2(cp, ep, sp) > rem) return -1;
  for (const m of P2_MOVES) {
    if (!allowed(m, prev)) continue;
    path2[depth] = m;
    const r = dfs2(T.cpermMove[cp * 18 + m], T.epermMove[ep * 18 + m], T.spermMove[sp * 18 + m], depth + 1, bound, m);
    if (r >= 0) return r;
    if (r === -2) return -2;
  }
  return -1;
}

/** Phase-2 coordinates of the cube reached by a phase-1 move list. */
function phase2Coords(start: Cubie, moves: Int32Array, len: number): { cp: number; ep: number; sp: number; lb: number } {
  let s = start;
  for (let i = 0; i < len; i++) s = applyMove(s, MOVES[moves[i]]);
  const cp = permCoord(s.cp);
  const ep = permCoord(s.ep.slice(0, 8));
  const sp = permCoord(s.ep.slice(8).map((v) => v - 8));
  return { cp, ep, sp, lb: h2(cp, ep, sp) };
}

/** One axis's two-phase solve, under the given node budgets. */
function solveAxis(start: Cubie, enumNodes: number, improveNodes: number, maxD1Cap: number = MAX_D1): number[] {
  const tw0 = twistCoord(start.co), fl0 = flipCoord(start.eo), sl0 = sliceCoord(start.ep);
  const lb1 = h1(tw0, fl0, sl0);
  let best: number[] | null = null;

  // Phase A: a first complete solution. Phase 1 at its minimum depth,
  // then phase 2 deepened until it closes. No budget: this always ends.
  budget.limit = Number.MAX_SAFE_INTEGER;
  const savedWorkLimit = work.limit;
  work.limit = Number.MAX_SAFE_INTEGER;
  for (let d1 = lb1; best === null && d1 <= 20; d1++) {
    let done = false;
    dfs1(tw0, fl0, sl0, 0, d1, -1, (len) => {
      const c = phase2Coords(start, path1, len);
      for (let lim = c.lb; lim <= c.lb + 20; lim++) {
        budget.used = 0;
        const r = dfs2(c.cp, c.ep, c.sp, 0, lim, len > 0 ? path1[len - 1] : -1);
        if (r >= 0) {
          best = [...path1.slice(0, len), ...path2.slice(0, r)];
          done = true;
          return false;
        }
      }
      return true;
    });
    if (done) break;
  }
  work.limit = savedWorkLimit;
  if (best === null) return []; // unreachable for a legal cube

  // Phase B: improvement. Enumerate every phase-1 solution up to depth
  // MAX_D1 once and cache it with its phase-2 coordinates and lower
  // bound. Then, for a shrinking total-length cap L, try the cached
  // candidates whose d1 + lb2 fits under L, most-constrained first
  // (least slack between the cap and d1 + lb2), each phase-2 attempt
  // under its own node sub-budget. All budgets are node counts, never
  // the clock, so the outcome is deterministic.
  type Cand = { moves: number[]; cp: number; ep: number; sp: number; lb: number };
  const cands: Cand[] = [];
  budget.used = 0;
  budget.limit = enumNodes;
  const maxD1 = Math.min(maxD1Cap, best.length - 4);
  for (let d1 = lb1; d1 <= maxD1 && budget.used < budget.limit; d1++) {
    dfs1(tw0, fl0, sl0, 0, d1, -1, (len) => {
      const c = phase2Coords(start, path1, len);
      cands.push({ moves: Array.from(path1.slice(0, len)), cp: c.cp, ep: c.ep, sp: c.sp, lb: c.lb });
      return true;
    });
  }
  budget.used = 0;
  budget.limit = improveNodes;
  let L = best.length - 1;
  let failRounds = 0;
  while (L >= lb1 + 4 && budget.used < budget.limit && work.n < work.limit) {
    // Try candidates in slack bands: slack s means the phase-2 search
    // may run s moves past its lower bound. Slack 0 almost never
    // closes (the bound is a max of two tables, the true depth is
    // usually lb + 2..3); the productive band is slack 2..4. Each
    // band gets an attempt limit and a per-attempt node sub-budget.
    let improved = false;
    outer:
    for (let s = 0; s <= 8; s++) {
      const level = cands
        .filter((c) => c.moves.length + c.lb === L - s)
        .sort((a, b) => b.moves.length - a.moves.length);
      const cap = s <= 1 ? 100_000 : s === 2 ? 800_000 : s === 3 ? 2_000_000 : 3_000_000;
      const maxTry = s <= 1 ? 300 : 800;
      let tried = 0;
      for (const c of level) {
        if (tried >= maxTry || budget.used >= budget.limit || work.n >= work.limit) break;
        tried++;
        const saved = budget.limit;
        budget.limit = Math.min(saved, budget.used + cap);
        const r = dfs2(c.cp, c.ep, c.sp, 0, L - c.moves.length, c.moves.length > 0 ? c.moves[c.moves.length - 1] : -1);
        budget.limit = saved;
        if (r >= 0) {
          // path2 was filled against this candidate's coordinates;
          // the phase-1 prefix is the candidate's own move list.
          best = [...c.moves, ...path2.slice(0, r)];
          improved = true;
          break outer;
        }
      }
    }
    if (improved) {
      failRounds = 0;
      if (best.length <= 17) break; // good enough; save the wall
      L = best.length - 1;
    } else if (++failRounds >= 2) break;
    else L--;
  }
  return best;
}

/** Deepest phase-1 depth enumerated for the improvement search. */
const MAX_D1 = 12;

// ------------------------------------------------------------ cube rotation
// The two-phase split favours the U/D axis. Rotating the whole cube so
// another pair of faces plays that role gives a genuinely different
// search, and the best of the axes is often a few moves shorter.
// A rotation is applied to the facelet string: every facelet's 3D
// position and sticker normal are rotated, and colour letters are
// renamed by the same rotation, so the result is a standard facelet
// string for the rotated cube. A solution found for it maps back by
// renaming each move's face through the inverse rotation.
type Vec = [number, number, number];
const FACE_NORMAL: Vec[] = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const FACE_LETTER = 'URFDLB';

/** (position, normal) of every facelet, from the net's geometry. */
const FACELET_GEO: { pos: Vec; nrm: Vec }[] = (() => {
  const out: { pos: Vec; nrm: Vec }[] = [];
  for (let f = 0; f < 6; f++) {
    for (let row = 0; row < 3; row++) {
      for (let col = 0; col < 3; col++) {
        let pos: Vec;
        switch (f) {
          case 0: pos = [col - 1, 1, row - 1]; break;        // U
          case 1: pos = [1, 1 - row, 1 - col]; break;        // R
          case 2: pos = [col - 1, 1 - row, 1]; break;        // F
          case 3: pos = [col - 1, -1, 1 - row]; break;       // D
          case 4: pos = [-1, 1 - row, col - 1]; break;       // L
          default: pos = [1 - col, 1 - row, -1]; break;      // B
        }
        out.push({ pos, nrm: FACE_NORMAL[f] });
      }
    }
  }
  return out;
})();

function rotationFrame(rot: (v: Vec) => Vec): { perm: number[]; renameChar: Map<string, string>; faceMap: number[] } {
  const key = (p: Vec, n: Vec) => p.join(',') + '|' + n.join(',');
  const index = new Map<string, number>();
  FACELET_GEO.forEach((g, i) => index.set(key(g.pos, g.nrm), i));
  const perm = new Array<number>(54);
  FACELET_GEO.forEach((g, i) => { perm[i] = index.get(key(rot(g.pos), rot(g.nrm)))!; });
  const same = (a: Vec, b: Vec) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
  // Colour letters rename by the rotation of their face's normal; a
  // move on rotated-frame face g turns the layer whose original face f
  // satisfies rot(normal_f) = normal_g (the same map on face indices).
  const renameChar = new Map<string, string>();
  const faceMap = new Array<number>(6);
  for (let f = 0; f < 6; f++) {
    const g = FACE_NORMAL.findIndex((n) => same(rot(FACE_NORMAL[f]), n));
    renameChar.set(FACE_LETTER[f], FACE_LETTER[g]);
    faceMap[g] = f;
  }
  return { perm, renameChar, faceMap };
}

const ROT_ID = rotationFrame((v) => v);
const ROT_X = rotationFrame(([x, y, z]) => [x, -z, y]);
const ROT_Z = rotationFrame(([x, y, z]) => [-y, x, z]);

function rotateFacelets(s: string, fr: ReturnType<typeof rotationFrame>): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[fr.perm[i]] = fr.renameChar.get(s[i])!;
  return out.join('');
}

/** The inverse of a cubie state: solving it and inverting the move
 *  list (reverse order, quarter turns swapped) solves the original.
 *  Its two-phase split is often much better than the original's. */
function inverseCubie(s: Cubie): Cubie {
  const cp = new Array<number>(8), co = new Array<number>(8);
  const ep = new Array<number>(12), eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) { cp[s.cp[i]] = i; co[s.cp[i]] = (3 - s.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[s.ep[i]] = i; eo[s.ep[i]] = s.eo[i]; }
  return { cp, co, ep, eo };
}
const invertMove = (m: number): number => (m - (m % 3)) + (m % 3 === 1 ? 1 : 2 - (m % 3));

/** Solve one cube on three axes (U/D, then the two rotated frames),
 *  each also on the inverse cube, and keep the shortest solution,
 *  mapped back to the original frame. */
function solveCube(facelets: string): number[] {
  const frames = [
    { fr: ROT_ID, enumNodes: 12_000_000, improveNodes: 40_000_000 },
    { fr: ROT_X, enumNodes: 8_000_000, improveNodes: 25_000_000 },
    { fr: ROT_Z, enumNodes: 8_000_000, improveNodes: 25_000_000 },
  ];
  let best: number[] | null = null;
  let bestVariant: { fr: (typeof frames)[number]['fr']; inv: boolean; base: Cubie } | null = null;
  const cubeWorkStart = work.n;
  work.limit = cubeWorkStart + CUBE_WORK_CAP;
  for (const { fr, enumNodes, improveNodes } of frames) {
    const base = fromFacelets(rotateFacelets(facelets, fr));
    for (const inv of [false, true]) {
      // One cube's total work is capped so the whole set stays well
      // inside the wall even when every cube is stubborn.
      if (best !== null && work.n - cubeWorkStart > CUBE_WORK_CAP) return best;
      const sol = solveAxis(inv ? inverseCubie(base) : base, enumNodes, improveNodes);
      const unrolled = inv ? sol.slice().reverse().map(invertMove) : sol;
      const mapped = unrolled.map((m) => fr.faceMap[(m / 3) | 0] * 3 + (m % 3));
      if (best === null || mapped.length < best.length) {
        best = mapped;
        bestVariant = { fr, inv, base };
      }
      if (best.length <= 16) return best;
      if (best.length <= 17 && work.n - cubeWorkStart > CUBE_WORK_CAP / 2) return best;
    }
  }
  return best ?? [];
}

/** Per-cube cap on total DFS nodes across all variants. */
const CUBE_WORK_CAP = 90_000_000;

// -------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const solution = solveCube(text);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), solution.map((m) => MOVE_NAME[m]).join(' ') + '\n');
}
