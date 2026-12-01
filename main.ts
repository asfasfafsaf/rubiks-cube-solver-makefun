// Rubik's cube solver: Kociemba two-phase search wrapped in an
// optimal-seeking loop (try total lengths L = lower bound, L+1, ... and
// enumerate many phase-1 prefixes per L), plus conjugate/inverse variants
// and a merge/cancel reduction pass. Every emitted solution is verified
// in memory against the input facelets before it is written.
// Node 22, built-ins only. All cut-offs are fixed node budgets; the search
// never reads the clock, so repeated runs are byte-identical.
//
// solver3: the phase-1 bound is no longer the max of the three pairwise
// tables. It is the EXACT phase-1 distance from a symmetry-reduced
// (flipSlice-class x twist) table: the 1,013,760 flipSlice coordinates
// fall into 64,430 classes under the 16 UD-axis symmetries, and a BFS
// over the 64,430 x 2,187 reduced space (with self-symmetry stamping)
// gives exact distances up to depth 9; deeper states (true distance
// 10-12) are stored as 10, which stays admissible and loses almost
// nothing (the pairwise tables it replaces max out at 9).

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

// ------------------------------------------------------------ cubie model
// Corner positions: 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB
// Edge positions:   0 UR, 1 UF, 2 UL, 3 UB, 4 DR, 5 DF, 6 DL, 7 DB,
//                   8 FR, 9 FL, 10 BL, 11 BR
// A state stores, for each position, the cubie sitting there and its
// orientation. A move is itself a state: the result of the move applied
// to the solved cube. applyMove(a, b) is the state after a, then b.

type Cube = { cp: Int8Array; co: Int8Array; ep: Int8Array; eo: Int8Array };

function blankCube(): Cube {
  return {
    cp: new Int8Array(8),
    co: new Int8Array(8),
    ep: new Int8Array(12),
    eo: new Int8Array(12),
  };
}

function solvedCube(): Cube {
  const c = blankCube();
  for (let i = 0; i < 8; i++) c.cp[i] = i;
  for (let i = 0; i < 12; i++) c.ep[i] = i;
  return c;
}

function cloneCube(a: Cube): Cube {
  return { cp: a.cp.slice(), co: a.co.slice(), ep: a.ep.slice(), eo: a.eo.slice() };
}

// out = a followed by b (both untouched)
function applyInto(out: Cube, a: Cube, b: Cube): void {
  for (let i = 0; i < 8; i++) {
    const s = b.cp[i];
    out.cp[i] = a.cp[s];
    out.co[i] = (a.co[s] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const s = b.ep[i];
    out.ep[i] = a.ep[s];
    out.eo[i] = (a.eo[s] + b.eo[i]) & 1;
  }
}

function applyMove(a: Cube, b: Cube): Cube {
  const out = blankCube();
  applyInto(out, a, b);
  return out;
}

function invertCube(a: Cube): Cube {
  const inv = blankCube();
  for (let i = 0; i < 8; i++) {
    const j = a.cp[i];
    inv.cp[j] = i;
    inv.co[j] = (3 - a.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const j = a.ep[i];
    inv.ep[j] = i;
    inv.eo[j] = a.eo[i];
  }
  return inv;
}

function cubesEqual(a: Cube, b: Cube): boolean {
  for (let i = 0; i < 8; i++)
    if (a.cp[i] !== b.cp[i] || a.co[i] !== b.co[i]) return false;
  for (let i = 0; i < 12; i++)
    if (a.ep[i] !== b.ep[i] || a.eo[i] !== b.eo[i]) return false;
  return true;
}

// The six clockwise quarter turns, faces ordered U R F D L B.
const BASE_CP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const BASE_CO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASE_EP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const BASE_EO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

const FACE_NAME = "URFDLB";
// Move index = face * 3 + power, power 0 = clockwise, 1 = half, 2 = prime.
const MOVES: Cube[] = [];
const MOVE_NAME: string[] = [];
for (let f = 0; f < 6; f++) {
  const q = blankCube();
  q.cp.set(BASE_CP[f]);
  q.co.set(BASE_CO[f]);
  q.ep.set(BASE_EP[f]);
  q.eo.set(BASE_EO[f]);
  const h = applyMove(q, q);
  const p = applyMove(h, q);
  MOVES.push(q, h, p);
  MOVE_NAME.push(FACE_NAME[f], FACE_NAME[f] + "2", FACE_NAME[f] + "'");
}
const MOVE_INDEX = new Map<string, number>();
MOVE_NAME.forEach((n, i) => MOVE_INDEX.set(n, i));
// Phase-2 moves: U/D turns and half turns of R, F, L, B.
const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const OPP_FACE = [3, 4, 5, 0, 1, 2]; // U<->D, R<->L, F<->B

// ------------------------------------------------------------- facelets
// Facelet order in the input string: U1..U9 R1..R9 F1..F9 D1..D9 L1..L9
// B1..B9, each read left-to-right, top-to-bottom as the face is viewed
// from outside with U (resp. D) held up in the usual net orientation.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const CORNER_COLOR = [
  ["U", "R", "F"], ["U", "F", "L"], ["U", "L", "B"], ["U", "B", "R"],
  ["D", "F", "R"], ["D", "L", "F"], ["D", "B", "L"], ["D", "R", "B"],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const EDGE_COLOR = [
  ["U", "R"], ["U", "F"], ["U", "L"], ["U", "B"], ["D", "R"], ["D", "F"],
  ["D", "L"], ["D", "B"], ["F", "R"], ["F", "L"], ["B", "L"], ["B", "R"],
];

function parseFacelets(s: string): Cube {
  const cube = blankCube();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    for (let j = 0; j < 3; j++) {
      const ch = s[CORNER_FACELET[i][j]];
      if (ch === "U" || ch === "D") { ori = j; break; }
    }
    const cols = [
      s[CORNER_FACELET[i][ori]],
      s[CORNER_FACELET[i][(ori + 1) % 3]],
      s[CORNER_FACELET[i][(ori + 2) % 3]],
    ];
    for (let c = 0; c < 8; c++) {
      const cc = CORNER_COLOR[c];
      if (cc[0] === cols[0] && cc[1] === cols[1] && cc[2] === cols[2]) {
        cube.cp[i] = c;
        break;
      }
    }
    cube.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    for (let e = 0; e < 12; e++) {
      const ec = EDGE_COLOR[e];
      if (ec[0] === a && ec[1] === b) { cube.ep[i] = e; cube.eo[i] = 0; break; }
      if (ec[0] === b && ec[1] === a) { cube.ep[i] = e; cube.eo[i] = 1; break; }
    }
  }
  return cube;
}

function toFacelets(cube: Cube): string {
  const out = new Array<string>(54).fill("");
  out[4] = "U"; out[13] = "R"; out[22] = "F";
  out[31] = "D"; out[40] = "L"; out[49] = "B";
  for (let i = 0; i < 8; i++)
    for (let k = 0; k < 3; k++)
      out[CORNER_FACELET[i][(cube.co[i] + k) % 3]] = CORNER_COLOR[cube.cp[i]][k];
  for (let i = 0; i < 12; i++)
    for (let k = 0; k < 2; k++)
      out[EDGE_FACELET[i][(cube.eo[i] + k) % 2]] = EDGE_COLOR[cube.ep[i]][k];
  return out.join("");
}

function faceletsSolved(s: string): boolean {
  for (let f = 0; f < 6; f++)
    for (let i = 1; i < 9; i++) if (s[f * 9 + i] !== s[f * 9]) return false;
  return true;
}

// ------------------------------------------------------------ coordinates
const FACT = [
  1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600,
];
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push([]);
  for (let k = 0; k <= 12; k++)
    BINOM[n].push(k > n ? 0 : FACT[n] / (FACT[k] * FACT[n - k]));
}

function twistCoord(c: Cube): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + c.co[i];
  return t;
}
function flipCoord(c: Cube): number {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + c.eo[i];
  return f;
}
// Colex rank of the set of positions holding the four slice edges (8..11).
function sliceCoord(c: Cube): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) pos.push(i);
  return (
    BINOM[pos[3]][4] + BINOM[pos[2]][3] + BINOM[pos[1]][2] + BINOM[pos[0]][1]
  );
}
const GOAL_SLICE = 494; // slice edges home: positions {8,9,10,11}

function permRank(p: ArrayLike<number>, n: number): number {
  let rank = 0;
  for (let i = 0; i < n; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++;
    rank += cnt * FACT[n - 1 - i];
  }
  return rank;
}
function cornerPermCoord(c: Cube): number {
  return permRank(c.cp, 8);
}
// Permutation of the eight non-slice edges across positions 0..7.
function udEdgePermCoord(c: Cube): number {
  return permRank(c.ep.subarray(0, 8), 8);
}
// Permutation of the slice edges inside positions 8..11, values rebased.
function slicePosCoord(c: Cube): number {
  let rank = 0;
  for (let i = 0; i < 4; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 4; j++) if (c.ep[8 + j] < c.ep[8 + i]) cnt++;
    rank += cnt * FACT[3 - i];
  }
  return rank;
}

// Representative cubes used to build coordinate move tables.
function cubeWithTwist(t: number): Cube {
  const c = solvedCube();
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    c.co[i] = t % 3;
    sum += c.co[i];
    t = (t / 3) | 0;
  }
  c.co[7] = (3 - (sum % 3)) % 3;
  return c;
}
function cubeWithFlip(f: number): Cube {
  const c = solvedCube();
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    c.eo[i] = f & 1;
    sum += c.eo[i];
    f >>= 1;
  }
  c.eo[11] = sum & 1;
  return c;
}
function cubeWithSlice(rank: number): Cube {
  const c = blankCube();
  // Colex unrank: choose the four slice positions, largest first.
  const pos = [0, 0, 0, 0];
  let r = rank;
  for (let k = 4; k >= 1; k--) {
    let q = k - 1;
    while (BINOM[q + 1][k] <= r) q++;
    pos[k - 1] = q;
    r -= BINOM[q][k];
  }
  const isSlicePos = new Array<boolean>(12).fill(false);
  for (const p of pos) isSlicePos[p] = true;
  let se = 8;
  let ne = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = isSlicePos[i] ? se++ : ne++;
  for (let i = 0; i < 8; i++) c.cp[i] = i;
  return c;
}
function cubeWithCornerPerm(rank: number): Cube {
  const c = solvedCube();
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  let r = rank;
  for (let i = 0; i < 8; i++) {
    const f = FACT[7 - i];
    const idx = (r / f) | 0;
    r -= idx * f;
    c.cp[i] = avail.splice(idx, 1)[0];
  }
  return c;
}
function cubeWithUDEdgePerm(rank: number): Cube {
  const c = solvedCube();
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  let r = rank;
  for (let i = 0; i < 8; i++) {
    const f = FACT[7 - i];
    const idx = (r / f) | 0;
    r -= idx * f;
    c.ep[i] = avail.splice(idx, 1)[0];
  }
  return c; // slice edges stay home at positions 8..11
}
function cubeWithSlicePos(rank: number): Cube {
  const c = solvedCube();
  const avail = [8, 9, 10, 11];
  let r = rank;
  for (let i = 0; i < 4; i++) {
    const f = FACT[3 - i];
    const idx = (r / f) | 0;
    r -= idx * f;
    c.ep[8 + i] = avail.splice(idx, 1)[0];
  }
  return c;
}

// ------------------------------------------------------- tables (runtime)
// Coordinate move tables: table[coord * 18 + move] = next coordinate.
function buildCoordMove(
  size: number,
  makeCube: (v: number) => Cube,
  coordOf: (c: Cube) => number,
  moves: number[] | null,
): Uint16Array {
  const table = new Uint16Array(size * 18);
  const out = blankCube();
  const list = moves ?? Array.from({ length: 18 }, (_, i) => i);
  for (let v = 0; v < size; v++) {
    const rep = makeCube(v);
    for (const m of list) {
      applyInto(out, rep, MOVES[m]);
      table[v * 18 + m] = coordOf(out);
    }
  }
  return table;
}

const twistMove = buildCoordMove(2187, cubeWithTwist, twistCoord, null);
const flipMove = buildCoordMove(2048, cubeWithFlip, flipCoord, null);
const sliceMove = buildCoordMove(495, cubeWithSlice, sliceCoord, null);
const cpermMove = buildCoordMove(40320, cubeWithCornerPerm, cornerPermCoord, null);
const udepMove = buildCoordMove(40320, cubeWithUDEdgePerm, udEdgePermCoord, PHASE2_MOVES);
const sliceposMove = buildCoordMove(24, cubeWithSlicePos, slicePosCoord, PHASE2_MOVES);

// Exact BFS distances on a product coordinate (a, b) from the goal pair.
function bfsPair(
  nA: number,
  nB: number,
  mvA: Uint16Array,
  mvB: Uint16Array,
  moves: number[],
  gA: number,
  gB: number,
): Int8Array {
  const size = nA * nB;
  const dist = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  const start = gA * nB + gB;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / nB) | 0;
    const b = cur - a * nB;
    const d = dist[cur] + 1;
    const aBase = a * 18;
    const bBase = b * 18;
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      const ns = mvA[aBase + m] * nB + mvB[bBase + m];
      if (dist[ns] === -1) {
        dist[ns] = d;
        queue[tail++] = ns;
      }
    }
  }
  return dist;
}

const ALL_MOVES = Array.from({ length: 18 }, (_, i) => i);
// Phase-1 pruning: exact distances on (twist,slice), (flip,slice),
// (twist,flip). The bound used in search is the max of the three.
const pruneTS = bfsPair(2187, 495, twistMove, sliceMove, ALL_MOVES, 0, GOAL_SLICE);
const pruneFS = bfsPair(2048, 495, flipMove, sliceMove, ALL_MOVES, 0, GOAL_SLICE);
const pruneTF = bfsPair(2187, 2048, twistMove, flipMove, ALL_MOVES, 0, 0);
// Phase-2 pruning: exact distances on (cornerPerm,slicePos) and
// (udEdgePerm,slicePos) inside the phase-2 subgroup.
const pruneCS = bfsPair(40320, 24, cpermMove, sliceposMove, PHASE2_MOVES, 0, 0);
const pruneES = bfsPair(40320, 24, udepMove, sliceposMove, PHASE2_MOVES, 0, 0);
// (cornerPerm, slice) distances in the full group. Any complete solution
// ends at cornerPerm = 0 with the slice home, so this lower-bounds the
// TOTAL moves still needed from any state — the strong prune that keeps
// the optimal-seeking loop cheap. (It is not a phase-1-completion bound:
// phase 1 may finish with corners unsolved.)
const pruneCPS = bfsPair(40320, 495, cpermMove, sliceMove, ALL_MOVES, 0, GOAL_SLICE);

function phase1Bound(twist: number, flip: number, slice: number): number {
  const a = pruneTS[twist * 495 + slice];
  const b = pruneFS[flip * 495 + slice];
  const c = pruneTF[twist * 2048 + flip];
  return a > b ? (a > c ? a : c) : b > c ? b : c;
}
function phase2Bound(cperm: number, udep: number, slicepos: number): number {
  const a = pruneCS[cperm * 24 + slicepos];
  const b = pruneES[udep * 24 + slicepos];
  return a > b ? a : b;
}

// --------------------------------------- exact phase-1 bound (symmetry)
// The 16 symmetries of the cube that preserve the UD axis, given as 3D
// orthogonal transforms (row-major, v' = M v; the y axis maps to +/-y
// and the xz plane to itself under a D4 element). Conjugation by such a
// symmetry preserves phase-1 coordinates and phase-1 distance. It is
// computed on facelet label strings, L'[j] = RHO[L[RHO_INV[j]]], which
// is exact for the improper (mirror) symmetries too — a cubie-level
// "symmetry cube" for a mirror would need virtual orientation values
// that a direct geometric construction gets wrong.
type Mat3 = number[];
function matVec(m: Mat3, x: number, y: number, z: number): number[] {
  return [
    m[0] * x + m[1] * y + m[2] * z,
    m[3] * x + m[4] * y + m[5] * z,
    m[6] * x + m[7] * y + m[8] * z,
  ];
}
const SYM_MATS: Mat3[] = [];
{
  const xz: number[][] = [
    [1, 0, 0, 1], [1, 0, 0, -1], [-1, 0, 0, 1], [-1, 0, 0, -1],
    [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, -1, 0], [0, -1, -1, 0],
  ];
  for (const [a, b, c, d] of xz)
    for (const s of [1, -1]) SYM_MATS.push([a, 0, b, 0, s, 0, c, 0, d]);
}
// RHO[s][i] = facelet position that position i's sticker moves to under
// the spatial transform M_s (facelets identified by (position, normal);
// faceletPos is defined in the variants section below and hoisted).
const RHO: Int8Array[] = SYM_MATS.map((m) => {
  const byKey = new Map<string, number>();
  for (let i = 0; i < 54; i++) byKey.set(faceletPos(i).join(","), i);
  const rho = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    const p = faceletPos(i);
    const np = matVec(m, p[0], p[1], p[2]);
    const nn = matVec(m, p[3], p[4], p[5]);
    rho[i] = byKey.get([...np, ...nn].join(","))!;
  }
  return rho;
});
const RHO_INV: Int8Array[] = RHO.map((rho) => {
  const inv = new Int8Array(54);
  for (let i = 0; i < 54; i++) inv[rho[i]] = i;
  return inv;
});
const RHO_KEYS = RHO.map((r) => Array.from(r).join(","));
const invSymIdx: number[] = RHO_INV.map((inv) =>
  RHO_KEYS.indexOf(Array.from(inv).join(",")),
);
// Label string of a cubie cube: L[j] = home position of the sticker now
// at position j.
function labelsOf(x: Cube): Int8Array {
  const L = new Int8Array(54);
  for (let i = 0; i < 8; i++)
    for (let k = 0; k < 3; k++)
      L[CORNER_FACELET[i][(x.co[i] + k) % 3]] = CORNER_FACELET[x.cp[i]][k];
  for (let i = 0; i < 12; i++)
    for (let k = 0; k < 2; k++)
      L[EDGE_FACELET[i][(x.eo[i] + k) % 2]] = EDGE_FACELET[x.ep[i]][k];
  return L;
}
function conjLabels(L: Int8Array, s: number, out: Int8Array): void {
  const rho = RHO[s];
  const rinv = RHO_INV[s];
  for (let j = 0; j < 54; j++) out[j] = rho[L[rinv[j]]];
}
// Fast coordinate extraction from a label string.
// EDGE_PAIR[h0 * 54 + h1] = edge cubie * 2 + orientation (ordered pair).
const EDGE_PAIR = new Int8Array(54 * 54).fill(-1);
for (let c = 0; c < 12; c++) {
  EDGE_PAIR[EDGE_FACELET[c][0] * 54 + EDGE_FACELET[c][1]] = c * 2;
  EDGE_PAIR[EDGE_FACELET[c][1] * 54 + EDGE_FACELET[c][0]] = c * 2 + 1;
}
// CORNER_TRIPLE[h0 * 2916 + h1 * 54 + h2] = corner cubie * 4 + orient.
const CORNER_TRIPLE = new Int8Array(54 * 54 * 54).fill(-1);
for (let c = 0; c < 8; c++)
  for (let shift = 0; shift < 3; shift++) {
    const h0 = CORNER_FACELET[c][shift];
    const h1 = CORNER_FACELET[c][(shift + 1) % 3];
    const h2 = CORNER_FACELET[c][(shift + 2) % 3];
    CORNER_TRIPLE[h0 * 2916 + h1 * 54 + h2] = c * 4 + ((3 - shift) % 3);
  }
function flipSliceFromLabels(L: Int8Array): number {
  let f = 0;
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) {
    const v = EDGE_PAIR[L[EDGE_FACELET[i][0]] * 54 + L[EDGE_FACELET[i][1]]];
    if (i < 11) f = f * 2 + (v & 1);
    if ((v >> 1) >= 8) pos.push(i);
  }
  const slice =
    BINOM[pos[3]][4] + BINOM[pos[2]][3] + BINOM[pos[1]][2] + BINOM[pos[0]][1];
  return f * 495 + slice;
}
function twistFromLabels(L: Int8Array): number {
  let t = 0;
  for (let i = 0; i < 7; i++) {
    const v =
      CORNER_TRIPLE[
        L[CORNER_FACELET[i][0]] * 2916 +
          L[CORNER_FACELET[i][1]] * 54 +
          L[CORNER_FACELET[i][2]]
      ];
    t = t * 3 + (v & 3);
  }
  return t;
}
function cubeFromFlipSlice(flip: number, slice: number): Cube {
  const c = cubeWithFlip(flip);
  c.ep.set(cubeWithSlice(slice).ep);
  return c;
}

// Symmetry classes of flipSlice: classIdx[fs] is the class of fs,
// symIdx[fs] a symmetry mapping fs to its class representative
// repFs[classIdx[fs]], symStateList[c] the bitmask of symmetries that
// fix repFs[c] (its self-symmetry group, needed for BFS stamping).
const N_FS = 2048 * 495; // 1,013,760
const classIdx = new Uint16Array(N_FS).fill(0xffff);
const symIdx = new Uint8Array(N_FS);
const repFs: number[] = [];
const symStateList: number[] = [];
{
  const out = new Int8Array(54);
  let nClass = 0;
  for (let fs = 0; fs < N_FS; fs++) {
    if (classIdx[fs] !== 0xffff) continue;
    const L = labelsOf(cubeFromFlipSlice((fs / 495) | 0, fs % 495));
    repFs.push(fs);
    let mask = 0;
    for (let s = 0; s < 16; s++) {
      conjLabels(L, s, out);
      const fs2 = flipSliceFromLabels(out);
      if (fs2 === fs) mask |= 1 << s;
      if (classIdx[fs2] === 0xffff) {
        classIdx[fs2] = nClass;
        symIdx[fs2] = invSymIdx[s];
      }
    }
    symStateList.push(mask);
    nClass++;
  }
}
const N_CLASS = repFs.length;
// twistConj[t * 16 + s] = twist of the conjugate of a twist-t state.
const twistConj = new Uint16Array(2187 * 16);
{
  const out = new Int8Array(54);
  for (let t = 0; t < 2187; t++) {
    const L = labelsOf(cubeWithTwist(t));
    for (let s = 0; s < 16; s++) {
      conjLabels(L, s, out);
      twistConj[t * 16 + s] = twistFromLabels(out);
    }
  }
}
// Self-symmetry lists per class, flattened (identity first).
const stabStart = new Int32Array(N_CLASS + 1);
const stabSymsArr: number[] = [];
for (let c = 0; c < N_CLASS; c++) {
  stabStart[c] = stabSymsArr.length;
  for (let s = 0; s < 16; s++)
    if (symStateList[c] & (1 << s)) stabSymsArr.push(s);
}
stabStart[N_CLASS] = stabSymsArr.length;
const stabSyms = Int8Array.from(stabSymsArr);
// Reduced-space move table, flattened: for the canonical
// representative of class c, move m leads to class cmFlat[q + 2] with
// canonical twist combTwist[cmFlat[q] + t] at packed-table offset
// cmFlat[q + 1], where q = c * 54 + m * 3.
const cmFlat = new Int32Array(N_CLASS * 54);
for (let c = 0; c < N_CLASS; c++) {
  const fs = repFs[c];
  const flip = (fs / 495) | 0;
  const slice = fs - flip * 495;
  for (let m = 0; m < 18; m++) {
    const fs2 = flipMove[flip * 18 + m] * 495 + sliceMove[slice * 18 + m];
    const q = c * 54 + m * 3;
    cmFlat[q] = (m * 16 + symIdx[fs2]) * 2187;
    cmFlat[q + 1] = classIdx[fs2] * 2187;
    cmFlat[q + 2] = classIdx[fs2];
  }
}
const combTwist = new Uint16Array(288 * 2187);
for (let m = 0; m < 18; m++)
  for (let s = 0; s < 16; s++) {
    const base = (m * 16 + s) * 2187;
    for (let t = 0; t < 2187; t++)
      combTwist[base + t] = twistConj[twistMove[t * 18 + m] * 16 + s];
  }

// BFS over the reduced (class, twist) space from the solved entry,
// exact to depth 9, with self-symmetry stamping: when an entry is
// assigned a depth, every entry equivalent to it under its class's
// self-symmetry group gets the same depth (they are the same orbit of
// states). The table is nibble-packed from the start; nibble 15 means
// unvisited (true distance 10-12) and exactBound reports it as
// EXACT_CAP = 10, which is admissible.
const EXACT_CAP = 10;
const exactPacked = ((): Uint8Array => {
  const N = N_CLASS * 2187;
  const dist = new Uint8Array((N + 1) >> 1).fill(0xff);
  const startC = classIdx[GOAL_SLICE];
  dist[startC * 2187 >> 1] = 0xf0; // entry 0 (even index): nibble 0
  let fC = new Int32Array(1 << 16);
  let fT = new Uint16Array(1 << 16);
  let nC = new Int32Array(1 << 16);
  let nT = new Uint16Array(1 << 16);
  fC[0] = startC;
  fT[0] = 0;
  let fLen = 1;
  const growI = (a: Int32Array): Int32Array => {
    const g = new Int32Array(a.length * 2);
    g.set(a);
    return g;
  };
  const growU = (a: Uint16Array): Uint16Array => {
    const g = new Uint16Array(a.length * 2);
    g.set(a);
    return g;
  };
  for (let depth = 0; depth < 9 && fLen > 0; depth++) {
    let nLen = 0;
    const nd = depth + 1;
    const ndHi = nd << 4;
    for (let i = 0; i < fLen; i++) {
      const base54 = fC[i] * 54;
      const t = fT[i];
      for (let m = 0; m < 18; m++) {
        const q = base54 + m * 3;
        const t2 = combTwist[cmFlat[q] + t];
        const cmb = cmFlat[q + 1];
        const nidx = cmb + t2;
        const bi = nidx >> 1;
        const byte = dist[bi];
        const unvis = (nidx & 1) ? byte >> 4 === 15 : (byte & 15) === 15;
        if (!unvis) continue;
        if (nidx & 1) dist[bi] = (byte & 15) | ndHi;
        else dist[bi] = (byte & 240) | nd;
        const nc = cmFlat[q + 2];
        if (nd < 9) {
          if (nLen === nC.length) {
            nC = growI(nC);
            nT = growU(nT);
          }
          nC[nLen] = nc;
          nT[nLen] = t2;
          nLen++;
        }
        const s0 = stabStart[nc];
        const s1 = stabStart[nc + 1];
        if (s1 - s0 > 1) {
          for (let k = s0; k < s1; k++) {
            const h = stabSyms[k];
            if (h === 0) continue;
            const e2 = cmb + twistConj[t2 * 16 + h];
            const b2i = e2 >> 1;
            const b2 = dist[b2i];
            const un2 = (e2 & 1) ? b2 >> 4 === 15 : (b2 & 15) === 15;
            if (!un2) continue;
            if (e2 & 1) dist[b2i] = (b2 & 15) | ndHi;
            else dist[b2i] = (b2 & 240) | nd;
          }
        }
      }
    }
    const tC = fC;
    fC = nC;
    nC = tC;
    const tT = fT;
    fT = nT;
    nT = tT;
    fLen = nLen;
  }
  return dist;
})();
// Exact phase-1 distance (capped at EXACT_CAP): an admissible bound
// that dominates the pairwise bound everywhere.
function exactBound(twist: number, flip: number, slice: number): number {
  const fs = flip * 495 + slice;
  const idx = classIdx[fs] * 2187 + twistConj[twist * 16 + symIdx[fs]];
  const b = exactPacked[idx >> 1];
  const v = (idx & 1) ? b >> 4 : b & 15;
  return v === 15 ? EXACT_CAP : v;
}

// --------------------------------------------------------------- search
// One shared node budget per solve attempt. `aborted` unwinds everything;
// `softOut` only gives up on the current sub-search.
class Budget {
  used = 0;
  aborted = false;
  cap: number;
  constructor(cap: number) {
    this.cap = cap;
  }
  tick(): boolean {
    if (++this.used > this.cap) {
      this.aborted = true;
      return false;
    }
    return true;
  }
}

// Legal continuations per previous face (index lastFace + 1; slot 0 is
// "no previous move"): never repeat a face, and for opposite faces keep
// only one commuting order.
function buildMoveLists(moves: number[]): number[][] {
  const lists: number[][] = [];
  for (let last = -1; last < 6; last++) {
    const list: number[] = [];
    for (const m of moves) {
      const face = (m / 3) | 0;
      if (face === last) continue;
      if (last >= 0 && face === OPP_FACE[last] && face < last) continue;
      list.push(m);
    }
    lists.push(list);
  }
  return lists;
}
const MOVES_AFTER = buildMoveLists(ALL_MOVES);
const P2_MOVES_AFTER = buildMoveLists(PHASE2_MOVES);
const FACE_OF = ALL_MOVES.map((m) => (m / 3) | 0);

// --- phase 2: IDA* on (cornerPerm, udEdgePerm, slicePos) ---
function dfs2(
  cp: number, ue: number, sp: number,
  depthLeft: number, lastFace: number,
  path: number[], budget: Budget, softCap: number,
): boolean {
  if (budget.aborted) return false;
  if (++budget.used > budget.cap) {
    budget.aborted = true;
    return false;
  }
  if (budget.used > softCap) return false;
  const bound = phase2Bound(cp, ue, sp);
  if (bound > depthLeft) return false;
  if (depthLeft === 0) return true;
  const list = P2_MOVES_AFTER[lastFace + 1];
  // Visit children in increasing bound order.
  const childM: number[] = [];
  const childB: number[] = [];
  for (const m of list) {
    const nb = phase2Bound(
      cpermMove[cp * 18 + m],
      udepMove[ue * 18 + m],
      sliceposMove[sp * 18 + m],
    );
    if (nb > depthLeft - 1) continue;
    let i = childM.length;
    childM.push(m);
    childB.push(nb);
    while (i > 0 && childB[i - 1] > nb) {
      childM[i] = childM[i - 1];
      childB[i] = childB[i - 1];
      i--;
    }
    childM[i] = m;
    childB[i] = nb;
  }
  for (const m of childM) {
    path.push(m);
    if (
      dfs2(
        cpermMove[cp * 18 + m],
        udepMove[ue * 18 + m],
        sliceposMove[sp * 18 + m],
        depthLeft - 1, FACE_OF[m], path, budget, softCap,
      )
    )
      return true;
    path.pop();
    if (budget.aborted || budget.used > softCap) return false;
  }
  return false;
}

// Set by solvePhase2: true when its null result is a proof (every depth
// up to the limit was fully explored), false when it gave up on budget.
// Only proven failures may be cached; a budget-starved null is not a
// fact about the state.
let p2Proven = false;

// Shortest phase-2 solution of length <= limit, or null. The root move
// may not reuse the face phase 1 ended on (they would merge).
function solvePhase2(
  cp: number, ue: number, sp: number,
  limit: number, budget: Budget, callCap: number, lastFace: number,
): number[] | null {
  p2Proven = false;
  const lb = phase2Bound(cp, ue, sp);
  if (lb > limit) {
    p2Proven = true;
    return null;
  }
  const softCap = budget.used + callCap;
  const path: number[] = [];
  for (let d = lb; d <= limit; d++) {
    path.length = 0;
    if (dfs2(cp, ue, sp, d, lastFace, path, budget, softCap)) return path.slice();
    if (budget.aborted || budget.used > softCap) return null;
  }
  p2Proven = true;
  return null;
}

// --- phase 1: enumerate exact-depth solutions, completing each in phase 2
type EnumCtx = {
  targetDepth: number;
  totalLimit: number;
  budget: Budget;
  phase2CallCap: number;
  path: number[];
  leavesLeft: number;
  // Exhaustive mode: do not stop at the first completed solution; keep
  // the shortest total seen and keep enumerating.
  exhaustive: boolean;
  best: number[] | null;
  root: Cube;
  // Phase-2 results keyed by (G1 state, last phase-1 face): many phase-1
  // prefixes converge to the same G1 state, so completions are reused.
  p2cache: Map<number, { tail: number[] | null; rest: number }>;
};

const leafCubeA = blankCube();
const leafCubeB = blankCube();

function dfs1(
  depth: number, twist: number, flip: number, slice: number, cperm: number,
  lastFace: number, ctx: EnumCtx,
): number[] | null {
  if (ctx.budget.aborted) return null;
  if (++ctx.budget.used > ctx.budget.cap) {
    ctx.budget.aborted = true;
    return null;
  }
  if (exactBound(twist, flip, slice) > ctx.targetDepth - depth) return null;
  // Total-length prune: even finishing the cube completely from here
  // (corners solved, slice home) takes pruneCPS[cp, slice] more moves.
  if (depth + pruneCPS[cperm * 495 + slice] > ctx.totalLimit) return null;
  if (depth === ctx.targetDepth) {
    // exactBound === 0 here, so phase 1 is solved by ctx.path.
    if (ctx.leavesLeft-- <= 0) return null;
    // Rebuild the cubie state by replaying the path from the root,
    // ping-ponging between two scratch cubes.
    let cur = leafCubeA;
    let nxt = leafCubeB;
    cur.cp.set(ctx.root.cp);
    cur.co.set(ctx.root.co);
    cur.ep.set(ctx.root.ep);
    cur.eo.set(ctx.root.eo);
    for (const m of ctx.path) {
      applyInto(nxt, cur, MOVES[m]);
      const t = cur;
      cur = nxt;
      nxt = t;
    }
    const cp = cornerPermCoord(cur);
    const ue = udEdgePermCoord(cur);
    const sp = slicePosCoord(cur);
    let limit = ctx.totalLimit;
    if (ctx.best) limit = Math.min(limit, ctx.best.length - 1);
    const rest = limit - depth;
    if (rest < 0) return null;
    if (phase2Bound(cp, ue, sp) > rest) return null;
    const cacheKey = ((cp * 40320 + ue) * 24 + sp) * 7 + (lastFace + 1);
    const cached = ctx.p2cache.get(cacheKey);
    let tail: number[] | null;
    if (cached && cached.tail && cached.tail.length <= rest) {
      tail = cached.tail;
    } else if (cached && !cached.tail && rest <= cached.rest) {
      return null;
    } else {
      tail = solvePhase2(
        cp, ue, sp, rest, ctx.budget, ctx.phase2CallCap, lastFace,
      );
      // Cache successes always; failures only when proven (see p2Proven).
      if (tail || p2Proven) ctx.p2cache.set(cacheKey, { tail, rest });
    }
    if (!tail) return null;
    const full = ctx.path.concat(tail);
    if (!ctx.exhaustive) return full;
    if (!ctx.best || full.length < ctx.best.length) ctx.best = full;
    return null;
  }
  const list = MOVES_AFTER[lastFace + 1];
  const lastStep = depth + 1 === ctx.targetDepth;
  const rem = ctx.targetDepth - depth;
  // Dominance: a phase-1 prefix never ends with a U/D turn — U and D
  // turns preserve the phase-1 coordinates, so such a turn can always
  // be shifted into phase 2 and the shorter prefix is enumerated too.
  if (rem >= 3 && depth <= 6) {
    // Two-bucket ordering (near the root only, where the steering
    // matters most and the per-node cost is amortized): children whose exact bound is strictly
    // below the remaining depth after the move (loose) are tried
    // before the exactly-tight ones; loose subtrees keep far more
    // completions reachable under the leaf cap. Each child's bound is
    // computed once and the child is partitioned into a bucket.
    const loose: number[] = [];
    const tight: number[] = [];
    for (const m of list) {
      const face = FACE_OF[m];
      if (lastStep && (face === 0 || face === 3)) continue;
      const cb = exactBound(
        twistMove[twist * 18 + m],
        flipMove[flip * 18 + m],
        sliceMove[slice * 18 + m],
      );
      if (cb > rem - 1) continue;
      (cb < rem - 1 ? loose : tight).push(m);
    }
    for (let bi = 0; bi < 2; bi++) {
      const bucket = bi === 0 ? loose : tight;
      for (const m of bucket) {
        ctx.path.push(m);
        const hit = dfs1(
          depth + 1,
          twistMove[twist * 18 + m],
          flipMove[flip * 18 + m],
          sliceMove[slice * 18 + m],
          cpermMove[cperm * 18 + m],
          FACE_OF[m], ctx,
        );
        ctx.path.pop();
        if (hit) return hit;
        if (ctx.budget.aborted || ctx.leavesLeft < 0) return null;
      }
    }
    return null;
  }
  for (const m of list) {
    const face = FACE_OF[m];
    if (lastStep && (face === 0 || face === 3)) continue;
    ctx.path.push(m);
    const hit = dfs1(
      depth + 1,
      twistMove[twist * 18 + m],
      flipMove[flip * 18 + m],
      sliceMove[slice * 18 + m],
      cpermMove[cperm * 18 + m],
      face, ctx,
    );
    ctx.path.pop();
    if (hit) return hit;
    if (ctx.budget.aborted || ctx.leavesLeft < 0) return null;
  }
  return null;
}

// Try to find a solution of total length <= L (exactly the L-loop body).
// When perP > 0, each phase-1 depth p gets its own sub-budget of at most
// perP nodes, so one exploding depth cannot starve the others; the total
// spent is still charged to `budget`.
function searchTotal(
  cube: Cube, L: number, budget: Budget, phase2CallCap: number,
  perP = 0, leaves = 2000,
): number[] | null {
  const t0 = twistCoord(cube);
  const f0 = flipCoord(cube);
  const s0 = sliceCoord(cube);
  const cp0 = cornerPermCoord(cube);
  const lb = exactBound(t0, f0, s0);
  const pMin = Math.max(lb, L - 14);
  const p2cache = new Map();
  // Phase-1 depths 8..11 first (they carry most short completions),
  // then the remaining depths ascending.
  const pList: number[] = [];
  for (const p of [8, 9, 10, 11]) if (p >= pMin && p <= L) pList.push(p);
  for (let p = pMin; p <= L; p++) if (!pList.includes(p)) pList.push(p);
  for (const p of pList) {
    let sub = budget;
    if (perP > 0) {
      const left = budget.cap - budget.used;
      if (left <= 0) return null;
      sub = new Budget(Math.min(perP, left));
    }
    const ctx: EnumCtx = {
      targetDepth: p,
      totalLimit: L,
      budget: sub,
      phase2CallCap,
      path: [],
      leavesLeft: leaves,
      exhaustive: false,
      best: null,
      root: cube,
      p2cache,
    };
    const hit = dfs1(0, t0, f0, s0, cp0, -1, ctx);
    if (perP > 0) budget.used += sub.used;
    if (hit) return hit;
    if (perP === 0 && budget.aborted) return null;
  }
  return null;
}

// Total lower bound on any solution of this cube: the phase-1 bound and
// the (cornerPerm, slice) bound, whichever is larger.
function totalLB(cube: Cube): number {
  const s0 = sliceCoord(cube);
  const a = exactBound(twistCoord(cube), flipCoord(cube), s0);
  const b = pruneCPS[cornerPermCoord(cube) * 495 + s0];
  return a > b ? a : b;
}

// Optimal-seeking loop: the first L that yields a solution wins.
function solveUpTo(
  cube: Cube, maxL: number, budget: Budget, phase2CallCap: number,
): number[] | null {
  const lb = totalLB(cube);
  for (let L = lb; L <= maxL; L++) {
    const hit = searchTotal(cube, L, budget, phase2CallCap);
    if (hit) return hit;
    if (budget.aborted) return null;
  }
  return null;
}

// First complete solution: enumerate phase-1 prefixes at the smallest
// depths, completing each with an optimal phase 2, until one succeeds.
function firstSolution(cube: Cube, budget: Budget): number[] | null {
  const t0 = twistCoord(cube);
  const f0 = flipCoord(cube);
  const s0 = sliceCoord(cube);
  const lb = exactBound(t0, f0, s0);
  for (let p = lb; p <= lb + 6; p++) {
    const ctx: EnumCtx = {
      targetDepth: p,
      totalLimit: 40,
      budget,
      phase2CallCap: 400_000,
      path: [],
      leavesLeft: 60,
      exhaustive: false,
      best: null,
      root: cube,
      p2cache: new Map(),
    };
    const hit = dfs1(0, t0, f0, s0, cornerPermCoord(cube), -1, ctx);
    if (hit) return hit;
    if (budget.aborted) return null;
  }
  return null;
}

// Classic enumeration tuning (module-level so experiments can sweep).
let CLASSIC_LEAVES = 2000;
let CLASSIC_P2CAP = 60_000;
let CLASSIC_P_SPAN = 5;

// Classic improved two-phase: enumerate many phase-1 prefixes at a few
// depths, complete each with an optimal phase 2, keep the shortest
// total. This is the reliable ~17-20 move starting point that the
// descending-L improvement pass then polishes.
function classicSolve(cube: Cube, budget: Budget): number[] | null {
  const t0 = twistCoord(cube);
  const f0 = flipCoord(cube);
  const s0 = sliceCoord(cube);
  const lb = exactBound(t0, f0, s0);
  let best: number[] | null = null;
  const p2cache = new Map();
  for (let p = lb; p <= lb + CLASSIC_P_SPAN; p++) {
    const ctx: EnumCtx = {
      targetDepth: p,
      totalLimit: 26,
      budget,
      phase2CallCap: CLASSIC_P2CAP,
      path: [],
      leavesLeft: CLASSIC_LEAVES,
      exhaustive: true,
      best,
      root: cube,
      p2cache,
    };
    dfs1(0, t0, f0, s0, cornerPermCoord(cube), -1, ctx);
    if (ctx.best) best = ctx.best;
    if (budget.aborted) break;
  }
  return best;
}

// One bounded attempt at a solution of total length <= L.
function tryLength(
  cube: Cube, L: number, nodeSlice: number, phase2CallCap: number,
  perP = 0, leaves = 2000,
): { sol: number[] | null; used: number } {
  const budget = new Budget(nodeSlice);
  const sol = searchTotal(cube, L, budget, phase2CallCap, perP, leaves);
  return { sol, used: budget.used };
}

// ------------------------------------------------------------- variants
// Whole-cube rotation about the URF-DLB axis, built geometrically:
// every facelet gets a 3D position and normal; the rotation sends
// (x, y, z) -> (z, x, y). Parsing the rotated solved cube yields the
// rotation as a cubie state ROT with ROT^3 = identity.
function faceletPos(idx: number): number[] {
  const face = (idx / 9) | 0;
  const r = ((idx % 9) / 3) | 0;
  const c = idx % 3;
  switch (face) {
    case 0: return [c - 1, 1, r - 1, 0, 1, 0]; // U
    case 1: return [1, 1 - r, 1 - c, 1, 0, 0]; // R
    case 2: return [c - 1, 1 - r, 1, 0, 0, 1]; // F
    case 3: return [c - 1, -1, 1 - r, 0, -1, 0]; // D
    case 4: return [-1, 1 - r, c - 1, -1, 0, 0]; // L
    default: return [1 - c, 1 - r, -1, 0, 0, -1]; // B
  }
}

function buildRotation(): Cube {
  const byKey = new Map<string, number>();
  for (let i = 0; i < 54; i++) byKey.set(faceletPos(i).join(","), i);
  const solvedStr = toFacelets(solvedCube());
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) {
    const [x, y, z, nx, ny, nz] = faceletPos(i);
    const dest = byKey.get([z, x, y, nz, nx, ny].join(","))!;
    out[dest] = solvedStr[i];
  }
  return parseFacelets(out.join(""));
}

const ROT1 = buildRotation();
const ROT2 = applyMove(ROT1, ROT1);
const ROTATIONS: (Cube | null)[] = [null, ROT1, ROT2];

const MOVE_KEY = new Map<string, number>();
MOVES.forEach((mv, i) =>
  MOVE_KEY.set(mv.cp.join(",") + "|" + mv.ep.join(","), i),
);

// The move R^-1 * m * R as a move index (conjugation of a single move).
function conjugateMove(m: number, R: Cube): number {
  const conj = applyMove(applyMove(invertCube(R), MOVES[m]), R);
  const idx = MOVE_KEY.get(conj.cp.join(",") + "|" + conj.ep.join(","));
  if (idx === undefined) throw new Error("conjugate move not a face turn");
  return idx;
}

function invertSequence(moves: number[]): number[] {
  const out: number[] = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const f = (moves[i] / 3) | 0;
    const p = moves[i] % 3;
    out.push(f * 3 + (p === 1 ? 1 : 2 - p));
  }
  return out;
}

type Variant = { cube: Cube; mapBack: (moves: number[]) => number[] };

// All six variants of a cube: identity, two diagonal rotations, the
// inverse, and the inverse under both rotations.
function buildVariants(cube: Cube): Variant[] {
  const inv = invertCube(cube);
  const variants: Variant[] = [{ cube, mapBack: (ms) => ms.slice() }];
  for (const R of [ROT1, ROT2]) {
    const conj = applyMove(applyMove(R, cube), invertCube(R));
    variants.push({
      cube: conj,
      mapBack: (ms) => ms.map((m) => conjugateMove(m, R)),
    });
  }
  variants.push({ cube: inv, mapBack: (ms) => invertSequence(ms) });
  for (const R of [ROT1, ROT2]) {
    const conj = applyMove(applyMove(R, inv), invertCube(R));
    variants.push({
      cube: conj,
      mapBack: (ms) => invertSequence(ms.map((m) => conjugateMove(m, R))),
    });
  }
  return variants;
}

// -------------------------------------------------- reduction + checking
const POWER_UNITS = [1, 2, 3]; // quarter turns for powers 0, 1, 2
const UNITS_POWER = [0, 0, 1, 2]; // total units mod 4 -> power (0 = vanish)

function reduceMoves(moves: number[]): number[] {
  const arr = moves.slice();
  let changed = true;
  while (changed) {
    changed = false;
    // Commute an opposite-face move left past a same-face pair so the
    // pair becomes adjacent: [f, opp(f), f] -> [opp(f), f, f].
    for (let i = 0; i + 2 < arr.length; i++) {
      const f0 = (arr[i] / 3) | 0;
      const f1 = (arr[i + 1] / 3) | 0;
      const f2 = (arr[i + 2] / 3) | 0;
      if (f0 === f2 && f1 === OPP_FACE[f0]) {
        const tmp = arr[i];
        arr[i] = arr[i + 1];
        arr[i + 1] = tmp;
        changed = true;
      }
    }
    // Merge adjacent turns of one face.
    for (let i = 0; i + 1 < arr.length; i++) {
      const f0 = (arr[i] / 3) | 0;
      const f1 = (arr[i + 1] / 3) | 0;
      if (f0 !== f1) continue;
      const total = (POWER_UNITS[arr[i] % 3] + POWER_UNITS[arr[i + 1] % 3]) % 4;
      if (total === 0) arr.splice(i, 2);
      else arr.splice(i, 2, f0 * 3 + UNITS_POWER[total]);
      changed = true;
      break;
    }
  }
  return arr;
}

function verifySolution(facelets: string, moves: number[]): boolean {
  let c = parseFacelets(facelets);
  for (const m of moves) c = applyMove(c, MOVES[m]);
  return faceletsSolved(toFacelets(c));
}

// --------------------------------------------------------------- driver
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";
const IDS = [
  "i001", "i002", "i003", "i004", "i005",
  "i006", "i007", "i008", "i009", "i010",
];

// Node budgets (fixed numbers only — never the clock). Node throughput
// is a few million per second; the whole improvement wallet is sized to
// keep the set comfortably inside the 60 s wall.
const FIRST_NODE_CAP = 3_000_000;
const CLASSIC_NODE_CAP = 6_000_000;
const DEEP_NODES = 45_000_000;
const DEEP_PER_JOB = 14_000_000;
const DEEP_SLICE_PER_L = 3_500_000;
const DEEP_LEAVES = 20_000;
const IMPROVE_TOTAL_NODES = 68_000_000;
const IMPROVE_PHASE2_CALL = 150_000;

type Job = {
  id: string;
  facelets: string;
  cube: Cube;
  lb: number;
  best: number[] | null;
};

// Reduce, verify, and keep the candidate if it beats the current best.
function acceptCandidate(job: Job, raw: number[]): boolean {
  const reduced = reduceMoves(raw);
  let cand: number[] | null = null;
  if (verifySolution(job.facelets, reduced)) cand = reduced;
  else if (verifySolution(job.facelets, raw)) cand = raw;
  if (cand && (job.best === null || cand.length < job.best.length)) {
    job.best = cand;
    return true;
  }
  return false;
}

// Descend from the job's current best: try L = best-1, then best-2, ...
// on one variant, spending at most slicePerL nodes per L from the shared
// wallet. A failed L (proven or budget-starved) ends this variant.
function improveOnVariant(
  job: Job, variant: Variant, wallet: { remaining: number },
  slicePerL: number, leaves = 2000,
): void {
  while (
    wallet.remaining > 0 &&
    job.best !== null &&
    job.best.length > job.lb
  ) {
    const L = job.best.length - 1;
    const slice = Math.min(slicePerL, wallet.remaining);
    const r = tryLength(variant.cube, L, slice, IMPROVE_PHASE2_CALL, 0, leaves);
    wallet.remaining -= r.used;
    if (!r.sol) return;
    if (!acceptCandidate(job, variant.mapBack(r.sol))) return;
  }
}

function main(): void {
  const jobs: Job[] = [];
  for (const id of IDS) {
    let raw: string;
    try {
      raw = readFileSync(join(INPUT_DIR, id, "cube.txt"), "utf8");
    } catch {
      continue;
    }
    const facelets = raw.replace(/\s+/g, "").slice(0, 54);
    const cube = parseFacelets(facelets);
    const job: Job = {
      id,
      facelets,
      cube,
      lb: totalLB(cube),
      best: null,
    };
    if (faceletsSolved(facelets)) {
      job.best = [];
    } else {
      const budget = new Budget(CLASSIC_NODE_CAP);
      const sol = classicSolve(cube, budget);
      if (sol) acceptCandidate(job, sol);
      if (!job.best) {
        const fb = new Budget(FIRST_NODE_CAP);
        const first = firstSolution(cube, fb);
        if (first) acceptCandidate(job, first);
      }
    }
    jobs.push(job);
  }

  // Phase D (deep dive): the worst cubes carry the most score headroom.
  // Concentrate on one cube at a time: chained exact-L descent (each
  // success immediately retries one move shorter with a fresh slice),
  // inverse variant first (it produced the deepest wins in testing),
  // with a high leaf cap (some cubes are leaf-limited, not node-
  // limited) and a per-job spend cap so a resistant cube cannot
  // starve the rest.
  const walletD = { remaining: DEEP_NODES };
  const orderD = jobs
    .filter((j) => j.best !== null && j.best.length >= 19)
    .sort((a, b) => b.best!.length - a.best!.length);
  for (const job of orderD) {
    if (walletD.remaining <= 0) break;
    const variants = buildVariants(job.cube);
    const jobWallet = { remaining: Math.min(DEEP_PER_JOB, walletD.remaining) };
    for (const vi of [3, 0]) {
      if (jobWallet.remaining <= 0 || job.best!.length <= 17) break;
      improveOnVariant(job, variants[vi], jobWallet, DEEP_SLICE_PER_L, DEEP_LEAVES);
    }
    walletD.remaining -= Math.min(DEEP_PER_JOB, walletD.remaining) - jobWallet.remaining;
  }

  // Phase C: exact-length descent (L = best-1, best-2, ...) over all
  // six variants, worst gap first, in rounds of growing slice size.
  // Cheap chained descents across many variants; a failed L ends that
  // variant, a success immediately retries lower.
  const wallet = { remaining: IMPROVE_TOTAL_NODES };
  const order = jobs
    .filter((j) => j.best !== null && j.best.length > j.lb)
    .sort((a, b) => b.best!.length - b.lb - (a.best!.length - a.lb));
  for (const slicePerL of [2_500_000, 6_000_000]) {
    for (const job of order) {
      if (wallet.remaining <= 0) break;
      // Per-job round cap: one resistant cube must not drain the
      // shared wallet before the other cubes get their round.
      const jobWallet = {
        remaining: Math.min(16_000_000, wallet.remaining),
      };
      const variants = buildVariants(job.cube);
      for (const vi of [0, 3, 1, 2, 4, 5]) {
        if (jobWallet.remaining <= 0 || job.best!.length <= job.lb) break;
        improveOnVariant(job, variants[vi], jobWallet, slicePerL);
      }
      wallet.remaining -=
        Math.min(16_000_000, wallet.remaining) - jobWallet.remaining;
    }
    if (wallet.remaining <= 0) break;
  }

  for (const job of jobs) {
    if (!job.best) continue;
    const dir = join(OUTPUT_DIR, job.id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(
      join(dir, "solution.txt"),
      job.best.map((m) => MOVE_NAME[m]).join(" "),
    );
  }
}


// ------------------------------------------------------- verify (dev)
// Runs only with SOLVER3_VERIFY=1; the production path never calls it.
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const CORNER_BY_SET = new Map<string, number>();
for (let c = 0; c < 8; c++)
  CORNER_BY_SET.set(CORNER_FACELET[c].slice().sort((a, b) => a - b).join(","), c);
const EDGE_BY_SET = new Map<string, number>();
for (let e = 0; e < 12; e++)
  EDGE_BY_SET.set(EDGE_FACELET[e].slice().sort((a, b) => a - b).join(","), e);
function cubeFromLabels(L: Int8Array): Cube {
  const c = blankCube();
  for (let i = 0; i < 8; i++) {
    const homes = [
      L[CORNER_FACELET[i][0]], L[CORNER_FACELET[i][1]], L[CORNER_FACELET[i][2]],
    ];
    const cub = CORNER_BY_SET.get(
      homes.slice().sort((a, b) => a - b).join(","))!;
    c.cp[i] = cub;
    for (let k = 0; k < 3; k++)
      if (homes[k] === CORNER_FACELET[cub][0]) c.co[i] = k;
  }
  for (let i = 0; i < 12; i++) {
    const homes = [L[EDGE_FACELET[i][0]], L[EDGE_FACELET[i][1]]];
    const cub = EDGE_BY_SET.get(
      homes.slice().sort((a, b) => a - b).join(","))!;
    c.ep[i] = cub;
    c.eo[i] = homes[0] === EDGE_FACELET[cub][0] ? 0 : 1;
  }
  return c;
}
function conjRho(x: Cube, s: number): Cube {
  const out = new Int8Array(54);
  conjLabels(labelsOf(x), s, out);
  return cubeFromLabels(out);
}
function ida1(
  tw: number, fl: number, sl: number, depthLeft: number, lastFace: number,
): boolean {
  if (phase1Bound(tw, fl, sl) > depthLeft) return false;
  if (depthLeft === 0) return tw === 0 && fl === 0 && sl === GOAL_SLICE;
  const list = MOVES_AFTER[lastFace + 1];
  for (const m of list) {
    if (
      ida1(
        twistMove[tw * 18 + m], flipMove[fl * 18 + m],
        sliceMove[sl * 18 + m], depthLeft - 1, FACE_OF[m],
      )
    )
      return true;
  }
  return false;
}
function idaDist(tw: number, fl: number, sl: number, cap: number): number {
  for (let d = phase1Bound(tw, fl, sl); d <= cap; d++)
    if (ida1(tw, fl, sl, d, -1)) return d;
  return -1;
}
function runVerify(): void {
  const rng = mulberry32(0x5eed);
  const randomCube = (): Cube => {
    let c = solvedCube();
    for (let i = 0; i < 30; i++) c = applyMove(c, MOVES[(rng() * 18) | 0]);
    return c;
  };
  let fails = 0;
  const check = (name: string, ok: boolean, extra = ""): void => {
    console.log((ok ? "PASS" : "FAIL") + " " + name + (extra ? " " + extra : ""));
    if (!ok) fails++;
  };
  check("class count is 64430", N_CLASS === 64430, "got " + N_CLASS);
  // Lookup is invariant under every symmetry conjugation.
  {
    let bad = 0;
    for (let n = 0; n < 150; n++) {
      const x = randomCube();
      const b0 = exactBound(twistCoord(x), flipCoord(x), sliceCoord(x));
      for (let s = 0; s < 16; s++) {
        const y = conjRho(x, s);
        if (exactBound(twistCoord(y), flipCoord(y), sliceCoord(y)) !== b0)
          bad++;
      }
    }
    check("bound invariant under conjugation", bad === 0, "violations " + bad);
  }
  // Exact bound dominates the pairwise bound and stays admissible.
  {
    let bad = 0;
    for (let n = 0; n < 50000; n++) {
      const x = randomCube();
      const e = exactBound(twistCoord(x), flipCoord(x), sliceCoord(x));
      const p = phase1Bound(twistCoord(x), flipCoord(x), sliceCoord(x));
      if (e < p) bad++;
    }
    check("exact bound >= pairwise bound (50k samples)", bad === 0,
      "violations " + bad);
  }
  // IDA* ground truth: equality where the table is exact (<=9), and
  // no solution below the stored value where it is capped (10).
  {
    let checkedEq = 0;
    let badEq = 0;
    let checkedCap = 0;
    let badCap = 0;
    for (let n = 0; n < 3000 && (checkedEq < 15 || checkedCap < 5); n++) {
      const x = randomCube();
      const tw = twistCoord(x);
      const fl = flipCoord(x);
      const sl = sliceCoord(x);
      const e = exactBound(tw, fl, sl);
      if (e <= 9 && checkedEq < 15) {
        checkedEq++;
        if (idaDist(tw, fl, sl, 9) !== e) badEq++;
      } else if (e === 10 && checkedCap < 5) {
        checkedCap++;
        if (idaDist(tw, fl, sl, 9) !== -1) badCap++;
      }
    }
    check("IDA* equality for exact entries", badEq === 0,
      "checked " + checkedEq + " bad " + badEq);
    check("IDA* no solution < 10 for capped entries", badCap === 0,
      "checked " + checkedCap + " bad " + badCap);
  }
  console.log(fails === 0 ? "VERIFY: ALL PASS" : "VERIFY: " + fails + " FAILURES");
}

if (process.env.SOLVER3_VERIFY) {
  runVerify();
} else {
  main();
}
