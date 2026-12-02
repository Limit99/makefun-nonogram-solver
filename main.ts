// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// The practice puzzles (and fresh draws from the kit generator) are
// random grids at ~50% density: exact line solving alone leaves ~99% of
// the cells unknown, single-cell probing barely moves the big puzzles,
// and plain depth-first search explodes. So this solver is layered:
//
//   1. Exact line solving (forward/backward placement DP) propagated to
//      a fixed point, with probing and a small bounded DFS for the easy
//      instances. This alone solves the 15-30/side puzzles.
//   2. Row DFS (the main engine): places one row at a time. Each column
//      is a small DFA over its clue, and suffix log-completion counts
//      say how many ways each column can still finish. Row placements
//      are sampled weighted by those counts, tried best-first, and the
//      search backtracks on dead ends, with seeded restarts. A one-row
//      lookahead (the number of feasible placements of the next row,
//      counted by DP) prunes placements that strand the next row. This
//      is what solves the 15-30/side puzzles that exact DFS misses, and
//      it is the only engine that ever got the 40-70/side puzzles past
//      the first few rows (it still does not finish them - they stay
//      the open problem for this entry).
//   3. Best-effort fallback: the leftmost valid placement of every row,
//      so every instance always gets a well-formed solution.txt.
//
// Every budget is a fixed count of work (DFS nodes, probe trials,
// sampled placements) - never wall-clock time - and every random draw
// comes from a xoshiro128** stream seeded by a hash of the puzzle text
// itself, so two runs on the same set produce byte-identical output.
// Instances are attempted smallest-first, and every instance always
// gets a well-formed solution.txt (the best grid seen, solved or not).
//
// Plain JavaScript (no TypeScript-only syntax) so it runs on Node 22
// (which strips types) and on the local Node 24 alike. No dependencies,
// no network, no clock reads.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing and output
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols, text };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Deterministic RNG (xoshiro128**) and puzzle seeding
// ---------------------------------------------------------------------------

function makeRng(seed) {
  let a = seed >>> 0;
  let b = (seed ^ 0x9e3779b9) >>> 0;
  let c = (seed ^ 0x85ebca6b) >>> 0;
  let d = (seed ^ 0xc2b2ae35) >>> 0;
  if ((a | b | c | d) === 0) d = 1;
  const rotl = (x, k) => (x << k) | (x >>> (32 - k));
  return {
    u32() {
      const r = Math.imul(rotl(Math.imul(b, 5), 7), 9) >>> 0;
      const t = b << 9;
      let nc = c ^ a;
      let nd = d ^ b;
      const nb = b ^ nc;
      const na = a ^ nd;
      nc ^= t;
      nd = rotl(nd, 11);
      a = na; b = nb; c = nc; d = nd;
      return r;
    },
    int(n) { return this.u32() % n; },
    float() { return this.u32() / 4294967296; },
  };
}

// FNV-1a hash of the puzzle text: the same puzzle always seeds the same
// stream, in any run, in any order, on any machine.
function hashSeed(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

// ---------------------------------------------------------------------------
// Exact line solving by placement DP
// ---------------------------------------------------------------------------
//
// lineDeduce(line, clue, out): `line` holds UNKNOWN/FILLED/EMPTY per cell.
// Writes into `out` every cell whose value is forced by *all* placements
// of the blocks consistent with the known cells. Returns false when no
// placement fits at all (a contradiction); true otherwise. Cells already
// known keep their value in `out`.
//
// Feasibility tables (both O(k * L)):
//   fwd[j][i]  - the first j blocks can be placed inside the prefix [0, i)
//   bwd[j][i]  - blocks j..k-1 can be placed inside the suffix [i, L)
// A cell can be empty when some split j has fwd[j][c] and bwd[j][c+1];
// it can be filled when some block j covers it with a fitting placement
// on both sides.
function lineDeduce(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const preE = new Int32Array(L + 1);
  const preF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;

  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;

  const W2 = L + 1;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }

  // Which cells can be empty: a split of the blocks around the cell.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canEmpty[c] = 1; break; }
    }
  }
  // Which cells can be filled: some block placed over the cell.
  const canFill = new Uint8Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1);
      if (!right) continue;
      for (let c = s; c < e; c++) canFill[c] = 1;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) { out[c] = line[c]; continue; }
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the placements of `clue` consistent with `line`, stopping at cap.
// Used to pick the most constrained line to branch on.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  let count = 0;
  const minStart = new Int32Array(k + 1);
  for (let j = 1; j <= k; j++) minStart[j] = minStart[j - 1] + clue[j - 1] + 1;
  const place = (j, from) => {
    if (count >= cap) return;
    if (j === k) {
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      count++;
      return;
    }
    const len = clue[j];
    let maxStart = L - len;
    for (let t = j + 1; t < k; t++) maxStart -= clue[t] + 1;
    for (let s = Math.max(from, minStart[j]); s <= maxStart; s++) {
      let ok = true;
      for (let i = from; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break; // any later start keeps this filled cell in the gap
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (j + 1 < k && s + len < L && line[s + len] === FILLED) continue;
      place(j + 1, s + len + 1);
      if (count >= cap) return;
    }
  };
  place(0, 0);
  return count;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point, verification, probing, DFS
// ---------------------------------------------------------------------------
//
// propagate(puzzle, grid, rowDirty, colDirty): repeatedly line-solve every
// dirty row/column until nothing changes. Returns 'solved' (no unknown
// cell left and every line consistent), 'stuck', or 'contradiction'.
// rowDirty/colDirty may be null (everything dirty) or Uint8Arrays marking
// the lines to start from; they are consumed in place.
function propagate(puzzle, grid, rowDirty, colDirty) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rd = rowDirty ?? new Uint8Array(H).fill(1);
  const cd = colDirty ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!rd[y]) continue;
      rd[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!lineDeduce(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          cd[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cd[x]) continue;
      cd[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!lineDeduce(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rd[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(puzzle, grid) ? 'solved' : 'contradiction';
}

// Check a fully known grid against every clue.
function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const sameClue = (cells, clue) => {
    const got = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { got.push(run); run = 0; }
    }
    if (run > 0) got.push(run);
    return got.length === clue.length && got.every((v, i) => v === clue[i]);
  };
  for (let y = 0; y < H; y++) {
    if (!sameClue(grid.subarray(y * W, (y + 1) * W), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(col, cols[x])) return false;
  }
  return true;
}

// Probing: try single unknown cells both ways on the most constrained
// line; a value that contradicts on a dirty-only propagation proves the
// opposite value. Returns 'solved', 'stuck', or 'contradiction'.
// `trials` counts the trial propagations spent (a fixed work budget).
function probe(puzzle, grid, trials) {
  const { width: W, height: H } = puzzle;
  let left = trials;
  for (;;) {
    const st = propagate(puzzle, grid, null, null);
    if (st !== 'stuck') return { status: st, trialsLeft: left };
    let bestLine = null;
    let bestCount = 9;
    const lineBuf = new Int8Array(Math.max(W, H));
    const scan = (isRow, idx, clue, len) => {
      if (bestCount <= 2) return;
      for (let i = 0; i < len; i++) lineBuf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
      let unk = 0;
      for (let i = 0; i < len; i++) if (lineBuf[i] === UNKNOWN) unk++;
      if (unk === 0) return;
      const n = countPlacements(lineBuf.subarray(0, len), clue, 8);
      if (n > 1 && n < bestCount) { bestCount = n; bestLine = { isRow, idx, len }; }
    };
    for (let y = 0; y < H; y++) scan(true, y, puzzle.rows[y], W);
    for (let x = 0; x < W; x++) scan(false, x, puzzle.cols[x], H);
    if (!bestLine) return { status: 'stuck', trialsLeft: left };
    let moved = false;
    const cells = [];
    for (let i = 0; i < bestLine.len; i++) {
      const cell = bestLine.isRow ? bestLine.idx * W + i : i * W + bestLine.idx;
      if (grid[cell] === UNKNOWN) cells.push(cell);
    }
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (left <= 0) return { status: 'stuck', trialsLeft: 0 };
      let proved = 0;
      for (const v of [FILLED, EMPTY]) {
        const trial = grid.slice();
        trial[cell] = v;
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        rd[(cell / W) | 0] = 1;
        cd[cell % W] = 1;
        const s = propagate(puzzle, trial, rd, cd);
        left--;
        if (s === 'solved') { grid.set(trial); return { status: 'solved', trialsLeft: left }; }
        if (s === 'contradiction') { proved = v === FILLED ? EMPTY : FILLED; break; }
      }
      if (proved) {
        grid[cell] = proved;
        moved = true;
        break; // re-propagate, then re-pick the most constrained line
      }
    }
    if (!moved) return { status: 'stuck', trialsLeft: left };
  }
}

// Bounded depth-first search: propagate, probe once at the root, then
// branch on one cell of the line with the fewest consistent placements,
// FILLED first, then EMPTY. Each recursive call is one node against the
// fixed node budget; exhausting it stops the search deterministically.
function solveExact(puzzle, nodeBudget, probeTrials) {
  const { width: W, height: H } = puzzle;
  const state = { nodesLeft: nodeBudget };
  const dfs = (g, depth) => {
    if (state.nodesLeft <= 0) return null;
    state.nodesLeft--;
    const st = propagate(puzzle, g, null, null);
    if (st === 'solved') return g;
    if (st === 'contradiction') return null;
    if (depth === 0 && probeTrials > 0) {
      const pr = probe(puzzle, g, probeTrials);
      if (pr.status === 'solved') return g;
      if (pr.status === 'contradiction') return null;
    }
    const lineBuf = new Int8Array(Math.max(W, H));
    let best = null;
    let bestCount = Infinity;
    const scan = (isRow, idx, clue, len) => {
      if (bestCount <= 2) return;
      for (let i = 0; i < len; i++) lineBuf[i] = isRow ? g[idx * W + i] : g[i * W + idx];
      let unk = 0;
      let first = -1;
      for (let i = 0; i < len; i++) if (lineBuf[i] === UNKNOWN) { unk++; if (first < 0) first = i; }
      if (unk === 0) return;
      const n = countPlacements(lineBuf.subarray(0, len), clue, 16);
      if (n > 1 && n < bestCount) {
        bestCount = n;
        best = { cell: isRow ? idx * W + first : first * W + idx };
      }
    };
    for (let y = 0; y < H; y++) scan(true, y, puzzle.rows[y], W);
    for (let x = 0; x < W; x++) scan(false, x, puzzle.cols[x], H);
    if (!best) return null;
    for (const v of [FILLED, EMPTY]) {
      if (state.nodesLeft <= 0) return null;
      const child = g.slice();
      child[best.cell] = v;
      const r = dfs(child, depth + 1);
      if (r) return r;
    }
    return null;
  };
  const solved = dfs(new Int8Array(W * H), 0);
  return { grid: solved, nodesUsed: nodeBudget - state.nodesLeft };
}

// ---------------------------------------------------------------------------
// Row DFS: per-column clue DFA, suffix completion counts, weighted sampling
// ---------------------------------------------------------------------------
//
// Each column clue is a tiny automaton (DFA) over its cells: states are
// "in gap j" or "inside block j, run r". suffixLogs gives, for every row
// index i and DFA state s, the log of the number of ways the column can
// still be completed from row i in state s (-1e100 when impossible).
// Those counts are the row DFS's guide: when a row is placed, each cell's
// fill/empty weight is the exponentiated completion count of the column
// state that value leads to, so placements that keep many column
// completions alive are sampled first. A one-row lookahead (countAllowed:
// how many placements of the next row are consistent with the columns'
// allowed values) prunes placements that strand the next row.

// Build the DFA for one column clue. trans[s][v] is the next state on
// cell value v (0/1), or -1 when the value is impossible in that state.
// accepting[s] marks states that may end the column (all blocks done).
function buildDFA(clue) {
  const k = clue.length;
  const states = []; // {gap: j} or {block: j, run: r}
  const index = new Map();
  const key = (s) => s.gap !== undefined ? 'g' + s.gap : 'b' + s.block + ',' + s.run;
  const add = (s) => { const kk = key(s); if (!index.has(kk)) { index.set(kk, states.length); states.push(s); } return index.get(kk); };
  add({ gap: 0 });
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]; r++) add({ block: j, run: r });
    add({ gap: j + 1 });
  }
  const S = states.length;
  const trans = Array.from({ length: S }, () => [-1, -1]);
  const accepting = new Uint8Array(S);
  for (let s = 0; s < S; s++) {
    const st = states[s];
    if (st.gap !== undefined) {
      const j = st.gap;
      trans[s][0] = s;
      if (j < k) trans[s][1] = index.get('b' + j + ',1');
      else trans[s][1] = -1;
      if (j === k) accepting[s] = 1;
    } else {
      const { block: j, run: r } = st;
      if (r < clue[j]) trans[s][1] = index.get('b' + j + ',' + (r + 1));
      else trans[s][1] = -1;
      if (r === clue[j]) trans[s][0] = index.get('g' + (j + 1));
      else trans[s][0] = -1;
      if (j === k - 1 && r === clue[j]) accepting[s] = 1;
    }
  }
  return { S, trans, accepting, start: index.get('g0') };
}

// lsuf[i * S + s] = log(# completions of the column from row i in state s).
function suffixLogs(dfa, H) {
  const { S, trans, accepting } = dfa;
  const NEG = -1e100;
  const lsuf = new Float64Array((H + 1) * S);
  for (let s = 0; s < S; s++) lsuf[H * S + s] = accepting[s] ? 0 : NEG;
  for (let i = H - 1; i >= 0; i--) {
    for (let s = 0; s < S; s++) {
      const a = trans[s][0] >= 0 ? lsuf[(i + 1) * S + trans[s][0]] : NEG;
      const b = trans[s][1] >= 0 ? lsuf[(i + 1) * S + trans[s][1]] : NEG;
      if (a === NEG && b === NEG) lsuf[i * S + s] = NEG;
      else if (a === NEG) lsuf[i * S + s] = b;
      else if (b === NEG) lsuf[i * S + s] = a;
      else { const m = Math.max(a, b); lsuf[i * S + s] = m + Math.log(Math.exp(a - m) + Math.exp(b - m)); }
    }
  }
  return lsuf;
}

// Sample one placement of `clue` in a line of length L, with probability
// proportional to the product of the per-cell weights (wF for a filled
// cell, wE for an empty one). Returns null when the weights admit no
// valid placement. Prefix products use zero counts so a zero weight never
// produces a 0/0 NaN.
function sampleWeighted(clue, L, wF, wE, rng, out) {
  const k = clue.length;
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  const preF = new Float64Array(L + 1);
  const preE = new Float64Array(L + 1);
  const zeroF = new Int32Array(L + 1);
  const zeroE = new Int32Array(L + 1);
  preF[0] = 1; preE[0] = 1;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] * (wF[i] === 0 ? 1 : wF[i]);
    preE[i + 1] = preE[i] * (wE[i] === 0 ? 1 : wE[i]);
    zeroF[i + 1] = zeroF[i] + (wF[i] === 0 ? 1 : 0);
    zeroE[i + 1] = zeroE[i] + (wE[i] === 0 ? 1 : 0);
  }
  const prodF = (a, b) => (zeroF[b] - zeroF[a] > 0 ? 0 : preF[b] / preF[a]);
  const prodE = (a, b) => (zeroE[b] - zeroE[a] > 0 ? 0 : preE[b] / preE[a]);
  for (let i = 0; i <= L; i++) fwd[i] = prodE(0, i);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const pf = prodF(s, i);
        if (j === 1) v += fwd[s] * pf;
        else if (s >= 1) v += fwd[prev + s - 1] * wE[s - 1] * pf;
      }
      fwd[base + i] = v;
    }
  }
  if (fwd[k * W1 + L] <= 0) return null; // weights admit no valid placement
  for (let i = 0; i < L; i++) out[i] = 0;
  let j = k, i = L;
  while (j > 0) {
    if (i <= 0) return null; // unreachable given the total above; guard anyway
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    const wA = fwd[base + i - 1] * wE[i - 1];
    const s = i - len;
    let wB = 0;
    if (s >= 0) {
      const pf = prodF(s, i);
      if (j === 1) wB = fwd[s] * pf;
      else if (s >= 1) wB = fwd[prev + s - 1] * wE[s - 1] * pf;
    }
    const tot = wA + wB;
    if (tot <= 0) {
      for (let c = s; c < i; c++) out[c] = 1;
      i = j === 1 ? s : s - 1;
      j--;
      continue;
    }
    if (rng.float() * tot < wB) {
      for (let c = s; c < i; c++) out[c] = 1;
      i = j === 1 ? s : s - 1;
      j--;
    } else {
      i--;
    }
  }
  return out;
}

// Count placements of clue in length L consistent with per-cell allowed
// sets (allowed[x]: bit 1 = may be empty, bit 2 = may be filled).
// Counts are capped at 1e18.
function countAllowed(clue, L, allowed) {
  const k = clue.length;
  const CAP = 1e18;
  const f = Array.from({ length: k + 1 }, () => new Float64Array(L + 1));
  f[0][0] = 1;
  for (let i = 1; i <= L; i++) f[0][i] = (allowed[i - 1] & 1) ? f[0][i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = (allowed[i - 1] & 1) ? f[j][i - 1] : 0;
      const s = i - len;
      if (s >= 0) {
        let canBlock = true;
        for (let c = s; c < i; c++) if (!(allowed[c] & 2)) { canBlock = false; break; }
        if (canBlock) {
          if (j === 1) v += f[0][s];
          else if (s >= 1 && (allowed[s - 1] & 1)) v += f[j - 1][s - 1];
        }
      }
      f[j][i] = Math.min(v, CAP);
    }
  }
  return f[k][L];
}

// Row DFS with backtracking. Places one row at a time; at each row samples
// placements weighted by column suffix-completion counts, tries them in
// weight order, recurses, and backtracks on dead ends. Deterministic:
// fixed seeds per restart, fixed node budget (placement attempts).
// Returns { solved, restart, grid } (grid is a Uint8Array of 0/1).
function rowDfs(puzzle, opts = {}) {
  const { width: W, height: H } = puzzle;
  const rows = puzzle.rows;
  const dfas = puzzle.cols.map(buildDFA);
  const lsufs = dfas.map((d) => suffixLogs(d, H));
  const NEG = -1e100;
  const SAMPLES = opts.samples || 24;
  const NODE_BUDGET = opts.nodes || 4000; // placement attempts per restart
  const RESTARTS = opts.restarts || 20;
  const grid = new Uint8Array(W * H);
  const states = new Uint8Array(W);
  const wF = new Float64Array(W);
  const wE = new Float64Array(W);
  const placement = new Uint8Array(W);
  // One saved-state array per recursion level: the array is shared across
  // levels, so a single saved array would be overwritten by deeper calls.
  const savedStack = Array.from({ length: H }, () => new Uint8Array(W));
  let nodes = 0;
  let aborted = false;
  const allowed = new Uint8Array(W);

  function dfs(y) {
    if (aborted) return false;
    if (y === H) {
      for (let x = 0; x < W; x++) if (!dfas[x].accepting[states[x]]) return false;
      return true;
    }
    // weights from current column states
    for (let x = 0; x < W; x++) {
      const dfa = dfas[x];
      const lsuf = lsufs[x];
      const st = states[x];
      const s1 = dfa.trans[st][1];
      const s0 = dfa.trans[st][0];
      const l1 = s1 >= 0 ? lsuf[(y + 1) * dfa.S + s1] : NEG;
      const l0 = s0 >= 0 ? lsuf[(y + 1) * dfa.S + s0] : NEG;
      const m = Math.max(l0, l1);
      wF[x] = l1 === NEG ? 0 : Math.exp(l1 - m);
      wE[x] = l0 === NEG ? 0 : Math.exp(l0 - m);
    }
    // sample placements, dedup, sort by weight product desc
    const cands = [];
    const seen = new Set();
    const rng = dfs.rng;
    for (let s = 0; s < SAMPLES; s++) {
      if (!sampleWeighted(rows[y], W, wF, wE, rng, placement)) continue;
      let key = '';
      let wp = 1;
      for (let x = 0; x < W; x++) { key += placement[x]; wp *= placement[x] ? wF[x] : wE[x]; }
      if (seen.has(key)) continue;
      seen.add(key);
      cands.push({ key, wp });
    }
    cands.sort((a, b) => b.wp - a.wp);
    for (const c of cands) {
      if (aborted) return false;
      nodes++;
      if (nodes > NODE_BUDGET) { aborted = true; return false; }
      // apply placement (reject if any column transition is dead)
      const saved = savedStack[y];
      for (let x = 0; x < W; x++) saved[x] = states[x]; // save ALL first
      let dead = false;
      for (let x = 0; x < W; x++) {
        const v = c.key.charCodeAt(x) - 48;
        const ns = dfas[x].trans[states[x]][v];
        if (ns < 0) { dead = true; break; }
        grid[y * W + x] = v;
        states[x] = ns;
      }
      if (dead) { for (let x = 0; x < W; x++) states[x] = saved[x]; continue; }
      // validity + one-row lookahead
      let ok = true;
      for (let x = 0; x < W; x++) {
        if (lsufs[x][(y + 1) * dfas[x].S + states[x]] === NEG) { ok = false; break; }
      }
      if (ok && y + 1 < H) {
        for (let x = 0; x < W; x++) {
          const dfa = dfas[x];
          let m = 0;
          const n0 = dfa.trans[states[x]][0];
          const n1 = dfa.trans[states[x]][1];
          if (n0 >= 0 && lsufs[x][(y + 2) * dfa.S + n0] !== NEG) m |= 1;
          if (n1 >= 0 && lsufs[x][(y + 2) * dfa.S + n1] !== NEG) m |= 2;
          allowed[x] = m;
        }
        if (countAllowed(rows[y + 1], W, allowed) <= 0) ok = false;
      }
      if (ok && dfs(y + 1)) return true;
      // restore
      for (let x = 0; x < W; x++) states[x] = saved[x];
    }
    return false;
  }

  for (let restart = 0; restart < RESTARTS; restart++) {
    dfs.rng = makeRng((opts.seed || 999) + restart * 7919);
    nodes = 0;
    aborted = false;
    states.fill(0);
    if (dfs(0)) return { solved: true, restart, grid: grid.slice() };
  }
  return { solved: false, restarts: RESTARTS };
}

// Leftmost valid placement of a clue (blocks as far left as possible).
function firstPlacement(clue, L) {
  const out = new Uint8Array(L);
  let pos = 0;
  for (let j = 0; j < clue.length; j++) {
    for (let i = pos; i < pos + clue[j]; i++) out[i] = 1;
    pos += clue[j] + 1;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Per-instance pipeline and main
// ---------------------------------------------------------------------------
//
// Budgets (fixed work counts):
//   ROW_SAMPLES    placements sampled per row in the row DFS
//   ROW_NODES      placement attempts per row-DFS restart
//   ROW_RESTARTS   seeded restarts of the row DFS per instance
//   EXACT_NODES    DFS nodes for small instances the row DFS missed
const ROW_SAMPLES = 40;
const ROW_NODES = 10000;
const ROW_RESTARTS = 10;
// Smaller row-DFS budget for the big puzzles (they are not solved by it
// even at the full budget; the small budget just fails faster).
const ROW_SAMPLES_BIG = 24;
const ROW_NODES_BIG = 2000;
const ROW_RESTARTS_BIG = 5;
const EXACT_NODES = 500;
const PROBE_TRIALS = 200;
const EXACT_MAX_CELLS = 2000;

function solveInstance(puzzle) {
  const { width: W, height: H } = puzzle;
  const cells = W * H;
  // 1. Exact propagation alone (cheap; sometimes enough on its own).
  const g0 = new Int8Array(cells);
  if (propagate(puzzle, g0, null, null) === 'solved') return { grid: g0, solved: true, method: 'propagate' };
  // 2. Row DFS (the main engine), seeded by the puzzle text. Big puzzles
  // get a smaller budget: they are not solved by it at any budget tried,
  // so the small budget just fails faster and saves wall time.
  const seed = hashSeed(puzzle.text);
  const isBig = cells > EXACT_MAX_CELLS;
  const rd = rowDfs(puzzle, {
    samples: isBig ? ROW_SAMPLES_BIG : ROW_SAMPLES,
    nodes: isBig ? ROW_NODES_BIG : ROW_NODES,
    restarts: isBig ? ROW_RESTARTS_BIG : ROW_RESTARTS,
    seed,
  });
  if (rd.solved) {
    const out = new Int8Array(cells);
    for (let i = 0; i < cells; i++) out[i] = rd.grid[i] === 1 ? FILLED : EMPTY;
    if (verifyGrid(puzzle, out)) return { grid: out, solved: true, method: 'rowdfs', restart: rd.restart };
  }
  // 3. Bounded exact DFS as a fallback for small instances.
  if (cells <= EXACT_MAX_CELLS) {
    const ex = solveExact(puzzle, EXACT_NODES, PROBE_TRIALS);
    if (ex.grid) return { grid: ex.grid, solved: true, method: 'exact' };
  }
  // 4. Best-effort fallback: leftmost valid placement per row, so the
  // answer is always in valid format (rows satisfy their clues).
  const out = new Int8Array(cells);
  for (let y = 0; y < H; y++) {
    const pl = firstPlacement(puzzle.rows[y], W);
    for (let x = 0; x < W; x++) out[y * W + x] = pl[x] === 1 ? FILLED : EMPTY;
  }
  return { grid: out, solved: false, method: 'best' };
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({
  id,
  puzzle: parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')),
}));
// Smallest first: bank the easy all-or-nothing points before the hard ones.
puzzles.sort((a, b) => (a.puzzle.width * a.puzzle.height) - (b.puzzle.width * b.puzzle.height));
for (const { id, puzzle } of puzzles) {
  const { grid } = solveInstance(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
