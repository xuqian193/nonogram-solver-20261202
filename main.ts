// Nonogram solver for make.fun `nonogram-solver-01-run-20261202`.
//
// One program answers a whole set of 10 nonograms in one run: it reads
// /input/<id>/puzzle.txt for each instance and writes /output/<id>/solution.txt.
// Node 22, plain JavaScript (type stripping), no dependencies, no network, no
// clock, no randomness: every budget is counted in work, so two executions
// write byte-identical outputs.
//
// Method (original implementation; the algorithm family is the standard one
// the competition names: line solving, probing and backtracking, as in
// pbnsolve and LalaFrogKK, plus belief propagation with agreement
// decimation, as the practice leaderboard's top entry demonstrates):
//   1. Exact line solving by forward/backward dynamic programming, run to a
//      fixed point over dirty rows and columns, with scratch buffers reused
//      across calls (no allocation in the hot loop).
//   2. Belief propagation over the grid's factor graph (one factor per row
//      and per column): each factor's messages come from a weighted
//      forward/backward DP, damped, iterated a fixed number of sweeps.
//   3. Agreement decimation: cells whose combined belief is at least 0.99
//      are set in one batch, then the grid is propagated again; this repeats
//      until the puzzle is solved, a contradiction appears, or no cell is
//      confident. A contradiction restarts the whole puzzle at a stricter
//      threshold (0.999, then 0.9999), because a confident batch can hold a
//      rare wrong cell.
//   4. Endgame: when decimation stalls, a belief-guided depth-first search
//      that probes its branch cell first (probing is sound: a value that
//      contradicts is ruled out, and cells both trials agree on are set),
//      falling back to branching on whole-line placements when probing
//      stalls. Any puzzle left unsolved inside its work budget is answered
//      with its propagated partial grid, which is still a valid answer file.
//
// Work accounting: one unit is one line solve; one weighted DP counts as 12
// (it does roughly twelve times the arithmetic). The whole set shares one
// global work budget, so the program always finishes far inside the 60 s
// wall on any machine the work unit is calibrated for.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// One weighted DP (belief propagation over one line) costs about this many
// line solves in arithmetic.
const DP_COST = 12;
// Belief-propagation sweeps for the decimation rounds and for the search.
// Two sweep counts form a portfolio (measured 2026-12-02): 12 sweeps solves
// puzzles 8 sweeps fails (practice i009/i010), and 8 sweeps solves puzzles
// 12 sweeps contradicts on (generated set1 i008). Neither dominates, so the
// solver tries 12 first and 8 second. 8 sweeps keeps decimation batches
// ~error-free; warm-starting BP was measured to amplify errors, so every
// round starts cold from 0.5.
const SWEEPS_A = 12;
const SWEEPS_B = 8;
const SEARCH_SWEEPS = 6;
// Work budgets: per puzzle, and for the whole set.
const PUZZLE_BUDGET = 350000;
const GLOBAL_BUDGET = 2400000;
// Sub-budgets inside one threshold attempt.
const SEARCH_BUDGET = 110000;
const BRANCH_BUDGET = 90000;

/** Parse puzzle.txt: "W H", then one clue line per row, then per column. */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** A solver for one puzzle: line solving, belief propagation, probing. */
function makeSolver(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const maxL = Math.max(W, H);
  const maxK = Math.max(1, ...rows.map((r) => r.length), ...cols.map((r) => r.length));

  // --- line-solving scratch (reused; never allocated in the hot loop) ---
  const fwd = new Uint8Array((maxK + 1) * (maxL + 2));
  const bwd = new Uint8Array((maxK + 1) * (maxL + 2));
  const emptyPref = new Int32Array(maxL + 1);
  const filledPref = new Int32Array(maxL + 1);
  const canEmpty = new Uint8Array(maxL);
  const fillMark = new Int32Array(maxL + 1);
  const lineBuf = new Int8Array(maxL);
  const outBuf = new Int8Array(maxL);
  // --- weighted-DP scratch (belief propagation) ---
  const fwdF = new Float64Array((maxK + 1) * (maxL + 2));
  const bwdF = new Float64Array((maxK + 1) * (maxL + 2));
  const pref = new Float64Array(maxL + 1);
  const zeroCnt = new Int32Array(maxL + 1);
  // --- placement-counting scratch ---
  const cntMemo = new Int32Array((maxK + 1) * (maxL + 2));

  let lineSolves = 0;
  let dpRuns = 0;

  /**
   * Solve one line exactly: `line[0..L)` against `clue`. Writes the cells
   * every consistent placement agrees on into `out` (UNKNOWN where they
   * disagree) and answers true, or false when no placement fits.
   * Forward/backward dynamic programming over the blocks.
   */
  function solveLine(line, L, clue, out) {
    lineSolves++;
    const k = clue.length;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    // Scratch is reused across calls: the first column of every block row
    // and the last column of every backward row must be zeroed explicitly
    // (a fresh array would give this for free).
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W1 + L]) return false;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    for (let c = 0; c < L; c++) {
      canEmpty[c] = 0;
      if (line[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canEmpty[c] = 1; break; }
        }
      }
    }
    for (let c = 0; c <= L; c++) fillMark[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const prev = j * W1;
      const next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0
          ? (fwd[s] ? 1 : 0)
          : (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] ? 1 : 0);
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? (bwd[k * W2 + e] ? 1 : 0)
          : (e < L && line[e] !== FILLED && bwd[next + e + 1] ? 1 : 0);
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Whether a full grid satisfies every row and column clue. */
  function verifyGrid(grid) {
    for (let y = 0; y < H; y++) {
      const clue = rows[y];
      let run = 0;
      let k = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === FILLED) run++;
        else if (run > 0) {
          if (k >= clue.length || clue[k] !== run) return false;
          k++;
          run = 0;
        }
      }
      if (run > 0) {
        if (k >= clue.length || clue[k] !== run) return false;
        k++;
      }
      if (k !== clue.length) return false;
    }
    for (let x = 0; x < W; x++) {
      const clue = cols[x];
      let run = 0;
      let k = 0;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === FILLED) run++;
        else if (run > 0) {
          if (k >= clue.length || clue[k] !== run) return false;
          k++;
          run = 0;
        }
      }
      if (run > 0) {
        if (k >= clue.length || clue[k] !== run) return false;
        k++;
      }
      if (k !== clue.length) return false;
    }
    return true;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place).
   * `seeds` is an array of cell indices whose row and column start dirty;
   * null means every line starts dirty. Answers 'solved' | 'stuck' |
   * 'contradiction'. A full grid is only 'solved' when it satisfies every
   * clue; a full grid that violates one is a contradiction.
   */
  function propagate(grid, seeds) {
    const rowQ = [];
    const colQ = [];
    const rowIn = new Uint8Array(H);
    const colIn = new Uint8Array(W);
    const markRow = (y) => { if (!rowIn[y]) { rowQ.push(y); rowIn[y] = 1; } };
    const markCol = (x) => { if (!colIn[x]) { colQ.push(x); colIn[x] = 1; } };
    if (seeds) {
      for (const cell of seeds) { markRow((cell / W) | 0); markCol(cell % W); }
    } else {
      for (let y = 0; y < H; y++) markRow(y);
      for (let x = 0; x < W; x++) markCol(x);
    }
    while (rowQ.length || colQ.length) {
      while (rowQ.length) {
        const y = rowQ.pop();
        rowIn[y] = 0;
        const base = y * W;
        let unk = 0;
        for (let x = 0; x < W; x++) { lineBuf[x] = grid[base + x]; if (lineBuf[x] === UNKNOWN) unk++; }
        if (!unk) continue;
        if (!solveLine(lineBuf, W, rows[y], outBuf)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (outBuf[x] !== lineBuf[x]) { grid[base + x] = outBuf[x]; markCol(x); }
        }
      }
      while (colQ.length) {
        const x = colQ.pop();
        colIn[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; if (lineBuf[y] === UNKNOWN) unk++; }
        if (!unk) continue;
        if (!solveLine(lineBuf, H, cols[x], outBuf)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (outBuf[y] !== lineBuf[y]) { grid[y * W + x] = outBuf[y]; markRow(y); }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verifyGrid(grid) ? 'solved' : 'contradiction';
  }

  /**
   * Weighted line messages for belief propagation: `wF[i]` / `wE[i]` are the
   * incoming weights for cell i (the other factor's message, or 1/0 for a
   * determined cell). Writes the factor-to-cell P(filled) into `out` — the
   * message with the cell's own incoming weight divided out — and answers
   * false when the line has zero total weight (infeasible). Same
   * forward/backward structure as solveLine, in probability space.
   */
  function lineMessages(wF, wE, L, clue, out) {
    dpRuns++;
    const k = clue.length;
    // Prefix products of wF, skipping zeros (a determined-empty cell before
    // a block must not zero the prefix); zeroCnt separately reports zeros
    // inside a block's own range.
    pref[0] = 1;
    zeroCnt[0] = 0;
    for (let i = 0; i < L; i++) {
      pref[i + 1] = pref[i] * (wF[i] === 0 ? 1 : wF[i]);
      zeroCnt[i + 1] = zeroCnt[i] + (wF[i] === 0 ? 1 : 0);
    }
    const blockW = (s, len) => {
      if (zeroCnt[s + len] - zeroCnt[s] > 0) return 0;
      const d = pref[s];
      return d === 0 ? 0 : pref[s + len] / d;
    };
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwdF[i] = i === 0 ? 1 : fwdF[i - 1] * wE[i - 1];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwdF[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = fwdF[base + i - 1] * wE[i - 1];
        const s = i - len;
        if (s >= 0) {
          const bw = blockW(s, len);
          if (bw !== 0) {
            // First block: any start s with an empty prefix, weight fwdF[s];
            // later blocks need the separator cell s-1 empty and the
            // earlier blocks placed in [0, s-1).
            if (j === 1) v += fwdF[s] * bw;
            else if (s >= 1) v += fwdF[prev + s - 1] * wE[s - 1] * bw;
          }
        }
        fwdF[base + i] = v;
      }
    }
    const Z = fwdF[k * W1 + L];
    if (!(Z > 0)) return false;
    const W2 = L + 2;
    bwdF[k * W2 + L] = 1;
    for (let i = L - 1; i >= 0; i--) bwdF[k * W2 + i] = bwdF[k * W2 + i + 1] * wE[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      bwdF[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = bwdF[base + i + 1] * wE[i];
        const e = i + len;
        if (e <= L) {
          const bw = blockW(i, len);
          if (bw !== 0) {
            if (j === k - 1) {
              if (e === L) v += bw;
              else v += bw * wE[e] * bwdF[k * W2 + e + 1];
            } else if (e < L) {
              v += bw * wE[e] * bwdF[next + e + 1];
            }
          }
        }
        bwdF[base + i] = v;
      }
    }
    for (let c = 0; c < L; c++) {
      let m1 = 0;
      let m0 = 0;
      for (let j = 0; j <= k; j++) m0 += fwdF[j * W1 + c] * wE[c] * bwdF[j * W2 + c + 1];
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        const prev = j * W1;
        const next = (j + 1) * W2;
        for (let s = c - len + 1; s <= c; s++) {
          if (s < 0 || s + len > L) continue;
          const bw = blockW(s, len);
          if (bw === 0) continue;
          let pre;
          if (s === 0) {
            if (j !== 0) continue;
            pre = 1;
          } else pre = fwdF[prev + s - 1] * wE[s - 1];
          if (pre === 0) continue;
          const e = s + len;
          let suf;
          if (j === k - 1) suf = e === L ? 1 : wE[e] * bwdF[k * W2 + e + 1];
          else suf = e < L ? wE[e] * bwdF[next + e + 1] : 0;
          m1 += pre * bw * suf;
        }
      }
      const wf = wF[c];
      const we = wE[c];
      const a = wf > 0 ? m1 / wf : m1;
      const b = we > 0 ? m0 / we : m0;
      let msg;
      if (a <= 0 && b <= 0) msg = 0.5;
      else if (a <= 0) msg = 0.001;
      else if (b <= 0) msg = 0.999;
      else {
        const o = a / b;
        msg = o / (1 + o);
      }
      if (msg < 0.001) msg = 0.001;
      if (msg > 0.999) msg = 0.999;
      out[c] = msg;
    }
    return true;
  }

  /**
   * One belief-propagation run on `grid`: up to `sweeps` full row+column
   * passes, damped by one half. `init` (a previous run's {rowMsg, colMsg})
   * warm-starts the messages instead of starting from 0.5; the run stops
   * early once the messages stop moving (after at least 3 sweeps). Answers
   * {rowMsg, colMsg}: P(filled) from the row factor and from the column
   * factor for every cell. Deterministic: the stop rule reads only the
   * messages, never the clock. NOTE: warm-starting is kept only for
   * diagnostics — production decimation always passes null (cold start),
   * because warm-starting was measured to amplify BP errors across rounds.
   */
  function runBP(grid, sweeps, init) {
    const rowMsg = init ? init.rowMsg.slice() : new Float64Array(W * H).fill(0.5);
    const colMsg = init ? init.colMsg.slice() : new Float64Array(W * H).fill(0.5);
    const wF = new Float64Array(maxL);
    const wE = new Float64Array(maxL);
    const out = new Float64Array(maxL);
    for (let s = 0; s < sweeps; s++) {
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        const base = y * W;
        let allKnown = true;
        for (let x = 0; x < W; x++) {
          const g = grid[base + x];
          if (g === UNKNOWN) {
            allKnown = false;
            wF[x] = colMsg[base + x];
            wE[x] = 1 - colMsg[base + x];
          } else if (g === FILLED) {
            wF[x] = 1;
            wE[x] = 0;
          } else {
            wF[x] = 0;
            wE[x] = 1;
          }
        }
        if (allKnown) continue;
        if (!lineMessages(wF, wE, W, rows[y], out)) continue;
        for (let x = 0; x < W; x++) {
          if (grid[base + x] !== UNKNOWN) continue;
          const nv = 0.5 * rowMsg[base + x] + 0.5 * out[x];
          const ch = nv > rowMsg[base + x] ? nv - rowMsg[base + x] : rowMsg[base + x] - nv;
          if (ch > maxChange) maxChange = ch;
          rowMsg[base + x] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        let allKnown = true;
        for (let y = 0; y < H; y++) {
          const g = grid[y * W + x];
          if (g === UNKNOWN) {
            allKnown = false;
            wF[y] = rowMsg[y * W + x];
            wE[y] = 1 - rowMsg[y * W + x];
          } else if (g === FILLED) {
            wF[y] = 1;
            wE[y] = 0;
          } else {
            wF[y] = 0;
            wE[y] = 1;
          }
        }
        if (allKnown) continue;
        if (!lineMessages(wF, wE, H, cols[x], out)) continue;
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] !== UNKNOWN) continue;
          const nv = 0.5 * colMsg[y * W + x] + 0.5 * out[y];
          const ch = nv > colMsg[y * W + x] ? nv - colMsg[y * W + x] : colMsg[y * W + x] - nv;
          if (ch > maxChange) maxChange = ch;
          colMsg[y * W + x] = nv;
        }
      }
      if (s >= 2 && maxChange < 0.005) break;
    }
    return { rowMsg, colMsg };
  }

  /**
   * Probe one cell: try it filled and empty, propagating each trial. A trial
   * that solves the puzzle is returned at once; a trial that contradicts
   * proves the other value, and its propagated grid is adopted; when both
   * trials stall, the cells they agree on are set (sound: true in every
   * solution extending this grid). Answers {status, grid}.
   */
  function probeCell(grid, cell) {
    const trials = [];
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const st = propagate(g, [cell]);
      if (st === 'solved') return { status: 'solved', grid: g };
      if (st === 'contradiction') {
        trials.push(null);
        continue;
      }
      trials.push(g);
    }
    if (trials[0] === null && trials[1] === null) return { status: 'contradiction', grid };
    if (trials[0] === null) return { status: 'ok', grid: trials[1] };
    if (trials[1] === null) return { status: 'ok', grid: trials[0] };
    const g = grid.slice();
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && trials[0][i] !== UNKNOWN && trials[0][i] === trials[1][i]) g[i] = trials[0][i];
    }
    return { status: 'ok', grid: g };
  }

  /** Count the placements of `clue` consistent with `line`, capped at `cap`. */
  function countPlacements(line, L, clue, cap) {
    const k = clue.length;
    const Wc = L + 2;
    for (let i = 0; i < (k + 1) * Wc; i++) cntMemo[i] = -1;
    const rec = (j, pos) => {
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return 0;
        return 1;
      }
      const idx = j * Wc + pos;
      if (cntMemo[idx] >= 0) return cntMemo[idx];
      let total = 0;
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        let ok = true;
        for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        if (ok) {
          if (j < k - 1 && s + len < L && line[s + len] === FILLED) ok = false;
          if (ok) {
            let pre = true;
            for (let i = pos; i < s; i++) if (line[i] === FILLED) { pre = false; break; }
            if (pre) {
              total += rec(j + 1, s + len + 1);
              if (total >= cap) {
                cntMemo[idx] = cap;
                return cap;
              }
            }
          }
        }
        // A filled cell at s must be covered by this block; starting later
        // would leave it uncovered.
        if (line[s] === FILLED) break;
      }
      cntMemo[idx] = total;
      return total;
    };
    return rec(0, 0);
  }

  /** Enumerate the placements of `clue` consistent with `line`, up to `cap`. */
  function enumeratePlacements(line, L, clue, cap) {
    const k = clue.length;
    const out = [];
    const cur = new Uint8Array(L);
    const rec = (j, pos) => {
      if (out.length >= cap) return;
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
        const p = new Uint8Array(L);
        for (let i = 0; i < L; i++) p[i] = cur[i] ? FILLED : EMPTY;
        out.push(p);
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        let ok = true;
        for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        if (ok) {
          if (j < k - 1 && s + len < L && line[s + len] === FILLED) ok = false;
          if (ok) {
            let pre = true;
            for (let i = pos; i < s; i++) if (line[i] === FILLED) { pre = false; break; }
            if (pre) {
              for (let i = s; i < s + len; i++) cur[i] = 1;
              rec(j + 1, s + len + 1);
              for (let i = s; i < s + len; i++) cur[i] = 0;
              if (out.length >= cap) return;
            }
          }
        }
        if (line[s] === FILLED) break;
      }
    };
    rec(0, 0);
    return out;
  }

  return {
    propagate,
    runBP,
    probeCell,
    countPlacements,
    enumeratePlacements,
    verifyGrid,
    get work() { return lineSolves + DP_COST * dpRuns; },
  };
}

/**
 * Solve one puzzle inside `budget` work units. Returns {grid, work}: the
 * solved grid (or the best propagated partial grid when the budget runs
 * out, which is still a valid answer file), and the work actually spent.
 */
function solvePuzzle(puzzle, budget) {
  const S = makeSolver(puzzle);
  const { width: W, height: H } = puzzle;
  const work = () => S.work;
  const lineBuf = new Int8Array(Math.max(W, H));

  /** Beliefs for every unknown cell, most confident first. */
  function beliefList(grid, sweeps, init) {
    const { rowMsg, colMsg } = S.runBP(grid, sweeps, init);
    const list = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const r = rowMsg[i];
      const c = colMsg[i];
      const b = (r * c) / ((r * c) + ((1 - r) * (1 - c)));
      list.push({ cell: i, val: b > 0.5 ? FILLED : EMPTY, conf: Math.abs(b - 0.5) * 2 });
    }
    list.sort((a, b) => b.conf - a.conf || a.cell - b.cell);
    return list;
  }

  /**
   * Agreement decimation at threshold `thr`: propagate, run belief
   * propagation, set every cell at least `thr` confident in one batch, and
   * repeat. Answers {status, grid} with status 'solved' | 'contradiction' |
   * 'stuck' | 'budget'.
   */
  function decimate(grid, thr, cap, sweeps) {
    for (let round = 0; round < 40; round++) {
      if (work() > cap) return { status: 'budget', grid };
      const st = S.propagate(grid, null);
      if (st !== 'stuck') return { status: st, grid };
      // Cold start every round: warm-starting was measured to amplify
      // belief-propagation errors across rounds.
      const list = beliefList(grid, sweeps, null);
      const batch = list.filter((d) => d.conf >= thr);
      if (batch.length === 0) return { status: 'stuck', grid };
      for (const d of batch) grid[d.cell] = d.val;
    }
    return { status: 'stuck', grid };
  }

  /**
   * One probing pass over the unknown cells (at most `maxProbes` probes):
   * probe each unknown cell once and adopt the sound deductions. Used to
   * shrink a small remainder before searching it.
   */
  function probePass(grid, maxProbes, cap) {
    let probes = 0;
    for (let i = 0; i < grid.length; i++) {
      if (probes >= maxProbes || work() > cap) break;
      if (grid[i] !== UNKNOWN) continue;
      probes++;
      const pr = S.probeCell(grid, i);
      if (pr.status === 'solved') return { status: 'solved', grid: pr.grid };
      if (pr.status === 'contradiction') return { status: 'contradiction', grid };
      grid = pr.grid;
    }
    return { status: 'stuck', grid };
  }

  /**
   * Belief-guided depth-first search with probing: at each node propagate,
   * take the most confident unknown cell, probe it (sound deductions, and
   * often the cell itself), and branch on it when probing leaves it open.
   * `cap` bounds this search's work. Answers a solved grid or null.
   */
  function probeDFS(grid, pending, seeds, cap, depth) {
    if (work() > cap || depth > 2000) return null;
    const st = S.propagate(grid, seeds);
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    let pend = pending.filter((d) => grid[d.cell] === UNKNOWN);
    if (pend.length === 0) {
      if (work() > cap) return null;
      pend = beliefList(grid, SEARCH_SWEEPS).slice(0, 200);
      if (pend.length === 0) return null;
    }
    const d = pend[0];
    const rest = pend.slice(1);
    const pr = S.probeCell(grid, d.cell);
    if (pr.status === 'solved') return pr.grid;
    if (pr.status === 'contradiction') return null;
    const g = pr.grid;
    if (g[d.cell] !== UNKNOWN) return probeDFS(g, rest, null, cap, depth + 1);
    const g1 = g.slice();
    g1[d.cell] = d.val;
    const r1 = probeDFS(g1, rest, [d.cell], cap, depth + 1);
    if (r1) return r1;
    if (work() > cap) return null;
    const g2 = g.slice();
    g2[d.cell] = d.val === FILLED ? EMPTY : FILLED;
    return probeDFS(g2, rest, [d.cell], cap, depth + 1);
  }

  /**
   * Whole-line placement search: branch on the line with the fewest
   * consistent placements (enumerated when small), else on one of its cells.
   * `cap` bounds this search's work. Answers a solved grid or null.
   */
  function branchDFS(grid, seeds, cap, depth) {
    if (work() > cap || depth > 2000) return null;
    const st = S.propagate(grid, seeds);
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    let best = null;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) {
        lineBuf[x] = grid[y * W + x];
        if (lineBuf[x] === UNKNOWN) unk++;
      }
      if (!unk) continue;
      const c = S.countPlacements(lineBuf, W, puzzle.rows[y], Infinity);
      if (c === 0) return null;
      if (!best || c < best.count) best = { isRow: true, idx: y, count: c };
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x];
        if (lineBuf[y] === UNKNOWN) unk++;
      }
      if (!unk) continue;
      const c = S.countPlacements(lineBuf, H, puzzle.cols[x], Infinity);
      if (c === 0) return null;
      if (!best || c < best.count) best = { isRow: false, idx: x, count: c };
    }
    if (!best) return null;
    const L = best.isRow ? W : H;
    const clue = best.isRow ? puzzle.rows[best.idx] : puzzle.cols[best.idx];
    for (let i = 0; i < L; i++) lineBuf[i] = best.isRow ? grid[best.idx * W + i] : grid[i * W + best.idx];
    if (best.count === 1) {
      const pls = S.enumeratePlacements(lineBuf, L, clue, 2);
      if (pls.length !== 1) return null;
      const g = grid.slice();
      if (best.isRow) for (let i = 0; i < L; i++) g[best.idx * W + i] = pls[0][i];
      else for (let i = 0; i < L; i++) g[i * W + best.idx] = pls[0][i];
      return branchDFS(g, null, cap, depth + 1);
    }
    if (best.count <= 256) {
      const placements = S.enumeratePlacements(lineBuf, L, clue, 257);
      if (placements.length !== best.count) return null;
      const seeds = [];
      if (best.isRow) for (let i = 0; i < L; i++) seeds.push(best.idx * W + i);
      else for (let i = 0; i < L; i++) seeds.push(i * W + best.idx);
      for (const p of placements) {
        if (work() > cap) return null;
        const g = grid.slice();
        if (best.isRow) for (let i = 0; i < L; i++) g[best.idx * W + i] = p[i];
        else for (let i = 0; i < L; i++) g[i * W + best.idx] = p[i];
        const r = branchDFS(g, seeds, cap, depth + 1);
        if (r) return r;
      }
      return null;
    }
    let cell = -1;
    for (let i = 0; i < L; i++) {
      if (lineBuf[i] === UNKNOWN) {
        cell = best.isRow ? best.idx * W + i : i * W + best.idx;
        break;
      }
    }
    for (const v of [FILLED, EMPTY]) {
      if (work() > cap) return null;
      const g = grid.slice();
      g[cell] = v;
      const r = branchDFS(g, [cell], cap, depth + 1);
      if (r) return r;
    }
    return null;
  }

  /** The endgame for a decimated grid: probe pass, probe search, line search. */
  function endgame(grid, cap) {
    let unk = 0;
    for (const c of grid) if (c === UNKNOWN) unk++;
    if (unk > 0 && unk <= 800) {
      const pr = probePass(grid, 800, cap);
      if (pr.status === 'solved') return pr.grid;
      if (pr.status === 'contradiction') return null;
      grid = pr.grid;
    }
    const start = work();
    // Probing barely moves a large remainder (measured: 3903 -> 3395
    // unknowns on a 60-70 puzzle) and burns its whole sub-budget, so on a
    // large remainder skip the probe search and give the line search a
    // modest budget instead: it solves a tractable remainder in a few
    // thousand work (31 nodes on a 204-unknown remainder) and wastes the
    // rest on an intractable one, so a large cap buys nothing.
    if (unk <= 400) {
      let sol = probeDFS(grid, [], null, Math.min(cap, start + SEARCH_BUDGET), 0);
      if (sol) return sol;
      if (work() > cap) return null;
      const start2 = work();
      sol = branchDFS(grid, null, Math.min(cap, start2 + BRANCH_BUDGET), 0);
      return sol;
    }
    return branchDFS(grid, null, Math.min(cap, start + 60000), 0);
  }

  const debug = process.env.MAKEFUN_DEBUG ? [] : null;
  const unknowns = (g) => { let n = 0; for (const c of g) if (c === UNKNOWN) n++; return n; };
  let bestPartial = null;
  const solved = (grid) => {
    if (debug) process.stderr.write('DEBUG ' + JSON.stringify({ puzzle: W + 'x' + H, attempts: debug, solved: true }) + '\n');
    return { grid, work: work() };
  };
  /**
   * One attempt: decimate at (`sweeps`, `thr`) under `cap`, then run the
   * endgame on the remainder. Decimation gets 70% of the attempt's cap so
   * the endgame always has work left. Answers 'solved' | 'contradiction' |
   * 'stuck' (decimation stalled and the endgame failed).
   */
  function attempt(sweeps, thr, cap) {
    const g = new Int8Array(W * H);
    const decCap = work() + Math.floor((cap - work()) * 0.7);
    const r = decimate(g, thr, decCap, sweeps);
    if (debug) debug.push({ sweeps, thr, decimate: r.status, unkAfterDecimate: unknowns(r.grid), work: work() });
    if (r.status === 'solved') { bestPartial = r.grid; return 'solved'; }
    if (r.status === 'contradiction') return 'contradiction';
    if (!bestPartial) bestPartial = r.grid;
    const sol = endgame(r.grid, cap);
    if (debug) debug[debug.length - 1].endgame = sol ? 'solved' : 'failed';
    if (sol) { bestPartial = sol; return 'solved'; }
    return 'stuck';
  }
  // Portfolio over belief-propagation sweep counts: 12 sweeps first, then
  // 8. Within one sweep count, a contradiction retries at a stricter
  // threshold (the bad batch is avoided); a stall with a failed endgame
  // moves on to the other sweep count, which is the useful change — a
  // stricter threshold after a stall only decimates fewer cells.
  // Each phase gets half the remaining work, so the second phase is never
  // starved by the first.
  for (const sweeps of [SWEEPS_A, SWEEPS_B]) {
    if (work() > budget) break;
    const phaseCap = sweeps === SWEEPS_B ? budget : work() + Math.floor((budget - work()) / 2);
    let thr = 0.99;
    for (let t = 0; t < 2; t++) {
      if (work() > phaseCap) break;
      const st = attempt(sweeps, thr, phaseCap);
      if (st === 'solved') return solved(bestPartial);
      if (st === 'contradiction') { thr = 0.999; continue; }
      break;
    }
  }
  if (debug) process.stderr.write('DEBUG ' + JSON.stringify({ puzzle: W + 'x' + H, attempts: debug, solved: false }) + '\n');
  return { grid: bestPartial, work: work() };
}

/** solution.txt for a grid: '#' filled, '.' anything else, one line a row. */
function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

export { makeSolver, readPuzzle, UNKNOWN, FILLED, EMPTY };

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

if (process.env.MAKEFUN_LIB === '1') {
  // Imported as a library (diagnostics): do not run the main loop.
} else {
let globalWork = 0;
const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const remaining = GLOBAL_BUDGET - globalWork;
  const budget = Math.max(0, Math.min(PUZZLE_BUDGET, remaining));
  let grid;
  if (budget < 5000) {
    // Almost no work left: just propagate and answer the partial grid.
    const S = makeSolver(puzzle);
    grid = new Int8Array(puzzle.width * puzzle.height);
    S.propagate(grid, null);
    globalWork += S.work;
  } else {
    const res = solvePuzzle(puzzle, budget);
    globalWork += res.work;
    grid = res.grid;
  }
  if (!grid) {
    const S = makeSolver(puzzle);
    grid = new Int8Array(puzzle.width * puzzle.height);
    S.propagate(grid, null);
    globalWork += S.work;
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
}
