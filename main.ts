// Nonogram solver — exact line solving (forward/backward DP) + propagation + DFS search.
// Own design, written from scratch. Deterministic: all budgets are work counters,
// never the wall clock, so two executions write byte-identical outputs.
// Node 22 runs this file directly (erasable TypeScript only).

import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line solver
// ---------------------------------------------------------------------------

// Exact line deductions for one line of length n with the given block clues and
// the currently known cells (0 unknown, 1 filled, 2 empty).
// Returns an Int8Array of deductions (0 = still unknown, 1 = filled, 2 = empty)
// or null when no placement is consistent with the known cells.
// `fwd`, `bwd`, `out` and `cover` are reusable scratch arrays, sized at least
// (n+1)*(m+1), (n+1)*(m+1), n and n+1, so solving allocates nothing.
// `emptyPref` is reusable scratch of size n+1 holding the prefix counts of
// EMPTY cells, so a block-fit test is O(1).
function solveLine(
  clues: number[],
  known: Int8Array,
  n: number,
  fwd: Uint8Array,
  bwd: Uint8Array,
  out: Int8Array,
  cover: Int16Array,
  emptyPref: Int16Array,
): Int8Array | null {
  const m = clues.length;
  const W = m + 1;
  fwd.fill(0, 0, (n + 1) * W);
  bwd.fill(0, 0, (n + 1) * W);
  out.fill(0, 0, n);
  cover.fill(0, 0, n + 1);
  fwd[0] = 1;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  // Block [s, s+len) fits iff it holds no EMPTY cell.
  const fits = (s: number, len: number): boolean =>
    emptyPref[s + len] - emptyPref[s] === 0;
  for (let pos = 0; pos < n; pos++) {
    for (let j = 0; j <= m; j++) {
      if (!fwd[pos * W + j]) continue;
      // Leave cell pos empty.
      if (known[pos] !== FILLED) fwd[(pos + 1) * W + j] = 1;
      // Start block j at pos.
      if (j < m) {
        const len = clues[j];
        const end = pos + len;
        if (end <= n && fits(pos, len)) {
          if (end === n) fwd[end * W + (j + 1)] = 1;
          else if (known[end] !== FILLED) fwd[(end + 1) * W + (j + 1)] = 1;
        }
      }
    }
  }
  if (!fwd[n * W + m]) return null;
  bwd[n * W + m] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let j = m; j >= 0; j--) {
      if (known[pos] !== FILLED && bwd[(pos + 1) * W + j]) bwd[pos * W + j] = 1;
      if (j < m) {
        const len = clues[j];
        const end = pos + len;
        if (end <= n && fits(pos, len)) {
          if (end === n) {
            if (bwd[end * W + (j + 1)]) bwd[pos * W + j] = 1;
          } else if (known[end] !== FILLED && bwd[(end + 1) * W + (j + 1)]) {
            bwd[pos * W + j] = 1;
          }
        }
      }
    }
  }
  // Valid starts per block: fwd[s][j] and the block fits and the rest fits after it.
  for (let j = 0; j < m; j++) {
    const len = clues[j];
    for (let s = 0; s + len <= n; s++) {
      if (!fwd[s * W + j]) continue;
      if (!fits(s, len)) continue;
      const end = s + len;
      if (end === n) {
        if (!bwd[end * W + (j + 1)]) continue;
      } else if (known[end] === FILLED || !bwd[(end + 1) * W + (j + 1)]) {
        continue;
      }
      cover[s]++;
      cover[end]--;
    }
  }
  let running = 0;
  for (let i = 0; i < n; i++) {
    running += cover[i];
    const canFill = running > 0;
    // Cell i can be empty iff some split j has the first j blocks fitting
    // before i — the last of them either ends before i (separator inside
    // [0,i)) or ends exactly at i (using i itself as its separator) — and
    // the remaining blocks fitting after i. The plain fwd[i][j] alone misses
    // the ends-exactly-at-i case, which wrongly forces cells filled.
    let canEmpty = false;
    if (known[i] !== FILLED) {
      for (let j = 0; j <= m; j++) {
        if (!bwd[(i + 1) * W + j]) continue;
        let pref = fwd[i * W + j] === 1;
        if (!pref && j > 0) {
          const len = clues[j - 1];
          const s = i - len;
          if (s >= 0 && fwd[s * W + (j - 1)] && fits(s, len)) pref = true;
        }
        if (pref) { canEmpty = true; break; }
      }
    }
    if (!canEmpty && !canFill) return null;
    if (!canEmpty) out[i] = FILLED;
    else if (!canFill) out[i] = EMPTY;
  }
  return out;
}

// Count the placements of a line consistent with the known cells, capped at cap.
// Same recurrence as solveLine, but summing counts. `scratch` is a reusable
// Float64Array of at least (n+1)*(m+1) entries, so counting allocates nothing.
// `emptyPref` is reusable scratch of size n+1 (prefix counts of EMPTY cells).
function countPlacements(
  clues: number[],
  known: Int8Array,
  n: number,
  cap: number,
  scratch: Float64Array,
  emptyPref: Int16Array,
): number {
  const m = clues.length;
  const W = m + 1;
  const fwd = scratch;
  fwd.fill(0, 0, (n + 1) * W);
  fwd[0] = 1;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  for (let pos = 0; pos < n; pos++) {
    for (let j = 0; j <= m; j++) {
      const cur = fwd[pos * W + j];
      if (cur === 0) continue;
      if (known[pos] !== FILLED) {
        fwd[(pos + 1) * W + j] = Math.min(cap, fwd[(pos + 1) * W + j] + cur);
      }
      if (j < m) {
        const len = clues[j];
        const end = pos + len;
        if (end <= n && emptyPref[end] - emptyPref[pos] === 0) {
          if (end === n) {
            fwd[end * W + (j + 1)] = Math.min(cap, fwd[end * W + (j + 1)] + cur);
          } else if (known[end] !== FILLED) {
            fwd[(end + 1) * W + (j + 1)] = Math.min(cap, fwd[(end + 1) * W + (j + 1)] + cur);
          }
        }
      }
    }
  }
  return Math.min(cap, fwd[n * W + m]);
}

// Enumerate placements of a line (as bitmasks over its cells, 1 = filled) that are
// consistent with the known cells, up to `limit` placements. Returns the list of
// masks (each a Uint8Array of 0/1) and whether the enumeration was truncated.
function enumPlacements(
  clues: number[],
  known: Int8Array,
  n: number,
  limit: number,
): { masks: Uint8Array[]; truncated: boolean } {
  const masks: Uint8Array[] = [];
  let truncated = false;
  const cur = new Uint8Array(n);
  const m = clues.length;
  function rec(pos: number, j: number): void {
    if (masks.length >= limit) { truncated = true; return; }
    if (j === m) {
      // Remaining cells must be empty-able.
      for (let k = pos; k < n; k++) if (known[k] === FILLED) return;
      masks.push(cur.slice());
      return;
    }
    const len = clues[j];
    // Earliest start: pos; latest start so the remaining blocks still fit.
    let minRest = 0;
    for (let t = j + 1; t < m; t++) minRest += clues[t] + 1;
    const lastStart = n - len - minRest;
    for (let s = pos; s <= lastStart; s++) {
      if (masks.length >= limit) { truncated = true; return; }
      // Cells pos..s-1 must be empty-able (they stay empty).
      let ok = true;
      for (let k = pos; k < s; k++) {
        if (known[k] === FILLED) { ok = false; break; }
      }
      if (!ok) {
        // A filled cell before s blocks every later start too.
        break;
      }
      // Block cells s..s+len-1 must be fillable.
      for (let k = s; k < s + len; k++) {
        if (known[k] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      // Separator after the block must be empty-able (or end of line).
      const end = s + len;
      if (end < n && known[end] === FILLED) continue;
      for (let k = s; k < end; k++) cur[k] = 1;
      rec(end + 1 > n ? n : end + 1, j + 1);
      for (let k = s; k < end; k++) cur[k] = 0;
      if (truncated) return;
    }
  }
  rec(0, 0);
  return { masks, truncated };
}

// ---------------------------------------------------------------------------
// Puzzle
// ---------------------------------------------------------------------------

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split("\n").map((l) => l.replace(/\r$/, ""));
  const first = lines[0].trim().split(/\s+/).map(Number);
  const w = first[0];
  const h = first[1];
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h; r++) {
    const t = (lines[1 + r] ?? "").trim();
    rows.push(t === "" || t === "0" ? [] : t.split(/\s+/).map(Number));
  }
  for (let c = 0; c < w; c++) {
    const t = (lines[1 + h + c] ?? "").trim();
    cols.push(t === "" || t === "0" ? [] : t.split(/\s+/).map(Number));
  }
  return { id, w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Solver state: grid + propagation queue
// ---------------------------------------------------------------------------

class Solver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array; // h*w, 0 unknown, 1 filled, 2 empty
  work: number; // line-solver calls, the deterministic work budget
  budget: number;
  nodes: number; // search() calls (debug/observability only)
  branchNulls: number; // times branching found nothing while unsolved
  firstBranch: number; // placements at the first branch (0 = none yet)
  lineBuf: Int8Array;
  colBuf: Int8Array;
  countScratch: Float64Array;
  fwdScratch: Uint8Array;
  bwdScratch: Uint8Array;
  outScratch: Int8Array;
  coverScratch: Int16Array;
  emptyScratch: Int16Array;

  constructor(p: Puzzle, budget: number) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.w * p.h);
    this.work = 0;
    this.budget = budget;
    this.nodes = 0;
    this.branchNulls = 0;
    this.firstBranch = 0;
    this.lineBuf = new Int8Array(Math.max(p.w, p.h));
    this.colBuf = new Int8Array(Math.max(p.w, p.h));
    let maxClues = 0;
    for (const r of p.rows) maxClues = Math.max(maxClues, r.length);
    for (const c of p.cols) maxClues = Math.max(maxClues, c.length);
    this.countScratch = new Float64Array((Math.max(p.w, p.h) + 1) * (maxClues + 1));
    this.fwdScratch = new Uint8Array((Math.max(p.w, p.h) + 1) * (maxClues + 1));
    this.bwdScratch = new Uint8Array((Math.max(p.w, p.h) + 1) * (maxClues + 1));
    this.outScratch = new Int8Array(Math.max(p.w, p.h));
    this.coverScratch = new Int16Array(Math.max(p.w, p.h) + 1);
    this.emptyScratch = new Int16Array(Math.max(p.w, p.h) + 1);
  }

  // Copy the grid for a search branch.
  snapshot(): Int8Array {
    return this.grid.slice();
  }

  restore(snap: Int8Array): void {
    this.grid.set(snap);
  }

  // Propagate line deductions to a fixpoint. Returns false on contradiction,
  // true when stable (or when the work budget runs out — caller checks work).
  // `seed` lists line indexes to start from (rows 0..h-1, cols h..h+w-1); empty
  // means all lines.
  propagate(seed: number[]): boolean {
    const total = this.h + this.w;
    const inQueue = new Uint8Array(total);
    const queue: number[] = [];
    let head = 0;
    const push = (li: number): void => {
      if (!inQueue[li]) {
        inQueue[li] = 1;
        queue.push(li);
      }
    };
    if (seed.length === 0) {
      for (let i = 0; i < total; i++) push(i);
    } else {
      for (const li of seed) push(li);
    }
    while (head < queue.length) {
      if (this.work >= this.budget) return true;
      const li = queue[head++];
      inQueue[li] = 0;
      const isRow = li < this.h;
      const n = isRow ? this.w : this.h;
      const clues = isRow ? this.rows[li] : this.cols[li - this.h];
      const known = isRow ? this.lineBuf : this.colBuf;
      if (isRow) {
        const base = li * this.w;
        for (let i = 0; i < n; i++) known[i] = this.grid[base + i];
      } else {
        const c = li - this.h;
        for (let i = 0; i < n; i++) known[i] = this.grid[i * this.w + c];
      }
      this.work++;
      const ded = solveLine(
        clues,
        known,
        n,
        this.fwdScratch,
        this.bwdScratch,
        this.outScratch,
        this.coverScratch,
        this.emptyScratch,
      );
      if (ded === null) return false;
      for (let i = 0; i < n; i++) {
        if (ded[i] === UNKNOWN) continue;
        if (isRow) {
          const idx = li * this.w + i;
          if (this.grid[idx] === UNKNOWN) {
            this.grid[idx] = ded[i];
            push(this.h + i);
          }
        } else {
          const idx = i * this.w + (li - this.h);
          if (this.grid[idx] === UNKNOWN) {
            this.grid[idx] = ded[i];
            push(i);
          }
        }
      }
    }
    return true;
  }

  isSolved(): boolean {
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) return false;
    }
    return true;
  }

  // Probing: try both values of a candidate unknown cell, each followed by
  // propagation. If one value contradicts, the other is forced. Returns true
  // when a deduction was made (and applied + propagated), false when no
  // candidate yielded one or the work budget ran out. Deterministic: the
  // candidate order is fixed (fewest-unknown lines first, row-major cells).
  // `maxCandidates` bounds the cost of one call.
  probeOnce(maxCandidates: number): boolean {
    // Lines with the fewest unknown cells, rows then columns.
    const lineUnknowns: { isRow: boolean; idx: number; n: number }[] = [];
    for (let r = 0; r < this.h; r++) {
      let n = 0;
      const base = r * this.w;
      for (let i = 0; i < this.w; i++) if (this.grid[base + i] === UNKNOWN) n++;
      if (n > 0) lineUnknowns.push({ isRow: true, idx: r, n });
    }
    for (let c = 0; c < this.w; c++) {
      let n = 0;
      for (let i = 0; i < this.h; i++) if (this.grid[i * this.w + c] === UNKNOWN) n++;
      if (n > 0) lineUnknowns.push({ isRow: false, idx: c, n });
    }
    lineUnknowns.sort((a, b) => a.n - b.n || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    const seen = new Uint8Array(this.grid.length);
    const candidates: number[] = [];
    for (const ln of lineUnknowns) {
      if (candidates.length >= maxCandidates) break;
      if (ln.isRow) {
        const base = ln.idx * this.w;
        for (let i = 0; i < this.w && candidates.length < maxCandidates; i++) {
          const id = base + i;
          if (this.grid[id] === UNKNOWN && !seen[id]) {
            seen[id] = 1;
            candidates.push(id);
          }
        }
      } else {
        for (let i = 0; i < this.h && candidates.length < maxCandidates; i++) {
          const id = i * this.w + ln.idx;
          if (this.grid[id] === UNKNOWN && !seen[id]) {
            seen[id] = 1;
            candidates.push(id);
          }
        }
      }
    }
    for (const id of candidates) {
      const r = Math.floor(id / this.w);
      const c = id % this.w;
      const seeds = [r, this.h + c];
      const snap = this.snapshot();
      this.grid[id] = FILLED;
      let ok = this.propagate(seeds);
      if (this.work >= this.budget) {
        this.restore(snap);
        return false;
      }
      if (!ok) {
        this.restore(snap);
        this.grid[id] = EMPTY;
        this.propagate(seeds);
        return true;
      }
      this.restore(snap);
      this.grid[id] = EMPTY;
      ok = this.propagate(seeds);
      if (this.work >= this.budget) {
        this.restore(snap);
        return false;
      }
      if (!ok) {
        this.restore(snap);
        this.grid[id] = FILLED;
        this.propagate(seeds);
        return true;
      }
      this.restore(snap);
    }
    return false;
  }

  // Exhaustive cell probing to a fixpoint: try every unknown cell both ways
  // with propagation; a value that contradicts is ruled out, forcing the
  // other. Repeat rounds until a round forces nothing. This is the step that
  // cracks the loose puzzles: single-line probing stalls, but each round's
  // forced cells unlock more forced cells in the next round (i005 goes from
  // 1874 unknowns to 26 in ~7 rounds, ~75k work). Returns "contradiction"
  // when both values of some cell contradict, "progress" when at least one
  // cell was forced, "none" when nothing was forced. Deterministic.
  probeAll(maxRounds: number): "contradiction" | "progress" | "none" {
    let anyProgress = false;
    for (let round = 0; round < maxRounds; round++) {
      let forced = 0;
      for (let idx = 0; idx < this.grid.length; idx++) {
        if (this.grid[idx] !== UNKNOWN) continue;
        const r = (idx / this.w) | 0;
        const c = idx % this.w;
        const snap = this.snapshot();
        let fillOk = true;
        let emptyOk = true;
        this.grid[idx] = FILLED;
        if (!this.propagate([r, this.h + c])) fillOk = false;
        this.restore(snap);
        this.grid[idx] = EMPTY;
        if (!this.propagate([r, this.h + c])) emptyOk = false;
        this.restore(snap);
        if (!fillOk && !emptyOk) return "contradiction";
        if (!fillOk) {
          this.grid[idx] = EMPTY;
          this.propagate([r, this.h + c]);
          forced++;
        } else if (!emptyOk) {
          this.grid[idx] = FILLED;
          this.propagate([r, this.h + c]);
          forced++;
        }
        if (this.work >= this.budget) {
          if (forced > 0) anyProgress = true;
          return anyProgress ? "progress" : "none";
        }
      }
      if (forced > 0) anyProgress = true;
      if (forced === 0) break;
      if (this.work >= this.budget) break;
    }
    return anyProgress ? "progress" : "none";
  }

  // Branching cell for DFS: first unknown cell of the line with the fewest
  // unknown cells. Returns {r, c} or null when solved.
  chooseBranchCell(): { r: number; c: number } | null {
    let bestIsRow = true;
    let bestIdx = -1;
    let bestN = Infinity;
    for (let r = 0; r < this.h; r++) {
      let n = 0;
      const base = r * this.w;
      for (let i = 0; i < this.w; i++) if (this.grid[base + i] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        bestIdx = r;
        bestIsRow = true;
      }
    }
    for (let c = 0; c < this.w; c++) {
      let n = 0;
      for (let i = 0; i < this.h; i++) if (this.grid[i * this.w + c] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        bestIdx = c;
        bestIsRow = false;
      }
    }
    if (bestIdx < 0) return null;
    if (bestIsRow) {
      const base = bestIdx * this.w;
      for (let i = 0; i < this.w; i++) {
        if (this.grid[base + i] === UNKNOWN) return { r: bestIdx, c: i };
      }
    } else {
      for (let i = 0; i < this.h; i++) {
        if (this.grid[i * this.w + bestIdx] === UNKNOWN) return { r: i, c: bestIdx };
      }
    }
    return null;
  }

  // Depth-first search with propagation. `seed` lists the lines to propagate
  // first (rows 0..h-1, cols h..h+w-1); empty means all lines. After a branch
  // only the branched cell's row and column can gain deductions, so deeper
  // calls seed just those two lines. Probing runs at every node: a deduction
  // there prunes the whole subtree below it. Returns true when solved.
  search(seed: number[]): boolean {
    this.nodes++;
    if (!this.propagate(seed)) return false;
    if (this.work >= this.budget) return this.isSolved();
    if (this.isSolved()) return true;
    if (this.probeOnce(12)) {
      if (this.work >= this.budget) return this.isSolved();
      return this.search([]);
    }
    if (this.work >= this.budget) return this.isSolved();
    const br = this.chooseBranchCell();
    if (br === null) return this.isSolved();
    const idx = br.r * this.w + br.c;
    const snap = this.snapshot();
    for (const v of [FILLED, EMPTY]) {
      this.restore(snap);
      this.grid[idx] = v;
      if (this.search([br.r, this.h + br.c])) return true;
      if (this.work >= this.budget) return false;
    }
    return false;
  }

  // Solve: propagate + exhaustive cell probing to a fixpoint, then DFS.
  // Exhaustive probing is the workhorse (see probeAll): it reduces the
  // loose puzzles to a small residual that cell-branching DFS finishes.
  // Returns true when solved.
  solve(): boolean {
    for (;;) {
      if (!this.propagate([])) return false;
      if (this.work >= this.budget) return this.isSolved();
      if (this.isSolved()) return true;
      const pr = this.probeAll(10);
      if (pr === "contradiction") return false;
      if (this.work >= this.budget) return this.isSolved();
      if (pr === "progress") continue;
      // Probing found nothing: cell-branching DFS on the small residual.
      return this.search([]);
    }
  }

  toText(): string {
    const lines: string[] = [];
    for (let r = 0; r < this.h; r++) {
      let s = "";
      for (let c = 0; c < this.w; c++) {
        s += this.grid[r * this.w + c] === FILLED ? "#" : ".";
      }
      lines.push(s);
    }
    return lines.join("\n") + "\n";
  }
}

// ---------------------------------------------------------------------------
// Belief propagation (v2): global reasoning for the loose 60-70 puzzles.
// Single-cell probing and cell DFS cannot crack them (every line has
// >= 10,000 consistent placements; probing forces ~0 cells), because the
// constraints only bite jointly across rows and columns. Loopy belief
// propagation passes soft messages between rows and columns until the
// per-cell marginals concentrate (on the practice set: 3970/4026 cells
// reach p > 0.99 or p < 0.01), and a DFS guided by those marginals —
// branching on the most confident unknown cell, trying the BP-preferred
// value first — then walks almost straight to a solution. Deterministic:
// a fixed iteration count, no randomness, no wall clock.
// ---------------------------------------------------------------------------

function logAdd(a: number, b: number): number {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

function logit(p: number): number {
  const q = Math.max(1e-9, Math.min(1 - 1e-9, p));
  return Math.log(q / (1 - q));
}

function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

// Posterior marginal P(cell i filled) for one line, given per-cell log-odds
// weights lam (messages from the perpendicular direction). The weight of a
// placement is exp(sum of lam over its filled cells). Forward-backward in
// log space; the marginal of cell i sums, over every block covering i, the
// weight of (prefix before the block) x (the block) x (suffix after it).
function lineMarginals(clues: number[], lam: Float64Array, n: number): Float64Array {
  const m = clues.length;
  const W = m + 1;
  const lamPref = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) lamPref[i + 1] = lamPref[i] + lam[i];
  const F = new Float64Array((n + 1) * W).fill(-Infinity);
  const B = new Float64Array((n + 2) * W).fill(-Infinity);
  F[0] = 0;
  for (let pos = 0; pos < n; pos++) {
    for (let j = 0; j <= m; j++) {
      const cur = F[pos * W + j];
      if (cur === -Infinity) continue;
      F[(pos + 1) * W + j] = logAdd(F[(pos + 1) * W + j], cur);
      if (j < m) {
        const len = clues[j];
        const end = pos + len;
        if (end <= n) {
          const c = cur + (lamPref[end] - lamPref[pos]);
          if (end === n) F[n * W + (j + 1)] = logAdd(F[n * W + (j + 1)], c);
          else F[(end + 1) * W + (j + 1)] = logAdd(F[(end + 1) * W + (j + 1)], c);
        }
      }
    }
  }
  const logZ = F[n * W + m];
  B[n * W + m] = 0;
  for (let pos = n - 1; pos >= 0; pos--) B[pos * W + m] = 0;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let j = m - 1; j >= 0; j--) {
      let best = B[(pos + 1) * W + j];
      const len = clues[j];
      const end = pos + len;
      if (end <= n) {
        const bw = lamPref[end] - lamPref[pos];
        let c: number;
        if (end === n) c = j + 1 === m ? bw : -Infinity;
        else c = bw + B[(end + 1) * W + (j + 1)];
        best = logAdd(best, c);
      }
      B[pos * W + j] = best;
    }
  }
  const marg = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let lp = -Infinity;
    for (let k = 0; k < m; k++) {
      const len = clues[k];
      const sMin = Math.max(0, i - len + 1);
      for (let s = sMin; s <= i; s++) {
        const e = s + len;
        if (e > n) continue;
        const a = F[s * W + k];
        if (a === -Infinity) continue;
        const bw = lamPref[e] - lamPref[s];
        let c: number;
        if (e === n) {
          if (k + 1 !== m) continue;
          c = a + bw;
        } else {
          const b = B[(e + 1) * W + (k + 1)];
          if (b === -Infinity) continue;
          c = a + bw + b;
        }
        lp = logAdd(lp, c);
      }
    }
    marg[i] = Math.exp(Math.max(-30, Math.min(0, lp - logZ)));
  }
  return marg;
}

// Loopy belief propagation over the row/column factor graph. Messages are
// log-odds; each row's outgoing message to a cell is the row's posterior
// logit minus the incoming column message (cavity correction), damped.
// Fixed iteration count (no early break, no clock) so the result is a
// deterministic function of the puzzle. Returns the combined marginal
// P(cell filled) for every cell.
function beliefProp(p: Puzzle, maxIter: number, damp: number): Float64Array {
  const w = p.w;
  const h = p.h;
  let muR = new Float64Array(w * h);
  let muC = new Float64Array(w * h);
  const clamp = (x: number): number => Math.max(-25, Math.min(25, x));
  for (let it = 0; it < maxIter; it++) {
    const newMuR = new Float64Array(w * h);
    for (let r = 0; r < h; r++) {
      const lam = new Float64Array(w);
      for (let c = 0; c < w; c++) lam[c] = muC[r * w + c];
      const marg = lineMarginals(p.rows[r], lam, w);
      for (let c = 0; c < w; c++) {
        newMuR[r * w + c] = clamp((1 - damp) * muR[r * w + c] + damp * clamp(logit(marg[c]) - muC[r * w + c]));
      }
    }
    muR = newMuR;
    const newMuC = new Float64Array(w * h);
    for (let c = 0; c < w; c++) {
      const lam = new Float64Array(h);
      for (let r = 0; r < h; r++) lam[r] = muR[r * w + c];
      const marg = lineMarginals(p.cols[c], lam, h);
      for (let r = 0; r < h; r++) {
        newMuC[r * w + c] = clamp((1 - damp) * muC[r * w + c] + damp * clamp(logit(marg[r]) - muR[r * w + c]));
      }
    }
    muC = newMuC;
  }
  const prob = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) prob[i] = sigmoid(muR[i] + muC[i]);
  return prob;
}

// Exact DFS guided by BP marginals: branch on the most confident unknown
// cell, trying the BP-preferred value first. Propagation is seeded to the
// branched cell's row and column, so each node is cheap; backtracking
// corrects any BP error. `seed` lists the lines to propagate first
// (rows 0..h-1, cols h..h+w-1); null means all lines. Returns true when solved.
function bpGuidedSearch(solver: Solver, prob: Float64Array, seed: number[] | null): boolean {
  if (!solver.propagate(seed ?? [])) return false;
  if (solver.work >= solver.budget) return solver.isSolved();
  if (solver.isSolved()) return true;
  let bestIdx = -1;
  let bestConf = -1;
  for (let i = 0; i < solver.grid.length; i++) {
    if (solver.grid[i] !== UNKNOWN) continue;
    const conf = Math.abs(prob[i] - 0.5);
    if (conf > bestConf) {
      bestConf = conf;
      bestIdx = i;
    }
  }
  if (bestIdx < 0) return solver.isSolved();
  const r = (bestIdx / solver.w) | 0;
  const c = bestIdx % solver.w;
  const first = prob[bestIdx] > 0.5 ? FILLED : EMPTY;
  const second = first === FILLED ? EMPTY : FILLED;
  const snap = solver.snapshot();
  for (const v of [first, second]) {
    solver.restore(snap);
    solver.grid[bestIdx] = v;
    if (bpGuidedSearch(solver, prob, [r, solver.h + c])) return true;
    if (solver.work >= solver.budget) return false;
  }
  return false;
}

// Solve one puzzle with belief propagation + BP-guided DFS. Falls back to
// the BP-rounded grid (format-valid) when the guided search runs out of
// budget, so an answer is always written. `prob` (BP marginals) and
// `budget` may be supplied by the caller to avoid recomputing BP.
function solveWithBP(p: Puzzle, probIn?: Float64Array, budgetIn?: number): string {
  const prob = probIn ?? beliefProp(p, 100, 0.5);
  const solver = new Solver(p, budgetIn ?? 200000);
  if (bpGuidedSearch(solver, prob, null)) return solver.toText();
  let out = "";
  for (let r = 0; r < p.h; r++) {
    let s = "";
    for (let c = 0; c < p.w; c++) s += prob[r * p.w + c] > 0.5 ? "#" : ".";
    out += s + "\n";
  }
  return out;
}

// ---------------------------------------------------------------------------
// Lazy clause generation / CDCL (v4, restarts changed in v5)
//
// Why this exists: on the big loose puzzles BP hardens WRONG (v3 diagnosis).
// Its confident cells are wrong in the dozens-to-hundreds, so the v2
// BP-guided DFS must backtrack through many wrong confident cells and its
// search tree explodes — and it never learns from a contradiction. This
// engine keeps the exact line solver as the theory propagator but learns
// from every conflict, like a lazy-clause-generation CP solver:
//
// - Variables are the cells (filled / empty). Decisions pick the most
//   active cell (VSIDS, seeded with BP confidence) and try its phase
//   (BP preference first, then phase saving).
// - Theory propagation is the exact line solver (solveLine) run to a
//   fixpoint over a dirty-line queue. When a line is inconsistent, the
//   engine builds an explanation clause — a greedily minimized subset of
//   the line's known cells that already makes the line unsat — and learns
//   it. Future branches containing that combination are pruned by unit
//   propagation over the learned clauses (watched literals).
// - A conflict backjumps to the second-highest decision level in the
//   learned clause (conflict-driven backjumping), and restarts are
//   geometric (v4) or Luby (v5 portfolio) — see the restartMode comment.
//   No reason tracking is needed: a theory
//   conflict's explanation IS the nogood, and a learned clause that
//   becomes falsified IS its own conflict clause.
//
// Everything is deterministic: budgets are work counters (line-solver
// calls) and conflict counters, never the wall clock; no randomness.
// ---------------------------------------------------------------------------

// Literal: cell*2 + (v===FILLED ? 0 : 1). A literal is true iff the cell
// currently holds that value; its negation is lit^1.
function litOf(cell: number, v: number): number {
  return cell * 2 + (v === FILLED ? 0 : 1);
}

class LCGSolver {
  p: Puzzle;
  w: number;
  h: number;
  n: number;
  grid: Int8Array;
  level: Int16Array; // decision level per cell, -1 = unassigned
  trail: number[] = [];
  levelStart: number[] = [0]; // trail length at the start of each level
  curLevel = 0;
  trailPos: Int32Array; // position of each cell in the trail, -1 = unassigned
  // Reason of each assignment, for 1-UIP conflict analysis:
  // kind 0 = decision (no reason), 1 = theory deduction from a line,
  // 2 = unit propagation from a learned clause.
  reasonKind: Int8Array;
  reasonLine: Int16Array; // line that deduced the cell (kind 1)
  reasonClause: Int32Array; // clause index that forced the cell (kind 2)
  seen: Uint8Array; // scratch for conflict analysis (per literal)
  activity: Float64Array; // VSIDS activity per cell
  phase: Int8Array; // phase saving: last value tried per cell
  prob: Float64Array; // BP marginals (initial activity + initial phase)
  work = 0;
  budget: number;
  conflicts = 0;
  conflictBudget: number;
  decisions = 0;
  restarts = 0;
  varInc = 1;
  // Learned clauses (watched literals).
  clauses: Int32Array[] = [];
  clauseAct: number[] = [];
  alive: boolean[] = [];
  watchA: number[] = [];
  watchB: number[] = [];
  watches: number[][] = []; // per literal: clause indices watching it
  propQueue: number[] = []; // true literals, in trail order (mirrors trail)
  qhead = 0;
  // Theory propagation (dirty-line queue, persistent across calls).
  dirty: number[] = [];
  dirtyHead = 0;
  inDirty: Uint8Array;
  conflictLine = -1;
  // Scratch for solveLine.
  lineBuf: Int8Array;
  colBuf: Int8Array;
  fwdScratch: Uint8Array;
  bwdScratch: Uint8Array;
  outScratch: Int8Array;
  coverScratch: Int16Array;
  emptyScratch: Int16Array;
  // Restarts (v5): two policies. 0 = geometric (v4: 100, x1.5) — solves
  // set9-i008 (83 konflik). 2 = Luby (base 50) — solves set2-i010
  // (109 konflik). Each borderline puzzle is solved by exactly one
  // policy, so solveBig runs both as a deterministic portfolio.
  restartMode = 0;
  confSinceRestart = 0;
  restartLimit = 100;
  restartBase = 50; // conflict count of the first Luby interval
  lubyIdx = 0; // index into the Luby sequence for restartLimit updates
  // Stats (observability only).
  explainCalls = 0;
  explainWork = 0;
  asserts = 0; // conflicts whose learned clause asserted one literal
  noAsserts = 0; // conflicts whose clause had >= 2 unassigned literals
  clauseLenSum = 0;
  clauseLenMax = 0;
  failPath = ""; // which return-false path ended the run (debug)
  confLog: string[] = []; // per-conflict diagnostics (debug)
  lastTrigLit = -1; // trigger literal of the last unit-prop conflict (debug)
  lastTrigLevel = -1;
  lateLog: string[] = []; // queue entries processed at a curLevel != cell level (debug)
  decidePending = 0; // decide() calls with unprocessed queue entries (debug)

  constructor(p: Puzzle, prob: Float64Array, budget: number, conflictBudget: number, opts: { restartMode?: number } = {}) {
    this.restartMode = opts.restartMode ?? 0;
    if (this.restartMode === 2) this.restartLimit = this.restartBase;
    this.p = p;
    this.w = p.w;
    this.h = p.h;
    this.n = p.w * p.h;
    this.grid = new Int8Array(this.n);
    this.level = new Int16Array(this.n).fill(-1);
    this.trailPos = new Int32Array(this.n).fill(-1);
    this.reasonKind = new Int8Array(this.n);
    this.reasonLine = new Int16Array(this.n).fill(-1);
    this.reasonClause = new Int32Array(this.n).fill(-1);
    this.seen = new Uint8Array(2 * this.n);
    this.prob = prob;
    this.budget = budget;
    this.conflictBudget = conflictBudget;
    this.activity = new Float64Array(this.n);
    this.phase = new Int8Array(this.n);
    for (let i = 0; i < this.n; i++) {
      this.activity[i] = Math.abs(prob[i] - 0.5);
      this.phase[i] = prob[i] > 0.5 ? FILLED : EMPTY;
    }
    this.watches = [];
    for (let i = 0; i < 2 * this.n; i++) this.watches.push([]);
    this.inDirty = new Uint8Array(this.h + this.w);
    this.lineBuf = new Int8Array(Math.max(p.w, p.h));
    this.colBuf = new Int8Array(Math.max(p.w, p.h));
    let maxClues = 0;
    for (const r of p.rows) maxClues = Math.max(maxClues, r.length);
    for (const c of p.cols) maxClues = Math.max(maxClues, c.length);
    const scratchSize = (Math.max(p.w, p.h) + 1) * (maxClues + 1);
    this.fwdScratch = new Uint8Array(scratchSize);
    this.bwdScratch = new Uint8Array(scratchSize);
    this.outScratch = new Int8Array(Math.max(p.w, p.h));
    this.coverScratch = new Int16Array(Math.max(p.w, p.h) + 1);
    this.emptyScratch = new Int16Array(Math.max(p.w, p.h) + 1);
    for (let li = 0; li < this.h + this.w; li++) this.pushDirty(li);
  }

  litTrue(lit: number): boolean {
    return this.grid[lit >> 1] === ((lit & 1) === 0 ? FILLED : EMPTY);
  }

  litFalse(lit: number): boolean {
    const v = this.grid[lit >> 1];
    return v !== UNKNOWN && v !== ((lit & 1) === 0 ? FILLED : EMPTY);
  }

  litUnassigned(lit: number): boolean {
    return this.grid[lit >> 1] === UNKNOWN;
  }

  pushDirty(li: number): void {
    if (!this.inDirty[li]) {
      this.inDirty[li] = 1;
      this.dirty.push(li);
    }
  }

  // Assign a cell (decision or unit propagation): both its lines may gain
  // deductions, so both go dirty. `rk`/`rc` record the reason for 1-UIP
  // analysis (0 = decision, 2 = unit propagation from clause rc).
  assign(cell: number, value: number, rk = 0, rc = -1): void {
    this.grid[cell] = value;
    this.level[cell] = this.curLevel;
    this.trailPos[cell] = this.trail.length;
    this.reasonKind[cell] = rk;
    this.reasonClause[cell] = rc;
    this.reasonLine[cell] = -1;
    this.trail.push(cell);
    this.phase[cell] = value;
    this.propQueue.push(litOf(cell, value));
    this.pushDirty((cell / this.w) | 0);
    this.pushDirty(this.h + (cell % this.w));
  }

  // Assign a theory deduction: it was derived from one line, and adding it
  // cannot eliminate any placement of that line (it holds in all of them),
  // so only the perpendicular line can gain deductions. The reason is the
  // deducing line; its cells assigned before this deduction (by trail
  // position) are exactly the reason's literals.
  assignDed(cell: number, value: number, perpLine: number, line: number): void {
    this.grid[cell] = value;
    this.level[cell] = this.curLevel;
    this.trailPos[cell] = this.trail.length;
    this.reasonKind[cell] = 1;
    this.reasonLine[cell] = line;
    this.reasonClause[cell] = -1;
    this.trail.push(cell);
    this.phase[cell] = value;
    this.propQueue.push(litOf(cell, value));
    this.pushDirty(perpLine);
  }

  undoToLevel(target: number): void {
    if (target >= this.curLevel) return;
    const keep =
      target + 1 < this.levelStart.length
        ? this.levelStart[target + 1]
        : this.trail.length;
    while (this.trail.length > keep) {
      const cell = this.trail.pop() as number;
      this.grid[cell] = UNKNOWN;
      this.level[cell] = -1;
      this.trailPos[cell] = -1;
      this.pushDirty((cell / this.w) | 0);
      this.pushDirty(this.h + (cell % this.w));
    }
    if (this.propQueue.length > keep) this.propQueue.length = keep;
    if (this.qhead > keep) this.qhead = keep;
    this.curLevel = target;
    this.levelStart.length = target + 1;
  }

  isSolved(): boolean {
    for (let i = 0; i < this.n; i++) if (this.grid[i] === UNKNOWN) return false;
    return true;
  }

  toText(): string {
    const lines: string[] = [];
    for (let r = 0; r < this.h; r++) {
      let s = "";
      for (let c = 0; c < this.w; c++) {
        s += this.grid[r * this.w + c] === FILLED ? "#" : ".";
      }
      lines.push(s);
    }
    return lines.join("\n") + "\n";
  }

  // Unit propagation over the learned clauses (watched literals).
  // Returns the index of a falsified clause, or -1 when nothing conflicts.
  unitPropagate(): number {
    while (this.qhead < this.propQueue.length) {
      const trueLit = this.propQueue[this.qhead++];
      const cellLv = this.level[trueLit >> 1];
      if (cellLv !== this.curLevel && this.lateLog.length < 20) {
        this.lateLog.push(`cell=${trueLit >> 1} cellLv=${cellLv} cur=${this.curLevel} qhead=${this.qhead - 1} qlen=${this.propQueue.length} trail=${this.trail.length}`);
      }
      const falseLit = trueLit ^ 1;
      const list = this.watches[falseLit];
      let i = 0;
      while (i < list.length) {
        const ci = list[i];
        if (!this.alive[ci]) {
          list[i] = list[list.length - 1];
          list.pop();
          continue;
        }
        const cl = this.clauses[ci];
        let other: number;
        if (this.watchA[ci] === falseLit) other = this.watchB[ci];
        else if (this.watchB[ci] === falseLit) other = this.watchA[ci];
        else {
          i++;
          continue;
        }
        if (this.litTrue(other)) {
          i++;
          continue;
        }
        let nw = -1;
        for (let k = 0; k < cl.length; k++) {
          const l = cl[k];
          if (l === falseLit || l === other) continue;
          if (!this.litFalse(l)) {
            nw = l;
            break;
          }
        }
        if (nw >= 0) {
          if (this.watchA[ci] === falseLit) this.watchA[ci] = nw;
          else this.watchB[ci] = nw;
          this.watches[nw].push(ci);
          list[i] = list[list.length - 1];
          list.pop();
          continue;
        }
        if (this.litUnassigned(other)) {
          this.assign(other >> 1, (other & 1) === 0 ? FILLED : EMPTY, 2, ci);
          i++;
        } else {
          this.lastTrigLit = falseLit;
          this.lastTrigLevel = this.level[falseLit >> 1];
          return ci;
        }
      }
    }
    return -1;
  }

  // Theory propagation: exact line solving to a fixpoint over the dirty
  // queue. Returns false on contradiction (this.conflictLine is set).
  theoryPropagate(): boolean {
    while (this.dirtyHead < this.dirty.length) {
      if (this.work >= this.budget) return true;
      const li = this.dirty[this.dirtyHead++];
      this.inDirty[li] = 0;
      const isRow = li < this.h;
      const n = isRow ? this.w : this.h;
      const clues = isRow ? this.p.rows[li] : this.p.cols[li - this.h];
      const known = isRow ? this.lineBuf : this.colBuf;
      if (isRow) {
        const base = li * this.w;
        for (let i = 0; i < n; i++) known[i] = this.grid[base + i];
      } else {
        const c = li - this.h;
        for (let i = 0; i < n; i++) known[i] = this.grid[i * this.w + c];
      }
      this.work++;
      const ded = solveLine(
        clues,
        known,
        n,
        this.fwdScratch,
        this.bwdScratch,
        this.outScratch,
        this.coverScratch,
        this.emptyScratch,
      );
      if (ded === null) {
        this.conflictLine = li;
        return false;
      }
      for (let i = 0; i < n; i++) {
        if (ded[i] === UNKNOWN) continue;
        const cell = isRow ? li * this.w + i : i * this.w + (li - this.h);
        if (this.grid[cell] === UNKNOWN) {
          this.assignDed(cell, ded[i], isRow ? this.h + i : i, li);
        }
      }
    }
    this.dirty.length = 0;
    this.dirtyHead = 0;
    return true;
  }

  // Build the explanation clause for a contradiction in `line`: the
  // disjunction of the negations of a greedily minimized subset of the
  // line's known cells that already makes the line unsat. Removing cells
  // in decreasing decision-level order keeps the clause's high levels low.
  explain(line: number): Int32Array {
    this.explainCalls++;
    const isRow = line < this.h;
    const n = isRow ? this.w : this.h;
    const clues = isRow ? this.p.rows[line] : this.p.cols[line - this.h];
    const cells: number[] = [];
    const vals: number[] = [];
    const pos: number[] = [];
    for (let i = 0; i < n; i++) {
      const cell = isRow ? line * this.w + i : i * this.w + (line - this.h);
      const v = this.grid[cell];
      if (v !== UNKNOWN) {
        cells.push(cell);
        vals.push(v);
        pos.push(i);
      }
    }
    const order = cells
      .map((_, k) => k)
      .sort((a, b) => this.level[cells[b]] - this.level[cells[a]] || cells[a] - cells[b]);
    const scratch = new Int8Array(n);
    for (let k = 0; k < cells.length; k++) scratch[pos[k]] = vals[k];
    const kept = new Uint8Array(cells.length).fill(1);
    let keptCount = cells.length;
    for (const k of order) {
      if (keptCount <= 8) break;
      scratch[pos[k]] = UNKNOWN;
      this.work++;
      this.explainWork++;
      const r = solveLine(
        clues,
        scratch,
        n,
        this.fwdScratch,
        this.bwdScratch,
        this.outScratch,
        this.coverScratch,
        this.emptyScratch,
      );
      if (r === null) {
        kept[k] = 0;
        keptCount--;
      } else {
        scratch[pos[k]] = vals[k];
      }
      if (this.work >= this.budget) break;
    }
    const lits: number[] = [];
    for (let k = 0; k < cells.length; k++) {
      if (kept[k]) lits.push(cells[k] * 2 + (vals[k] === FILLED ? 1 : 0));
    }
    return Int32Array.from(lits);
  }

  addClause(lits: Int32Array): number {
    const ci = this.clauses.length;
    this.clauses.push(lits);
    this.clauseAct.push(1);
    this.alive.push(true);
    // Watches are fixed up by the caller after the backjump (they depend
    // on which literals are unassigned then); start with the first two.
    this.watchA.push(lits.length > 0 ? lits[0] : -1);
    this.watchB.push(lits.length > 1 ? lits[1] : lits.length > 0 ? lits[0] : -1);
    if (lits.length > 0) this.watches[lits[0]].push(ci);
    if (lits.length > 1 && lits[1] !== lits[0]) this.watches[lits[1]].push(ci);
    return ci;
  }

  // Remove a clause from the watch lists of its two watched literals.
  unwatch(ci: number): void {
    for (const w of [this.watchA[ci], this.watchB[ci]]) {
      if (w < 0) continue;
      const list = this.watches[w];
      const idx = list.indexOf(ci);
      if (idx >= 0) {
        list[idx] = list[list.length - 1];
        list.pop();
      }
    }
  }

  // Fix a clause's watches after a backjump: watch unassigned literals
  // when there are any (a unit clause must watch its unassigned literal,
  // or a later falsifying assignment would be missed).
  fixWatches(ci: number): void {
    const cl = this.clauses[ci];
    this.unwatch(ci);
    const un: number[] = [];
    for (let k = 0; k < cl.length; k++) {
      if (this.litUnassigned(cl[k])) un.push(cl[k]);
    }
    let a: number;
    let b: number;
    if (un.length >= 2) {
      a = un[0];
      b = un[1];
    } else if (un.length === 1) {
      a = un[0];
      b = cl[0] === un[0] ? (cl.length > 1 ? cl[1] : un[0]) : cl[0];
    } else {
      a = cl[0];
      b = cl.length > 1 ? cl[1] : cl[0];
    }
    this.watchA[ci] = a;
    this.watchB[ci] = b;
    this.watches[a].push(ci);
    if (b !== a) this.watches[b].push(ci);
  }

  // Delete the least-active learned clauses when the database grows too
  // large (keeps binary clauses, which are the most constraining).
  pruneClauses(): void {
    let aliveCount = 0;
    for (let i = 0; i < this.alive.length; i++) if (this.alive[i]) aliveCount++;
    if (aliveCount <= 30000) return;
    const cand: number[] = [];
    for (let i = 0; i < this.alive.length; i++) {
      if (this.alive[i] && this.clauses[i].length > 2) cand.push(i);
    }
    cand.sort((a, b) => this.clauseAct[a] - this.clauseAct[b]);
    const drop = Math.floor(cand.length / 2);
    for (let k = 0; k < drop; k++) {
      const ci = cand[k];
      this.alive[ci] = false;
      this.unwatch(ci);
    }
  }

  bumpActivity(cell: number): void {
    this.activity[cell] += this.varInc;
    if (this.activity[cell] > 1e100) {
      for (let i = 0; i < this.n; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
  }

  // The reason clause of an assignment, as a list of literals. It always
  // contains the assignment's own (true) literal; every other literal is
  // false under the current trail, and was assigned strictly before the
  // cell itself (by trail position), which is what makes 1-UIP analysis
  // terminate. Returns null for a decision (no reason).
  getReasonClause(cell: number): number[] | null {
    const kind = this.reasonKind[cell];
    if (kind === 0) return null;
    if (kind === 2) {
      const cl = this.clauses[this.reasonClause[cell]];
      const out: number[] = [];
      for (let k = 0; k < cl.length; k++) out.push(cl[k]);
      return out;
    }
    // Theory deduction: the reason is the deducing line's cells assigned
    // before this cell (by trail position), negated, plus the cell itself.
    const line = this.reasonLine[cell];
    const myPos = this.trailPos[cell];
    const isRow = line < this.h;
    const n = isRow ? this.w : this.h;
    const out: number[] = [];
    for (let i = 0; i < n; i++) {
      const c = isRow ? line * this.w + i : i * this.w + (line - this.h);
      if (c === cell) continue;
      const tp = this.trailPos[c];
      if (tp >= 0 && tp < myPos) {
        out.push(c * 2 + (this.grid[c] === FILLED ? 1 : 0));
      }
    }
    out.push(litOf(cell, this.grid[cell]));
    return out;
  }

  // 1-UIP conflict analysis (MiniSat-style). Starts from a falsified
  // conflict clause and resolves away current-level literals, always the
  // most recently assigned one, until exactly one current-level literal
  // remains (the unique implication point). Returns the learned clause and
  // the backjump level (max level among the other literals, 0 if none).
  // The learned clause is guaranteed to assert its UIP literal after the
  // backjump — unlike the pre-analysis version, which asserted nothing.
  analyze(conflictLits: Int32Array): { clause: Int32Array; bj: number } {
    const learnt: number[] = [];
    let count = 0;
    for (let k = 0; k < conflictLits.length; k++) {
      const l = conflictLits[k];
      if (!this.seen[l]) {
        this.seen[l] = 1;
        learnt.push(l);
        if (this.level[l >> 1] === this.curLevel) count++;
      }
    }
    let index = this.trail.length - 1;
    while (count > 1) {
      // Most recently assigned current-level literal in the clause.
      let cell = -1;
      while (index >= 0) {
        const c = this.trail[index--];
        if (this.level[c] !== this.curLevel) continue;
        const fl = c * 2 + (this.grid[c] === FILLED ? 1 : 0);
        if (this.seen[fl]) {
          cell = c;
          break;
        }
      }
      if (cell < 0) break; // cannot happen while count > 1
      const fl = cell * 2 + (this.grid[cell] === FILLED ? 1 : 0);
      this.seen[fl] = 0;
      const at = learnt.indexOf(fl);
      if (at >= 0) {
        learnt[at] = learnt[learnt.length - 1];
        learnt.pop();
      }
      count--;
      const reason = this.getReasonClause(cell);
      if (reason === null) break; // decision: cannot resolve further
      const ownLit = litOf(cell, this.grid[cell]);
      for (const rl of reason) {
        if (rl === ownLit) continue;
        if (!this.seen[rl]) {
          this.seen[rl] = 1;
          learnt.push(rl);
          if (this.level[rl >> 1] === this.curLevel) count++;
        }
      }
    }
    let bj = 0;
    for (const l of learnt) {
      const lv = this.level[l >> 1];
      if (lv !== this.curLevel && lv > bj) bj = lv;
    }
    for (const l of learnt) this.seen[l] = 0;
    return { clause: Int32Array.from(learnt), bj };
  }

  // Luby sequence (1-based): 1,1,2,1,1,2,4,1,1,2,1,1,2,4,8,...
  lubyVal(i: number): number {
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return this.lubyVal(i - ((1 << (k - 1)) - 1));
  }

  // Handle a conflict clause (a falsified learned clause or a theory
  // explanation). Returns false when the puzzle is proven UNSAT.
  handleConflict(lits: Int32Array): boolean {
    this.conflicts++;
    this.confSinceRestart++;
    this.clauseLenSum += lits.length;
    if (lits.length > this.clauseLenMax) this.clauseLenMax = lits.length;
    for (let k = 0; k < lits.length; k++) this.bumpActivity(lits[k] >> 1);
    this.varInc /= 0.95;
    if (lits.length === 0) {
      this.failPath = "empty-conflict";
      return false;
    }
    if (this.curLevel === 0) {
      this.failPath = "conflict-at-level-0";
      return false;
    }
    const { clause, bj } = this.analyze(lits);
    if (clause.length === 0) {
      this.failPath = "empty-learnt";
      return false;
    }
    // Diagnostic: how many learnt literals are at the current level?
    let curCount = 0;
    for (let k = 0; k < clause.length; k++) {
      if (this.level[clause[k] >> 1] === this.curLevel) curCount++;
    }
    this.confLog.push(
      `c#${this.conflicts} in=${lits.length} learnt=${clause.length} cur=${this.curLevel} bj=${bj} curLits=${curCount}`,
    );
    if (clause.length === 1) {
      this.undoToLevel(0);
      const l = clause[0];
      if (this.litUnassigned(l)) {
        this.assign(l >> 1, (l & 1) === 0 ? FILLED : EMPTY);
        return true;
      }
      if (!this.litTrue(l)) this.failPath = "unit-clause-false-at-0";
      return this.litTrue(l);
    }
    const ci = this.addClause(clause);
    this.undoToLevel(bj);
    if (this.confSinceRestart >= this.restartLimit) {
      this.undoToLevel(0);
      this.confSinceRestart = 0;
      if (this.restartMode === 2) {
        // Luby restarts (x50): 50,50,100,50,50,100,200,... Frequent
        // restarts re-decide from scratch with learned clauses + updated
        // VSIDS, escaping the bad early (BP-guided) decisions that the
        // geometric schedule never escapes — this cracks set2-i010.
        this.lubyIdx++;
        this.restartLimit = this.restartBase * this.lubyVal(this.lubyIdx);
      } else {
        this.restartLimit = Math.floor(this.restartLimit * 1.5) + 1;
      }
      this.restarts++;
    }
    this.fixWatches(ci);
    this.pruneClauses();
    // The 1-UIP clause has exactly one unassigned literal now: assert it.
    let unassigned = -1;
    let unCount = 0;
    for (let k = 0; k < clause.length; k++) {
      if (this.litUnassigned(clause[k])) {
        unassigned = clause[k];
        unCount++;
      }
    }
    if (unCount === 1) {
      this.asserts++;
      this.assign(unassigned >> 1, (unassigned & 1) === 0 ? FILLED : EMPTY, 2, ci);
    } else if (unCount === 0) {
      this.failPath = "learnt-still-falsified";
      return false;
    } else {
      this.noAsserts++;
    }
    return true;
  }

  decide(): boolean {
    let best = -1;
    let bestAct = -1;
    let bestConf = -1;
    for (let i = 0; i < this.n; i++) {
      if (this.grid[i] !== UNKNOWN) continue;
      const a = this.activity[i];
      const conf = Math.abs(this.prob[i] - 0.5);
      if (a > bestAct || (a === bestAct && conf > bestConf)) {
        bestAct = a;
        bestConf = conf;
        best = i;
      }
    }
    if (best < 0) return false;
    this.decisions++;
    this.curLevel++;
    this.levelStart[this.curLevel] = this.trail.length;
    this.assign(best, this.phase[best]);
    return true;
  }

  run(): boolean {
    if (!this.theoryPropagate()) {
      if (!this.handleConflict(this.explain(this.conflictLine))) return false;
    }
    for (;;) {
      const c = this.unitPropagate();
      if (c >= 0) {
        this.clauseAct[c] += 1;
        if (!this.handleConflict(this.clauses[c])) return false;
        continue;
      }
      // Theory deductions enqueue unit-prop work; they must be drained
      // by unitPropagate BEFORE any decision, otherwise a conflict is
      // detected one level late and 1-UIP learns a non-asserting clause.
      const before = this.trail.length;
      if (!this.theoryPropagate()) {
        if (!this.handleConflict(this.explain(this.conflictLine))) return false;
        continue;
      }
      if (this.trail.length > before) continue;
      if (this.work >= this.budget || this.conflicts >= this.conflictBudget) {
        return this.isSolved();
      }
      if (this.isSolved()) return true;
      if (this.qhead < this.propQueue.length) this.decidePending++;
      if (!this.decide()) return this.isSolved();
    }
  }
}

// Solve one big puzzle with the LCG/CDCL engine; falls back to the v2
// BP-guided DFS when the engine runs out of budget, so an answer is
// always written.
function solveBig(p: Puzzle): string {
  const prob = beliefProp(p, 60, 0.5);
  // v5: deterministic portfolio of two CDCL restart policies, 30k work
  // each. The two borderline puzzles are each solved by exactly one
  // policy and fail under the other: geometric (v4) solves set9-i008
  // (83 konflik, 11.669 work), Luby-50 solves set2-i010 (109 konflik,
  // 23.636 work). Running both keeps both wins; the six stubborn puzzles
  // fail under both even at 2M work, so 30k per pass is enough and the
  // extra pass only costs ~1,5 dtk per stubborn puzzle. A single policy
  // (either one) scores 92/100 — the portfolio is what makes v5 better
  // than v4.
  const geom = new LCGSolver(p, prob, 30000, 100000);
  if (geom.run()) return geom.toText();
  const luby = new LCGSolver(p, prob, 30000, 100000, { restartMode: 2 });
  if (luby.run()) return luby.toText();
  // Fallback must be byte-identical to v2's path (BP(100), budget 200k):
  // passing the LCG's BP(60) marginals or a smaller budget flips
  // borderline puzzles from solved to unsolved (set2-i009, set4-i010,
  // set6-i007 all regressed until this was fixed).
  return solveWithBP(p);
}

// Solve one puzzle: the exact v1 solver for small puzzles (it cracks them
// fast), the LCG/CDCL engine (v4, two-policy portfolio in v5) for the
// loose 60-70 puzzles, with the v2 BP-guided DFS as fallback when the
// engine runs out of budget.
function solvePuzzle(p: Puzzle): string {
  if (p.w * p.h <= 2500) {
    const solver = new Solver(p, budgetFor(p.w, p.h));
    if (solver.solve()) return solver.toText();
    return solveWithBP(p);
  }
  return solveBig(p);
}

// ---------------------------------------------------------------------------
// Driver: /input/<id>/puzzle.txt -> /output/<id>/solution.txt
// ---------------------------------------------------------------------------

function budgetFor(w: number, h: number): number {
  const cells = w * h;
  if (cells <= 900) return 60000;
  if (cells <= 2500) return 250000;
  // 60-70 puzzles resist every method tried (min line placement count
  // >= 5000; even 6M work does not solve i007), so a bigger budget only
  // burns wall time without solving them — cap them hard and keep the
  // total far under the 60 s limit.
  return 100000;
}

function main(): void {
  const inputDir = "/input";
  const outputDir = "/output";
  const ids = fs
    .readdirSync(inputDir)
    .filter((d) => {
      try {
        return fs.statSync(path.join(inputDir, d)).isDirectory();
      } catch {
        return false;
      }
    })
    .sort();
  // Smallest puzzles first: they solve cheaply and leave the budget for the big ones.
  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    const text = fs.readFileSync(path.join(inputDir, id, "puzzle.txt"), "utf8");
    puzzles.push(parsePuzzle(id, text));
  }
  puzzles.sort((a, b) => a.w * a.h - b.w * b.h || (a.id < b.id ? -1 : 1));
  for (const p of puzzles) {
    const outDir = path.join(outputDir, p.id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, "solution.txt"), solvePuzzle(p), "utf8");
  }
}

export { Solver, LCGSolver, parsePuzzle, solveLine, countPlacements, enumPlacements, beliefProp, bpGuidedSearch, solvePuzzle, solveBig, solveWithBP };

if (
  process.argv[1] &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  main();
}
