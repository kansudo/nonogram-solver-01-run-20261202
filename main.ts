// Nonogram solver: exact line DP, loopy belief propagation, decimation, repair.
//
// Why this combination: on the practice set, exact line solving alone leaves
// ~91% of a big grid's cells undecided, while loopy BP over the row/column
// clue factors converges to near-certain marginals for ~99% of cells. So BP
// proposes which cells to fix, every proposed fix is vetted by an exact
// forward DP on its row and column, and an exact cascade runs after each
// batch. A fix that later exposes a contradiction is repaired by flipping or
// unfixing a cell of the line that exposes it. A puzzle that exhausts its
// work budget still gets a valid-format answer ('.' for undecided cells), so
// the entry always passes the format gate.
//
// Deterministic by construction: no clock, no randomness, no environment
// reads except MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR. Work is budgeted by
// counting DP calls, never by wall time, so repeated runs write identical
// bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget, counted in line-DP calls. Calibrated locally: the whole
// practice set costs ~200k calls in ~15 s on one CPU; the caps keep a run
// near ~25 s worst case, inside the 60 s wall with room for a slower grader.
const GLOBAL_CAP = 320000;
const ROUND_LIMIT = 120;
const REPAIR_LIMIT = 20;

const UNSET = -1;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const ls = text.trim().split('\n');
  const [w, h] = ls[0]!.trim().split(/\s+/).map(Number);
  const parse = (s: string): number[] => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows = ls.slice(1, 1 + h!).map(parse);
  const cols = ls.slice(1 + h!, 1 + h! + w!).map(parse);
  return { w: w!, h: h!, rows, cols };
}

// ---- Clue automaton --------------------------------------------------------
// A state is (blocksDone, runLen): runLen 0 means "in a gap between blocks".
// From a gap, empty stays and filled starts the next block; from a run,
// filled extends it while it is short and empty closes it once complete.
interface Auto {
  next: Int16Array; // [state * 2 + value] -> next state, or -1
  start: number;
  ends: number[];
  n: number;
}

function makeAuto(clue: number[]): Auto {
  const k = clue.length;
  const ids = new Map<string, number>();
  const states: Array<[number, number]> = [];
  const id = (b: number, r: number): number => {
    const key = b + ':' + r;
    let v = ids.get(key);
    if (v === undefined) {
      v = states.length;
      ids.set(key, v);
      states.push([b, r]);
    }
    return v;
  };
  id(0, 0);
  for (let j = 0; j < k; j++) for (let r = 1; r <= clue[j]!; r++) id(j, r);
  for (let j = 1; j <= k; j++) id(j, 0);
  const n = states.length;
  const next = new Int16Array(n * 2).fill(-1);
  for (let s = 0; s < n; s++) {
    const [b, r] = states[s]!;
    if (r === 0) {
      next[s * 2] = s;
      next[s * 2 + 1] = b < k ? id(b, 1) : -1;
    } else if (r < clue[b]!) {
      next[s * 2 + 1] = id(b, r + 1);
    } else {
      next[s * 2] = id(b + 1, 0);
    }
  }
  const ends = [id(k, 0)];
  if (k > 0) ends.push(id(k - 1, clue[k - 1]!));
  return { next, start: id(0, 0), ends, n };
}

// ---- Forward-backward DP over one line -------------------------------------
// wEmpty[i] / wFill[i] are the per-cell weights (1/0 for a fixed cell, the
// incoming message from the other direction for an open one). share0[i] and
// share1[i] come out as the factor-to-variable message: the share of valid
// arrangements with cell i empty / filled, excluding cell i's own weight.
// Returns false when no valid arrangement exists.
interface LineCtx {
  auto: Auto;
  len: number;
  fwd: Float64Array;
  bwd: Float64Array;
  share0: Float64Array;
  share1: Float64Array;
}

function newLineCtx(auto: Auto, len: number): LineCtx {
  return {
    auto,
    len,
    fwd: new Float64Array((len + 1) * auto.n),
    bwd: new Float64Array((len + 1) * auto.n),
    share0: new Float64Array(len),
    share1: new Float64Array(len),
  };
}

function forwardBackward(ctx: LineCtx, wEmpty: ArrayLike<number>, wFill: ArrayLike<number>): boolean {
  const { auto, len, fwd, bwd, share0, share1 } = ctx;
  const { next, start, ends, n } = auto;
  fwd.fill(0);
  fwd[start] = 1;
  for (let i = 0; i < len; i++) {
    for (let s = 0; s < n; s++) {
      const a = fwd[i * n + s];
      if (a === 0) continue;
      const e = next[s * 2];
      const f = next[s * 2 + 1];
      if (e >= 0) fwd[(i + 1) * n + e] += a * wEmpty[i]!;
      if (f >= 0) fwd[(i + 1) * n + f] += a * wFill[i]!;
    }
    let tot = 0;
    for (let s = 0; s < n; s++) tot += fwd[(i + 1) * n + s];
    if (tot <= 0) return false;
    const inv = 1 / tot;
    for (let s = 0; s < n; s++) fwd[(i + 1) * n + s] *= inv;
  }
  bwd.fill(0);
  for (const s of ends) bwd[len * n + s] = 1;
  for (let i = len - 1; i >= 0; i--) {
    for (let s = 0; s < n; s++) {
      const e = next[s * 2];
      const f = next[s * 2 + 1];
      let tot = 0;
      if (e >= 0) tot += wEmpty[i]! * bwd[(i + 1) * n + e];
      if (f >= 0) tot += wFill[i]! * bwd[(i + 1) * n + f];
      bwd[i * n + s] = tot;
    }
    let tot = 0;
    for (let s = 0; s < n; s++) tot += bwd[i * n + s];
    if (tot > 0) {
      const inv = 1 / tot;
      for (let s = 0; s < n; s++) bwd[i * n + s] *= inv;
    }
  }
  for (let i = 0; i < len; i++) {
    let z0 = 0;
    let z1 = 0;
    for (let s = 0; s < n; s++) {
      const a = fwd[i * n + s];
      if (a === 0) continue;
      const e = next[s * 2];
      const f = next[s * 2 + 1];
      if (e >= 0) z0 += a * bwd[(i + 1) * n + e];
      if (f >= 0) z1 += a * bwd[(i + 1) * n + f];
    }
    const tot = z0 + z1;
    if (tot > 0) {
      share0[i] = z0 / tot;
      share1[i] = z1 / tot;
    } else {
      share0[i] = 0.5;
      share1[i] = 0.5;
    }
  }
  return true;
}

// Forward-only feasibility of a line under hard values (UNSET = open).
// trialAt/trialVal override one cell (-1 = no override). buf holds 2 * n.
function lineOk(
  auto: Auto,
  len: number,
  vals: ArrayLike<number>,
  trialAt: number,
  trialVal: number,
  buf: Float64Array,
): boolean {
  const { next, start, ends, n } = auto;
  let cur = buf.subarray(0, n);
  let nxt = buf.subarray(n, 2 * n);
  cur.fill(0);
  cur[start] = 1;
  for (let i = 0; i < len; i++) {
    nxt.fill(0);
    const v = i === trialAt ? trialVal : vals[i]!;
    for (let s = 0; s < n; s++) {
      const a = cur[s];
      if (a === 0) continue;
      if (v === UNSET || v === 0) {
        const e = next[s * 2];
        if (e >= 0) nxt[e] += a;
      }
      if (v === UNSET || v === 1) {
        const f = next[s * 2 + 1];
        if (f >= 0) nxt[f] += a;
      }
    }
    let tot = 0;
    for (let s = 0; s < n; s++) tot += nxt[s];
    if (tot <= 0) return false;
    const t = cur;
    cur = nxt;
    nxt = t;
  }
  for (const s of ends) if (cur[s] > 0) return true;
  return false;
}

// ---- One puzzle -------------------------------------------------------------
type LineRef = ['row', number] | ['col', number];

class Solver {
  p: Puzzle;
  w: number;
  h: number;
  cell: Int8Array; // UNSET unknown, 0 empty, 1 filled
  cert: Float64Array; // certainty when fixed; 2 = forced before any belief
  rowAuto: Auto[];
  colAuto: Auto[];
  rowCtx: LineCtx[];
  colCtx: LineCtx[];
  rowBuf: Float64Array[];
  colBuf: Float64Array[];
  // Messages: rowMsg[y][x] is the row factor's message about cell (x, y),
  // colMsg[x][y] the column factor's. [0] = empty share, [1] = filled share.
  rowMsg0: Float64Array[];
  rowMsg1: Float64Array[];
  colMsg0: Float64Array[];
  colMsg1: Float64Array[];
  spent = 0; // work units on this puzzle (1 = one full line DP)
  limit = 70000;
  exhausted = false;
  total: { work: number };

  constructor(p: Puzzle, total: { work: number }) {
    this.p = p;
    this.w = p.w;
    this.h = p.h;
    this.total = total;
    const cells = p.w * p.h;
    this.cell = new Int8Array(cells).fill(UNSET);
    this.cert = new Float64Array(cells);
    this.limit = cells < 1000 ? 8000 : cells < 2500 ? 25000 : 70000;
    this.rowAuto = p.rows.map(makeAuto);
    this.colAuto = p.cols.map(makeAuto);
    this.rowCtx = this.rowAuto.map((a) => newLineCtx(a, p.w));
    this.colCtx = this.colAuto.map((a) => newLineCtx(a, p.h));
    this.rowBuf = this.rowAuto.map((a) => new Float64Array(2 * a.n));
    this.colBuf = this.colAuto.map((a) => new Float64Array(2 * a.n));
    this.rowMsg0 = Array.from({ length: p.h }, () => new Float64Array(p.w).fill(0.5));
    this.rowMsg1 = Array.from({ length: p.h }, () => new Float64Array(p.w).fill(0.5));
    this.colMsg0 = Array.from({ length: p.w }, () => new Float64Array(p.h).fill(0.5));
    this.colMsg1 = Array.from({ length: p.w }, () => new Float64Array(p.h).fill(0.5));
  }

  charge(n: number): boolean {
    this.spent += n;
    this.total.work += n;
    if (this.total.work >= GLOBAL_CAP || this.spent >= this.limit) {
      this.exhausted = true;
      return false;
    }
    return true;
  }

  // A full line DP costs 1 unit; a forward-only feasibility check ~0.3.
  runDP(ctx: LineCtx, w0: ArrayLike<number>, w1: ArrayLike<number>): boolean {
    if (!this.charge(1)) return false;
    return forwardBackward(ctx, w0, w1);
  }

  check(
    auto: Auto,
    len: number,
    vals: ArrayLike<number>,
    at: number,
    val: number,
    buf: Float64Array,
  ): boolean {
    this.charge(0.3);
    return lineOk(auto, len, vals, at, val, buf);
  }

  rowCells(y: number): Int8Array {
    const v = new Int8Array(this.w);
    for (let x = 0; x < this.w; x++) v[x] = this.cell[y * this.w + x]!;
    return v;
  }

  colCells(x: number): Int8Array {
    const v = new Int8Array(this.h);
    for (let y = 0; y < this.h; y++) v[y] = this.cell[y * this.w + x]!;
    return v;
  }

  // Exact line solving to a fixed point. A cell is forced when one share is
  // zero (share0 == 0 -> filled, share1 == 0 -> empty). A fully fixed line
  // is still DP-checked: a full line breaking its clue is a contradiction
  // with that line as the culprit (the kit's lineSolve skips full lines —
  // that bug is not copied here).
  exact(): { status: string; bad: LineRef | null } {
    const { w, h } = this;
    const dirtyRow = new Uint8Array(h).fill(1);
    const dirtyCol = new Uint8Array(w).fill(1);
    const w0 = new Float64Array(Math.max(w, h));
    const w1 = new Float64Array(Math.max(w, h));
    for (;;) {
      let moved = false;
      for (let y = 0; y < h; y++) {
        if (!dirtyRow[y]) continue;
        dirtyRow[y] = 0;
        let open = 0;
        for (let x = 0; x < w; x++) {
          const f = this.cell[y * w + x]!;
          if (f === UNSET) open++;
          w0[x] = f === 0 ? 1 : f === 1 ? 0 : 0.5;
          w1[x] = f === 1 ? 1 : f === 0 ? 0 : 0.5;
        }
        if (!this.runDP(this.rowCtx[y]!, w0.subarray(0, w), w1.subarray(0, w))) {
          return { status: this.exhausted ? 'budget' : 'contradiction', bad: ['row', y] };
        }
        if (open === 0) continue;
        for (let x = 0; x < w; x++) {
          if (this.cell[y * w + x] !== UNSET) continue;
          if (this.rowCtx[y]!.share0[x] === 0) {
            this.cell[y * w + x] = 1;
            this.cert[y * w + x] = 1;
            dirtyCol[x] = 1;
            moved = true;
          } else if (this.rowCtx[y]!.share1[x] === 0) {
            this.cell[y * w + x] = 0;
            this.cert[y * w + x] = 1;
            dirtyCol[x] = 1;
            moved = true;
          }
        }
      }
      for (let x = 0; x < w; x++) {
        if (!dirtyCol[x]) continue;
        dirtyCol[x] = 0;
        let open = 0;
        for (let y = 0; y < h; y++) {
          const f = this.cell[y * w + x]!;
          if (f === UNSET) open++;
          w0[y] = f === 0 ? 1 : f === 1 ? 0 : 0.5;
          w1[y] = f === 1 ? 1 : f === 0 ? 0 : 0.5;
        }
        if (!this.runDP(this.colCtx[x]!, w0.subarray(0, h), w1.subarray(0, h))) {
          return { status: this.exhausted ? 'budget' : 'contradiction', bad: ['col', x] };
        }
        if (open === 0) continue;
        for (let y = 0; y < h; y++) {
          if (this.cell[y * w + x] !== UNSET) continue;
          if (this.colCtx[x]!.share0[y] === 0) {
            this.cell[y * w + x] = 1;
            this.cert[y * w + x] = 1;
            dirtyRow[y] = 1;
            moved = true;
          } else if (this.colCtx[x]!.share1[y] === 0) {
            this.cell[y * w + x] = 0;
            this.cert[y * w + x] = 1;
            dirtyRow[y] = 1;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    for (let i = 0; i < w * h; i++) if (this.cell[i] === UNSET) return { status: 'stuck', bad: null };
    return { status: 'solved', bad: null };
  }

  // One BP sweep: rows then columns, messages damped by 0.5 toward the new
  // factor message. Returns ok, or the failing line when a factor finds no
  // valid arrangement under the fixed cells.
  sweep(maxIters: number, tol: number): { ok: boolean; fail: LineRef | null } {
    const { w, h } = this;
    const w0 = new Float64Array(Math.max(w, h));
    const w1 = new Float64Array(Math.max(w, h));
    for (let it = 0; it < maxIters; it++) {
      if (this.total.work >= GLOBAL_CAP || this.spent >= this.limit) return { ok: false, fail: null };
      let biggest = 0;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const f = this.cell[y * w + x]!;
          if (f === 0) {
            w0[x] = 1;
            w1[x] = 0;
          } else if (f === 1) {
            w0[x] = 0;
            w1[x] = 1;
          } else {
            w0[x] = this.colMsg0[x]![y]!;
            w1[x] = this.colMsg1[x]![y]!;
          }
        }
        if (!this.runDP(this.rowCtx[y]!, w0.subarray(0, w), w1.subarray(0, w))) {
          return { ok: false, fail: ['row', y] };
        }
        for (let x = 0; x < w; x++) {
          if (this.cell[y * w + x] !== UNSET) {
            this.rowMsg0[y]![x] = this.cell[y * w + x] === 1 ? 0 : 1;
            this.rowMsg1[y]![x] = this.cell[y * w + x] === 1 ? 1 : 0;
            continue;
          }
          const n0 = 0.5 * this.rowMsg0[y]![x]! + 0.5 * this.rowCtx[y]!.share0[x]!;
          const n1 = 0.5 * this.rowMsg1[y]![x]! + 0.5 * this.rowCtx[y]!.share1[x]!;
          biggest = Math.max(biggest, Math.abs(n0 - this.rowMsg0[y]![x]!));
          this.rowMsg0[y]![x] = n0;
          this.rowMsg1[y]![x] = n1;
        }
      }
      for (let x = 0; x < w; x++) {
        for (let y = 0; y < h; y++) {
          const f = this.cell[y * w + x]!;
          if (f === 0) {
            w0[y] = 1;
            w1[y] = 0;
          } else if (f === 1) {
            w0[y] = 0;
            w1[y] = 1;
          } else {
            w0[y] = this.rowMsg0[y]![x]!;
            w1[y] = this.rowMsg1[y]![x]!;
          }
        }
        if (!this.runDP(this.colCtx[x]!, w0.subarray(0, h), w1.subarray(0, h))) {
          return { ok: false, fail: ['col', x] };
        }
        for (let y = 0; y < h; y++) {
          if (this.cell[y * w + x] !== UNSET) {
            this.colMsg0[x]![y] = this.cell[y * w + x] === 1 ? 0 : 1;
            this.colMsg1[x]![y] = this.cell[y * w + x] === 1 ? 1 : 0;
            continue;
          }
          const n0 = 0.5 * this.colMsg0[x]![y]! + 0.5 * this.colCtx[x]!.share0[y]!;
          const n1 = 0.5 * this.colMsg1[x]![y]! + 0.5 * this.colCtx[x]!.share1[y]!;
          biggest = Math.max(biggest, Math.abs(n0 - this.colMsg0[x]![y]!));
          this.colMsg0[x]![y] = n0;
          this.colMsg1[x]![y] = n1;
        }
      }
      if (biggest < tol) break;
    }
    return { ok: true, fail: null };
  }

  belief(i: number): number {
    const f = this.cell[i]!;
    if (f !== UNSET) return f;
    const x = i % this.w;
    const y = (i / this.w) | 0;
    const a = this.rowMsg1[y]![x]!;
    const b = this.colMsg1[x]![y]!;
    return (a * b) / (a * b + (1 - a) * (1 - b) + 1e-300);
  }

  clearCell(i: number): void {
    this.cell[i] = UNSET;
    const x = i % this.w;
    const y = (i / this.w) | 0;
    this.rowMsg0[y]![x] = 0.5;
    this.rowMsg1[y]![x] = 0.5;
    this.colMsg0[x]![y] = 0.5;
    this.colMsg1[x]![y] = 0.5;
  }

  // Repair a contradiction exposed by `fail`: a cell of that line holds a
  // wrong value. First try flipping one cell when the flip keeps both its
  // lines feasible; else unfix a cell whose removal restores the line.
  // Root cells (cert 2) are never touched. False when nothing can be blamed.
  targetedRepair(fail: LineRef | null): boolean {
    if (!fail) return false;
    const [kind, idx] = fail;
    const { w, h } = this;
    const cells: number[] = [];
    if (kind === 'row') {
      for (let x = 0; x < w; x++) {
        const i = idx * w + x;
        if (this.cell[i] !== UNSET && this.cert[i]! < 2) cells.push(i);
      }
    } else {
      for (let y = 0; y < h; y++) {
        const i = y * w + idx;
        if (this.cell[i] !== UNSET && this.cert[i]! < 2) cells.push(i);
      }
    }
    cells.sort((a, b) => this.cert[a]! - this.cert[b]!);
    for (const i of cells) {
      const x = i % w;
      const y = (i / w) | 0;
      const flipped = 1 - this.cell[i]!;
      const rowOk = this.check(this.rowAuto[y]!, w, this.rowCells(y), x, flipped, this.rowBuf[y]!);
      const colOk = this.check(this.colAuto[x]!, h, this.colCells(x), y, flipped, this.colBuf[x]!);
      if (rowOk && colOk) {
        this.cell[i] = flipped;
        this.cert[i] = Math.max(this.cert[i]!, 0.9);
        this.rowMsg0[y]![x] = flipped === 1 ? 0 : 1;
        this.rowMsg1[y]![x] = flipped === 1 ? 1 : 0;
        this.colMsg0[x]![y] = flipped === 1 ? 0 : 1;
        this.colMsg1[x]![y] = flipped === 1 ? 1 : 0;
        return true;
      }
    }
    for (const i of cells) {
      const x = i % w;
      const y = (i / w) | 0;
      const saved = this.cell[i]!;
      this.cell[i] = UNSET;
      let ok: boolean;
      if (kind === 'row') {
        ok = this.check(this.rowAuto[y]!, w, this.rowCells(y), -1, 0, this.rowBuf[y]!);
      } else {
        ok = this.check(this.colAuto[x]!, h, this.colCells(x), -1, 0, this.colBuf[x]!);
      }
      if (ok) {
        this.clearCell(i);
        return true;
      }
      this.cell[i] = saved;
    }
    return false;
  }

  // Last resort: unfix the least-certain 10% of the non-root fixed cells.
  broadRepair(): boolean {
    const idxs: number[] = [];
    for (let i = 0; i < this.w * this.h; i++) {
      if (this.cell[i] !== UNSET && this.cert[i]! < 2) idxs.push(i);
    }
    if (idxs.length === 0) return false;
    idxs.sort((a, b) => this.cert[a]! - this.cert[b]!);
    const n = Math.max(1, Math.floor(idxs.length * 0.1));
    for (let k = 0; k < n; k++) this.clearCell(idxs[k]!);
    return true;
  }

  solve(): { solved: boolean; work: number } {
    const { w, h } = this;
    const first = this.exact();
    // Everything the first exact pass forced is root: never unfixed.
    for (let i = 0; i < w * h; i++) if (this.cell[i] !== UNSET) this.cert[i] = 2;
    if (first.status === 'solved') return { solved: true, work: this.spent };
    if (first.status === 'budget') return { solved: false, work: this.spent };
    if (first.status === 'contradiction') return { solved: false, work: this.spent };
    let rounds = 0;
    let repairs = 0;
    let firstSweep = true;
    for (;;) {
      rounds++;
      if (rounds > ROUND_LIMIT || this.total.work >= GLOBAL_CAP) {
        return { solved: false, work: this.spent };
      }
      const bp = this.sweep(firstSweep ? 80 : 15, firstSweep ? 1e-4 : 5e-3);
      firstSweep = false;
      if (this.exhausted) return { solved: false, work: this.spent };
      if (!bp.ok) {
        if (repairs >= REPAIR_LIMIT) return { solved: false, work: this.spent };
        repairs++;
        if (bp.fail && this.targetedRepair(bp.fail)) continue;
        if (!this.broadRepair()) return { solved: false, work: this.spent };
        continue;
      }
      const cands: Array<[number, number, number]> = [];
      for (let i = 0; i < w * h; i++) {
        if (this.cell[i] === UNSET) {
          const b = this.belief(i);
          cands.push([Math.abs(b - 0.5), i, b]);
        }
      }
      if (cands.length === 0) break;
      cands.sort((a, b) => b[0] - a[0]);
      let batch = cands.filter((c) => c[0] > 0.45);
      if (batch.length === 0) batch = [cands[0]!];
      let accepted = 0;
      for (const [, i, b] of batch) {
        if (this.cell[i] !== UNSET) continue;
        if (this.total.work >= GLOBAL_CAP) return { solved: false, work: this.spent };
        const x = i % w;
        const y = (i / w) | 0;
        const pref = b >= 0.5 ? 1 : 0;
        const rv = this.rowCells(y);
        const cv = this.colCells(x);
        let v = -1;
        if (
          this.check(this.rowAuto[y]!, w, rv, x, pref, this.rowBuf[y]!) &&
          this.check(this.colAuto[x]!, h, cv, y, pref, this.colBuf[x]!)
        ) {
          v = pref;
        } else if (
          this.check(this.rowAuto[y]!, w, rv, x, 1 - pref, this.rowBuf[y]!) &&
          this.check(this.colAuto[x]!, h, cv, y, 1 - pref, this.colBuf[x]!)
        ) {
          v = 1 - pref;
        }
        if (v >= 0) {
          this.cell[i] = v;
          this.cert[i] = Math.abs(b - 0.5);
          accepted++;
        }
      }
      if (accepted === 0) {
        // No candidate fits in either value: the current partial assignment
        // is contradictory. Find the culprit line first — the row (else the
        // column) of the most-certain candidate, when it is already
        // infeasible under the fixed cells — and repair against it; only
        // fall back to the broad repair when no culprit line shows up.
        if (repairs >= REPAIR_LIMIT) return { solved: false, work: this.spent };
        repairs++;
        const top = cands[0]!;
        const tx = top[1] % w;
        const ty = (top[1] / w) | 0;
        let fixed = false;
        if (!this.check(this.rowAuto[ty]!, w, this.rowCells(ty), -1, 0, this.rowBuf[ty]!)) {
          fixed = this.targetedRepair(['row', ty]);
        } else if (!this.check(this.colAuto[tx]!, h, this.colCells(tx), -1, 0, this.colBuf[tx]!)) {
          fixed = this.targetedRepair(['col', tx]);
        }
        if (fixed) continue;
        if (!this.broadRepair()) return { solved: false, work: this.spent };
        continue;
      }
      const st = this.exact();
      if (st.status === 'solved') break;
      if (st.status === 'budget') return { solved: false, work: this.spent };
      if (st.status === 'contradiction') {
        if (repairs >= REPAIR_LIMIT) return { solved: false, work: this.spent };
        repairs++;
        if (st.bad && this.targetedRepair(st.bad)) continue;
        if (!this.broadRepair()) return { solved: false, work: this.spent };
        continue;
      }
    }
    // Exact verification of the finished grid before claiming a solve.
    for (let y = 0; y < h; y++) {
      if (!this.check(this.rowAuto[y]!, w, this.rowCells(y), -1, 0, this.rowBuf[y]!)) {
        return { solved: false, work: this.spent };
      }
    }
    for (let x = 0; x < w; x++) {
      if (!this.check(this.colAuto[x]!, h, this.colCells(x), -1, 0, this.colBuf[x]!)) {
        return { solved: false, work: this.spent };
      }
    }
    return { solved: true, work: this.spent };
  }

  gridText(): string {
    const out: string[] = [];
    for (let y = 0; y < this.h; y++) {
      let row = '';
      for (let x = 0; x < this.w; x++) row += this.cell[y * this.w + x] === 1 ? '#' : '.';
      out.push(row);
    }
    return out.join('\n') + '\n';
  }
}

// ---- Run the whole set ------------------------------------------------------
const total = { work: 0 };
const ids = readdirSync(INPUT).sort();
for (const id of ids) {
  const puzzle = readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle, total);
  const r = solver.solve();
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), solver.gridText());
  console.error(`${id} ${puzzle.w}x${puzzle.h} ${r.solved ? 'SOLVED' : 'partial'} work=${r.work} total=${total.work}`);
}
