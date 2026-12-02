const fs = require('node:fs');
const path = require('node:path');

const FILLED = 1;
const EMPTY = 2;
const STUCK = 0;
const SOLVED = 1;
const CONFLICT = -1;
const EXHAUSTED = -2;
const FIRST_PASS_WORK = 790_000_000;
const SET_WORK = 835_000_000;
const MIN_RETRY_WORK = 12_000_000;

// Retry profiles vary message order, feedback strength, and the weight
// given to a previously reached grid. Priors only affect branch ordering.
const recoveryAttempts = [
  { seed: 1, budget: 54_000_000, prior: 0.6, firstAttemptGuide: true },
  { budget: 285_000_000, feedbackRestarts: true },
  { seed: 13, budget: 44_000_000, prior: 0.8, shuffled: true },
  { budget: 182_000_000, rotate: true },
  { seed: 4, budget: 65_000_000, prior: 1.05, feedback: 1.4, rootSweeps: 22, sweepEvery: 6 },
  { seed: 16, budget: 53_000_000, prior: 1.05, feedback: 0.8, sweepEvery: 6 },
  { seed: 10, budget: 55_000_000, prior: 1.05, rootSweeps: 19, sweepEvery: 6 },
  { seed: 9, budget: 55_000_000, prior: 0.4, sweepEvery: 5 },
  { seed: 7, budget: 42_000_000, prior: 2.4, shuffled: true },
  { seed: 4, budget: 48_000_000, prior: 1.05, earlyProbe: true, rootSweeps: 22, sweepEvery: 6 },
  { seed: 3, budget: 46_000_000, prior: 2.4, shuffled: true },
  { seed: 15, budget: 54_000_000, prior: 2.4, shuffled: true },
];

// Early conflicts favor shorter restarts with different strengths of
// feedback between the row and column placement estimates.
const feedbackAttempts = [
  { seed: 0, budget: 115_000_000 },
  { seed: 1, budget: 85_000_000, prior: 0.6 },
  { seed: 2, budget: 85_000_000, prior: 0.6 },
  ...[4, 7, 10, 13, 16].map(seed => ({
    seed,
    budget: 35_000_000,
    failures: 130,
    prior: seed % 3 === 1 ? (seed % 3) * 0.65 + 0.4 : 0,
    feedback: 0.6 + (seed % 5) * 0.2,
    rootSweeps: 10 + (seed % 7) * 3,
    sweepEvery: 2 + seed % 6,
  })),
];

function* solve(width, height, clues, firstPassLimit, retries = true, initialProfiles) {
  const size = width * height;
  const words = Math.ceil(Math.max(width, height) / 16);
  const cacheBuckets = 128;
  const cacheStride = words * 2 + 1;
  const lineCount = width + height;
  const lines = clues.map((blocks, line) => {
    const row = line < height;
    const length = row ? width : height;
    const start = row ? line * width : line - height;
    const step = row ? 1 : width;
    const cells = Int32Array.from({ length }, (_, i) => start + i * step);
    const crossing = Int32Array.from({ length }, (_, i) => row ? height + i : i);
    const base = [0];
    for (let j = 0; j < blocks.length; j++) {
      base.push(base[j] + blocks[j] + (j + 1 < blocks.length ? 1 : 0));
    }
    return { blocks, length, cells, crossing, base, span: length - base.at(-1) + 1 };
  });
  const longest = Math.max(width, height);
  const forward = new Uint8Array((longest + 1) ** 2);
  const backward = new Uint8Array(forward.length);
  const values = new Uint8Array(longest);
  const emptyPrefix = new Uint8Array(longest + 1);
  const canEmpty = new Uint8Array(longest);
  const fillDelta = new Int16Array(longest + 1);
  const cellRow = Int32Array.from({ length: size }, (_, i) => Math.floor(i / width));
  const cellCol = Int32Array.from({ length: size }, (_, i) => height + i % width);

  // A cache hit compares every packed cell, so a hash collision only
  // replaces an entry. Toggling the same bits restores the line on undo.
  const signature = new Int32Array(lineCount * words);
  const signatureOffsetRow = Int32Array.from({ length: size }, (_, i) => cellRow[i] * words + ((i % width) >> 4));
  const signatureOffsetCol = Int32Array.from({ length: size }, (_, i) => cellCol[i] * words + (cellRow[i] >> 4));
  const shiftRow = Uint8Array.from({ length: size }, (_, i) => ((i % width) & 15) * 2);
  const shiftCol = Uint8Array.from({ length: size }, (_, i) => (cellRow[i] & 15) * 2);
  const cache = new Int32Array(lineCount * cacheBuckets * cacheStride);
  const deductions = new Int32Array(words);
  const grid = new Uint8Array(size);
  const best = grid.slice();
  const trail = new Int32Array(size);
  const unknown = Int32Array.from(lines, line => line.length);
  const revisions = new Uint32Array(lineCount);
  // Reasons are sets of decision levels. Bit zero is reserved for the
  // temporary assumption in a probe.
  const reasons = Array(size).fill(0n);
  const activity = new Float64Array(lineCount);
  let bump = 1;
  const probeBit = 1n;
  let conflict = 0n;
  let top = 0;
  let bestTop = 0;
  let revision = 0;

  // Charge for scanning a line and for its DP states, regardless of early exits.
  const initialBudget = Math.min(115_000_000, size * 90_000, firstPassLimit);
  let work = initialBudget;
  const queue = new Int32Array(lineCount);
  const pending = new Uint8Array(lineCount);
  let head = 0;
  let tail = 0;

  function enqueue(line) {
    if (pending[line]) return;
    pending[line] = 1;
    queue[tail++ % lineCount] = line;
  }

  function toggleSignature(cell, value) {
    signature[signatureOffsetRow[cell]] ^= value << shiftRow[cell];
    signature[signatureOffsetCol[cell]] ^= value << shiftCol[cell];
  }

  function assign(cell, value, reason) {
    reasons[cell] = reason;
    toggleSignature(cell, value);
    grid[cell] = value;
    trail[top++] = cell;
    unknown[cellRow[cell]]--;
    unknown[cellCol[cell]]--;
  }

  function undo(mark) {
    while (top > mark) {
      const cell = trail[--top];
      toggleSignature(cell, grid[cell]);
      grid[cell] = 0;
      unknown[cellRow[cell]]++;
      unknown[cellCol[cell]]++;
    }
  }

  function setCell(cell, value, reason) {
    assign(cell, value, reason);
    enqueue(cellRow[cell]);
    enqueue(cellCol[cell]);
  }

  function solveLine(line) {
    const { blocks, length, cells, base, span } = lines[line];
    const count = blocks.length;
    let prefix = 0;
    for (let i = 0; i < length; i++) {
      const value = grid[cells[i]];
      values[i] = value;
      prefix += value === EMPTY;
      emptyPrefix[i + 1] = prefix;
    }
    if (unknown[line] === 0) {
      let block = 0;
      let run = 0;
      for (let i = 0; i <= length; i++) {
        if (i < length && values[i] === FILLED) run++;
        else if (run) {
          if (blocks[block++] !== run) return false;
          run = 0;
        }
      }
      return block === count;
    }

    // A state has placed j blocks and used s optional empty cells. A block
    // edge includes the mandatory separator, except for the final block.
    const states = (count + 1) * span;
    forward.fill(0, 0, states);
    forward[0] = 1;
    for (let j = 0; j <= count; j++) {
      const offset = j * span;
      const block = blocks[j];
      const separator = j + 1 < count;
      for (let s = 0; s < span; s++) {
        const state = offset + s;
        if (!forward[state]) continue;
        const pos = base[j] + s;
        if (s + 1 < span && values[pos] !== FILLED) forward[state + 1] = 1;
        if (j < count && emptyPrefix[pos] === emptyPrefix[pos + block] &&
            (!separator || values[pos + block] !== FILLED)) {
          forward[state + span] = 1;
        }
      }
    }
    if (!forward[states - 1]) return false;

    // Walk backwards over reachable edges. Every edge that can reach the
    // terminal state contributes its cells to the corresponding value support.
    backward.fill(0, 0, states);
    backward[states - 1] = 1;
    canEmpty.fill(0, 0, length);
    fillDelta.fill(0, 0, length + 1);
    for (let j = count; j >= 0; j--) {
      const offset = j * span;
      const block = blocks[j];
      const separator = j + 1 < count;
      for (let s = span - 1; s >= 0; s--) {
        const state = offset + s;
        if (!forward[state]) continue;
        const pos = base[j] + s;
        if (s + 1 < span && backward[state + 1] && values[pos] !== FILLED) {
          backward[state] = 1;
          canEmpty[pos] = 1;
        }
        const end = pos + block;
        if (j < count && backward[state + span] && emptyPrefix[pos] === emptyPrefix[end] &&
            (!separator || values[end] !== FILLED)) {
          backward[state] = 1;
          fillDelta[pos]++;
          fillDelta[end]--;
          if (separator) canEmpty[end] = 1;
        }
      }
    }
    let fills = 0;
    for (let i = 0; i < length; i++) {
      fills += fillDelta[i];
      if (values[i] || (fills && canEmpty[i])) continue;
      const value = fills ? FILLED : EMPTY;
      deductions[i >> 4] |= value << ((i & 15) * 2);
    }
    return true;
  }

  function lineReason(cells) {
    let reason = 0n;
    for (let i = 0; i < cells.length; i++) {
      const cell = cells[i];
      if (grid[cell]) reason |= reasons[cell];
    }
    return reason;
  }

  function propagate() {
    while (head < tail) {
      const line = queue[head++ % lineCount];
      pending[line] = 0;
      const { length, span, blocks, cells, crossing } = lines[line];
      const offset = line * words;
      let hash = 0;
      for (let i = 0; i < words; i++) hash = Math.imul(hash ^ signature[offset + i], 0x9e3779b1);
      hash = (hash ^ (hash >>> 16)) & (cacheBuckets - 1);
      const slot = (line * cacheBuckets + hash) * cacheStride;
      let verdict = cache[slot];
      for (let i = 0; verdict && i < words; i++) {
        if (signature[offset + i] !== cache[slot + 1 + i]) verdict = 0;
      }
      work -= length;
      if (!verdict && work >= 0) {
        work -= unknown[line] ? span * (blocks.length + 1) : 0;
        if (work >= 0) {
          deductions.fill(0);
          verdict = solveLine(line) ? 1 : -1;
          cache[slot] = verdict;
          for (let i = 0; i < words; i++) {
            cache[slot + 1 + i] = signature[offset + i];
            cache[slot + 1 + words + i] = deductions[i];
          }
        }
      }
      if (work < 0 || verdict < 0) {
        if (verdict < 0) {
          conflict = lineReason(cells);
          activity[line] += bump;
          bump *= 1.02;
          if (bump > 1e12) {
            for (let i = 0; i < lineCount; i++) activity[i] *= 1e-12;
            bump *= 1e-12;
          }
        }
        while (head < tail) pending[queue[head++ % lineCount]] = 0;
        head = tail = 0;
        return work < 0 ? EXHAUSTED : CONFLICT;
      }
      let reason;
      for (let i = 0; i < words; i++) {
        let packed = cache[slot + 1 + words + i];
        while (packed) {
          const bit = 31 - Math.clz32(packed & -packed);
          const shift = bit & ~1;
          const pos = i * 16 + (shift >> 1);
          reason ??= lineReason(cells);
          assign(cells[pos], (packed >>> shift) & 3, reason);
          enqueue(crossing[pos]);
          packed &= ~(3 << shift);
        }
      }
    }
    head = tail = 0;
    return top === size ? SOLVED : STUCK;
  }

  function remember() {
    if (top > bestTop) {
      best.set(grid);
      bestTop = top;
    }
  }

  function recordChanges(mark) {
    revision++;
    for (let i = mark; i < top; i++) {
      const cell = trail[i];
      revisions[cellRow[cell]] = revision;
      revisions[cellCol[cell]] = revision;
    }
  }

  const firstTrial = new Uint8Array(size);
  const firstReasons = Array(size).fill(0n);
  const trialCells = new Int32Array(size);

  // Start with the most constrained cells. After deductions, retest cells
  // on changed lines. Shallow searches also check for distant effects.
  function probe(depth, maxCandidates = 0) {
    const tested = new Uint32Array(size);
    let branch = -1;
    let preferred = FILLED;
    let bestRank = -1;
    let fullSweep = true;
    for (;;) {
      const passStart = top;
      const candidates = [];
      for (let cell = 0; cell < size; cell++) {
        if (grid[cell]) continue;
        const row = cellRow[cell];
        const col = cellCol[cell];
        if (fullSweep || Math.max(revisions[row], revisions[col]) > tested[cell]) {
          candidates.push(cell);
        }
      }
      work -= candidates.length * 2 + 32;
      if (work < 0) return { status: EXHAUSTED };
      candidates.sort((a, b) => priority(a) - priority(b));
      const limit = maxCandidates ? Math.min(candidates.length, maxCandidates)
        : depth < 3 ? candidates.length : Math.min(candidates.length, 160);
      for (let i = 0; i < limit; i++) {
        const cell = candidates[i];
        if (grid[cell]) continue;
        tested[cell] = revision;
        const mark = top;
        setCell(cell, FILLED, probeBit);
        const first = propagate();
        if (first === SOLVED || first === EXHAUSTED) return { status: first };
        const firstConflict = conflict;
        let firstCount = 0;
        if (first === STUCK) {
          firstCount = top - mark;
          for (let j = 0; j < firstCount; j++) {
            const changed = trail[mark + j];
            trialCells[j] = changed;
            firstTrial[changed] = grid[changed];
            firstReasons[changed] = reasons[changed];
          }
        }
        undo(mark);
        setCell(cell, EMPTY, probeBit);
        const second = propagate();
        if (second === SOLVED || second === EXHAUSTED) return { status: second };
        if (first === CONFLICT) {
          if (second === CONFLICT) {
            conflict = (conflict | firstConflict) & ~probeBit;
            return { status: CONFLICT };
          }
          for (let j = mark; j < top; j++) {
            const changed = trail[j];
            reasons[changed] = (reasons[changed] | firstConflict) & ~probeBit;
          }
        } else {
          const secondCount = top - mark;
          let agreed = 0;
          if (second === STUCK) {
            for (let j = 0; j < firstCount; j++) {
              const changed = trialCells[j];
              if (grid[changed] === firstTrial[changed]) {
                firstReasons[changed] |= reasons[changed];
                trialCells[agreed++] = changed;
              }
            }
          }
          undo(mark);
          if (second === CONFLICT) agreed = firstCount;
          for (let j = 0; j < agreed; j++) {
            const changed = trialCells[j];
            const reason = firstReasons[changed] | (second === CONFLICT ? conflict : 0n);
            setCell(changed, firstTrial[changed], reason & ~probeBit);
          }
          if (agreed) {
            const status = propagate();
            if (status !== STUCK) return { status };
          } else {
            const rank = (Math.min(firstCount, secondCount) * 2 + Math.max(firstCount, secondCount)) *
              (mode === 0 ? 1 : 1 + 0.08 * cellActivity(cell));
            if (rank > bestRank) {
              branch = cell;
              preferred = firstCount >= secondCount ? FILLED : EMPTY;
              bestRank = rank;
            }
          }
        }
        if (top !== mark) {
          remember();
          recordChanges(mark);
        }
      }
      if (maxCandidates) return { status: STUCK, branch, preferred };
      if (top !== passStart) {
        fullSweep = false;
        branch = -1;
        bestRank = -1;
      } else if (!fullSweep && depth < 3) {
        fullSweep = true;
      } else {
        return { status: STUCK, branch, preferred };
      }
    }
  }

  function cellActivity(cell) {
    return (activity[cellRow[cell]] + activity[cellCol[cell]]) / bump;
  }

  function priority(cell) {
    const row = unknown[cellRow[cell]];
    const col = unknown[cellCol[cell]];
    const constrained = Math.min(row, col) * (longest + 1) + Math.max(row, col);
    return mode === 0 ? constrained : constrained / (1 + 0.15 * cellActivity(cell));
  }

  const weightedForward = new Float64Array(forward.length);
  const weightedBackward = new Float64Array(forward.length);
  const filledPrefix = new Float64Array(longest + 1);
  filledPrefix[0] = 1;
  const emptyWeight = new Float64Array(longest);
  const blockWeight = new Float64Array(forward.length);
  const filledMass = new Float64Array(longest + 1);
  const emptyMass = new Float64Array(longest);
  const rowMessage = new Float64Array(size);
  const colMessage = new Float64Array(size);

  // Sum-product on the same placement graph, exchanging log odds between
  // rows and columns. These weights only choose which guess to try first.
  function updateMessages(line) {
    if (!unknown[line]) return;
    const { cells, length, span, blocks, base } = lines[line];
    const count = blocks.length;
    const states = (count + 1) * span;
    work -= length + states * 3;
    const incoming = line < height ? colMessage : rowMessage;
    const outgoing = line < height ? rowMessage : colMessage;
    let empty = 0;
    for (let i = 0; i < length; i++) {
      const cell = cells[i];
      const value = grid[cell];
      const probability = 1 / (1 + Math.exp(-feedback * incoming[cell] - priors[cell]));
      empty += value === EMPTY;
      emptyPrefix[i + 1] = empty;
      filledPrefix[i + 1] = filledPrefix[i] * (value ? 1 : probability);
      emptyWeight[i] = value ? Number(value === EMPTY) : 1 - probability;
    }

    weightedForward.fill(0, 0, states);
    weightedForward[0] = 1;
    for (let j = 0; j <= count; j++) {
      const block = blocks[j];
      const separator = j + 1 < count;
      for (let s = 0; s < span; s++) {
        const state = j * span + s;
        const pos = base[j] + s;
        const mass = weightedForward[state];
        if (s + 1 < span) weightedForward[state + 1] += mass * emptyWeight[pos];
        if (j === count) continue;
        const end = pos + block;
        const weight = mass && emptyPrefix[pos] === emptyPrefix[end]
          ? (filledPrefix[end] / filledPrefix[pos]) * (separator ? emptyWeight[end] : 1) : 0;
        blockWeight[state] = weight;
        weightedForward[state + span] += mass * weight;
      }
    }

    weightedBackward.fill(0, 0, states);
    weightedBackward[states - 1] = 1;
    filledMass.fill(0, 0, length + 1);
    emptyMass.fill(0, 0, length);
    for (let j = count; j >= 0; j--) {
      const separator = j + 1 < count;
      for (let s = span - 1; s >= 0; s--) {
        const state = j * span + s;
        const mass = weightedForward[state];
        if (!mass) continue;
        const pos = base[j] + s;
        if (s + 1 < span) {
          const suffix = weightedBackward[state + 1] * emptyWeight[pos];
          weightedBackward[state] += suffix;
          emptyMass[pos] += suffix * mass;
        }
        if (j === count) continue;
        const suffix = weightedBackward[state + span] * blockWeight[state];
        weightedBackward[state] += suffix;
        const end = pos + blocks[j];
        const edge = mass * suffix;
        filledMass[pos] += edge;
        filledMass[end] -= edge;
        if (separator) emptyMass[end] += edge;
      }
    }
    let filled = 0;
    const floor = weightedForward[states - 1] * 1e-12;
    for (let i = 0; i < length; i++) {
      filled += filledMass[i];
      const cell = cells[i];
      if (grid[cell]) continue;
      const odds = Math.log(Math.max(floor, filled) / Math.max(floor, emptyMass[i])) -
        feedback * incoming[cell] - priors[cell];
      outgoing[cell] = 0.45 * outgoing[cell] + 0.55 * Math.max(-5, Math.min(5, odds));
    }
  }

  let refresh = false;
  let mode = 0;
  let failures = 0;
  let failureLimit = Infinity;
  let profile;
  let scanOrder;
  let feedback = 1;
  const noise = new Float64Array(size);
  const priors = new Float64Array(size);

  function confidenceBranch(rounds) {
    for (let round = 0; round < rounds && work >= 0; round++) {
      for (let line = 0; line < lineCount && work >= 0; line++) {
        updateMessages(scanOrder ? scanOrder[line] : mode & 1 ? lineCount - 1 - line : line);
      }
    }
    const activityWeight = profile?.feedback ? 0.1 : 0;
    let cell = -1;
    let bestOdds = -1;
    for (let i = 0; i < size; i++) {
      if (grid[i]) continue;
      const row = rowMessage[i];
      const col = colMessage[i];
      const agreement = mode & 2 ? Math.sign(row * col) * Math.min(Math.abs(row), Math.abs(col)) * 0.75 : 0;
      const odds = Math.abs(row + col + priors[i]) + agreement + noise[i] +
        (activityWeight ? activityWeight * cellActivity(i) : 0);
      if (odds > bestOdds) {
        bestOdds = odds;
        cell = i;
      }
    }
    return cell;
  }

  function choose(depth) {
    let result;
    const late = scanOrder ? (mode % 3 === 0 ? 180 : 450) : mode === 0 ? 500 : 900;
    if (size >= 1500 && size - top > late) {
      const probeEvery = profile?.earlyProbe ? 9 : scanOrder ? 13 : 8;
      if (mode && depth % probeEvery === 0 && (profile?.earlyProbe || top * 4 > size)) {
        const mark = top;
        const cap = profile?.earlyProbe && depth === 0 ? 128 : top * 2 > size ? 48 : 20;
        const lookahead = probe(depth, cap);
        if (lookahead.status !== STUCK) return lookahead;
        if (top > mark) refresh = true;
      }
      const sweepEvery = profile?.sweepEvery ?? (scanOrder ? 4 + mode % 9 : 4);
      const rootSweeps = profile?.rootSweeps ?? (scanOrder ? 8 + mode % 5 * 5 : 16);
      const rounds = depth === 0 ? rootSweeps : (refresh || depth % sweepEvery === 0 ? 1 : 0);
      refresh = false;
      const branch = confidenceBranch(rounds);
      if (work < 0) return { status: EXHAUSTED };
      result = { status: STUCK, branch, preferred: rowMessage[branch] + colMessage[branch] + priors[branch] > 0 ? FILLED : EMPTY };
    } else {
      const cap = scanOrder ? (mode & 1 ? 16 : 48) : profile?.earlyProbe ? 48 : 0;
      result = probe(depth, cap);
    }
    if (result.status !== STUCK) return result;
    let cell = result.branch;
    if (cell < 0 || grid[cell]) {
      let rank = Infinity;
      for (let i = 0; i < size; i++) {
        if (!grid[i] && priority(i) < rank) {
          rank = priority(i);
          cell = i;
        }
      }
    }
    return { status: STUCK, cell, preferred: result.preferred };
  }

  function search() {
    const frames = [];
    let status = STUCK;
    for (;;) {
      if (status === STUCK) {
        remember();
        const choice = choose(frames.length);
        status = choice.status;
        if (status === STUCK) {
          const bit = 2n << BigInt(frames.length);
          frames.push({ cell: choice.cell, preferred: choice.preferred, bit, mark: top, failed: null });
          setCell(choice.cell, choice.preferred, bit);
          status = propagate();
          continue;
        }
      }
      if (status !== CONFLICT) return status;

      while (status === CONFLICT) {
        const frame = frames.at(-1);
        if (!frame) return CONFLICT;
        undo(frame.mark);
        refresh = true;
        if (++failures >= failureLimit) return EXHAUSTED;
        if (!(conflict & frame.bit)) {
          frames.pop();
        } else if (frame.failed === null) {
          frame.failed = conflict;
          setCell(frame.cell, 3 - frame.preferred, frame.bit);
          status = propagate();
        } else {
          conflict = (conflict | frame.failed) & ~frame.bit;
          frames.pop();
        }
      }
      if (status !== STUCK) return status;
    }
  }

  for (let line = 0; line < lineCount; line++) enqueue(line);
  let status = propagate();
  const initialMark = top;
  const initialStatus = status;
  const rounds = initialProfiles?.length ?? (size < 1500 ? 1 : 3);
  const allowRecovery = retries && Math.min(width, height) >= 60;
  const attemptCount = rounds + (allowRecovery ? recoveryAttempts.length : 0);
  let firstAttemptGuide;
  let hitWorkLimit = false;
  let used = initialBudget - work;
  for (let attempt = 0; attempt < attemptCount; attempt++) {
    const recovering = attempt >= rounds;
    profile = recovering ? recoveryAttempts[attempt - rounds] : initialProfiles?.[attempt];
    // Rotation gets a longer allowance. Use it after a work cutoff, when
    // another sustained search is more useful than a short restart.
    if ((profile?.rotate && !hitWorkLimit) || (profile?.feedbackRestarts && hitWorkLimit)) continue;
    let budget;
    if (recovering) {
      budget = Math.min(profile.budget, yield { grid: best, used });
      used = 0;
    } else {
      const cap = profile?.budget ?? (attempt === 0 ? 115_000_000 : 85_000_000);
      budget = Math.min(cap, size * 90_000, firstPassLimit - used);
      if (budget <= 0) break;
    }
    if (profile?.feedbackRestarts) {
      const retry = solve(width, height, clues, budget, false, feedbackAttempts).next().value;
      used = retry.used;
      if (retry.solved) return retry;
      continue;
    }
    if (profile?.rotate) {
      // Rotate the scan order to change both message updates and probe ties.
      const rotatedClues = [
        ...clues.slice(height).map(blocks => blocks.slice().reverse()),
        ...clues.slice(0, height).reverse(),
      ];
      const rotated = solve(height, width, rotatedClues, budget, false).next().value;
      used = rotated.used;
      if (rotated.solved) {
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < width; x++) grid[y * width + x] = rotated.grid[x * height + height - 1 - y];
        }
        return { grid, used, solved: true };
      }
      continue;
    }
    mode = profile?.seed ?? attempt;
    if (mode) {
      undo(initialMark);
      rowMessage.fill(0);
      colMessage.fill(0);
      const salt = Math.imul(mode, 0x85ebca6b);
      if (profile?.firstAttemptGuide) {
        activity.set(firstAttemptGuide.activity);
        bump = firstAttemptGuide.bump;
      }
      feedback = profile?.feedback ?? 1;
      scanOrder = undefined;
      if (profile?.shuffled) {
        feedback = 0.7 + mode % 5 * 0.13;
        scanOrder = Array.from({ length: lineCount }, (_, i) => i);
        let state = salt;
        for (let i = lineCount - 1; i > 0; i--) {
          state ^= state << 13;
          state ^= state >>> 17;
          state ^= state << 5;
          const j = (state >>> 0) % (i + 1);
          [scanOrder[i], scanOrder[j]] = [scanOrder[j], scanOrder[i]];
        }
      }
      const reliability = profile?.prior ?? (mode === 2 ? 0.6 : 0);
      const guide = profile?.firstAttemptGuide ? firstAttemptGuide.grid : best;
      for (let cell = 0; cell < size; cell++) {
        const hash = Math.imul(cell ^ salt, 0x9e3779b1);
        noise[cell] = ((hash ^ (hash >>> 16)) >>> 0) * (1.6 / 2 ** 32);
        priors[cell] = guide[cell] ? (guide[cell] === FILLED ? reliability : -reliability) /
          (1 + 0.5 * cellActivity(cell)) : 0;
      }
    }
    work = budget;
    failures = 0;
    failureLimit = profile?.failures ?? (rounds === 1 ? Infinity : mode === 0 ? 320 : scanOrder ? 260 : 500);
    status = initialStatus === STUCK ? search() : initialStatus;
    used += budget - work;
    if (!profile && work < 0) hitWorkLimit = true;
    if (status === SOLVED) return { grid, used, solved: true };
    if (status === CONFLICT) break;
    if (attempt === 0 && allowRecovery) {
      firstAttemptGuide = { grid: best.slice(), activity: activity.slice(), bump };
    }
  }
  return { grid: best, used };
}

const inputRoot = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputRoot = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function writeGrid(id, width, height, grid) {
  let output = '';
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) output += grid[y * width + x] === FILLED ? '#' : '.';
    output += '\n';
  }
  const destination = path.join(outputRoot, id);
  fs.mkdirSync(destination, { recursive: true });
  fs.writeFileSync(path.join(destination, 'solution.txt'), output);
}

const pending = [];
let firstPassWork = 0;
for (let index = 1; index <= 10; index++) {
  const id = 'i' + String(index).padStart(3, '0');
  const source = fs.readFileSync(path.join(inputRoot, id, 'puzzle.txt'), 'utf8').trim().split(/\r?\n/);
  const [width, height] = source.shift().trim().split(/\s+/).map(Number);
  const clues = source.map(line => line.trim().split(/\s+/).map(Number).filter(Boolean));
  let grid = new Uint8Array(width * height);
  try {
    const reservedForLater = (10 - index) * 75_000_000;
    const allowance = Math.max(0, FIRST_PASS_WORK - firstPassWork - reservedForLater);
    const solver = solve(width, height, clues, allowance);
    const { done, value } = solver.next();
    grid = value.grid;
    firstPassWork += value.used;
    if (!done) pending.push({ solver, id, width, height, remaining: 385_000_000 });
  } catch (error) {
    console.error(id, error.message);
  }
  writeGrid(id, width, height, grid);
}

// All answers are on disk before recovery starts. Give each unfinished
// puzzle one attempt per turn, with limits both per puzzle and per set.
let reserve = Math.min(535_000_000, SET_WORK - firstPassWork);
for (let i = 0; i < pending.length && reserve >= MIN_RETRY_WORK; i++) {
  const item = pending[i];
  const { solver, id, width, height } = item;
  try {
    const share = Math.max(MIN_RETRY_WORK, Math.floor(reserve / (pending.length - i)));
    const { done, value } = solver.next(Math.min(share, item.remaining));
    reserve -= value.used;
    item.remaining -= value.used;
    writeGrid(id, width, height, value.grid);
    if (!done && item.remaining >= MIN_RETRY_WORK) pending.push(item);
  } catch (error) {
    console.error(id, error.message);
  }
}
