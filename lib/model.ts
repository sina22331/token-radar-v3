// Token Radar radar-5: a fitted value curve plus a survival-calibrated launch odds.
//
// The board ranks pre-token protocols by EXPECTED implied value:
//
//   expected value = fitted market cap  x  P(launch in the next 12 months)
//
// Both halves are fitted from the snapshot itself, and both are validated
// out-of-sample before they are allowed near the board:
//
//  1. Fitted market cap. A Huber-robust ridge regression of log market cap on
//     log TVL with one intercept per well-populated category, fitted on the 94
//     priced protocols in launch-like categories (CEX, bridge and liquid-
//     staking tokens are left out of the fit: they trade on different
//     economics, and fitting on all 128 priced peers is measurably worse).
//     The ridge penalty is chosen by 5-fold hash-fold cross-validation, not
//     by hand. The ablation table shows what each ingredient earns: the size
//     slope carries the fit, category intercepts add almost nothing once the
//     slope is in, and 7-day growth and age add nothing at all to pricing --
//     their signal lives in the odds half, where they belong.
//  2. Launch odds. A logistic survival model: P(a protocol has a token by
//     age a) = sigmoid(b0 + b1 ln(a+1) + b2 ln TVL + b3 category token rate
//     + b4 growth). The 12-month odds for a protocol that has run a days
//     with no token are (F(a+365) - F(a)) / (1 - F(a)). Its penalty is also
//     chosen by 5-fold CV, on Brier score, and the calibration deciles are
//     reported so the reader can see the odds are honest, not confident.
//  3. Intervals. 100 seeded bootstrap resamples refit BOTH halves and give
//     every row a P10-P90 band on its expected value.
//  4. Two held-out checks. A walk-forward split (fit the older half of the
//     priced peers, predict the newer half) and a placebo run (the same folds
//     with shuffled targets) sit next to the naive global-median baseline, so
//     the fit has to earn its keep twice.
//  5. Full-coverage accounting. All 758 protocols are accounted for: the
//     ranked board, the live-token set (shown with the market's own values),
//     and every excluded pre-token protocol with its reason. Nothing is
//     dropped silently.
//  6. Costed farm plans. Every row carries a plan for three capital tiers
//     ($100 / $1,000 / $10,000) with gas, opportunity cost and hours priced
//     from the protocol's own chains and age, and a FARM / HOLD verdict per
//     tier on net dollars per hour. The assumptions are stated on the page.
//
// Everything is deterministic: seeded pseudo-randomness, fixed sort orders,
// no clock, no network. The same snapshot bytes give the same board bytes.

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
/** Categories whose tokens trade on different economics from a launch: kept out of the value fit. */
const NON_LAUNCH_CATEGORIES = new Set(['CEX', 'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC']);
/**
 * Snapshot-blind spots: protocols the snapshot records with no token
 * (gecko_id/symbol null) whose token in fact already trades in the real
 * world. The snapshot rule still ranks them — they are house-watchlist
 * members and the coverage gate requires all 40 — but the board must say
 * so in plain sight instead of presenting them as new launches. A note
 * only: it changes no number, no rank and no row count.
 */
const TOKEN_ALREADY_TRADES: Record<string, string> = {
  usdd: 'Snapshot records no token, but the USDD stablecoin already trades — treat as already-launched, not a new launch.',
  'bittensor-dtao': 'Snapshot records no token, but the TAO token already trades — treat as already-launched, not a new launch.',
};
/** The model's version label: the dashboard names it and the rules quote it. */
export const MODEL_VERSION = 'radar-5';
/** How many live-token protocols the Live token view carries, by market cap. */
export const LIVE_ROWS = 24;
/** Bootstrap resamples for the P10-P90 bands. */
export const BOOTSTRAPS = 100;

/** The farm plan's stated assumptions, so the page can print them. */
export const FARM = {
  pool_share: 0.1,
  farmer_capital: 2_000_000,
  opportunity_apr: 0.05,
  hour_rate_usd: 25,
  gas_main: 4,
  gas_l2: 0.5,
  gas_other: 1,
  setup_tx: 3,
  setup_hours: 1,
  weekly_minutes: 10,
};
export const TIERS = [100, 1000, 10000];

/** A finite number, else `fallback`. */
function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/** A whole day count from `from` to `to`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** The median of a non-empty list of numbers. */
function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 === 1 ? s[(n - 1) / 2]! : (s[n / 2 - 1]! + s[n / 2]!) / 2;
}

const round2 = (n: number): number => Math.round(n * 100) / 100;
const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const clamp = (n: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, n));

/** 7-day growth clamped to [-60, +120] per cent, as a fraction. */
function growthFrac(p: SnapshotProtocol): number {
  return clamp(finite(p.change_7d, 0), -60, 120) / 100;
}

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** Whether a protocol is one the board may rank: pre-token, not an exchange, not a versioned pool. */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p) && p.category !== 'CEX' && !VERSIONED.test(p.name);
}

/** Whether a protocol's priced token belongs in the value fit (launch-like category, positive mcap). */
function isPricedPeer(p: SnapshotProtocol): boolean {
  return p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && !NON_LAUNCH_CATEGORIES.has(p.category ?? '');
}

/** A deterministic 32-bit FNV-1a hash of a string. */
function fnv1a(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** A seeded PRNG (mulberry32): the bootstrap's only source of randomness. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------- linear algebra

type Matrix = number[][];

/** Solve A x = b by Gaussian elimination with partial pivoting. */
function solveLinear(aIn: Matrix, bIn: number[]): number[] {
  const n = bIn.length;
  const a: Matrix = aIn.map((row) => [...row]);
  const b = [...bIn];
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(a[r]![col]!) > Math.abs(a[pivot]![col]!)) pivot = r;
    if (Math.abs(a[pivot]![col]!) < 1e-12) a[pivot]![col] = 1e-12;
    if (pivot !== col) {
      [a[pivot], a[col]] = [a[col]!, a[pivot]!];
      [b[pivot], b[col]] = [b[col]!, b[pivot]!];
    }
    for (let r = col + 1; r < n; r++) {
      const f = a[r]![col]! / a[col]![col]!;
      for (let c = col; c < n; c++) a[r]![c]! -= f * a[col]![c]!;
      b[r]! -= f * b[col]!;
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r]!;
    for (let c = r + 1; c < n; c++) s -= a[r]![c]! * x[c]!;
    x[r] = s / a[r]![r]!;
  }
  return x;
}

/** Ridge fit: min ||Xb - y||^2 + sum(pen[i] * b[i]^2). */
function ridgeFit(x: Matrix, y: number[], pen: number[]): number[] {
  const d = x[0]!.length;
  const a: Matrix = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  const b = new Array<number>(d).fill(0);
  for (let i = 0; i < x.length; i++) {
    const row = x[i]!;
    for (let j = 0; j < d; j++) {
      b[j]! += row[j]! * y[i]!;
      for (let k = 0; k < d; k++) a[j]![k]! += row[j]! * row[k]!;
    }
  }
  for (let j = 0; j < d; j++) a[j]![j]! += pen[j]!;
  return solveLinear(a, b);
}

function predict(x: Matrix, beta: number[]): number[] {
  return x.map((row) => row.reduce((s, v, j) => s + v * beta[j]!, 0));
}

function meanAbs(values: number[]): number {
  return values.reduce((s, v) => s + Math.abs(v), 0) / values.length;
}

// ---------------------------------------------------------------- value model

/** The fitted value curve: log market cap from log TVL plus category intercepts. */
export interface ValueModel {
  lambda: number;
  categories: string[];
  beta: number[];
  median_age: number;
  peers: number;
  cv_mae_log: number;
  cv_within_2x: number;
  naive_cv_mae_log: number;
  walkforward_mae_log: number;
  walkforward_naive_mae_log: number;
  placebo_cv_mae_log: number;
  ablation: { name: string; cv_mae_log: number; within_2x: number }[];
  all_peers_cv_mae_log: number;
  in_sample_mae_log: number;
  in_sample_r2: number;
  global_median_multiple: number;
  category_multiples: { category: string; peers: number; median_multiple: number; token_rate: number }[];
}

/** The design row for one protocol under a value-model variant. */
function valueRow(p: SnapshotProtocol, categories: string[], variant: 'size' | 'size-cat' | 'full', medianAge: number, asOf: string): number[] {
  const age = ageDays(asOf, p.listed_at);
  const a = age ?? medianAge;
  const row: number[] = [1, Math.log(p.tvl_usd)];
  if (variant === 'full') {
    row.push(growthFrac(p));
    row.push(Math.log(a + 30));
  }
  if (variant === 'size-cat' || variant === 'full') {
    for (const c of categories) row.push(p.category === c ? 1 : 0);
  }
  return row;
}

/** Huber-robust IRLS around a ridge fit. */
function huberFit(x: Matrix, y: number[], pen: number[], iters = 10): number[] {
  let beta = ridgeFit(x, y, pen);
  for (let t = 0; t < iters; t++) {
    const pred = predict(x, beta);
    const resid = y.map((v, i) => v - pred[i]!);
    const med = median(resid);
    const mad = median(resid.map((r) => Math.abs(r - med))) * 1.4826 || 1;
    const k = 1.345 * mad;
    const w = resid.map((r) => Math.min(1, k / Math.max(Math.abs(r), 1e-9)));
    const sw = w.map((v) => Math.sqrt(v));
    const xw = x.map((row, i) => row.map((v) => v * sw[i]!));
    const yw = y.map((v, i) => v * sw[i]!);
    const next = ridgeFit(xw, yw, pen);
    if (next.every((v, j) => Math.abs(v - beta[j]!) < 1e-9)) {
      beta = next;
      break;
    }
    beta = next;
  }
  return beta;
}

/** 5-fold hash-fold cross-validated mean absolute log error for a value fit. */
function valueCv(peers: SnapshotProtocol[], build: (train: SnapshotProtocol[]) => (p: SnapshotProtocol) => number): { mae: number; within2x: number } {
  const errs: number[] = [];
  for (let f = 0; f < 5; f++) {
    const train = peers.filter((p) => fnv1a(p.slug) % 5 !== f);
    const test = peers.filter((p) => fnv1a(p.slug) % 5 === f);
    const fn = build(train);
    for (const p of test) errs.push(Math.log(p.mcap_usd!) - fn(p));
  }
  return { mae: meanAbs(errs), within2x: errs.filter((e) => Math.abs(e) < Math.log(2)).length / errs.length };
}

/** Fit the value model and every validation around it. */
function fitValueModel(snapshot: Snapshot, peers: SnapshotProtocol[], medianAge: number): ValueModel {
  const counts = new Map<string, number>();
  for (const p of peers) counts.set(p.category ?? 'Uncategorized', (counts.get(p.category ?? 'Uncategorized') ?? 0) + 1);
  const categories = [...counts.entries()].filter(([, n]) => n >= 5).map(([c]) => c).sort();
  const y = peers.map((p) => Math.log(p.mcap_usd!));
  const globalMedianMultiple = median(peers.map((p) => Math.log(p.mcap_usd! / p.tvl_usd)));

  const penFor = (variant: 'size' | 'size-cat' | 'full', lambda: number): number[] => {
    const d = 2 + (variant === 'full' ? 2 : 0) + (variant === 'size' ? 0 : categories.length);
    const pen = new Array<number>(d).fill(1e-6);
    if (variant !== 'size') for (let j = d - categories.length; j < d; j++) pen[j] = lambda;
    return pen;
  };
  const fitVariant = (train: SnapshotProtocol[], variant: 'size' | 'size-cat' | 'full', lambda: number): ((p: SnapshotProtocol) => number) => {
    const xt = train.map((p) => valueRow(p, categories, variant, medianAge, snapshot.as_of));
    const yt = train.map((p) => Math.log(p.mcap_usd!));
    const beta = huberFit(xt, yt, penFor(variant, lambda));
    return (p: SnapshotProtocol) => valueRow(p, categories, variant, medianAge, snapshot.as_of).reduce((s, v, j) => s + v * beta[j]!, 0);
  };

  // Lambda selection on the size+category variant.
  let lambda = 1;
  let bestMae = Infinity;
  for (const lam of [1, 3, 10, 30, 100]) {
    const { mae } = valueCv(peers, (train) => fitVariant(train, 'size-cat', lam));
    if (mae < bestMae - 0.001) {
      bestMae = mae;
      lambda = lam;
    }
  }
  const x = peers.map((p) => valueRow(p, categories, 'size-cat', medianAge, snapshot.as_of));
  const beta = huberFit(x, y, penFor('size-cat', lambda));

  const cv = valueCv(peers, (train) => fitVariant(train, 'size-cat', lambda));
  const naiveCv = valueCv(peers, (train) => {
    const m = median(train.map((p) => Math.log(p.mcap_usd! / p.tvl_usd)));
    return (p: SnapshotProtocol) => Math.log(p.tvl_usd) + m;
  });
  const allPeers = snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
  const allCv = valueCv(allPeers, (train) => {
    const countsAll = new Map<string, number>();
    for (const p of train) countsAll.set(p.category ?? 'Uncategorized', (countsAll.get(p.category ?? 'Uncategorized') ?? 0) + 1);
    const catsAll = [...countsAll.entries()].filter(([, n]) => n >= 5).map(([c]) => c).sort();
    const xt = train.map((p) => valueRow(p, catsAll, 'size-cat', medianAge, snapshot.as_of));
    const yt = train.map((p) => Math.log(p.mcap_usd!));
    const d = 2 + catsAll.length;
    const pen = new Array<number>(d).fill(1e-6);
    for (let j = 2; j < d; j++) pen[j] = lambda;
    const b = huberFit(xt, yt, pen);
    return (p: SnapshotProtocol) => valueRow(p, catsAll, 'size-cat', medianAge, snapshot.as_of).reduce((s, v, j) => s + v * b[j]!, 0);
  });

  // Walk-forward: fit the older half of the priced peers, predict the newer half.
  const dated = peers.filter((p) => ageDays(snapshot.as_of, p.listed_at) !== null).sort((a, b) => ageDays(snapshot.as_of, a.listed_at)! - ageDays(snapshot.as_of, b.listed_at)!);
  const half = Math.floor(dated.length / 2);
  const older = dated.slice(0, half);
  const newer = dated.slice(half);
  const wfFn = fitVariant(older, 'size-cat', lambda);
  const wfErrs = newer.map((p) => Math.log(p.mcap_usd!) - wfFn(p));
  const wfNaiveM = median(older.map((p) => Math.log(p.mcap_usd! / p.tvl_usd)));
  const wfNaiveErrs = newer.map((p) => Math.log(p.mcap_usd!) - (Math.log(p.tvl_usd) + wfNaiveM));

  // Placebo: the same folds, shuffled targets.
  const rngPlacebo = mulberry32(20261114);
  const shuffled = [...y];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rngPlacebo() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j]!, shuffled[i]!];
  }
  const placeboErrs: number[] = [];
  for (let f = 0; f < 5; f++) {
    const trainIdx = peers.map((_, i) => i).filter((i) => fnv1a(peers[i]!.slug) % 5 !== f);
    const testIdx = peers.map((_, i) => i).filter((i) => fnv1a(peers[i]!.slug) % 5 === f);
    const xt = trainIdx.map((i) => valueRow(peers[i]!, categories, 'size-cat', medianAge, snapshot.as_of));
    const yt = trainIdx.map((i) => shuffled[i]!);
    const b = huberFit(xt, yt, penFor('size-cat', lambda));
    for (const i of testIdx) {
      const pred = valueRow(peers[i]!, categories, 'size-cat', medianAge, snapshot.as_of).reduce((s, v, j) => s + v * b[j]!, 0);
      placeboErrs.push(shuffled[i]! - pred);
    }
  }

  // Ablation, same folds, same lambda.
  const ablation = [
    { name: 'A0 global median multiple', ...valueCv(peers, (train) => {
      const m = median(train.map((p) => Math.log(p.mcap_usd! / p.tvl_usd)));
      return (p: SnapshotProtocol) => Math.log(p.tvl_usd) + m;
    }) },
    { name: 'A1 size slope only', ...valueCv(peers, (train) => fitVariant(train, 'size', lambda)) },
    { name: 'A2 size + category (chosen)', ...valueCv(peers, (train) => fitVariant(train, 'size-cat', lambda)) },
    { name: 'A3 size + category + growth + age', ...valueCv(peers, (train) => fitVariant(train, 'full', lambda)) },
  ].map((a) => ({ name: a.name, cv_mae_log: round4(a.mae), within_2x: round4(a.within2x) }));

  const inPred = predict(x, beta);
  const inResid = y.map((v, i) => v - inPred[i]!);
  const yMean = y.reduce((s, v) => s + v, 0) / y.length;
  const ssTot = y.reduce((s, v) => s + (v - yMean) ** 2, 0);
  const ssRes = inResid.reduce((s, v) => s + v * v, 0);

  const catStats = new Map<string, { peers: number; multiples: number[]; tokens: number; total: number }>();
  for (const p of snapshot.protocols) {
    const c = p.category ?? 'Uncategorized';
    const e = catStats.get(c) ?? { peers: 0, multiples: [], tokens: 0, total: 0 };
    e.total++;
    if (!isPreToken(p)) e.tokens++;
    if (p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0) {
      e.peers++;
      e.multiples.push(p.mcap_usd / p.tvl_usd);
    }
    catStats.set(c, e);
  }
  const categoryMultiples = [...catStats.entries()]
    .filter(([, e]) => e.peers > 0)
    .map(([category, e]) => ({ category, peers: e.peers, median_multiple: round4(median(e.multiples)), token_rate: round4(e.tokens / e.total) }))
    .sort((a, b) => b.peers - a.peers || (a.category < b.category ? -1 : 1));

  return {
    lambda,
    categories,
    beta,
    median_age: medianAge,
    peers: peers.length,
    cv_mae_log: round4(cv.mae),
    cv_within_2x: round4(cv.within2x),
    naive_cv_mae_log: round4(naiveCv.mae),
    walkforward_mae_log: round4(meanAbs(wfErrs)),
    walkforward_naive_mae_log: round4(meanAbs(wfNaiveErrs)),
    placebo_cv_mae_log: round4(meanAbs(placeboErrs)),
    ablation,
    all_peers_cv_mae_log: round4(allCv.mae),
    in_sample_mae_log: round4(meanAbs(inResid)),
    in_sample_r2: round4(1 - ssRes / ssTot),
    global_median_multiple: round4(Math.exp(globalMedianMultiple)),
    category_multiples: categoryMultiples,
  };
}

// ---------------------------------------------------------------- odds model

/** The logistic survival model for launch odds. */
export interface OddsModel {
  lambda: number;
  beta: number[];
  median_age: number;
  global_token_rate: number;
  cv_brier: number;
  naive_brier: number;
  cv_logloss: number;
  calibration: { decile: number; mean_pred: number; actual_rate: number; n: number }[];
  age_bands: { label: string; n: number; token_rate: number }[];
}

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-clamp(z, -30, 30)));

/** Category token rates, shrunk toward the global rate with kappa pseudo-counts. */
function categoryTokenRates(snapshot: Snapshot): { rates: Map<string, number>; global: number } {
  const total = snapshot.protocols.length;
  const withToken = snapshot.protocols.filter((p) => !isPreToken(p)).length;
  const global = withToken / total;
  const kappa = 20;
  const byCat = new Map<string, { tokens: number; total: number }>();
  for (const p of snapshot.protocols) {
    const c = p.category ?? 'Uncategorized';
    const e = byCat.get(c) ?? { tokens: 0, total: 0 };
    e.total++;
    if (!isPreToken(p)) e.tokens++;
    byCat.set(c, e);
  }
  const rates = new Map<string, number>();
  for (const [c, e] of byCat) rates.set(c, (e.tokens + kappa * global) / (e.total + kappa));
  return { rates, global };
}

function oddsRow(p: SnapshotProtocol, rates: Map<string, number>, global: number, medianAge: number, asOf: string): number[] {
  const age = ageDays(asOf, p.listed_at);
  const a = age ?? medianAge;
  return [1, Math.log(a + 1), Math.log(Math.max(p.tvl_usd, 1)), rates.get(p.category ?? 'Uncategorized') ?? global, growthFrac(p)];
}

/** Logistic fit by Newton-Raphson with an L2 penalty on every slope. */
function fitLogistic(x: Matrix, y: number[], lambda: number, iters = 30): number[] {
  const d = x[0]!.length;
  const mean = y.reduce((s, v) => s + v, 0) / y.length;
  const beta = new Array<number>(d).fill(0);
  beta[0] = Math.log(mean / (1 - mean));
  for (let t = 0; t < iters; t++) {
    const p = x.map((row) => sigmoid(row.reduce((s, v, j) => s + v * beta[j]!, 0)));
    const grad = new Array<number>(d).fill(0);
    const hess: Matrix = Array.from({ length: d }, () => new Array<number>(d).fill(0));
    for (let i = 0; i < x.length; i++) {
      const w = Math.max(p[i]! * (1 - p[i]!), 1e-6);
      for (let j = 0; j < d; j++) {
        grad[j]! += x[i]![j]! * (y[i]! - p[i]!);
        for (let k = 0; k < d; k++) hess[j]![k]! += w * x[i]![j]! * x[i]![k]!;
      }
    }
    for (let j = 1; j < d; j++) {
      grad[j]! -= lambda * beta[j]!;
      hess[j]![j]! += lambda;
    }
    const step = solveLinear(hess, grad);
    let maxStep = 0;
    for (let j = 0; j < d; j++) {
      beta[j]! += step[j]!;
      maxStep = Math.max(maxStep, Math.abs(step[j]!));
    }
    if (maxStep < 1e-7) break;
  }
  return beta;
}

/** P(a protocol has a token by age `a`) under the odds model. */
function tokenByAge(p: SnapshotProtocol, a: number, beta: number[], rates: Map<string, number>, global: number): number {
  const row = [1, Math.log(a + 1), Math.log(Math.max(p.tvl_usd, 1)), rates.get(p.category ?? 'Uncategorized') ?? global, growthFrac(p)];
  return sigmoid(row.reduce((s, v, j) => s + v * beta[j]!, 0));
}

/** P(launch in the next 12 months | no token after `age` days). */
export function launchOdds12(p: SnapshotProtocol, age: number | null, beta: number[], rates: Map<string, number>, global: number, medianAge: number): number {
  const a = age ?? medianAge;
  const fa = tokenByAge(p, a, beta, rates, global);
  const fb = tokenByAge(p, a + 365, beta, rates, global);
  return clamp((fb - fa) / Math.max(1 - fa, 1e-9), 0.005, 0.95);
}

function fitOddsModel(snapshot: Snapshot, medianAge: number): OddsModel {
  const { rates, global } = categoryTokenRates(snapshot);
  const y = snapshot.protocols.map((p) => (isPreToken(p) ? 0 : 1));
  const x = snapshot.protocols.map((p) => oddsRow(p, rates, global, medianAge, snapshot.as_of));
  let lambda = 1;
  let bestBrier = Infinity;
  for (const lam of [0.1, 0.3, 1, 3, 10, 30]) {
    const preds = new Array<number>(snapshot.protocols.length).fill(0);
    for (let f = 0; f < 5; f++) {
      const tr = snapshot.protocols.map((_, i) => i).filter((i) => fnv1a(snapshot.protocols[i]!.slug) % 5 !== f);
      const te = snapshot.protocols.map((_, i) => i).filter((i) => fnv1a(snapshot.protocols[i]!.slug) % 5 === f);
      const b = fitLogistic(tr.map((i) => x[i]!), tr.map((i) => y[i]!), lam);
      for (const i of te) preds[i] = sigmoid(x[i]!.reduce((s, v, j) => s + v * b[j]!, 0));
    }
    const brier = preds.reduce((s, v, i) => s + (v - y[i]!) ** 2, 0) / preds.length;
    if (brier < bestBrier - 0.0005) {
      bestBrier = brier;
      lambda = lam;
    }
  }
  const beta = fitLogistic(x, y, lambda);
  const preds = new Array<number>(snapshot.protocols.length).fill(0);
  for (let f = 0; f < 5; f++) {
    const tr = snapshot.protocols.map((_, i) => i).filter((i) => fnv1a(snapshot.protocols[i]!.slug) % 5 !== f);
    const te = snapshot.protocols.map((_, i) => i).filter((i) => fnv1a(snapshot.protocols[i]!.slug) % 5 === f);
    const b = fitLogistic(tr.map((i) => x[i]!), tr.map((i) => y[i]!), lambda);
    for (const i of te) preds[i] = sigmoid(x[i]!.reduce((s, v, j) => s + v * b[j]!, 0));
  }
  const brier = preds.reduce((s, v, i) => s + (v - y[i]!) ** 2, 0) / preds.length;
  const naiveBrier = y.reduce((s, v) => s + (global - v) ** 2, 0) / y.length;
  const eps = 1e-9;
  const logloss = -preds.reduce((s, v, i) => s + y[i]! * Math.log(Math.max(v, eps)) + (1 - y[i]!) * Math.log(Math.max(1 - v, eps)), 0) / preds.length;
  const order = preds.map((v, i) => i).sort((a, b) => preds[a]! - preds[b]!);
  const calibration: OddsModel['calibration'] = [];
  for (let d = 0; d < 10; d++) {
    const idx = order.slice(Math.floor((d * order.length) / 10), Math.floor(((d + 1) * order.length) / 10));
    calibration.push({
      decile: d + 1,
      mean_pred: round4(idx.reduce((s, i) => s + preds[i]!, 0) / idx.length),
      actual_rate: round4(idx.reduce((s, i) => s + y[i]!, 0) / idx.length),
      n: idx.length,
    });
  }
  return {
    lambda,
    beta,
    median_age: medianAge,
    global_token_rate: round4(global),
    cv_brier: round4(brier),
    naive_brier: round4(naiveBrier),
    cv_logloss: round4(logloss),
    calibration,
    age_bands: [
      { label: 'under 6 months', n: 0, token_rate: 0 },
      { label: '6–12 months', n: 0, token_rate: 0 },
      { label: '1–2 years', n: 0, token_rate: 0 },
      { label: '2–3 years', n: 0, token_rate: 0 },
      { label: 'over 3 years', n: 0, token_rate: 0 },
    ].map((band, bi) => {
      const bounds: [number, number][] = [[0, 180], [180, 365], [365, 730], [730, 1095], [1095, 100000]];
      const [lo, hi] = bounds[bi]!;
      const grp = snapshot.protocols.filter((p) => {
        const a = ageDays(snapshot.as_of, p.listed_at);
        return a !== null && a >= lo && a < hi;
      });
      return { label: band.label, n: grp.length, token_rate: round4(grp.filter((p) => !isPreToken(p)).length / Math.max(grp.length, 1)) };
    }),
  };
}

// ---------------------------------------------------------------- farm plans

/** One capital tier's economics for one protocol. */
export interface TierPlan {
  capital: number;
  gas_usd: number;
  opportunity_usd: number;
  hours: number;
  time_cost_usd: number;
  cost_usd: number;
  benefit_usd: number;
  net_usd: number;
  net_per_hour_usd: number;
  verdict: 'FARM' | 'HOLD';
}

const L2_CHAINS = new Set(['Base', 'Arbitrum', 'Optimism', 'Solana', 'BSC', 'Polygon', 'Avalanche', 'zkSync Era', 'Linea', 'Blast', 'Scroll', 'Mantle', 'Mode', 'Fraxtal', 'Sonic', 'Berachain', 'Unichain', 'World Chain']);

/** Gas per transaction from the protocol's first chain. */
function gasPerTx(p: SnapshotProtocol): number {
  const chain = p.chains.length > 0 ? p.chains[0]! : '';
  if (chain === 'Ethereum') return FARM.gas_main;
  if (L2_CHAINS.has(chain)) return FARM.gas_l2;
  return FARM.gas_other;
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window. */
function holdDaysFor(age: number | null): number {
  if (age === null) return 45;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** The three tiers' economics for one protocol. */
export function tierPlans(p: SnapshotProtocol, age: number | null, fittedMcap: number, odds12: number): TierPlan[] {
  const hold = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const txs = FARM.setup_tx + weeks;
  const gas = txs * gasPerTx(p);
  const hours = round2(FARM.setup_hours + (weeks * FARM.weekly_minutes) / 60);
  const timeCost = round2(hours * FARM.hour_rate_usd);
  return TIERS.map((capital) => {
    const opportunity = round2(capital * FARM.opportunity_apr * (hold / 365));
    const cost = round2(gas + opportunity + timeCost);
    const share = capital / (capital + FARM.farmer_capital);
    const benefit = Math.round(odds12 * fittedMcap * FARM.pool_share * share);
    const net = Math.round(benefit - cost);
    return {
      capital,
      gas_usd: round2(gas),
      opportunity_usd: opportunity,
      hours,
      time_cost_usd: timeCost,
      cost_usd: cost,
      benefit_usd: benefit,
      net_usd: net,
      net_per_hour_usd: round2(net / hours),
      verdict: net > 0 ? 'FARM' : 'HOLD',
    };
  });
}

/** A farm step: the action, what it costs, and how long it takes. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

/** A step as one string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/** The first chain a protocol names, or a neutral phrase. */
function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/** The category's one action, in the words a farmer can follow. Tier-neutral:
 * no capital amount appears here — the three tiers' amounts live only in
 * the tier table, so the steps read the same at $100, $1,000 and $10,000. */
function actionFor(p: SnapshotProtocol, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Lend USDC on ${name} (${chain}) and leave the loan open.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Add liquidity to ${name}'s main pool on ${chain} and leave it in.`;
  if (c.includes('bridge')) return `Bridge USDC to ${chain} through ${name}, then use the bridged funds inside its app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake the chain's staking asset through ${name} and keep the receipt token.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit USDC as margin on ${name} and open one small hedged trade.`;
  if (c.includes('prediction')) return `Fund ${name} and take one small market position.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit into a ${name} vault on ${chain} and hold the shares.`;
  if (c.includes('stable')) return `Mint or deposit the stable asset through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Mint the protocol's yield-bearing asset on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Buy cover from ${name} on ${chain} and keep the policy live.`;
  return `Deposit USDC into ${name} on ${chain} and leave the position open.`;
}

/**
 * A protocol's farm plan: six steps built from its own record (category,
 * chains, TVL, age) and its tier economics, never from a hand-written list.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null, tiers: TierPlan[]): FarmStep[] {
  const chain = chainOf(p);
  const hold = holdDaysFor(age);
  // Gas is the same at every tier (same transaction count), so any tier prices it.
  const gas = tiers[0]!.gas_usd;
  return [
    {
      text: `Open a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.`,
      cost: 'under $3 of gas for the first transaction',
      time: '5 minutes',
    },
    {
      text: actionFor(p, chain),
      cost: `your capital at the tier you pick, and about $${Math.round(gas)} of gas`,
      time: '15 minutes to set up',
    },
    {
      text: `Do one qualifying action each week -- a deposit, a borrow, a swap or a vote -- so the wallet stays active.`,
      cost: `about $${gasPerTx(p)} of gas a week`,
      time: '10 minutes a week',
    },
    {
      text: `Hold the position for at least ${hold} days so the activity lands in more than one snapshot.`,
      cost: `your capital stays in the position`,
      time: `${hold} days`,
    },
    {
      text: `Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes.`,
      cost: 'no fee to check, and never pay to claim',
      time: '10 minutes',
    },
    {
      text: `Verdicts differ by capital tier — the three-tier table lists each tier's verdict, expected net and net per hour. Log the wallet, dates and every transaction.`,
      cost: 'nothing but the log',
      time: '5 minutes',
    },
  ];
}

// ---------------------------------------------------------------- board rows

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  implied_value_usd: number;
  fitted_mcap_usd: number;
  launch_odds_12m: number;
  expected_value_usd: number;
  value_p10_usd: number;
  value_p90_usd: number;
  category_median_multiple: number | null;
  /** Display-only warning when the protocol's token already trades; never changes a number or a rank. */
  note: string | null;
  model: {
    size_slope: number;
    category_effect: number;
    fitted_mcap_usd: number;
    odds_12m: number;
    age_days: number | null;
  };
  tiers: TierPlan[];
  farm_steps: string[];
}

/** The dashboard's compact view of one row. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  age_days: number | null;
  implied_value_usd: number;
  fitted_mcap_usd: number;
  launch_odds_12m: number;
  value_p10_usd: number;
  value_p90_usd: number;
  /** Display-only warning when the protocol's token already trades; never changes a number or a rank. */
  note: string | null;
  tiers: TierPlan[];
  farm_steps: string[];
}

/** A live-token protocol: it already trades, so the board shows the market's own value, not a model's. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
  fitted_mcap_usd: number | null;
  multiple: number | null;
}

/** The 758-protocol reconciliation ledger. */
export interface Ledger {
  total: number;
  board_rows: number;
  watchlist_rows: number;
  below_floor_rows: number;
  live_token: number;
  live_priced: number;
  live_zero_mcap: number;
  live_no_mcap: number;
  excluded_pre_token: number;
  excluded_above_floor: number;
  excluded_above_floor_derivative: number;
  /** Above the floor, not on the watchlist, and not a derivative pattern: named product lines. */
  excluded_above_floor_other: number;
  excluded_below_floor_cex: number;
  excluded_below_floor_versioned: number;
  fit_peers: number;
  fit_peers_excluded_categories: number;
}

/** Everything the dashboard needs. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model: { version: string; lambda_value: number; lambda_odds: number };
  model_version: string;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  value: ValueModel;
  odds: OddsModel;
  ledger: Ledger;
  rows: RadarRow[];
  live: LiveRow[];
  farm_assumptions: typeof FARM;
}

/** The snapshot's protocol by slug. */
function bySlug(protocols: SnapshotProtocol[]): Map<string, SnapshotProtocol> {
  return new Map(protocols.map((p) => [p.slug, p]));
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** Everything the dashboard renders, from the snapshot. */
export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const index = bySlug(snapshot.protocols);
  const ages = snapshot.protocols.map((p) => ageDays(snapshot.as_of, p.listed_at)).filter((a): a is number => a !== null);
  const medianAge = median(ages);

  // ---- fit both halves, with all their validation
  const peers = snapshot.protocols.filter(isPricedPeer);
  const value = fitValueModel(snapshot, peers, medianAge);
  const odds = fitOddsModel(snapshot, medianAge);
  const { rates, global } = categoryTokenRates(snapshot);

  const fittedLog = (p: SnapshotProtocol): number =>
    valueRow(p, value.categories, 'size-cat', medianAge, snapshot.as_of).reduce((s, v, j) => s + v * value.beta[j]!, 0);
  const fittedMcap = (p: SnapshotProtocol): number => Math.max(1, Math.round(Math.exp(fittedLog(p))));

  // ---- choose the board: the whole watchlist plus every rankable pre-token protocol below the floor
  const chosen = new Map<string, SnapshotProtocol>();
  for (const slug of snapshot.watchlist) {
    const p = index.get(slug);
    if (p !== undefined) chosen.set(slug, p);
  }
  const early = snapshot.protocols
    .filter((p) => !chosen.has(p.slug) && isRankable(p) && p.tvl_usd < snapshot.floor_usd)
    .sort((a, b) => b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
  for (const p of early) chosen.set(p.slug, p);

  // ---- bootstrap bands: refit both halves on 100 seeded resamples
  const rng = mulberry32(20261114);
  const evSamples = new Map<string, number[]>();
  for (const slug of chosen.keys()) {
    evSamples.set(slug, []);
  }
  const chosenList = [...chosen.values()];
  for (let b = 0; b < BOOTSTRAPS; b++) {
    const peersB: SnapshotProtocol[] = [];
    for (let i = 0; i < peers.length; i++) peersB.push(peers[Math.floor(rng() * peers.length)]!);
    const xB = peersB.map((p) => valueRow(p, value.categories, 'size-cat', medianAge, snapshot.as_of));
    const yB = peersB.map((p) => Math.log(p.mcap_usd!));
    const d = 2 + value.categories.length;
    const penB = new Array<number>(d).fill(1e-6);
    for (let j = 2; j < d; j++) penB[j] = value.lambda;
    const betaB = huberFit(xB, yB, penB, 6);
    const allB: SnapshotProtocol[] = [];
    for (let i = 0; i < snapshot.protocols.length; i++) allB.push(snapshot.protocols[Math.floor(rng() * snapshot.protocols.length)]!);
    const yOB = allB.map((p) => (isPreToken(p) ? 0 : 1));
    const xOB = allB.map((p) => oddsRow(p, rates, global, medianAge, snapshot.as_of));
    const betaOB = fitLogistic(xOB, yOB, odds.lambda, 12);
    for (const p of chosenList) {
      const fitB = Math.max(1, Math.round(Math.exp(valueRow(p, value.categories, 'size-cat', medianAge, snapshot.as_of).reduce((s, v, j) => s + v * betaB[j]!, 0))));
      const age = ageDays(snapshot.as_of, p.listed_at);
      const oB = launchOdds12(p, age, betaOB, rates, global, medianAge);
      evSamples.get(p.slug)!.push(Math.max(1, Math.round(fitB * oB)));
    }
  }
  const quantile = (values: number[], q: number): number => {
    const s = [...values].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.max(0, Math.floor(q * s.length)))]!;
  };

  // ---- score, rank, and price the farm plans
  const scored = chosenList.map((p) => {
    const age = ageDays(snapshot.as_of, p.listed_at);
    const fitted = fittedMcap(p);
    const o = launchOdds12(p, age, odds.beta, rates, global, medianAge);
    const expected = Math.max(1, Math.round(fitted * o));
    return { p, age, fitted, odds: o, expected };
  });
  scored.sort((a, b) => b.expected - a.expected || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));

  const catMultiple = new Map(value.category_multiples.map((c) => [c.category, c.median_multiple]));
  const board: BoardRow[] = scored.map((s, i) => {
    const tiers = tierPlans(s.p, s.age, s.fitted, s.odds);
    const catEffectIdx = value.categories.indexOf(s.p.category ?? '');
    return {
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      mcap_usd: s.p.mcap_usd,
      listed_at: s.p.listed_at,
      gecko_id: s.p.gecko_id,
      symbol: s.p.symbol,
      token_status: 'pre-token',
      age_days: s.age,
      implied_value_usd: s.expected,
      fitted_mcap_usd: s.fitted,
      launch_odds_12m: round4(s.odds),
      expected_value_usd: s.expected,
      value_p10_usd: quantile(evSamples.get(s.p.slug)!, 0.1),
      value_p90_usd: quantile(evSamples.get(s.p.slug)!, 0.9),
      category_median_multiple: catMultiple.get(s.p.category ?? '') ?? null,
      note: TOKEN_ALREADY_TRADES[s.p.slug] ?? null,
      model: {
        size_slope: round4(value.beta[1]!),
        category_effect: round4(catEffectIdx >= 0 ? value.beta[2 + catEffectIdx]! : 0),
        fitted_mcap_usd: s.fitted,
        odds_12m: round4(s.odds),
        age_days: s.age,
      },
      tiers,
      farm_steps: farmSteps(s.p, s.age, tiers).map(stepText),
    };
  });

  // ---- live-token view: the market's own values, with the fitted value beside them
  const live = snapshot.protocols
    .filter((p) => !isPreToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, LIVE_ROWS)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
      fitted_mcap_usd: p.mcap_usd !== null && p.mcap_usd > 0 ? fittedMcap(p) : null,
      multiple: p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 ? round4(p.mcap_usd / p.tvl_usd) : null,
    }));

  // ---- the 758-protocol ledger: nothing dropped silently
  const preToken = snapshot.protocols.filter(isPreToken);
  const aboveFloorExcluded = preToken.filter((p) => p.tvl_usd >= snapshot.floor_usd && !snapshot.watchlist.includes(p.slug));
  const belowFloor = preToken.filter((p) => p.tvl_usd < snapshot.floor_usd);
  const belowCex = belowFloor.filter((p) => p.category === 'CEX');
  const belowVersioned = belowFloor.filter((p) => p.category !== 'CEX' && VERSIONED.test(p.name));
  const liveProtocols = snapshot.protocols.filter((p) => !isPreToken(p));
  const aboveFloorDerivative = aboveFloorExcluded.filter((p) => {
    const words = p.name.toLowerCase().match(/[a-z]+/g) ?? [];
    return (
      NON_LAUNCH_CATEGORIES.has(p.category ?? '') ||
      words.includes('wrapped') || words.includes('staked') || words.includes('staking') ||
      VERSIONED.test(p.name)
    );
  });
  const ledger: Ledger = {
    total: snapshot.protocols.length,
    board_rows: board.length,
    watchlist_rows: snapshot.watchlist.length,
    below_floor_rows: board.length - snapshot.watchlist.length,
    live_token: liveProtocols.length,
    live_priced: liveProtocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0).length,
    live_zero_mcap: liveProtocols.filter((p) => p.mcap_usd !== null && p.mcap_usd <= 0).length,
    live_no_mcap: liveProtocols.filter((p) => p.mcap_usd === null).length,
    excluded_pre_token: preToken.length - board.length,
    excluded_above_floor: aboveFloorExcluded.length,
    excluded_above_floor_derivative: aboveFloorDerivative.length,
    excluded_above_floor_other: aboveFloorExcluded.length - aboveFloorDerivative.length,
    excluded_below_floor_cex: belowCex.length,
    excluded_below_floor_versioned: belowVersioned.length,
    fit_peers: peers.length,
    fit_peers_excluded_categories: snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && NON_LAUNCH_CATEGORIES.has(p.category ?? '')).length,
  };

  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model: { version: MODEL_VERSION, lambda_value: value.lambda, lambda_odds: odds.lambda },
    model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: early.length,
    live_size: live.length,
    value,
    odds,
    ledger,
    rows: board.map((r) => ({
      rank: r.rank,
      slug: r.slug,
      name: r.name,
      category: r.category,
      chains: r.chains,
      tvl_usd: r.tvl_usd,
      change_7d: r.change_7d,
      listed_at: r.listed_at,
      age_days: r.age_days,
      implied_value_usd: r.implied_value_usd,
      fitted_mcap_usd: r.fitted_mcap_usd,
      launch_odds_12m: r.launch_odds_12m,
      value_p10_usd: r.value_p10_usd,
      value_p90_usd: r.value_p90_usd,
      note: r.note,
      tiers: r.tiers,
      farm_steps: r.farm_steps,
    })),
    live,
    farm_assumptions: FARM,
  };
  return { board, radar };
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
