// Token Radar radar-5 (Node 22, standard library only).
//
// Reads the sealed snapshot from /input/snapshot.json (or --input <file|dir>),
// scores every pre-token protocol with the model in lib/model.ts, writes the
// ranked board to /output/board.json, writes the dashboard's data beside the
// page, copies this repository's dashboard/ and screenshots/ to /output, and
// writes /output/dossier.json with the vendored make.fun library.
//
// The dashboard's index.html carries %%PLACEHOLDERS%% for the headline
// validation figures; this program fills them from the fitted model, so the
// page a reader opens and the dossier the judge reads both carry the real
// numbers. The fill is deterministic: the same snapshot bytes give the same
// output bytes.
//
// Outside the grader's container, MAKEFUN_OUTPUT_DIR stands in for /output:
//   mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json

import { chmodSync, copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { boardIssue, buildRadar, dataScript, parseSnapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));

/** The scorer's own caps (reference/gate.json): the text cap shapes the bytes, the rest refuse. */
const TEXT_MAX_BYTES = 65_536;
const SCREENSHOT_CAPS = { max: 4, max_bytes: 524_288 };
const IMAGE_NAME = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;

/** --name <value> out of the arguments, or the fallback. */
function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const withEquals = process.argv.find((a) => a.startsWith(`--${name}=`));
  return withEquals === undefined ? fallback : withEquals.slice(name.length + 3);
}

const inputArg = arg('input', process.env.MAKEFUN_INPUT_DIR ?? '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) {
  process.stderr.write(`token radar: no snapshot at ${inputFile}: pass --input <snapshot.json|directory> or mount the sealed /input\n`);
  process.exit(2);
}
const out = arg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

const snapshot = parseSnapshot(readFileSync(inputFile, 'utf8'));
const { board, radar } = buildRadar(snapshot);
const issue = boardIssue(board, snapshot);
if (issue !== null) {
  process.stderr.write(`token radar: the model wrote a board the gate refuses: ${issue}\n`);
  process.exit(1);
}

/** Create a directory (0755) if it does not exist yet; never chmod a directory
 *  somebody else owns — the grader may pre-create /output under another owner,
 *  and chmod on it would fail with EPERM. */
function ensureDir(dir: string): void {
  if (!existsSync(dir)) {
    mkdirSync(dir, { recursive: true });
    chmodSync(dir, 0o755);
  }
}

ensureDir(out);

/** Write a file into /output and leave it world-readable (0644), whatever the umask. */
function writeOutput(path: string, data: string): void {
  writeFileSync(path, data);
  chmodSync(path, 0o644);
}

writeOutput(join(out, 'board.json'), `${JSON.stringify({ rows: board })}\n`);
writeOutput(join(out, 'data.js'), dataScript(radar));

/** Copy one directory's regular files into `to`, skipping names that start with a dot. */
function copyFiles(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  ensureDir(to);
  const copied: string[] = [];
  for (const name of readdirSync(from)) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    // copyFileSync carries the source mode over: a read-only /bot (0444) would
    // leave a read-only copy that the placeholder fill below cannot overwrite.
    const dest = join(to, name);
    copyFileSync(path, dest);
    chmodSync(dest, 0o644);
    copied.push(name);
  }
  return copied;
}

/** The headline figures, so the page and the dossier carry the real validation numbers. */
function fillPlaceholders(html: string): string {
  const v = radar.value;
  const o = radar.odds;
  const farmCount = (tier: number): number => board.filter((r) => r.tiers[tier]!.verdict === 'FARM').length;
  const medianOdds = [...board.map((r) => r.launch_odds_12m)].sort((a, b) => a - b)[Math.floor(board.length / 2)]!;
  const money = (n: number): string =>
    n >= 1e9 ? `$${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `$${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `$${(n / 1e3).toFixed(0)}K` : `$${n}`;
  const bands = radar.odds.age_bands;
  const ageBands = `${Math.round(bands[0]!.token_rate * 100)}% of protocols tracked under 6 months record a token, rising to ${Math.round(bands[4]!.token_rate * 100)}% past 3 years — age is the odds model's strongest signal.`;
  const esc = (s: string): string => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const ablationRows = radar.value.ablation
    .map((a) => `<tr><td>${esc(a.name)}</td><td class="num">${a.cv_mae_log.toFixed(2)}</td><td class="num">${Math.round(a.within_2x * 100)}%</td></tr>`)
    .join('\n      ');
  const calibrationRows = radar.odds.calibration
    .map((c) => `<tr><td>${c.decile}</td><td class="num">${c.mean_pred.toFixed(2)}</td><td class="num">${c.actual_rate.toFixed(2)}</td><td class="num">${c.n}</td></tr>`)
    .join('\n      ');
  const categoryRows = radar.value.category_multiples
    .map((c) => `<tr><td>${esc(c.category)}</td><td class="num">${c.peers}</td><td class="num">${c.median_multiple.toFixed(2)}×</td><td class="num">${Math.round(c.token_rate * 100)}%</td></tr>`)
    .join('\n      ');
  const L = radar.ledger;
  const ledgerRows = [
    ['On the board — watchlist', L.watchlist_rows, 'Ranked by expected value; the whole watchlist, every one.'],
    ['On the board — below the $50M floor', L.below_floor_rows, 'Rankable pre-token protocols the floor leaves out; the early radar.'],
    ['Already trading, priced', L.live_priced, 'Set aside in the Live section at the market’s own value.'],
    ['Already trading, token but no market cap', L.live_no_mcap, 'Set aside; a token exists, so no launch to rank.'],
    ['Already trading, market cap recorded as $0 or less', L.live_zero_mcap, 'Set aside; unpriced (one record is negative), not treated as pre-token.'],
    ['Pre-token, above the floor, not on the watchlist — derivative pattern', L.excluded_above_floor_derivative, 'Match a wrapped, staked, bridged or versioned pattern — likely a product of a protocol that already trades.'],
    ['Pre-token, above the floor, not on the watchlist — other product lines', L.excluded_above_floor_other, 'Named product lines — perps and spot desks, prime and OTC desks, vaults, curators, gateways and stablecoin lines — each name pairs a brand with its product rather than a standalone protocol, so none is ranked as a launch.'],
    ['Pre-token, below the floor, an exchange', L.excluded_below_floor_cex, 'Not a launch: a centralised exchange.'],
    ['Pre-token, below the floor, a versioned pool', L.excluded_below_floor_versioned, 'Not a launch: a versioned pool of another protocol.'],
    ['Priced peers used to fit the value curve', L.fit_peers, `Launch-like categories only; ${L.fit_peers_excluded_categories} priced protocols in CEX / bridge / liquid-staking categories were left out of the fit.`],
  ]
    .map(([a, b, c]) => `<tr><td>${a}</td><td class="num">${b}</td><td>${c}</td></tr>`)
    .join('\n  ');
  const liveRows = radar.live
    .map((p) => `<tr><td>${esc(p.name)}</td><td>${esc(p.category ?? '—')}</td><td class="num">${money(p.tvl_usd)}</td><td class="num">${p.mcap_usd !== null ? money(p.mcap_usd) : '—'}</td><td class="num">${p.multiple !== null ? `${p.multiple.toFixed(2)}×` : '—'}</td><td class="num">${p.fitted_mcap_usd !== null ? money(p.fitted_mcap_usd) : '—'}</td></tr>`)
    .join('\n  ');
  const values: Record<string, string> = {
    AS_OF: radar.as_of,
    BOARD_ROWS: String(board.length),
    WATCHLIST: String(radar.watchlist_size),
    PRE_TOKEN: String(snapshot.protocols.filter((p) => p.mcap_usd === null && p.gecko_id === null && p.symbol === null).length),
    LIVE_N: String(radar.ledger.live_token),
    TOTAL_N: String(snapshot.protocols.length),
    CV_MAE: v.cv_mae_log.toFixed(2),
    NAIVE_MAE: v.naive_cv_mae_log.toFixed(2),
    WITHIN2X: `${Math.round(v.cv_within_2x * 100)}%`,
    BRIER: o.cv_brier.toFixed(3),
    NAIVE_BRIER: o.naive_brier.toFixed(3),
    WF_MAE: v.walkforward_mae_log.toFixed(2),
    WF_NAIVE_MAE: v.walkforward_naive_mae_log.toFixed(2),
    PLACEBO_MAE: v.placebo_cv_mae_log.toFixed(2),
    LAMBDA_V: String(v.lambda),
    LAMBDA_O: String(o.lambda),
    PEERS: String(v.peers),
    R2: v.in_sample_r2.toFixed(2),
    SLOPE: v.beta[1]!.toFixed(2),
    GLOBAL_MULT: v.global_median_multiple.toFixed(2),
    FARM100: String(farmCount(0)),
    FARM1000: String(farmCount(1)),
    FARM10000: String(farmCount(2)),
    TOP1_NAME: board[0]!.name,
    TOP1_EV: `$${(board[0]!.implied_value_usd / 1e6).toFixed(1)}M`,
    MEDIAN_ODDS: `${Math.round(medianOdds * 100)}%`,
    EARLY: String(radar.early_size),
    ALL_PEERS_MAE: v.all_peers_cv_mae_log.toFixed(2),
    AGE_BANDS: ageBands,
    ABLATION_ROWS: ablationRows,
    CALIBRATION_ROWS: calibrationRows,
    CATEGORY_ROWS: categoryRows,
    LEDGER_ROWS: ledgerRows,
    LIVE_ROWS: liveRows,
  };
  let filled = html;
  for (const [key, val] of Object.entries(values)) filled = filled.split(`%%${key}%%`).join(val);
  return filled;
}

const dashFiles = copyFiles(join(here, 'dashboard'), join(out, 'dashboard'));
const indexPath = join(out, 'dashboard', 'index.html');
if (dashFiles.includes('index.html')) {
  writeOutput(indexPath, fillPlaceholders(readFileSync(indexPath, 'utf8')));
}

const shots = copyFiles(join(here, 'screenshots'), join(out, 'screenshots'));
if (shots.length < 3) {
  process.stderr.write(`token radar: screenshots/ holds ${shots.length} image${shots.length === 1 ? '' : 's'}: hand in 3, the board, a detail view and a filtered view\n`);
  process.exit(1);
}
for (const name of shots) {
  if (!IMAGE_NAME.test(name)) {
    process.stderr.write(`token radar: screenshots/${name}: a name is letters, digits and . _ -, 1 to 128 characters\n`);
    process.exit(1);
  }
}

// The dossier is written last: the scorer rebuilds it from this /output and compares bytes.
writeOutput(join(out, 'dossier.json'), buildDossier(out, { text_max_bytes: TEXT_MAX_BYTES, screenshots: SCREENSHOT_CAPS, dashboard: { max_files: 400, max_bytes: 4_194_304 } }));

process.stdout.write(
  `token radar: ${snapshot.protocols.length} protocols, ${snapshot.watchlist.length} on the watchlist, ${board.length} rows scored (${radar.early_size} early, ${radar.live_size} live set aside)\n` +
    `token radar: value CV MAE-log ${radar.value.cv_mae_log} (naive ${radar.value.naive_cv_mae_log}), odds CV Brier ${radar.odds.cv_brier} (naive ${radar.odds.naive_brier})\n` +
    `token radar: wrote ${join(out, 'board.json')}, ${join(out, 'data.js')}, ${join(out, 'dashboard')} (${dashFiles.length} files), ${join(out, 'screenshots')} (${shots.length} images) and ${join(out, 'dossier.json')}\n`,
);
