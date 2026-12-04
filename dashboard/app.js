// Token Radar dashboard: filter, sort, detail. Static page, no network:
// every figure comes from window.RADAR, written by main.ts from the snapshot.
(function () {
  'use strict';
  var R = window.RADAR;
  var rows = R.rows;
  var params = new URLSearchParams(location.search);
  var state = {
    q: params.get('q') || '',
    cat: params.get('cat') || '',
    chain: params.get('chain') || '',
    minOdds: parseInt(params.get('min-odds') || '0', 10) || 0,
    minEv: parseInt(params.get('min-ev') || '0', 10) || 0,
    sort: params.get('sort') || 'ev',
    tier: parseInt(params.get('tier') || '1', 10) || 0,
    limit: 25,
    detail: params.get('detail') || null,
  };
  // Screenshot presets: ?shot=detail opens rank 1, ?shot=filtered shows a worked filter.
  if (params.get('shot') === 'detail') state.detail = state.detail || rows[0].slug;
  if (params.get('shot') === 'filtered') {
    state.cat = 'Dexs'; state.minOdds = 15; state.tier = 2; state.sort = 'ev';
  }
  if (state.tier < 0 || state.tier > 2) state.tier = 1;

  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function money(n) {
    if (n == null) return '—';
    if (n >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (n >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (n >= 1e3) return '$' + (n / 1e3).toFixed(0) + 'K';
    return '$' + Math.round(n);
  }
  function signed(n, suffix) { return (n > 0 ? '+' : '') + n.toFixed(1) + (suffix || ''); }

  // ---- filter controls
  var cats = [], chains = [];
  rows.forEach(function (r) {
    if (cats.indexOf(r.category) < 0 && r.category) cats.push(r.category);
    r.chains.forEach(function (c) { if (chains.indexOf(c) < 0) chains.push(c); });
  });
  cats.sort(); chains.sort();
  var catSel = $('cat'), chainSel = $('chain');
  cats.forEach(function (c) { var o = document.createElement('option'); o.value = c; o.textContent = c; catSel.appendChild(o); });
  chains.forEach(function (c) { var o = document.createElement('option'); o.value = c; o.textContent = c; chainSel.appendChild(o); });
  $('q').value = state.q; catSel.value = state.cat; chainSel.value = state.chain;
  $('min-odds').value = String(state.minOdds);
  $('odds-out').textContent = state.minOdds + '%';
  $('min-ev').value = String(state.minEv);
  $('sort').value = state.sort;
  document.querySelectorAll('.tiers button').forEach(function (b) {
    b.classList.toggle('on', parseInt(b.getAttribute('data-tier'), 10) === state.tier);
    b.addEventListener('click', function () { state.tier = parseInt(b.getAttribute('data-tier'), 10); render(); });
  });

  function filtered() {
    var q = state.q.trim().toLowerCase();
    var list = rows.filter(function (r) {
      if (q && r.name.toLowerCase().indexOf(q) < 0 && r.slug.toLowerCase().indexOf(q) < 0) return false;
      if (state.cat && r.category !== state.cat) return false;
      if (state.chain && r.chains.indexOf(state.chain) < 0) return false;
      if (r.launch_odds_12m * 100 < state.minOdds) return false;
      if (r.implied_value_usd < state.minEv) return false;
      return true;
    });
    var key = state.sort;
    list.sort(function (a, b) {
      if (key === 'fitted') return b.fitted_mcap_usd - a.fitted_mcap_usd;
      if (key === 'odds') return b.launch_odds_12m - a.launch_odds_12m;
      if (key === 'tvl') return b.tvl_usd - a.tvl_usd;
      if (key === 'growth') return (b.change_7d == null ? -1e9 : b.change_7d) - (a.change_7d == null ? -1e9 : a.change_7d);
      if (key === 'age') return (b.age_days == null ? -1 : b.age_days) - (a.age_days == null ? -1 : a.age_days);
      return b.implied_value_usd - a.implied_value_usd;
    });
    return list;
  }

  function rangeBar(r) {
    var max = Math.max.apply(null, rows.map(function (x) { return x.value_p90_usd; }));
    var lo = Math.max(0, (r.value_p10_usd / max) * 100);
    var hi = Math.min(100, (r.value_p90_usd / max) * 100);
    var at = Math.min(100, (r.implied_value_usd / max) * 100);
    return '<div class="rng"><span>' + money(r.value_p10_usd) + '</span><span>' + money(r.value_p90_usd) + '</span></div>' +
      '<div class="bar"><i style="left:' + lo.toFixed(1) + '%;width:' + Math.max(1, hi - lo).toFixed(1) + '%"></i>' +
      '<em style="left:' + at.toFixed(1) + '%"></em></div>';
  }

  function render() {
    var list = filtered();
    var shown = list.slice(0, state.limit);
    $('count').textContent = '— showing ' + shown.length + ' of ' + list.length + ' matching (' + rows.length + ' on the board)';
    $('more').style.display = list.length > state.limit ? '' : 'none';
    document.querySelectorAll('.tiers button').forEach(function (b) {
      b.classList.toggle('on', parseInt(b.getAttribute('data-tier'), 10) === state.tier);
    });
    $('board-body').innerHTML = shown.map(function (r) {
      var t = r.tiers[state.tier];
      var g = r.change_7d;
      return '<tr data-slug="' + esc(r.slug) + '"' + (state.detail === r.slug ? ' class="sel"' : '') + '>' +
        '<td class="num">' + r.rank + '</td>' +
        '<td><span class="name">' + esc(r.name) + '</span><br><span class="slug">' + esc(r.slug) + '</span>' + (r.note ? '<span class="notetag">⚠ TOKEN ALREADY TRADES</span>' : '') + '</td>' +
        '<td>' + esc(r.category || '—') + '</td>' +
        '<td>' + esc(r.chains.slice(0, 2).join(', ') || '—') + '</td>' +
        '<td class="num">' + money(r.tvl_usd) + '</td>' +
        '<td class="num ' + (g == null ? '' : g >= 0 ? 'pos' : 'neg') + '">' + (g == null ? '—' : signed(g, '%')) + '</td>' +
        '<td class="num">' + (r.age_days == null ? '—' : r.age_days + 'd') + '</td>' +
        '<td class="num">' + money(r.fitted_mcap_usd) + '</td>' +
        '<td class="num">' + Math.round(r.launch_odds_12m * 100) + '%</td>' +
        '<td class="num"><b>' + money(r.implied_value_usd) + '</b></td>' +
        '<td class="range-cell">' + rangeBar(r) + '</td>' +
        '<td class="num"><span class="badge ' + t.verdict.toLowerCase() + '">' + t.verdict + '</span></td>' +
        '<td class="num ' + (t.net_per_hour_usd >= 0 ? 'pos' : 'neg') + '">' + (t.net_per_hour_usd >= 0 ? '+' : '') + '$' + t.net_per_hour_usd + '/h</td>' +
        '</tr>';
    }).join('');
    document.querySelectorAll('#board-body tr').forEach(function (tr) {
      tr.addEventListener('click', function () { openDetail(tr.getAttribute('data-slug')); });
    });
    renderDetail();
  }

  function openDetail(slug) {
    state.detail = slug;
    render();
    var el = $('detail');
    if (el && !el.hidden) el.scrollIntoView({ block: 'nearest' });
  }

  function renderDetail() {
    var el = $('detail');
    var r = rows.filter(function (x) { return x.slug === state.detail; })[0];
    if (!r) { el.hidden = true; el.innerHTML = ''; return; }
    var t = r.tiers;
    var tierRows = t.map(function (x) {
      return '<tr><td>$' + x.capital.toLocaleString('en-US') + '</td>' +
        '<td class="num">$' + x.cost_usd.toLocaleString('en-US') + '</td>' +
        '<td class="num">$' + x.benefit_usd.toLocaleString('en-US') + '</td>' +
        '<td class="num">' + (x.net_usd >= 0 ? '+' : '−') + '$' + Math.abs(x.net_usd).toLocaleString('en-US') + '</td>' +
        '<td class="num">' + (x.net_per_hour_usd >= 0 ? '+' : '') + '$' + x.net_per_hour_usd + '/h</td>' +
        '<td class="num"><span class="badge ' + x.verdict.toLowerCase() + '">' + x.verdict + '</span></td></tr>';
    }).join('');
    el.hidden = false;
    el.innerHTML =
      '<button class="close" id="detail-close">Close ✕</button>' +
      '<h2>#' + r.rank + ' ' + esc(r.name) + (r.note ? ' <span class="notetag">⚠ TOKEN ALREADY TRADES</span>' : '') + '<span class="cat">' + esc(r.category || 'Uncategorized') + ' · ' + esc(r.chains.join(', ') || '—') + '</span></h2>' +
      (r.note ? '<p class="note">⚠ ' + esc(r.note) + '</p>' : '') +
      '<div class="facts">' +
      '<span>TVL <b>' + money(r.tvl_usd) + '</b></span>' +
      '<span>7-day <b>' + (r.change_7d == null ? '—' : signed(r.change_7d, '%')) + '</b></span>' +
      '<span>Tracked <b>' + (r.age_days == null ? 'unknown' : r.age_days + ' days') + '</b> since ' + esc(r.listed_at || '—') + '</span>' +
      '<span>Fitted mcap <b>' + money(r.fitted_mcap_usd) + '</b></span>' +
      '<span>Launch odds (12m) <b>' + Math.round(r.launch_odds_12m * 100) + '%</b></span>' +
      '<span>Expected value <b>' + money(r.implied_value_usd) + '</b></span>' +
      '</div>' +
      '<div class="cols"><div>' +
      '<h3>Why this value</h3>' +
      '<p>Expected value is the fitted market cap times the 12-month launch odds: ' + money(r.fitted_mcap_usd) + ' × ' + Math.round(r.launch_odds_12m * 100) + '% = <b>' + money(r.implied_value_usd) + '</b>. The bootstrap P10–P90 band is ' + money(r.value_p10_usd) + ' – ' + money(r.value_p90_usd) + ' (100 resamples, both halves refit).</p>' +
      rangeBar(r) +
      '<p class="small">The fitted cap comes from the value curve (log market cap on log TVL, category intercepts, Huber-robust ridge, λ = ' + R.model.lambda_value + ' by 5-fold CV). The odds come from the logistic survival model (λ = ' + R.model.lambda_odds + ', CV Brier ' + R.odds.cv_brier + ' vs ' + R.odds.naive_brier + ' naive). Neither uses the protocol’s name — the same functions score every row.</p>' +
      '<h3>Farm plan — three capital tiers</h3>' +
      '<table class="mini"><thead><tr><th>Capital</th><th class="num">Cost</th><th class="num">Expected benefit</th><th class="num">Net</th><th class="num">Net / hour</th><th class="num">Verdict</th></tr></thead><tbody>' + tierRows + '</tbody></table>' +
      '<p class="small">Cost = gas + 5% APR opportunity cost over the hold + time at $25/hour. Benefit = odds × fitted mcap × 10% airdrop pool × capital ÷ (capital + $2,000,000) of farmer capital.</p>' +
      '</div><div>' +
      '<h3>Steps to farm it</h3><ol class="steps">' + r.farm_steps.map(function (s) { return '<li>' + esc(s) + '</li>'; }).join('') + '</ol>' +
      '<h3>Watch out</h3><p class="small">This protocol records no token in DefiLlama’s snapshot of ' + esc(R.as_of) + ' — that is the record, not proof it has none. A FARM verdict is an expected-value statement under the assumptions above, not a promise. Claim only from links the protocol itself publishes, and never pay to claim.</p>' +
      '</div></div>';
    $('detail-close').addEventListener('click', function () { state.detail = null; render(); });
  }

  $('q').addEventListener('input', function () { state.q = $('q').value; state.limit = 25; render(); });
  catSel.addEventListener('change', function () { state.cat = catSel.value; state.limit = 25; render(); });
  chainSel.addEventListener('change', function () { state.chain = chainSel.value; state.limit = 25; render(); });
  $('min-odds').addEventListener('input', function () { state.minOdds = parseInt($('min-odds').value, 10); $('odds-out').textContent = state.minOdds + '%'; state.limit = 25; render(); });
  $('min-ev').addEventListener('change', function () { state.minEv = parseInt($('min-ev').value, 10); state.limit = 25; render(); });
  $('sort').addEventListener('change', function () { state.sort = $('sort').value; render(); });
  $('more').addEventListener('click', function () { state.limit += 25; render(); });
  render();
})();
