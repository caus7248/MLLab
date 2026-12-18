'use strict';

// Bump the key when the sampling rules or stored metric shapes change.
const storageKey = 'mllab.runs.v1';
const limit = 50;

function splitKey(config) {
  const {project, seed = 42, train_size, test_size, sensors, noise} = config;
  return JSON.stringify([project, seed, train_size, test_size, sensors, noise]);
}

function scores({config, metrics}) {
  if (config.project === 'heat') {
    const values = {'Validation RMSE': metrics.validation_rmse};
    for (const [name, scenario] of Object.entries(metrics.scenarios)) {
      values[name + ' · network RMSE'] = scenario.mlp.rmse;
      values[name + ' · physics RMSE'] = scenario.least_squares.rmse;
    }
    values['Training warnings'] = metrics.candidate_diagnostics.reduce(
      (count, item) => count + item.warnings.length, 0);
    return values;
  }
  if (config.project === 'mnist') {
    const last = metrics.history.at(-1);
    return {
      'Validation accuracy (%)': last.validation.accuracy * 100,
      'Validation loss': last.validation.loss,
      'Train accuracy (%)': last.train.accuracy * 100,
      'Train loss': last.train.loss,
    };
  }
  if (config.project === "iris") return {"Test accuracy (%)": 100 * metrics.accuracy};
  return metrics;
}

function createHistory($, restore) {
  const first = $('#runA'), second = $('#runB'), table = $('#comparison');
  let records = [], current = [], persistent = true;
  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey) || '[]');
    if (Array.isArray(saved)) records = saved.filter(r => r?.config && r.metrics && r.runtime);
  } catch {
    persistent = false;
  }

  function save() {
    try {
      sessionStorage.setItem(storageKey, JSON.stringify(records));
      persistent = true;
    } catch {
      persistent = false;
    }
  }

  function selected() {
    return current[Number(first.value)];
  }

  function render() {
    const a = selected(), b = second.value ? current[Number(second.value)] : null;
    const fmt = x => Number(x.toPrecision(5)).toString();
    table.replaceChildren();
    const head = table.createTHead().insertRow();
    for (const heading of b ? ['Measure', 'A', 'B', 'B − A'] : ['Measure', 'A']) {
      const th = document.createElement('th');
      th.textContent = heading;
      head.append(th);
    }
    const body = table.createTBody();
    function row(label, x, y, numeric = false) {
      const tr = body.insertRow();
      const th = document.createElement('th');
      th.scope = 'row';
      th.textContent = label;
      tr.append(th);
      tr.insertCell().textContent = numeric ? fmt(x) : x;
      if (b) {
        tr.insertCell().textContent = numeric ? fmt(y) : y;
        tr.insertCell().textContent = numeric ? fmt(y - x) : '';
        if (!numeric && x !== y) tr.className = 'changed';
      }
    }
    const left = scores(a), right = b && scores(b);
    for (const [label, value] of Object.entries(left)) row(label, value, right?.[label], true);
    row('Server seconds', a.runtime.seconds, b?.runtime.seconds, true);
    for (const [key, value] of Object.entries(a.config)) {
      if (key !== 'project') row(key.replaceAll('_', ' '), value, b?.config[key]);
    }
    const versions = r => ({...r.runtime.versions, torch: r.metrics.torch_version});
    if (b && JSON.stringify(versions(a)) !== JSON.stringify(versions(b))) {
      row('Versions', JSON.stringify(versions(a)), JSON.stringify(versions(b)));
    }
    $('#comparisonNote').textContent = b
      ? 'Highlighted rows differ. Accuracy differences are in percentage points.'
      : 'Run again with the same data settings to compare. Run B lists matching runs only.';
  }

  function label(run) {
    const time = new Date(run.finished).toLocaleTimeString();
    const {optimizer, model, seed} = run.config;
    return ['#' + run.id, time, model, optimizer, seed !== undefined ? 'seed ' + seed : '',
            run.summary].filter(Boolean).join(' · ');
  }

  function match() {
    second.replaceChildren(new Option('Single run', ''));
    current.forEach((run, index) => {
      if (run !== selected() && run.split === selected().split) {
        second.add(new Option(label(run), String(index)));
      }
    });
    second.disabled = second.options.length === 1;
    second.selectedIndex = second.disabled ? 0 : 1;
    render();
  }

  function show(project) {
    current = records.filter(r => r.config.project === project);
    $('#runs').hidden = !current.length;
    if (!current.length) return;
    $('#retention').textContent = current.length + ' for this project · ' + records.length +
      ' of ' + limit + ' across all projects · ' + (persistent ? 'This tab only' : 'Memory only. Export before reloading.');
    first.replaceChildren(...current.map((run, i) => new Option(label(run), String(i))));
    first.selectedIndex = 0;
    match();
  }

  first.onchange = match;
  second.onchange = render;
  $('#restore').onclick = () => {
    const run = selected();
    restore(run.config);
    first.value = String(current.indexOf(run));
    match();
  };
  $('#clear').onclick = () => {
    if (!confirm('Clear all runs for every project in this tab?')) return;
    records = [];
    save();
    $('#runs').hidden = true;
    current = [];
    first.replaceChildren();
    second.replaceChildren();
    table.replaceChildren();
  };
  $('#export').onclick = () => {
    const file = new Blob([JSON.stringify(records, null, 2)], {type:'application/json'});
    const link = document.createElement('a');
    link.href = URL.createObjectURL(file);
    link.download = 'mllab-runs.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };

  function add(config, {summary, metrics, runtime}) {
    records.unshift({id:(records[0]?.id || 0) + 1, finished:new Date().toISOString(),
                     config, split:splitKey(config), summary, metrics, runtime});
    records.length = Math.min(records.length, limit);
    save();
    show(config.project);
  }
  return {add, show};
}
