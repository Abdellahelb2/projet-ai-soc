const viewLinks = [...document.querySelectorAll('[data-view]')];
const rows = [...document.querySelectorAll('[data-alert]')];
const filters = [...document.querySelectorAll('[data-filter]')];
const search = document.querySelector('#queue-search');
const detail = document.querySelector('#alert-detail');
const toast = document.querySelector('#toast');
const decisions = [...document.querySelectorAll('[data-decision]')];
const alerts = new Map(rows.map(row => [row, JSON.parse(row.dataset.alert)]));
let selected;
let filter = 'all';

function setupThemePicker() {
  const key = 'blue-team-soc-theme';
  const picker = document.createElement('div');
  picker.className = 'theme-picker';
  picker.setAttribute('role', 'group');
  picker.setAttribute('aria-label', 'Color theme');

  const choices = ['Light', 'Night'].map(label => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.value = label.toLowerCase();
    button.addEventListener('click', () => {
      applyTheme(button.value);
      try { localStorage.setItem(key, button.value); } catch { /* The theme still applies on this page. */ }
    });
    picker.append(button);
    return button;
  });

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    for (const button of choices) {
      button.setAttribute('aria-pressed', String(button.value === theme));
    }
  }

  let savedTheme;
  try { savedTheme = localStorage.getItem(key); } catch { /* Use the default when storage is unavailable. */ }
  applyTheme(savedTheme === 'night' ? 'night' : 'light');
  document.querySelector('#refresh').before(picker);
}

function showView() {
  const active = viewLinks.find(link => link.hash === location.hash) || viewLinks[0];
  for (const link of viewLinks) {
    const isActive = link === active;
    document.querySelector(link.hash).hidden = !isActive;
    if (isActive) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  document.querySelector('#current-view').textContent = active.dataset.view;
}

function showAlert(row) {
  selected = alerts.get(row);
  for (const item of rows) {
    item.classList.toggle('selected', item === row);
    item.querySelector('button').setAttribute('aria-pressed', String(item === row));
  }
  detail.hidden = !selected;
  document.querySelector('#detail-empty').hidden = !!selected;
  if (!selected) return;

  for (const field of detail.querySelectorAll('[data-field]')) {
    field.textContent = selected[field.dataset.field];
  }
  const priority = detail.querySelector('[data-field="priority"]');
  priority.className = 'priority ' + selected.priority.toLowerCase();
  detail.querySelector('.detail-status').classList.toggle('pending', selected.pending);
  const signals = selected.reasons.map(reason => {
    const item = document.createElement('li');
    item.textContent = reason;
    return item;
  });
  detail.querySelector('ul').replaceChildren(...signals);
  detail.querySelector('.review-actions').hidden = !selected.pending;
}

function filterRows() {
  const term = search.value.trim().toLowerCase();
  const visible = rows.filter(row => {
    const alert = alerts.get(row);
    const matchesFilter = filter === 'all' || (filter === 'review' && alert.pending)
      || (filter === 'priority' && ['P1', 'P2'].includes(alert.priority));
    const matchesSearch = [alert.id, alert.family, alert.type, alert.playbook]
      .some(value => value.toLowerCase().includes(term));
    row.hidden = !matchesFilter || !matchesSearch;
    return !row.hidden;
  });
  document.querySelector('#queue-empty').hidden = !!visible.length;
  document.querySelector('#row-count').textContent = `${visible.length} of ${rows.length} queue entries`;
  showAlert(visible.find(row => alerts.get(row) === selected) || visible[0]);
}

async function postAction(path, button, payload = {}) {
  button.disabled = true;
  toast.textContent = 'Working…';
  toast.hidden = false;
  try {
    const response = await fetch(path, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
    if (!response.ok) throw new Error(`Request failed (${response.status}).`);
    const result = await response.json();
    toast.textContent = result.message || 'Done';
    setTimeout(() => location.reload(), 450);
  } catch (error) {
    toast.textContent = error.message;
    button.disabled = false;
  }
}

window.addEventListener('hashchange', showView);
search.addEventListener('input', filterRows);
for (const row of rows) {
  row.querySelector('button').addEventListener('click', () => {
    showAlert(row);
    if (matchMedia('(max-width: 860px)').matches) detail.scrollIntoView({block: 'nearest'});
  });
}
for (const button of filters) {
  button.addEventListener('click', () => {
    filter = button.dataset.filter;
    for (const option of filters) option.setAttribute('aria-pressed', String(button === option));
    filterRows();
  });
}
for (const button of document.querySelectorAll('[data-endpoint]')) {
  button.addEventListener('click', () => postAction(button.dataset.endpoint, button));
}
for (const button of decisions) {
  button.addEventListener('click', () => {
    if (selected?.pending) postAction('/api/action', button, {event_id: selected.id, decision: button.dataset.decision});
  });
}
document.querySelector('#refresh').addEventListener('click', () => location.reload());
setupThemePicker();
showView();
filterRows();
