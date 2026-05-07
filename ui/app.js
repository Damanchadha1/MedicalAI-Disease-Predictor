const API = '/predict';

// ── Symptom data ──────────────────────────────────────────────────────────────
const SYMPTOM_GROUPS = {
  "General": ["fever","chills","fatigue","weight_loss","weight_gain","night_sweats","loss_of_appetite","malaise","weakness"],
  "Head & Neurological": ["headache","dizziness","fainting","confusion","memory_loss","seizures","numbness","tingling","blurred_vision","double_vision","ringing_in_ears","loss_of_smell","loss_of_taste"],
  "Respiratory": ["cough","shortness_of_breath","wheezing","chest_tightness","rapid_breathing","coughing_up_blood","runny_nose","nasal_congestion","sore_throat","hoarseness"],
  "Cardiovascular": ["chest_pain","palpitations","rapid_heart_rate","slow_heart_rate","swollen_legs","leg_pain_while_walking"],
  "Gastrointestinal": ["nausea","vomiting","diarrhea","constipation","abdominal_pain","bloating","heartburn","blood_in_stool","loss_of_bowel_control","yellow_skin"],
  "Musculoskeletal": ["joint_pain","muscle_pain","back_pain","swollen_joints","muscle_weakness","stiff_joints","neck_pain"],
  "Skin": ["rash","itching","skin_lesions","hives","bruising","pale_skin","yellow_skin","excessive_sweating","hair_loss","dry_skin"],
  "Urinary": ["frequent_urination","painful_urination","blood_in_urine","difficulty_urinating","urinary_incontinence"],
  "Mental Health": ["anxiety","depression","mood_swings","insomnia","hallucinations","irritability"],
};

let selected = new Set();

// Build symptom groups UI
function buildGroups(filter = '') {
  const container = document.getElementById('symptomGroups');
  container.innerHTML = '';
  const q = filter.toLowerCase().replace(/\s+/g,'_');
  let anyVisible = false;

  for (const [group, symptoms] of Object.entries(SYMPTOM_GROUPS)) {
    const visible = symptoms.filter(s => s.includes(q));
    if (visible.length === 0) continue;
    anyVisible = true;
    const grpEl = document.createElement('div');
    grpEl.className = 'symptom-group';
    grpEl.innerHTML = `<h3>${group}</h3><div class="symptom-chips" id="chips_${group.replace(/\s/g,'_')}"></div>`;
    container.appendChild(grpEl);
    const chips = grpEl.querySelector('.symptom-chips');
    for (const s of symptoms) {
      const chip = document.createElement('div');
      chip.className = 'chip' + (selected.has(s) ? ' selected' : '') + (visible.includes(s) ? '' : ' hidden');
      chip.textContent = s.replace(/_/g,' ');
      chip.dataset.symptom = s;
      chip.onclick = () => toggleSymptom(s, chip);
      chips.appendChild(chip);
    }
  }
  if (!anyVisible) container.innerHTML = '<p style="font-size:13px;color:var(--hint);padding:8px 0;">No symptoms found for that search.</p>';
}

function filterSymptoms(val) { buildGroups(val); }

function toggleSymptom(s, chip) {
  if (selected.has(s)) { selected.delete(s); chip.classList.remove('selected'); }
  else { selected.add(s); chip.classList.add('selected'); }
  renderTags();
  document.getElementById('toStep2Btn').disabled = selected.size === 0;
}

function renderTags() {
  const container = document.getElementById('selectedTags');
  if (selected.size === 0) { container.innerHTML = '<span class="empty-hint">None selected yet</span>'; return; }
  container.innerHTML = '';
  for (const s of selected) {
    const tag = document.createElement('div');
    tag.className = 'tag';
    tag.innerHTML = `${s.replace(/_/g,' ')}<button class="tag-remove" onclick="removeTag('${s}')" title="Remove">×</button>`;
    container.appendChild(tag);
  }
}

function removeTag(s) {
  selected.delete(s);
  renderTags();
  buildGroups(document.getElementById('symptomSearch').value);
  document.getElementById('toStep2Btn').disabled = selected.size === 0;
}

// ── Step navigation ───────────────────────────────────────────────────────────
function goToStep(n) {
  [1,2,3].forEach(i => {
    document.getElementById('panel'+i).classList.toggle('active', i===n);
    const tab = document.getElementById('tab'+i);
    tab.className = 'step-tab' + (i===n ? ' active' : i<n ? ' done' : '');
  });
}

// ── Prediction ────────────────────────────────────────────────────────────────
async function runPrediction() {
  goToStep(3);
  document.getElementById('analyzing').style.display = 'block';
  document.getElementById('resultsContent').style.display = 'none';

  const symptoms = [...selected];
  const severity = parseInt(document.getElementById('severity').value);

  try {
    const res = await fetch(API, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symptoms })
    });
    if (!res.ok) throw new Error('Server returned ' + res.status);
    const data = await res.json();
    showResults(data, symptoms, severity);
  } catch (err) {
    showError(err.message);
  }
}

function showResults(data, symptoms, severity) {
  document.getElementById('analyzing').style.display = 'none';
  const el = document.getElementById('resultsContent');
  el.style.display = 'block';

  const isUrgent = severity >= 8 && (symptoms.includes('chest_pain') || symptoms.includes('shortness_of_breath') || symptoms.includes('coughing_up_blood'));
  const top = data[0];
  const rankClass = ['rank-1','rank-2','rank-3'];
  const rankLabel = ['1st','2nd','3rd'];

  const urgentHTML = isUrgent ? `
    <div class="urgent-alert">
      <svg viewBox="0 0 24 24"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
      <div><strong>Seek immediate medical attention.</strong> Your symptoms and severity suggest this may need urgent care. Do not rely on this tool — call emergency services or go to an ER.</div>
    </div>` : '';

  const itemsHTML = data.map((d, i) => `
    <div class="result-item">
      <div class="result-rank ${rankClass[i]}">${rankLabel[i]}</div>
      <div class="result-info">
        <div class="result-name">${d.disease}</div>
        <div class="result-bar-wrap">
          <div class="result-bar-bg"><div class="result-bar-fill" style="width:${Math.max(d.confidence, 4)}%"></div></div>
          <div class="result-pct">${d.confidence.toFixed(1)}%</div>
        </div>
      </div>
    </div>`).join('');

  el.innerHTML = `
    <div class="results-wrap">
      ${urgentHTML}
      <div class="result-summary">
        <h3>Most likely condition</h3>
        <div class="top-disease">${top.disease}</div>
        <div class="confidence">${top.confidence.toFixed(1)}% confidence · based on ${symptoms.length} symptom${symptoms.length!==1?'s':''}</div>
      </div>
      <div class="result-list">${itemsHTML}</div>
      <div class="symptoms-used">Symptoms analyzed: <span>${symptoms.map(s=>s.replace(/_/g,' ')).join(', ')}</span></div>
      <div class="btn-row" style="justify-content:space-between">
        <button class="btn btn-ghost" onclick="startOver()">← Check new symptoms</button>
        <button class="btn btn-ghost" onclick="goToStep(2)">Adjust details</button>
      </div>
    </div>`;

  // Animate bars
  setTimeout(() => {
    document.querySelectorAll('.result-bar-fill').forEach((bar, i) => {
      bar.style.width = Math.max(data[i]?.confidence ?? 0, 4) + '%';
    });
  }, 50);
}

function showError(msg) {
  document.getElementById('analyzing').style.display = 'none';
  const el = document.getElementById('resultsContent');
  el.style.display = 'block';
  el.innerHTML = `
    <div class="error-box">
      <div>
        <strong>Could not reach the local model server.</strong><br>
        Make sure Flask is running: <code>python app.py</code><br><br>
        Error: <code>${msg}</code>
      </div>
    </div>
    <div class="btn-row">
      <button class="btn btn-ghost" onclick="goToStep(2)">← Go back</button>
      <button class="btn btn-primary" onclick="runPrediction()">Retry</button>
    </div>`;
}

function startOver() {
  selected.clear();
  renderTags();
  buildGroups();
  document.getElementById('symptomSearch').value = '';
  document.getElementById('toStep2Btn').disabled = true;
  goToStep(1);
}

// ── Connection check ──────────────────────────────────────────────────────────
async function checkConnection() {
  const dot = document.getElementById('connDot');
  const label = document.getElementById('connLabel');
  try {
    const res = await fetch('/health', { signal: AbortSignal.timeout(2000) });
    const data = await res.json();
    if (data.status === 'ok') {
      dot.className = 'conn-dot ok';
      label.textContent = 'Model loaded and ready';
    } else { throw new Error(); }
  } catch {
    dot.className = 'conn-dot err';
    label.textContent = 'Model server offline — run: python app.py';
  }
}

// Init
buildGroups();
checkConnection();
setInterval(checkConnection, 10000);