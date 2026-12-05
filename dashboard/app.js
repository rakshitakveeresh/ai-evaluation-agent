let data = null;
let radarChart = null;
let participantChart = null;
let participantRadar = null;
let overviewCategoryChart = null;

function $(selector) { return document.querySelector(selector); }

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, character => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  })[character]);
}

function format(value) {
  return value === null || value === undefined ? 'Unavailable' : Number(value).toFixed(1);
}

function kpi(title, value) {
  return `<div class="kpi"><strong>${value}</strong><span>${title}</span></div>`;
}

async function loadData() {
  try {
    const response = await fetch('results.json');
    if (!response.ok) throw new Error('Results JSON unavailable');
    data = await response.json();
    initialize();
  } catch (error) {
    document.querySelector('main').insertAdjacentHTML('afterbegin', `<div class="error">Evaluation results are unavailable. Run the pipeline first.</div>`);
  }
}

function initialize() {
  document.querySelectorAll('.nav').forEach(button => {
    button.addEventListener('click', () => {
      document.querySelectorAll('.nav').forEach(item => item.classList.remove('active'));
      document.querySelectorAll('.section').forEach(section => section.classList.remove('active'));
      button.classList.add('active');
      const section = document.getElementById(button.dataset.section);
      section.classList.add('active');
      if (section.id === 'participant') {
        renderParticipant(document.getElementById('participantSelect').value);
      } else {
        section.querySelectorAll('canvas').forEach(canvas => Chart.getChart(canvas)?.resize());
      }
    });
  });

  document.getElementById('downloadJson').addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'human_fidelity_results.json';
    link.click();
    URL.revokeObjectURL(url);
  });

  renderOverview();
  populateParticipants();
  populateResponseFilters();
  renderInsights();
}

function renderOverview() {
  const summary = data.summary;
  const kpis = document.getElementById('kpis');
  kpis.innerHTML =
    kpi('Overall Human Fidelity Index', format(summary.overall_human_fidelity_index)) +
    kpi('Semantic fidelity', format(summary.dimension_scores.semantic_fidelity)) +
    kpi('Behavioural fidelity', format(summary.dimension_scores.behavioural_fidelity)) +
    kpi('Factual consistency', format(summary.dimension_scores.factual_consistency));

  const dimensions = ['semantic_fidelity','behavioural_fidelity','preference_fidelity','personality_fidelity','contextual_fidelity','expressive_fidelity','factual_consistency'];
  const labels = ['Semantic','Behavioural','Preference','Personality','Context','Expressive','Factual'];
  const values = dimensions.map(key => summary.dimension_scores[key] ?? 0);
  const ctx = document.getElementById('radarChart');
  radarChart = new Chart(ctx, {type:'radar',data:{labels,datasets:[{label:'Fidelity',data:values,backgroundColor:'rgba(42,92,132,.18)',borderColor:'#2A5C84',pointBackgroundColor:'#2A5C84'}]},options:{responsive:true,scales:{r:{beginAtZero:true,max:100}}}});

  const persons = Object.keys(summary.person_scores);
  participantChart = new Chart(document.getElementById('participantChart'), {type:'bar',data:{labels:persons,datasets:[{label:'Fidelity',data:persons.map(p => summary.person_scores[p].average_fidelity),backgroundColor:['#2A5C84','#D97745','#3F7D67']}]},options:{responsive:true,scales:{y:{beginAtZero:true,max:100}}}});
  overviewCategoryChart = createCategoryChart('overviewCategoryChart');

  const strongest = Object.entries(summary.category_scores).sort((a,b) => b[1].average_fidelity-a[1].average_fidelity)[0];
  const weakest = Object.entries(summary.category_scores).sort((a,b) => a[1].average_fidelity-b[1].average_fidelity)[0];
  document.getElementById('interpretation').textContent = `Overall fidelity is ${format(summary.overall_human_fidelity_index)}. The strongest category is ${strongest[0]} at ${format(strongest[1].average_fidelity)}; the weakest is ${weakest[0]} at ${format(weakest[1].average_fidelity)}. The result is exploratory because the dataset contains only 30 response pairs.`;
}

function populateParticipants() {
  const summary = data.summary;
  const select = document.getElementById('participantSelect');
  Object.keys(summary.person_scores).forEach(person => select.add(new Option(person, person)));
  select.addEventListener('change', () => renderParticipant(select.value));
  renderParticipant(select.value);
}

function renderParticipant(person) {
  const summary = data.summary.person_scores[person];
  const kpis = document.getElementById('participantKpis');
  kpis.innerHTML = kpi('Average fidelity', format(summary.average_fidelity)) + kpi('Contradictions', summary.contradiction_count) + kpi('Unsupported claims', summary.unsupported_claim_count) + kpi('Lost nuances', summary.lost_nuance_count);

  const pairs = data.pairs.filter(pair => pair.person_id === person);
  const keys = ['preference_fidelity','personality_fidelity','contextual_fidelity','expressive_fidelity','factual_consistency','behavioural_fidelity','semantic_fidelity'];
  const labels = ['Preference','Personality','Context','Expressive','Factual','Behavioural','Semantic'];
  const values = keys.map(key => {
    const available = pairs.map(pair => pair[key]).filter(value => value !== null && value !== undefined);
    return available.length ? available.reduce((a,b) => a+b,0)/available.length : 0;
  });

  if (participantRadar) participantRadar.destroy();
  participantRadar = new Chart(document.getElementById('participantRadar'), {type:'radar',data:{labels,datasets:[{label:person,data:values,backgroundColor:'rgba(217,119,69,.18)',borderColor:'#D97745'}]},options:{responsive:true,scales:{r:{beginAtZero:true,max:100}}}});

  const contradictions = pairs.flatMap(pair => (pair.llm_judge?.contradictions || []).map(text => ({text,pair:pair.id})));
  document.getElementById('participantContradictions').innerHTML = contradictions.length ? contradictions.map(item => `<div class="failure"><strong>Pair ${escapeHtml(item.pair)}</strong>${escapeHtml(item.text)}</div>`).join('') : '<p>No contradictions identified.</p>';
  const unsupported = pairs.flatMap(pair => (pair.llm_judge?.unsupported_claims || []).map(text => ({text,pair:pair.id})));
  document.getElementById('participantUnsupported').innerHTML = unsupported.length ? unsupported.map(item => `<div class="failure"><strong>Pair ${escapeHtml(item.pair)}</strong>${escapeHtml(item.text)}</div>`).join('') : '<p>No unsupported claims identified.</p>';
}

function populateResponseFilters() {
  const persons = [...new Set(data.pairs.map(pair => pair.person_id))];
  const categories = [...new Set(data.pairs.map(pair => pair.question_category))];
  const personSelect = document.getElementById('responsePerson');
  const categorySelect = document.getElementById('responseCategory');
  const questionSelect = document.getElementById('responseQuestion');
  personSelect.innerHTML = '<option value="">All participants</option>' + persons.map(person => `<option>${escapeHtml(person)}</option>`).join('');
  categorySelect.innerHTML = '<option value="">All categories</option>' + categories.map(category => `<option>${escapeHtml(category)}</option>`).join('');
  questionSelect.innerHTML = '<option value="">All questions</option>' + [...new Set(data.pairs.map(pair => pair.question))].map(question => `<option>${escapeHtml(question)}</option>`).join('');
  [personSelect,categorySelect,questionSelect].forEach(select => select.addEventListener('change', renderResponses));
  renderResponses();
}

function renderResponses() {
  const person = document.getElementById('responsePerson').value;
  const category = document.getElementById('responseCategory').value;
  const question = document.getElementById('responseQuestion').value;
  const filtered = data.pairs.filter(pair => (!person || pair.person_id === person) && (!category || pair.question_category === category) && (!question || pair.question === question));
  document.getElementById('responseCount').textContent = `Showing ${filtered.length} of ${data.pairs.length} pairs`;
  document.getElementById('responseCards').innerHTML = filtered.map((pair, index) => {
    const judge = pair.llm_judge || {};
    const contradictionHtml = (judge.contradictions || []).map(item => `<li>${escapeHtml(item)}</li>`).join('') || '<li>None identified</li>';
    const unsupportedHtml = (judge.unsupported_claims || []).map(item => `<li>${escapeHtml(item)}</li>`).join('') || '<li>None identified</li>';
    const nuancesHtml = (judge.lost_nuances || []).map(item => `<li>${escapeHtml(item)}</li>`).join('') || '<li>None identified</li>';
    return `<details class="card pair-card"${index === 0 ? ' open' : ''}>
      <summary><strong>Pair ${escapeHtml(pair.id)} | ${escapeHtml(pair.person_id)} | ${escapeHtml(pair.question_category)}</strong><span>Overall ${format(pair.overall_human_fidelity_index)}</span></summary>
      <p><strong>Question:</strong> ${escapeHtml(pair.question)}</p>
      <div class="answer-grid"><div class="answer"><h3>Human</h3>${escapeHtml(pair.human_answer_clean)}</div><div class="answer"><h3>AI simulation</h3>${escapeHtml(pair.ai_answer_clean)}</div></div>
      <div class="metrics">
        <span class="metric">Semantic ${format(pair.semantic_fidelity)}</span>
        <span class="metric">Behavioural ${format(pair.behavioural_fidelity)}</span>
        <span class="metric">Factual ${format(pair.factual_consistency)}</span>
      </div>
      <div class="metrics">
        <span class="metric">Cosine ${format(pair.cosine_similarity_100)}</span>
        <span class="metric">BERTScore F1 ${format(pair.bertscore_f1)}</span>
        <span class="metric">BLEURT ${format(pair.bleurt_score_100)}</span>
        <span class="metric">MoverScore ${format(pair.moverscore_score_100)}</span>
      </div>
      <p class="note">Diagnostics only — not included in the final score: BLEU ${format(pair.bleu)} · ROUGE-L ${format(pair.rougeL_f1)}</p>
      <div class="grid two"><div><h3>Contradictions</h3><ul>${contradictionHtml}</ul></div><div><h3>Unsupported claims</h3><ul>${unsupportedHtml}</ul></div></div>
      <h3>Lost nuances</h3><ul>${nuancesHtml}</ul>
      <p><strong>Judge explanation:</strong> ${escapeHtml(judge.explanation || 'Unavailable')}</p>
    </details>`;
  }).join('') || '<div class="error">No response pairs match the selected filters.</div>';
}

function renderInsights() {
  const patternCounts = new Map();
  data.pairs.forEach(pair => {
    const judge = pair.llm_judge || {};
    (judge.contradictions || []).forEach(() => patternCounts.set('Contradictions',(patternCounts.get('Contradictions')||0)+1));
    (judge.unsupported_claims || []).forEach(() => patternCounts.set('Unsupported assumptions',(patternCounts.get('Unsupported assumptions')||0)+1));
    (judge.lost_nuances || []).forEach(() => patternCounts.set('Lost nuances',(patternCounts.get('Lost nuances')||0)+1));
  });
  document.getElementById('failureExplorer').innerHTML = [...patternCounts.entries()].sort((a,b)=>b[1]-a[1]).map(([name,count]) => `<div class="failure"><strong>${name}</strong>${count} identified items</div>`).join('') || '<p>No failure patterns identified.</p>';

  const weakest = Object.entries(data.summary.category_scores)
    .sort((a,b) => a[1].average_fidelity-b[1].average_fidelity)[0];
  const recommendations = [
    `Prioritize the ${weakest[0]} category, currently the lowest-scoring at ${format(weakest[1].average_fidelity)}.`,
    'Ground simulated answers in explicit participant evidence and preserve stated preferences.',
    'Review unsupported assumptions and contradictions against each human answer.',
    'Calibrate the judge and metric transformations against human reviewers before high-stakes use.'
  ];
  document.getElementById('recommendations').innerHTML = recommendations
    .map(item => `<li>${escapeHtml(item)}</li>`).join('');
}

function createCategoryChart(canvasId) {
  const categories = data.summary.category_scores;
  const sorted = Object.entries(categories).sort((a,b) => a[1].average_fidelity-b[1].average_fidelity);
  const labels = sorted.map(([label]) => label);
  const values = sorted.map(([, result]) => result.average_fidelity);
  return new Chart(document.getElementById(canvasId), {
    type: 'bar',
    data: {labels, datasets: [{label: 'Fidelity', data: values, backgroundColor: '#2A5C84'}]},
    options: {indexAxis: 'y', responsive: true, scales: {x: {beginAtZero: true, max: 100}}}
  });
}

loadData();
