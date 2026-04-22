const API_URL = 'http://localhost:5000/predict';
const DEBOUNCE_MS = 500;   // wait this long after the user stops typing
const MIN_CHARS   = 10;    // don't bother calling API for very short input

// ── DOM refs ──────────────────────────────────────────────────────────────────
const textInput       = document.getElementById('textInput');
const charCount       = document.getElementById('charCount');
const statusDot       = document.getElementById('statusIndicator');
const resultCard      = document.getElementById('resultCard');
const resultPercent   = document.getElementById('resultPercent');
const resultBadge     = document.getElementById('resultBadge');
const progressBar     = document.getElementById('progressBar');
const resultDesc      = document.getElementById('resultDescription');
const loadingCard     = document.getElementById('loadingCard');
const errorCard       = document.getElementById('errorCard');
const errorMessage    = document.getElementById('errorMessage');

// ── State ─────────────────────────────────────────────────────────────────────
let debounceTimer = null;
let currentController = null;   // AbortController for in-flight fetch

// ── Helpers ───────────────────────────────────────────────────────────────────
function setStatus(state) {
  statusDot.className = `status-dot ${state}`;
}

function showOnly(card) {
  // card is one of: 'result', 'loading', 'error', 'none'
  loadingCard.classList.add('hidden');
  errorCard.classList.add('hidden');

  if (card === 'loading') {
    resultCard.classList.remove('visible');
    loadingCard.classList.remove('hidden');
  } else if (card === 'error') {
    resultCard.classList.remove('visible');
    errorCard.classList.remove('hidden');
  } else if (card === 'result') {
    // reveal handled separately for animation
  }
  // 'none' → all hidden
}

function getColorState(prob) {
  if (prob < 0.40) return 'green';
  if (prob < 0.70) return 'yellow';
  return 'red';
}

function getDescription(prob, state) {
  if (state === 'green') {
    return `This text shows strong markers of human writing — informal phrasing, natural hesitation, and conversational tone. (${Math.round(prob * 100)}% AI probability)`;
  }
  if (state === 'yellow') {
    return `This text is ambiguous — it blends human-like and AI-like patterns. Consider reviewing it more closely. (${Math.round(prob * 100)}% AI probability)`;
  }
  return `This text exhibits strong AI-generated patterns — structured sentences, formal phrasing, and a consistent style throughout. (${Math.round(prob * 100)}% AI probability)`;
}

function getBadgeLabel(state) {
  return { green: 'Likely Human', yellow: 'Uncertain', red: 'Likely AI' }[state];
}

function displayResult(prob) {
  const pct   = Math.round(prob * 100);
  const state = getColorState(prob);

  // update values
  resultPercent.textContent  = `${pct}%`;
  resultBadge.textContent    = getBadgeLabel(state);
  resultDesc.textContent     = getDescription(prob, state);

  // update colour state classes
  resultCard.classList.remove('state-green', 'state-yellow', 'state-red');
  resultCard.classList.add(`state-${state}`);

  // progress bar (defer 1 frame so transition fires)
  progressBar.style.width = '0%';
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      progressBar.style.width = `${pct}%`;
    });
  });

  // show card with animation
  resultCard.classList.remove('hidden');
  loadingCard.classList.add('hidden');
  errorCard.classList.add('hidden');
  requestAnimationFrame(() => resultCard.classList.add('visible'));
}

// ── API call ──────────────────────────────────────────────────────────────────
async function predict(text) {
  // cancel any previous in-flight request
  if (currentController) currentController.abort();
  currentController = new AbortController();

  setStatus('loading');
  showOnly('loading');

  try {
    const response = await fetch(API_URL, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ text }),
      signal:  currentController.signal,
    });

    if (!response.ok) {
      throw new Error(`Server returned ${response.status}`);
    }

    const data = await response.json();

    if (typeof data.ai_probability !== 'number') {
      throw new Error('Unexpected response format from API.');
    }

    displayResult(data.ai_probability);
    setStatus('ok');

  } catch (err) {
    if (err.name === 'AbortError') return;   // superseded by newer request — silent

    errorMessage.textContent =
      err.message.includes('fetch')
        ? 'Cannot reach the API. Make sure the Flask server is running on port 5000.'
        : err.message;

    showOnly('error');
    setStatus('error');
  } finally {
    currentController = null;
  }
}

// ── Input handler (debounced) ─────────────────────────────────────────────────
textInput.addEventListener('input', () => {
  const text = textInput.value;

  // update char counter
  const len = text.length;
  charCount.textContent = `${len} character${len !== 1 ? 's' : ''}`;

  // clear pending timer
  clearTimeout(debounceTimer);

  if (text.trim().length < MIN_CHARS) {
    // hide everything when input is cleared / too short
    if (currentController) { currentController.abort(); currentController = null; }
    showOnly('none');
    resultCard.classList.remove('visible');
    resultCard.classList.add('hidden');
    loadingCard.classList.add('hidden');
    errorCard.classList.add('hidden');
    setStatus('idle');
    return;
  }

  // schedule API call after user pauses typing
  debounceTimer = setTimeout(() => predict(text.trim()), DEBOUNCE_MS);
});
