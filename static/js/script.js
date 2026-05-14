// ── Spam Email Detector — Frontend Logic ──

async function analyzeEmail() {
  const input   = document.getElementById('emailInput').value.trim();
  const btn     = document.getElementById('predictBtn');
  const card    = document.getElementById('resultCard');
  const errDiv  = document.getElementById('errorMsg');

  // Reset UI state
  card.classList.add('hidden');
  errDiv.classList.add('hidden');

  if (!input) {
    showError("Please paste some email text before analyzing.");
    return;
  }

  // Loading state
  btn.disabled    = true;
  btn.textContent = "Analyzing...";

  try {
    const res  = await fetch('/predict', {
      method : 'POST',
      headers: { 'Content-Type': 'application/json' },
      body   : JSON.stringify({ email_text: input })
    });

    const data = await res.json();

    if (data.error) {
      showError(data.error);
      return;
    }

    // Populate result card
    const badge = document.getElementById('labelBadge');
    badge.textContent = data.label === 'Spam' ? '🚨 SPAM' : '✅ NOT SPAM';
    badge.className   = `badge ${data.label.toLowerCase()}`;

    document.getElementById('confidenceText').textContent =
      `Confidence: ${data.confidence}%`;

    document.getElementById('cleanedText').textContent =
      data.cleaned || '(empty after cleaning)';

    card.classList.remove('hidden');

  } catch (err) {
    showError("Server error. Make sure app.py is running.");
  } finally {
    btn.disabled    = false;
    btn.textContent = "Analyze Email";
  }
}

function showError(msg) {
  const errDiv       = document.getElementById('errorMsg');
  errDiv.textContent = msg;
  errDiv.classList.remove('hidden');
}

// Allow Ctrl+Enter to submit
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey && e.key === 'Enter') analyzeEmail();
});