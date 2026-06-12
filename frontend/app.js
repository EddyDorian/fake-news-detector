/**
 * app.js
 * ──────
 * Lógica de interactividad del frontend VeritasScan.
 * Responsabilidad única: comunicación con la API y actualización del DOM.
 *
 * Módulos lógicos:
 *   1. Configuración
 *   2. Contador de caracteres
 *   3. Función principal de análisis
 *   4. Renderizado del resultado
 *   5. Manejo de errores
 *   6. Estado de carga
 *   7. Limpieza
 *   8. Atajo de teclado
 */

// ─────────────────────────────────────────────
// 1. Configuración
// ─────────────────────────────────────────────
const API_BASE    = 'http://localhost:8000';
const WARN_CHARS  = 2500;

// Referencias al DOM
const textarea    = document.getElementById('news-input');
const charCount   = document.getElementById('char-count');
const analyzeBtn  = document.getElementById('analyze-btn');
const resultEl    = document.getElementById('result');
const errorBox    = document.getElementById('error-box');


// ─────────────────────────────────────────────
// 2. Contador de caracteres
// ─────────────────────────────────────────────
textarea.addEventListener('input', () => {
  const n = textarea.value.length;
  charCount.textContent = `${n.toLocaleString('es')} caracteres`;
  charCount.classList.toggle('warn', n > WARN_CHARS);
  analyzeBtn.disabled = n === 0;
  hideError();
  hideResult();
});


// ─────────────────────────────────────────────
// 3. Función principal de análisis
// ─────────────────────────────────────────────
async function analyze() {
  const texto = textarea.value.trim();
  if (!texto) return;

  hideError();
  hideResult();
  setLoading(true);

  try {
    const response = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ texto }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Error HTTP ${response.status}`);
    }

    const data = await response.json();
    renderResult(data);

  } catch (error) {
    showError(
      error.message ||
      'No se pudo conectar con el backend. Verifica que el servidor esté corriendo en localhost:8000.'
    );
  } finally {
    setLoading(false);
  }
}


// ─────────────────────────────────────────────
// 4. Renderizado del resultado
// ─────────────────────────────────────────────
function renderResult(data) {
  const isVeraz = data.etiqueta === 'Veraz';

  // Clase de color
  resultEl.classList.remove('veraz', 'falso');
  resultEl.classList.add(isVeraz ? 'veraz' : 'falso');

  // Veredicto
  document.getElementById('verdict-label').textContent = data.etiqueta.toUpperCase();
  document.getElementById('verdict-sub').textContent = isVeraz
    ? 'El modelo clasifica esta noticia como veraz'
    : 'El modelo detecta indicios de información falsa';

  // Barra de confianza (diferida para activar la transición CSS)
  document.getElementById('confidence-val').textContent = `${data.confianza}%`;
  const bar = document.getElementById('bar-fill');
  bar.style.width = '0%';
  requestAnimationFrame(() => requestAnimationFrame(() => {
    bar.style.width = `${data.confianza}%`;
  }));

  // Probabilidades
  document.getElementById('prob-veraz').textContent = `${data.probabilidades.Veraz}%`;
  document.getElementById('prob-falso').textContent = `${data.probabilidades.Falso}%`;

  // Texto procesado
  document.getElementById('processed-text').textContent = data.texto_procesado || '—';

  // Mostrar panel con animación
  resultEl.classList.add('visible');
}

function hideResult() {
  resultEl.classList.remove('visible', 'veraz', 'falso');
  document.getElementById('bar-fill').style.width = '0%';
}


// ─────────────────────────────────────────────
// 5. Manejo de errores
// ─────────────────────────────────────────────
function showError(msg) {
  document.getElementById('error-msg').textContent = msg;
  errorBox.classList.add('visible');
}

function hideError() {
  errorBox.classList.remove('visible');
}


// ─────────────────────────────────────────────
// 6. Estado de carga
// ─────────────────────────────────────────────
function setLoading(on) {
  analyzeBtn.disabled = on;
  analyzeBtn.innerHTML = on
    ? '<span class="spinner"></span>Analizando…'
    : 'Analizar noticia';
}


// ─────────────────────────────────────────────
// 7. Limpieza
// ─────────────────────────────────────────────
function clearAll() {
  textarea.value = '';
  charCount.textContent = '0 caracteres';
  charCount.classList.remove('warn');
  analyzeBtn.disabled = true;
  hideError();
  hideResult();
  textarea.focus();
}


// ─────────────────────────────────────────────
// 8. Atajo de teclado: Ctrl+Enter para analizar
// ─────────────────────────────────────────────
textarea.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') analyze();
});
