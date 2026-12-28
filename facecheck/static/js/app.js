(function () {
  'use strict';

  var MAX_BYTES = 4 * 1024 * 1024;
  var MAX_PIXELS = 16000000;
  var THEME_KEY = 'facecheck-theme';
  var MODE_KEY = 'facecheck-mode';
  var ZOOMS = [1, 1.5, 2, 3];
  var DISPLAY = {
    LIKELY_REAL: 'LIKELY REAL',
    LIKELY_FAKE: 'LIKELY FAKE',
    LIKELY_MANIPULATED: 'LIKELY FAKE',
    INCONCLUSIVE: 'INCONCLUSIVE',
    NO_FACE: 'No face detected',
    MULTIPLE_FACES: 'Multiple faces detected',
    INSUFFICIENT_EVIDENCE: 'Insufficient image quality'
  };
  var INVALID_COPY = {
    NO_FACE: 'YuNet did not find a face, so this image was not scored.',
    MULTIPLE_FACES: 'More than one face was found. This model scores one face and did not return a label.',
    INSUFFICIENT_EVIDENCE: 'The image or the detected face is too small to score.'
  };
  var ICONS = {
    check: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6.5 12.5 10 16l7.5-8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    alert: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4.5 20 19H4L12 4.5Z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M12 10v4.2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><circle cx="12" cy="16.6" r=".8" fill="currentColor"/></svg>',
    minus: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="7.25" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M8.5 12h7" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
    frame: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5H6.5A1.5 1.5 0 0 0 5 7v1.5M16 5.5h1.5A1.5 1.5 0 0 1 19 7v1.5M19 15.5V17a1.5 1.5 0 0 1-1.5 1.5H16M8 18.5H6.5A1.5 1.5 0 0 1 5 17v-1.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
    frames: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="6" width="10" height="12" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M9 6V5.2A1.2 1.2 0 0 1 10.2 4H19a1 1 0 0 1 1 1V15a1 1 0 0 1-1 1h-.8" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>',
    image: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4.5" y="5.5" width="15" height="13" rx="2" fill="none" stroke="currentColor" stroke-width="1.6"/><circle cx="9" cy="10" r="1.2" fill="currentColor"/><path d="M6.5 16.5 10 13l2.2 2.2 1.6-1.6L17.5 17" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/></svg>'
  };
  var LOGO = '<svg viewBox="0 0 32 32" aria-hidden="true"><rect x="2.75" y="2.75" width="26.5" height="26.5" rx="7" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M10 12.4V10.2h2.2M19.8 10.2H22v2.2M10 19.6v2.2h2.2M19.8 21.8H22v-2.2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/><circle cx="16" cy="16" r="2.1" fill="currentColor"/></svg>';

  function must(id) {
    var node = document.getElementById(id);
    if (!node) throw new Error('Missing #' + id);
    return node;
  }

  var localFlag = must('local-flag');
  var themeToggle = must('theme-toggle');
  var drop = must('drop');
  var dropEmpty = must('drop-empty');
  var dropTitle = drop.querySelector('.drop-title');
  var dropTitleText = dropTitle.textContent;
  var fileInput = must('file-input');
  var browseBtn = must('browse');
  var preview = must('preview');
  var previewImg = must('preview-img');
  var fileMeta = must('file-meta');
  var metaName = must('meta-name');
  var metaSize = must('meta-size');
  var metaDim = must('meta-dim');
  var formError = must('form-error');
  var replaceBtn = must('replace');
  var removeBtn = must('remove');
  var zoomBtn = must('zoom');
  var analyzeBtn = must('analyze');
  var resultsPanel = must('results-panel');
  var resultStatus = must('result-status');
  var modeStandard = must('mode-standard');
  var modeStrict = must('mode-strict');
  var resultBody = must('result-body');
  var emptyState = must('empty-state');
  var resultActions = must('result-actions');
  var downloadBtn = must('download-report');
  var anotherBtn = must('another');
  var historyBlock = must('history');
  var historyList = must('history-list');
  var clearHistoryBtn = must('clear-history');
  var live = must('live');
  var viewer = must('viewer');
  var zoomOutBtn = must('zoom-out');
  var zoomLevel = must('zoom-level');
  var zoomInBtn = must('zoom-in');
  var fullscreenBtn = must('fullscreen');
  var viewerStage = must('viewer-stage');
  var viewerImg = must('viewer-img');
  var reportSheet = must('report-sheet');

  var analysisMode = 'standard';
  try {
    var storedMode = localStorage.getItem(MODE_KEY);
    if (storedMode === 'strict' || storedMode === 'standard') analysisMode = storedMode;
  } catch (err) {}
  var current = null;
  var busy = false;
  var decoding = false;
  var last = null;
  var requestId = 0;
  var sessionLog = [];
  var zoomIndex = 0;
  var dragDepth = 0;

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function icon(name) {
    var span = document.createElement('span');
    span.className = 'glyph';
    span.innerHTML = ICONS[name] || ICONS.minus;
    return span;
  }

  function displayName(file) {
    return (file && file.name) ? file.name : 'Pasted image';
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) {
      var kb = bytes / 1024;
      return (kb >= 10 ? kb.toFixed(0) : kb.toFixed(1)) + ' KB';
    }
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
  }

  function formatScore(value) {
    return value.toFixed(5);
  }

  function formatLong(date) {
    return new Intl.DateTimeFormat(undefined, { dateStyle: 'full', timeStyle: 'long' }).format(date);
  }

  function formatShort(date) {
    return new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' }).format(date);
  }

  function scoreNumber(value) {
    return typeof value === 'number' && isFinite(value) ? value : null;
  }

  function reducedMotion() {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  function announce(text) {
    live.textContent = '';
    window.setTimeout(function () { live.textContent = text; }, 30);
  }

  function setStatus(text) {
    resultStatus.textContent = text;
  }

  function showFormError(message) {
    formError.hidden = false;
    formError.textContent = message;
    announce(message);
  }

  function clearFormError() {
    formError.hidden = true;
    formError.textContent = '';
  }

  function isAllowedType(file) {
    var type = (file.type || '').toLowerCase();
    var allowed = {
      'image/jpeg': 1,
      'image/jpg': 1,
      'image/pjpeg': 1,
      'image/png': 1,
      'image/x-png': 1
    };
    if (type && type !== 'application/octet-stream') return !!allowed[type];
    var name = (file.name || '').toLowerCase();
    return name.endsWith('.jpg') || name.endsWith('.jpeg') || name.endsWith('.png');
  }

  function decodeImage(file) {
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () {
        var w = img.naturalWidth;
        var h = img.naturalHeight;
        if (!w || !h) {
          URL.revokeObjectURL(url);
          reject(new Error('unreadable'));
          return;
        }
        if (w * h > MAX_PIXELS) {
          URL.revokeObjectURL(url);
          reject(new Error('pixels'));
          return;
        }
        resolve({ file: file, url: url, width: w, height: h });
      };
      img.onerror = function () {
        URL.revokeObjectURL(url);
        reject(new Error('unreadable'));
      };
      img.src = url;
    });
  }

  function syncControls() {
    var locked = busy || decoding;
    var has = !!current;
    replaceBtn.disabled = !has || locked;
    removeBtn.disabled = !has || locked;
    zoomBtn.disabled = !has || locked;
    analyzeBtn.disabled = !has || locked;
    browseBtn.disabled = locked;
    analyzeBtn.textContent = busy ? 'Analyzing' : 'Analyze image';
    drop.tabIndex = locked ? -1 : 0;
    preview.hidden = !has;
    dropEmpty.hidden = has;
    fileMeta.hidden = !has;
    drop.classList.toggle('is-empty', !has);
    drop.classList.toggle('is-busy', locked);
    drop.setAttribute('aria-disabled', locked ? 'true' : 'false');
  }

  function renderEmpty() {
    resultBody.replaceChildren(emptyState);
  }

  function clearOutcome() {
    last = null;
    resultActions.hidden = true;
    renderEmpty();
  }

  function releaseCurrent() {
    if (current && current.url) URL.revokeObjectURL(current.url);
    current = null;
    previewImg.removeAttribute('src');
    previewImg.alt = '';
    viewerImg.removeAttribute('src');
    if (viewer.open) viewer.close();
    syncControls();
  }

  function applyTheme(theme, persist) {
    var next = theme === 'dark' ? 'dark' : 'light';
    var root = document.documentElement;
    root.classList.add('theme-switching');
    root.setAttribute('data-theme', next);
    window.requestAnimationFrame(function () {
      root.classList.remove('theme-switching');
    });
    var dark = next === 'dark';
    themeToggle.setAttribute('aria-pressed', dark ? 'true' : 'false');
    themeToggle.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
    var themeColor = document.querySelector('meta[name="theme-color"]');
    if (themeColor) themeColor.setAttribute('content', dark ? '#0B101B' : '#F7F9FC');
    if (persist) {
      try { localStorage.setItem(THEME_KEY, next); } catch (err) { /* private mode */ }
    }
  }

  function toggleTheme() {
    applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark', true);
  }

  function openDialog(id) {
    var dialog = document.getElementById(id);
    if (!dialog || dialog.open) return;
    dialog.showModal();
  }

  function anyDialogOpen() {
    return !!document.querySelector('dialog[open]');
  }

  function pick() {
    if (busy || decoding) return;
    fileInput.click();
  }

  function pickFromList(list) {
    var files = Array.prototype.slice.call(list || []);
    if (!files.length) return;
    var image = null;
    for (var i = 0; i < files.length; i += 1) {
      if (isAllowedType(files[i])) { image = files[i]; break; }
    }
    acceptFile(image || files[0]);
  }

  function acceptFile(file) {
    if (busy || decoding || !file) return;
    decoding = true;
    syncControls();
    clearFormError();
    if (!isAllowedType(file)) {
      decoding = false;
      syncControls();
      showFormError('Use a JPEG or PNG file.');
      return;
    }
    if (file.size <= 0) {
      decoding = false;
      syncControls();
      showFormError('This file is empty.');
      return;
    }
    if (file.size > MAX_BYTES) {
      decoding = false;
      syncControls();
      showFormError('This file is larger than 4 MB.');
      return;
    }
    var accepted = false;
  decodeImage(file).then(function (decoded) {
      if (busy) {
        URL.revokeObjectURL(decoded.url);
        return;
      }
      if (current && current.url) URL.revokeObjectURL(current.url);
      current = decoded;
      var name = displayName(current.file);
      previewImg.src = current.url;
      previewImg.alt = 'Preview of ' + name;
      metaName.textContent = name;
      metaName.title = name;
      metaSize.textContent = formatBytes(current.file.size);
      metaDim.textContent = current.width + ' × ' + current.height;
      clearOutcome();
      setStatus('Ready to analyze');
      if (viewer.open) {
        viewerImg.src = current.url;
        viewerImg.alt = 'Larger preview of ' + name;
        zoomIndex = 0;
        applyZoom();
      }
      announce('Selected ' + name + ', ' + formatBytes(current.file.size) + ', ' + current.width + ' by ' + current.height + ' pixels.');
      accepted = true;
    }).catch(function (error) {
      showFormError(error && error.message === 'pixels'
        ? 'This image is over 16 megapixels.'
        : 'This file could not be read as an image.');
    }).then(function () {
      decoding = false;
      syncControls();
      if (accepted && current && !busy) analyzeBtn.focus({ preventScroll: true });
    });
  }

  function renderLoading() {
    var wrap = el('div', 'loading');
    wrap.setAttribute('role', 'status');
    var spinner = el('span', 'spinner');
    spinner.setAttribute('aria-hidden', 'true');
    var copy = el('div', '');
    copy.appendChild(el('p', 'empty-title', 'Analyzing image'));
    copy.appendChild(el('p', 'empty-copy', 'Scoring this image with the research model. No progress percentage is available.'));
    var skeletons = el('div', 'skeletons');
    skeletons.setAttribute('aria-hidden', 'true');
    [72, 100, 84].forEach(function (width) {
      var bar = el('span', 'skeleton');
      bar.style.width = width + '%';
      skeletons.appendChild(bar);
    });
    copy.appendChild(skeletons);
    wrap.appendChild(spinner);
    wrap.appendChild(copy);
    resultBody.replaceChildren(wrap);
  }

  function addFact(list, term, value, mono, wide) {
    var row = el('div', wide ? 'wide' : '');
    var dt = el('dt', '', term);
    var dd = el('dd', mono ? 'mono' : '', value);
    dd.title = value;
    row.appendChild(dt);
    row.appendChild(dd);
    list.appendChild(row);
  }

  function iconFor(code, strength) {
    if (code === 'NO_FACE') return 'frame';
    if (code === 'MULTIPLE_FACES') return 'frames';
    if (code === 'INSUFFICIENT_EVIDENCE') return 'image';
    if (code === 'LIKELY_REAL' && strength !== 'weak') return 'check';
    if ((code === 'LIKELY_FAKE' || code === 'LIKELY_MANIPULATED') && strength === 'strong') return 'alert';
    return 'minus';
  }

  function toneFor(code, strength) {
    if (code === 'NO_FACE' || code === 'MULTIPLE_FACES' || code === 'INSUFFICIENT_EVIDENCE') return 'slate';
    if (code === 'INCONCLUSIVE' || strength === 'weak') return 'amber';
    if (code === 'LIKELY_REAL') return 'real';
    if (code === 'LIKELY_FAKE' || code === 'LIKELY_MANIPULATED') return 'fake';
    return 'slate';
  }

  function strengthText(code, strength) {
    if (code === 'INCONCLUSIVE') return 'Strict mode leaves this image unlabeled. It classifies fewer images.';
    if (strength === 'weak') return 'Weak evidence — result uncertain.';
    if (strength === 'moderate') return 'Evidence strength: Moderate';
    if (strength === 'strong') return 'Evidence strength: Strong';
    return '';
  }

  function activeDecision(data) {
    var bucket = data && data.modes && data.modes[analysisMode];
    if (bucket && typeof bucket.result === 'string') {
      return {
        code: bucket.result,
        strength: typeof bucket.strength === 'string' ? bucket.strength : null
      };
    }
    return {
      code: data.result,
      strength: typeof data.strength === 'string' ? data.strength : null
    };
  }

  function present(record) {
    var data = record.payload;
    var decision = activeDecision(data);
    return {
      at: record.at,
      name: record.name,
      size: record.size,
      width: typeof data.width === 'number' ? data.width : record.width,
      height: typeof data.height === 'number' ? data.height : record.height,
      payload: data,
      score: scoreNumber(data.fake_score),
      mode: analysisMode,
      code: decision.code,
      strength: decision.strength,
      label: DISPLAY[decision.code] || decision.code,
      tone: toneFor(decision.code, decision.strength),
      icon: iconFor(decision.code, decision.strength),
      strengthText: strengthText(decision.code, decision.strength),
      invalidCopy: INVALID_COPY[decision.code] || '',
      limitation: typeof data.note === 'string' ? data.note : ''
    };
  }

  function analysisDetails(view) {
    var data = view.payload || {};
    var box = document.createElement('details');
    box.className = 'analysis-details';
    var summary = document.createElement('summary');
    summary.textContent = 'Analysis details';
    box.appendChild(summary);
    var facts = el('dl', 'facts');
    addFact(facts, 'Analysis mode', view.mode === 'strict' ? 'Strict' : 'Standard', false, false);
    addFact(facts, 'Model score', view.score == null ? 'Not scored' : formatScore(view.score), true, false);
    if (typeof data.calibration === 'string') addFact(facts, 'Calibration', data.calibration, false, true);
    addFact(facts, 'Image resolution', view.width + ' × ' + view.height, true, false);
    addFact(facts, 'Face count', typeof data.faces === 'number' ? String(data.faces) : 'Not available', true, false);
    addFact(facts, 'Model version', typeof data.model_version === 'string' ? data.model_version : 'Not reported', true, false);
    addFact(facts, 'Analysis duration', typeof data.duration_ms === 'number' ? data.duration_ms + ' ms' : 'Not reported', true, false);
    if (data.branches && typeof data.branches.texture === 'number') {
      addFact(facts, 'Texture branch', formatScore(data.branches.texture), true, false);
    }
    if (data.branches && typeof data.branches.efficientnet_v2_b0 === 'number') {
      addFact(facts, 'EfficientNet branch', formatScore(data.branches.efficientnet_v2_b0), true, false);
    }
    addFact(facts, 'File', view.name, false, true);
    box.appendChild(facts);
    return box;
  }

  function buildOutcome(view) {
    var wrap = el('div', 'outcome reveal tone-' + view.tone);
    var verdict = el('div', 'verdict');
    verdict.appendChild(icon(view.icon));
    var copy = el('div', '');
    copy.appendChild(el('h3', 'verdict-title', view.label));
    verdict.appendChild(copy);
    wrap.appendChild(verdict);
    if (view.strengthText) wrap.appendChild(el('p', 'strength-line', view.strengthText));
    if (view.invalidCopy) wrap.appendChild(el('p', 'strength-line', view.invalidCopy));
    if (view.score != null && view.limitation) wrap.appendChild(el('p', 'limitation', view.limitation));
    wrap.appendChild(analysisDetails(view));
    return wrap;
  }

  function showFailure(message) {
    last = null;
    resultActions.hidden = true;
    setStatus('Could not analyze');
    var wrap = el('div', 'outcome reveal tone-slate');
    var verdict = el('div', 'verdict');
    verdict.appendChild(icon('alert'));
    var copy = el('div', '');
    copy.appendChild(el('p', 'kicker', 'Status'));
    copy.appendChild(el('h3', 'verdict-title', 'Could not analyze'));
    verdict.appendChild(copy);
    wrap.appendChild(verdict);
    wrap.appendChild(el('p', 'explain', message));
    resultBody.replaceChildren(wrap);
    announce('Could not analyze. ' + message);
    revealResults();
  }

  function pushHistory(record) {
    sessionLog.unshift({
      at: record.at,
      name: record.name,
      label: record.label,
      tone: record.tone,
      score: record.score
    });
    if (sessionLog.length > 8) sessionLog.pop();
    renderHistory();
  }

  function renderHistory() {
    historyList.replaceChildren();
    if (!sessionLog.length) {
      historyBlock.hidden = true;
      return;
    }
    historyBlock.hidden = false;
    sessionLog.forEach(function (item) {
      var li = el('li', 'tone-' + item.tone);
      var main = el('div', 'history-main');
      var dot = el('span', 'history-dot');
      dot.setAttribute('aria-hidden', 'true');
      main.appendChild(dot);
      main.appendChild(el('span', 'history-label', item.label));
      main.appendChild(el('span', 'history-name truncate', item.name));
      var side = el('div', 'history-side');
      if (item.score != null) side.appendChild(el('span', 'mono history-score', formatScore(item.score)));
      var time = document.createElement('time');
      time.dateTime = item.at;
      time.textContent = formatShort(new Date(item.at));
      side.appendChild(time);
      li.appendChild(main);
      li.appendChild(side);
      historyList.appendChild(li);
    });
  }

  function revealResults() {
    if (!window.matchMedia('(max-width: 1023px)').matches) return;
    resultsPanel.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'start' });
  }

  function showResult(data, snapshot) {
    last = {
      at: new Date().toISOString(),
      name: displayName(snapshot.file),
      size: snapshot.file.size,
      width: snapshot.width,
      height: snapshot.height,
      payload: data
    };
    var view = present(last);
    setStatus(analysisMode === 'strict' ? 'Strict analysis' : 'Standard analysis');
    resultBody.replaceChildren(buildOutcome(view));
    resultActions.hidden = false;
    pushHistory(view);
    announce(view.label + (view.strengthText ? '. ' + view.strengthText : '.'));
    revealResults();
  }

  function applyModeButtons() {
    modeStandard.setAttribute('aria-checked', analysisMode === 'standard' ? 'true' : 'false');
    modeStrict.setAttribute('aria-checked', analysisMode === 'strict' ? 'true' : 'false');
  }

  function setAnalysisMode(next) {
    if (busy || (next !== 'standard' && next !== 'strict')) return;
    analysisMode = next;
    try { localStorage.setItem(MODE_KEY, next); } catch (err) {}
    applyModeButtons();
    if (!last) {
      setStatus('Waiting for an image');
      return;
    }
    var view = present(last);
    if (sessionLog[0] && sessionLog[0].at === last.at) {
      sessionLog[0].label = view.label;
      sessionLog[0].tone = view.tone;
      renderHistory();
    }
    setStatus(analysisMode === 'strict' ? 'Strict analysis' : 'Standard analysis');
    resultBody.replaceChildren(buildOutcome(view));
    announce(view.label + (view.strengthText ? '. ' + view.strengthText : '.'));
  }

  function runAnalysis() {
    if (busy || decoding || !current) return;
    var snapshot = current;
    var id = ++requestId;
    busy = true;
    syncControls();
    preview.classList.add('scanning');
    resultsPanel.setAttribute('aria-busy', 'true');
    setStatus('Analyzing image');
    renderLoading();
    resultActions.hidden = true;
    announce('Analyzing image.');
    var body = new FormData();
    body.append('file', snapshot.file, snapshot.file.name || 'image.jpg');
    fetch('/detect', { method: 'POST', body: body }).then(function (response) {
      return response.json().catch(function () { return null; }).then(function (data) {
        return { ok: response.ok, data: data };
      });
    }).then(function (payload) {
      if (id !== requestId) return;
      var data = payload.data;
      if (!payload.ok) {
        showFailure((data && typeof data.error === 'string' && data.error) || 'The server could not analyze this image.');
        return;
      }
      if (!data || typeof data.result !== 'string') {
        showFailure('The server returned an unexpected response.');
        return;
      }
      showResult(data, snapshot);
    }).catch(function () {
      if (id !== requestId) return;
      showFailure('FaceCheck could not reach the server at http://127.0.0.1:5056. Start the application and try again.');
    }).then(function () {
      if (id !== requestId) return;
      busy = false;
      preview.classList.remove('scanning');
      resultsPanel.removeAttribute('aria-busy');
      syncControls();
    });
  }

  function fillReport(record) {
    var view = present(record);
    var data = view.payload || {};
    reportSheet.replaceChildren();
    var brand = el('header', 'report-brand');
    var mark = el('div', 'report-mark');
    mark.innerHTML = LOGO;
    var titles = el('div', '');
    titles.appendChild(el('p', 'report-name', 'FaceCheck'));
    titles.appendChild(el('p', 'report-sub', 'Analysis report'));
    brand.appendChild(mark);
    brand.appendChild(titles);

    var when = new Date(view.at);
    var stamp = el('p', 'report-stamp', formatLong(when) + ' · ' + when.toISOString());
    var facts = el('dl', 'report-facts');
    addFact(facts, 'File', view.name, false, false);
    addFact(facts, 'Classification', view.label, false, false);
    addFact(facts, 'Analysis mode', view.mode === 'strict' ? 'Strict' : 'Standard', false, false);
    if (view.strengthText) addFact(facts, 'Evidence', view.strengthText, false, true);
    addFact(facts, 'Model score', view.score == null ? 'Not scored' : formatScore(view.score), true, false);
    if (typeof data.calibration === 'string') addFact(facts, 'Calibration', data.calibration, false, true);
    addFact(facts, 'Image resolution', view.width + ' × ' + view.height, true, false);
    addFact(facts, 'Face count', typeof data.faces === 'number' ? String(data.faces) : 'Not available', true, false);
    addFact(facts, 'Model version', typeof data.model_version === 'string' ? data.model_version : 'Not reported', true, false);
    addFact(facts, 'Analysis duration', typeof data.duration_ms === 'number' ? data.duration_ms + ' ms' : 'Not reported', true, false);

    reportSheet.appendChild(brand);
    reportSheet.appendChild(stamp);
    reportSheet.appendChild(facts);
    if (view.invalidCopy) reportSheet.appendChild(el('p', 'report-copy', view.invalidCopy));
    if (view.score != null && view.limitation) reportSheet.appendChild(el('p', 'report-copy', view.limitation));
    reportSheet.appendChild(el('p', 'report-copy', 'The photograph is not included in this report.'));
  }

  function printReport() {
    if (!last) return;
    fillReport(last);
    reportSheet.hidden = false;
    document.body.classList.add('printing');
    function cleanup() {
      document.body.classList.remove('printing');
      reportSheet.hidden = true;
      window.removeEventListener('afterprint', cleanup);
    }
    window.addEventListener('afterprint', cleanup);
    window.requestAnimationFrame(function () { window.print(); });
  }

  function resetWorkspace() {
    if (busy || decoding) return;
    requestId += 1;
    releaseCurrent();
    clearOutcome();
    clearFormError();
    setStatus('Waiting for an image');
    browseBtn.focus();
  }

  function applyZoom() {
    var zoom = ZOOMS[zoomIndex];
    zoomLevel.textContent = Math.round(zoom * 100) + '%';
    zoomOutBtn.disabled = zoomIndex === 0;
    zoomInBtn.disabled = zoomIndex === ZOOMS.length - 1;
    if (!current) return;
    if (zoom === 1) {
      viewerStage.classList.remove('is-zoomed');
      viewerImg.style.width = '';
    } else {
      viewerStage.classList.add('is-zoomed');
      viewerImg.style.width = Math.round(Math.min(current.width * zoom, 3200)) + 'px';
    }
  }

  function changeZoom(step) {
    var next = zoomIndex + step;
    if (next < 0 || next >= ZOOMS.length) return;
    zoomIndex = next;
    applyZoom();
  }

  function openViewer() {
    if (!current) return;
    viewerImg.src = current.url;
    viewerImg.alt = 'Larger preview of ' + displayName(current.file);
    zoomIndex = 0;
    applyZoom();
    viewer.showModal();
  }

  function setDragTitle(active) {
    if (!dropTitle) return;
    dropTitle.textContent = active && !current ? 'Drop to upload' : dropTitleText;
  }

  applyModeButtons();
  modeStandard.addEventListener('click', function () { setAnalysisMode('standard'); });
  modeStrict.addEventListener('click', function () { setAnalysisMode('strict'); });

  browseBtn.addEventListener('click', function (event) {
    event.stopPropagation();
    pick();
  });
  replaceBtn.addEventListener('click', pick);
  removeBtn.addEventListener('click', resetWorkspace);
  zoomBtn.addEventListener('click', openViewer);
  analyzeBtn.addEventListener('click', runAnalysis);
  anotherBtn.addEventListener('click', resetWorkspace);
  downloadBtn.addEventListener('click', printReport);
  clearHistoryBtn.addEventListener('click', function () {
    sessionLog = [];
    renderHistory();
  });
  themeToggle.addEventListener('click', toggleTheme);

  drop.addEventListener('click', function (event) {
    if (event.target.closest('button')) return;
    if (current) return;
    pick();
  });
  drop.addEventListener('keydown', function (event) {
    if (current) return;
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      pick();
    }
  });

  fileInput.addEventListener('change', function () {
    var file = fileInput.files && fileInput.files[0];
    fileInput.value = '';
    if (file) acceptFile(file);
  });

  drop.addEventListener('dragenter', function (event) {
    event.preventDefault();
    dragDepth += 1;
    if (!busy && !decoding) {
      drop.classList.add('dragover');
      setDragTitle(true);
    }
  });
  drop.addEventListener('dragover', function (event) {
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = (busy || decoding) ? 'none' : 'copy';
  });
  drop.addEventListener('dragleave', function () {
    dragDepth -= 1;
    if (dragDepth <= 0) {
      dragDepth = 0;
      drop.classList.remove('dragover');
      setDragTitle(false);
    }
  });
  drop.addEventListener('drop', function (event) {
    event.preventDefault();
    dragDepth = 0;
    drop.classList.remove('dragover');
    setDragTitle(false);
    if (busy || decoding) return;
    pickFromList(event.dataTransfer && event.dataTransfer.files);
  });

  window.addEventListener('dragover', function (event) { event.preventDefault(); });
  window.addEventListener('drop', function (event) { event.preventDefault(); });

  window.addEventListener('paste', function (event) {
    if (busy || decoding) return;
    var data = event.clipboardData;
    if (!data) return;
    var files = [];
    if (data.files && data.files.length) {
      for (var i = 0; i < data.files.length; i += 1) files.push(data.files[i]);
    }
    if (data.items) {
      for (var j = 0; j < data.items.length; j += 1) {
        if (data.items[j].kind === 'file') {
          var file = data.items[j].getAsFile();
          if (file) files.push(file);
        }
      }
    }
    if (!files.length) return;
    event.preventDefault();
    pickFromList(files);
  });

  document.addEventListener('keydown', function (event) {
    if (event.key === '?' && !event.ctrlKey && !event.metaKey && !event.altKey) {
      if (anyDialogOpen()) return;
      event.preventDefault();
      openDialog('help');
      return;
    }
    if ((event.key === 'd' || event.key === 'D') && event.shiftKey && !event.ctrlKey && !event.metaKey && !event.altKey) {
      event.preventDefault();
      toggleTheme();
      return;
    }
    if (viewer.open && (event.key === '+' || event.key === '=' || event.key === '-' || event.key === '_')) {
      event.preventDefault();
      changeZoom(event.key === '+' || event.key === '=' ? 1 : -1);
      return;
    }
    if (event.key === 'Enter' && !event.repeat && !event.shiftKey && !event.ctrlKey && !event.metaKey && !event.altKey) {
      if (anyDialogOpen()) return;
      if (event.target && event.target.closest && event.target.closest('button, a, input, textarea')) return;
      if (current && !busy && !decoding) {
        event.preventDefault();
        runAnalysis();
      }
    }
  });

  document.querySelectorAll('[data-open]').forEach(function (button) {
    button.addEventListener('click', function () {
      openDialog(button.getAttribute('data-open'));
    });
  });
  document.querySelectorAll('dialog').forEach(function (dialog) {
    dialog.addEventListener('click', function (event) {
      if (event.target === dialog) dialog.close();
    });
    dialog.querySelectorAll('[data-close]').forEach(function (button) {
      button.addEventListener('click', function () { dialog.close(); });
    });
  });

  zoomOutBtn.addEventListener('click', function () { changeZoom(-1); });
  zoomInBtn.addEventListener('click', function () { changeZoom(1); });
  fullscreenBtn.addEventListener('click', function () {
    if (document.fullscreenElement) {
      document.exitFullscreen();
      return;
    }
    if (viewer.classList.contains('viewer-fill')) {
      viewer.classList.remove('viewer-fill');
      fullscreenBtn.textContent = 'Full screen';
      return;
    }
    var target = viewer.requestFullscreen ? viewer : viewerStage;
    target.requestFullscreen().then(function () {
      fullscreenBtn.textContent = 'Exit full screen';
    }).catch(function () {
      viewer.classList.add('viewer-fill');
      fullscreenBtn.textContent = 'Exit full screen';
    });
  });
  document.addEventListener('fullscreenchange', function () {
    var on = document.fullscreenElement === viewer || document.fullscreenElement === viewerStage;
    fullscreenBtn.textContent = on ? 'Exit full screen' : 'Full screen';
  });
  viewer.addEventListener('close', function () {
    zoomIndex = 0;
    viewerStage.classList.remove('is-zoomed');
    viewer.classList.remove('viewer-fill');
    fullscreenBtn.textContent = 'Full screen';
    if (document.fullscreenElement) document.exitFullscreen().catch(function () {});
  });

  previewImg.addEventListener('dragstart', function (event) { event.preventDefault(); });

  var host = location.hostname;
  if (host === '127.0.0.1' || host === 'localhost' || host === '::1' || host === '[::1]') {
    localFlag.hidden = false;
  }

  applyTheme(document.documentElement.getAttribute('data-theme') || 'light', false);
  try {
    var media = window.matchMedia('(prefers-color-scheme: dark)');
    media.addEventListener('change', function (event) {
      var stored = null;
      try { stored = localStorage.getItem(THEME_KEY); } catch (err) { stored = 'set'; }
      if (!stored) applyTheme(event.matches ? 'dark' : 'light', false);
    });
  } catch (err) { /* matchMedia unavailable */ }

  syncControls();
  applyZoom();
})();
