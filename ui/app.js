/* Meeting copilot panel. Live mode talks to the helper over HTTP.
   Tauri is optional: window.__TAURI__ is ignored unless it is really there.
   Preview mode does not call the network. */
(function () {
  const state = {
    mode: "live",
    host: "127.0.0.1",
    port: 8765,
    model: "grok-4.20-non-reasoning",
    hotkey: "Ctrl+Shift+Space",
    showConsent: false,
    sessionActive: false,
    paused: false,
    muted: false,
    questionsFrom: "them",
    cardFloor: 0,
    rev: 0,
    llmConfigured: true,
    saveTranscripts: false,
    sttModel: "",
    sttDevice: "",
    mergeGapS: 3,
    audioError: "",
    connectionError: "",
    consentError: "",
    elapsed: 0,
    startedAt: 0,
    transcript: [],
    questions: [],
    errors: {},
  };

  let events = null;
  let timer = null;
  let pageHotkeyBound = false;
  /* Stick to the newest line only while the reader is already near the bottom. */
  let transcriptPinned = true;
  let cardsPinned = true;
  let transcriptHold = 0;
  let cardsHold = 0;
  const PIN_SLACK = 24;

  function bootPreview(sample) {
    Object.assign(state, sample, { mode: "preview", showConsent: false });
    render();
  }

  function bootLive() {
    state.mode = "live";
    state.showConsent = true;
    // The browser panel is served by the helper, so this page's origin is
    // the API. Tauri serves the UI on a different port and injects __COPILOT__.
    if (!tauriEventApi()) applyPageOrigin();
    const cfg = window.__COPILOT__ || {};
    if (cfg.host) state.host = cfg.host;
    if (cfg.port) state.port = Number(cfg.port);
    render();
    refreshHealth();
    bindHotkey();
    if (!timer) {
      timer = setInterval(tick, 1000);
    }
  }

  function applyPageOrigin() {
    try {
      if (location.protocol !== "http:" && location.protocol !== "https:") return;
      const host = location.hostname;
      if (host !== "127.0.0.1" && host !== "localhost" && host !== "::1") return;
      state.host = host;
      if (location.port) state.port = Number(location.port);
    } catch (_err) {
      /* file:// and a missing location keep the defaults. */
    }
  }

  function base() {
    let host = state.host;
    if (host.indexOf(":") !== -1 && host.charAt(0) !== "[") host = "[" + host + "]";
    return "http://" + host + ":" + state.port;
  }

  async function refreshHealth() {
    try {
      const health = await getJSON("/health");
      state.model = health.model || state.model;
      state.hotkey = health.hotkey || state.hotkey;
      state.llmConfigured = !!health.llm_configured;
      state.saveTranscripts = !!health.save_transcripts;
      if (health.stt_model) state.sttModel = health.stt_model;
      if (health.stt_device) state.sttDevice = health.stt_device;
      if (health.merge_gap_s !== undefined && health.merge_gap_s !== null) {
        state.mergeGapS = Number(health.merge_gap_s);
      }
      if (health.questions_from) state.questionsFrom = String(health.questions_from).toLowerCase();
      state.connectionError = "";
      render();
    } catch (_err) {
      state.connectionError = "The sidecar is not running on " + base() + ".";
      render();
    }
  }

  async function getJSON(path) {
    const response = await fetch(base() + path);
    if (!response.ok) throw new Error(String(response.status));
    return response.json();
  }

  async function post(action, extra) {
    const response = await fetch(base() + "/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.assign({ action: action }, extra || {})),
    });
    const payload = await response.json().catch(function () { return {}; });
    if (!response.ok) {
      const error = new Error(payload.message || payload.error || "request failed");
      error.payload = payload;
      error.status = response.status;
      throw error;
    }
    return payload;
  }

  async function startSession() {
    state.consentError = "";
    try {
      const snap = await post("start", { consent: true });
      state.showConsent = false;
      state.sessionActive = true;
      state.startedAt = Date.now();
      state.elapsed = 0;
      state.audioError = snap.audio_error || "";
      applySnapshot(snap);
      openEvents();
    } catch (err) {
      state.consentError = (err && err.message) || "Could not start the session.";
      render();
    }
  }

  async function endSession() {
    try {
      await post("end");
    } catch (_err) {
      /* The reminder still returns if the sidecar already stopped. */
    }
    if (events) {
      events.close();
      events = null;
    }
    state.sessionActive = false;
    state.paused = false;
    state.muted = false;
    state.showConsent = true;
    render();
  }

  async function togglePause() {
    if (!state.sessionActive || state.showConsent) return;
    if (state.mode === "preview") {
      state.paused = !state.paused;
      render();
      return;
    }
    const snap = await post(state.paused ? "resume" : "pause");
    applySnapshot(snap);
  }

  async function toggleMute() {
    if (!state.sessionActive) return;
    if (state.mode === "preview") {
      state.muted = !state.muted;
      render();
      return;
    }
    const snap = await post(state.muted ? "unmute" : "mute");
    applySnapshot(snap);
  }

  async function setQuestionsFrom(value) {
    value = String(value || "").toLowerCase();
    if (value !== "them" && value !== "me" && value !== "both") return;
    if (state.questionsFrom === value) return;
    if (state.mode === "preview") {
      state.questionsFrom = value;
      render();
      return;
    }
    const snap = await post("questions_from", { value: value });
    applySnapshot(snap);
  }

  async function clearBoard() {
    if (!state.sessionActive) return;
    if (state.mode === "preview") {
      state.transcript = [];
      state.questions = [];
      state.errors = {};
      render();
      return;
    }
    const snap = await post("clear");
    state.errors = {};
    applySnapshot(snap);
  }

  function applyFlags(snap) {
    if (!snap) return;
    if (snap.session_active !== undefined) state.sessionActive = !!snap.session_active;
    if (snap.paused !== undefined) state.paused = !!snap.paused;
    if (snap.muted !== undefined) state.muted = !!snap.muted;
    if (snap.questions_from) state.questionsFrom = String(snap.questions_from).toLowerCase();
    if (snap.model) state.model = snap.model;
    if (snap.stt_model) state.sttModel = snap.stt_model;
    if (snap.stt_device) state.sttDevice = snap.stt_device;
    if (snap.merge_gap_s !== undefined && snap.merge_gap_s !== null) {
      state.mergeGapS = Number(snap.merge_gap_s);
    }
  }

  function newerThan(item, rev) {
    return Number(item && item.rev || 0) > rev;
  }

  function applySnapshot(snap) {
    snap = snap || {};
    var rev = snap.rev == null || snap.rev === "" ? null : Number(snap.rev);
    if (rev != null && state.rev && rev < state.rev) {
      // Clear's HTTP body can arrive after a newer card on the event stream.
      // An older snapshot must not replace that card.
      render();
      return;
    }
    applyFlags(snap);
    if (rev != null && isFinite(rev)) state.rev = Math.max(state.rev || 0, rev);
    state.transcript = (snap.transcript || []).concat(snap.partials || []);
    state.questions = snap.questions || [];
    render();
  }

  function noteRev(data) {
    if (!data || data.rev == null || data.rev === "") return true;
    var rev = Number(data.rev);
    if (!isFinite(rev)) return true;
    if (state.rev && rev < state.rev) return false;
    if (rev > state.rev) state.rev = rev;
    return true;
  }

  function cardEventAccepted(floor, event) {
    if (!event || event.id == null || event.id === "") return false;
    var id = Number(event.id);
    if (!isFinite(id)) return true;
    if (floor && id < floor) return false;
    return true;
  }

  function noteCardId(id) {
    var n = Number(id);
    if (isFinite(n) && n > state.cardFloor) state.cardFloor = n;
  }

  function applyEvent(type, data) {
    data = data || {};
    if (type === "snapshot") {
      applySnapshot(data);
      return true;
    }
    if (type === "cleared") {
      if (!noteRev(data)) return false;
      var rev = Number(data.rev || 0);
      state.transcript = state.transcript.filter(function (item) { return newerThan(item, rev); });
      state.questions = state.questions.filter(function (item) { return newerThan(item, rev); });
      state.errors = {};
      state.cardFloor = 0;
      applyFlags(data);
      render();
      return true;
    }
    if (type === "state") {
      if (!noteRev(data)) return false;
      applyFlags(data);
      render();
      return true;
    }
    if (!noteRev(data)) return false;
    if (type === "transcript") {
      upsert(state.transcript, data);
      render();
      return true;
    }
    if (type === "suggestion_start") {
      if (!cardEventAccepted(state.cardFloor, data)) return false;
      noteCardId(data.id);
      upsert(state.questions, {
        id: data.id,
        rev: data.rev,
        speaker: data.speaker,
        text: data.text,
        categories: data.categories,
        suggestion: "",
        answer: "",
        points: [],
        sources: [],
        done: false,
      });
      render();
      return true;
    }
    if (type === "suggestion_token") {
      if (data.target === "insight") return false;
      var tokenCard = find(state.questions, data.id);
      if (!tokenCard) return false;
      tokenCard.suggestion = (tokenCard.suggestion || "") + data.token;
      patchSuggestion(data.id, tokenCard.suggestion);
      return true;
    }
    if (type === "suggestion_done") {
      if (data.target === "insight") return false;
      var question = find(state.questions, data.id);
      if (!question) return false;
      question.suggestion = data.suggestion || "";
      question.answer = "";
      var incoming = (data.points || []).map(finishBullet).filter(Boolean);
      if (!incoming.length) incoming = liveBullets(data.suggestion || data.answer || "");
      question.points = incoming;
      question.sources = [];
      question.done = true;
      question.cancelled = !!data.cancelled;
      if (data.rev != null) question.rev = data.rev;
      render();
      return true;
    }
    if (type === "error") {
      if (data.id) state.errors[data.id] = data.message;
      else state.audioError = data.message || "Something went wrong.";
      render();
      return true;
    }
    return false;
  }

  function openEvents() {
    if (events) events.close();
    events = new EventSource(base() + "/events");
    ["snapshot", "transcript", "suggestion_start", "suggestion_token", "suggestion_done", "error", "cleared", "state"].forEach(function (type) {
      events.addEventListener(type, function (message) {
        var data = {};
        try {
          data = JSON.parse(message.data);
        } catch (_err) {
          return;
        }
        applyEvent(type, data);
      });
    });
  }

  function upsert(list, item) {
    const index = list.findIndex(function (row) { return row.id === item.id; });
    if (item.drop) {
      if (index !== -1) list.splice(index, 1);
      return;
    }
    if (index === -1) list.push(item);
    else list[index] = Object.assign({}, list[index], item);
  }

  function mergeLines(lines, gapS) {
    var gap = Number(gapS);
    if (!isFinite(gap) || gap < 0) gap = 3;
    var out = [];
    (lines || []).forEach(function (line) {
      if (!line || line.drop) return;
      if (line.partial) {
        out.push(line);
        return;
      }
      var prev = out.length ? out[out.length - 1] : null;
      var dt = Number(line.t || 0) - Number(prev && prev.t || 0);
      if (prev && !prev.partial && prev.speaker === line.speaker && dt >= 0 && dt <= gap) {
        out[out.length - 1] = {
          id: prev.id,
          speaker: prev.speaker,
          text: String((prev.text || "") + " " + (line.text || "")).replace(/\s+/g, " ").trim(),
          t: prev.t,
          partial: false,
        };
        return;
      }
      out.push(line);
    });
    return out;
  }

  function find(list, id) {
    return list.find(function (row) { return row.id === id; });
  }

  function tick() {
    if (state.mode !== "live" || !state.sessionActive || state.paused || !state.startedAt) return;
    state.elapsed = (Date.now() - state.startedAt) / 1000;
    const node = document.querySelector("[data-timer]");
    if (node) node.textContent = formatTime(state.elapsed);
  }

  function patchSuggestion(id, text) {
    const node = document.querySelector('[data-suggestion="' + id + '"]');
    if (!node || node.tagName !== "UL") {
      render();
      return;
    }
    const bullets = liveBullets(text);
    node.classList.toggle("pending", !bullets.length);
    if (!bullets.length) {
      node.innerHTML = '<li class="pending">Drafting…</li>';
      return;
    }
    node.innerHTML = bullets.map(function (point) {
      return "<li>" + esc(point) + "</li>";
    }).join("");
    followNewestCard();
  }

  let lastCardCount = 0;

  function nearBottom(node) {
    if (!node) return true;
    return node.scrollTop + node.clientHeight >= node.scrollHeight - PIN_SLACK;
  }

  function render() {
    const root = document.getElementById("app");
    if (!root) return;
    const log = root.querySelector(".transcript");
    const cards = root.querySelector(".questions-scroll");
    if (log) {
      transcriptPinned = nearBottom(log);
      if (!transcriptPinned) transcriptHold = log.scrollTop;
    }
    if (cards) {
      cardsPinned = nearBottom(cards);
      if (!cardsPinned) cardsHold = cards.scrollTop;
    }
    root.innerHTML = template();
    bind();
    restoreColumnScroll();
  }

  function restoreColumnScroll() {
    const log = document.querySelector(".transcript");
    if (log) log.scrollTop = transcriptPinned ? log.scrollHeight : transcriptHold;
    const cards = document.querySelector(".questions-scroll");
    if (cards) {
      const list = cards.querySelector(".questions");
      const count = list ? list.children.length : 0;
      if (count > lastCardCount) {
        cardsPinned = true;
      }
      lastCardCount = count;
      cards.scrollTop = cardsPinned ? cards.scrollHeight : cardsHold;
    }
  }

  function followNewestCard() {
    const cards = document.querySelector(".questions-scroll");
    if (cards && cardsPinned) cards.scrollTop = cards.scrollHeight;
  }

  function onTranscriptScroll() {
    transcriptPinned = nearBottom(this);
    if (!transcriptPinned) transcriptHold = this.scrollTop;
  }

  function onCardsScroll() {
    cardsPinned = nearBottom(this);
    if (!cardsPinned) cardsHold = this.scrollTop;
  }

  function bindColumns() {
    const log = document.querySelector(".transcript");
    const cards = document.querySelector(".questions-scroll");
    if (log) log.addEventListener("scroll", onTranscriptScroll);
    if (cards) cards.addEventListener("scroll", onCardsScroll);
  }

  function bind() {
    const start = document.getElementById("start-session");
    const later = document.getElementById("not-now");
    const end = document.getElementById("end-session");
    const pause = document.getElementById("pause");
    const mute = document.getElementById("mute");
    const clear = document.getElementById("clear");
    const download = document.getElementById("download-transcript");
    const retry = document.getElementById("retry-health");
    const ask = document.querySelectorAll("[data-questions-from]");
    if (start) start.addEventListener("click", startSession);
    if (later) later.addEventListener("click", function () {
      state.showConsent = false;
      render();
    });
    if (end) end.addEventListener("click", endSession);
    if (pause) pause.addEventListener("click", function () { togglePause().catch(showActionError); });
    if (mute) mute.addEventListener("click", function () { toggleMute().catch(showActionError); });
    if (clear) clear.addEventListener("click", function () { clearBoard().catch(showActionError); });
    if (download) download.addEventListener("click", downloadTranscript);
    if (retry) retry.addEventListener("click", refreshHealth);
    ask.forEach(function (button) {
      button.addEventListener("click", function () {
        setQuestionsFrom(button.getAttribute("data-questions-from")).catch(showActionError);
      });
    });
    bindColumns();
  }

  function showActionError(err) {
    state.audioError = (err && err.message) || "The sidecar did not accept that.";
    render();
  }

  function tauriEventApi() {
    try {
      const tauri = window.__TAURI__;
      if (!tauri || !tauri.event || typeof tauri.event.listen !== "function") return null;
      return tauri.event;
    } catch (_err) {
      return null;
    }
  }

  function bindHotkey() {
    const eventsApi = tauriEventApi();
    if (eventsApi) {
      Promise.resolve(eventsApi.listen("hotkey", function () {
        togglePause().catch(showActionError);
      })).catch(function () {
        bindPageHotkey();
      });
      return;
    }
    bindPageHotkey();
  }

  function bindPageHotkey() {
    if (pageHotkeyBound) return;
    pageHotkeyBound = true;
    document.addEventListener("keydown", function (event) {
      if (state.mode !== "live" || event.repeat) return;
      const tag = event.target && event.target.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!matchesHotkey(event, state.hotkey)) return;
      event.preventDefault();
      togglePause().catch(showActionError);
    });
  }

  function matchesHotkey(event, spec) {
    const parts = String(spec || "").split("+").map(function (part) {
      return part.trim().toLowerCase();
    }).filter(Boolean);
    let wantCtrl = false;
    let wantShift = false;
    let wantAlt = false;
    let wantMeta = false;
    let key = "";
    parts.forEach(function (part) {
      if (part === "ctrl" || part === "control") wantCtrl = true;
      else if (part === "shift") wantShift = true;
      else if (part === "alt" || part === "option") wantAlt = true;
      else if (part === "super" || part === "win" || part === "meta" || part === "cmd" || part === "command") wantMeta = true;
      else key = part;
    });
    if (!key) return false;
    if (event.ctrlKey !== wantCtrl || event.shiftKey !== wantShift || event.altKey !== wantAlt || event.metaKey !== wantMeta) {
      return false;
    }
    if (key === "space") {
      return event.code === "Space" || event.key === " " || event.key === "Spacebar";
    }
    if (key === "enter" || key === "return") return event.key === "Enter";
    if (key === "escape" || key === "esc") return event.key === "Escape";
    if (key === "tab") return event.key === "Tab";
    return String(event.key || "").toLowerCase() === key;
  }

  function template() {
    const live = state.mode === "live";
    return (
      '<div class="panel">' +
      header() +
      reminder() +
      askFrom() +
      banners() +
      '<div class="columns">' +
      '<section class="column" aria-label="Live transcript">' +
      '<h2 class="column-head">Transcript</h2>' +
      transcript() +
      "</section>" +
      '<section class="column" aria-label="Questions and answers">' +
      '<h2 class="column-head">Questions</h2>' +
      questions() +
      "</section>" +
      "</div>" +
      controls() +
      "</div>" +
      (live && state.showConsent ? consent() : "")
    );
  }

  function header() {
    const dotClass = !state.sessionActive ? "dot idle" : state.paused ? "dot paused" : "dot";
    const label = !state.sessionActive ? "Idle" : state.paused ? "Paused" : "Live";
    const end = state.mode === "live" && state.sessionActive
      ? '<button type="button" id="end-session" class="end-session">End session</button>'
      : "";
    var deviceLine = sttShort();
    return (
      '<header class="top">' +
      '<div class="brand"><span class="mark" aria-hidden="true">' + mark() + "</span>" +
      "<div><h1>Meeting copilot</h1>" +
      '<p class="eyebrow">Teams · on this PC' + end + "</p></div></div>" +
      '<div class="status' + (state.sessionActive && state.paused ? " is-paused" : "") + '" aria-label="' + esc(label + (deviceLine ? ", " + sttLine() : "")) + '">' +
      '<span class="' + dotClass + '"></span>' +
      '<span class="status-stack"><span class="live-label">' + esc(label) + '</span>' +
      '<span data-timer>' + formatTime(state.elapsed) + "</span>" +
      (deviceLine ? '<span class="stt-status">' + esc(deviceLine) + "</span>" : "") +
      "</span></div></header>"
    );
  }

  function sttDeviceLabel() {
    var device = String(state.sttDevice || "").toLowerCase();
    if (device === "cuda") return "CUDA";
    if (device === "cpu") return "CPU";
    return device ? device.toUpperCase() : "";
  }

  function sttShort() {
    var model = state.sttModel || "";
    var device = sttDeviceLabel();
    if (model && device) return model + " · " + device;
    return model || device || "";
  }

  function sttLine() {
    var short = sttShort();
    return short ? "Whisper " + short : "Whisper local";
  }

  function reminder() {
    const saved = state.saveTranscripts
      ? "Transcript saving is on."
      : "Transcripts are not saved.";
    return (
      '<div class="reminder"><p>Microphone (Me) and meeting audio (Them) stay on this computer. ' +
      saved + "</p><p class=\"meta\">Grok · " + esc(state.model) + " · " + esc(sttLine()) + "</p></div>"
    );
  }

  function banners() {
    const parts = [];
    if (state.connectionError) {
      parts.push('<div class="banner">' + esc(state.connectionError) +
        ' <button type="button" id="retry-health" class="linkish">Retry</button></div>');
    }
    if (state.paused && state.sessionActive) {
      parts.push('<div class="banner pause">Paused. Transcription and suggestions are stopped.</div>');
    }
    if (state.audioError) parts.push('<div class="banner">' + esc(state.audioError) + "</div>");
    if (state.mode === "live" && state.sessionActive && !state.llmConfigured) {
      parts.push('<div class="banner">Set XAI_API_KEY to draft suggestions. Transcription still runs locally.</div>');
    }
    return parts.join("");
  }

  function transcript() {
    if (state.showConsent) {
      return '<div class="transcript" id="transcript"></div>';
    }
    const rows = mergeLines(state.transcript, state.mergeGapS).map(function (line) {
      const who = line.speaker === "Me" ? "me" : "them";
      return (
        '<div class="line">' +
        '<div class="who ' + who + '">' + esc(line.speaker) +
        '<span class="when">' + formatTime(line.t || 0) + "</span></div>" +
        '<p class="say' + (line.partial ? " partial" : "") + '">' + esc(line.text) + "</p></div>"
      );
    }).join("");
    const empty = rows
      ? ""
      : '<p class="empty">The transcript appears here once the session is listening.</p>';
    return '<div class="transcript" id="transcript">' + (rows || empty) + "</div>";
  }

  function askFrom() {
    if (state.showConsent && state.mode === "live") return "";
    var current = state.questionsFrom || "them";
    var options = ["them", "me", "both"];
    var buttons = options.map(function (value) {
      var on = current === value;
      var label = value === "them" ? "Them" : value === "me" ? "Me" : "Both";
      return '<button type="button" role="radio" data-questions-from="' + value + '" aria-checked="' +
        (on ? "true" : "false") + '">' + label + "</button>";
    }).join("");
    return '<div class="ask-from"><span class="ask-label" id="ask-from-label">Answer questions from:</span>' +
      '<div class="segment" role="radiogroup" aria-labelledby="ask-from-label">' + buttons + "</div></div>";
  }

  function questions() {
    if (state.showConsent) return '<div class="questions-scroll" id="questions"></div>';
    const cards = state.questions.map(function (card) {
      const points = cardBullets(card);
      const pending = !card.done && !points.length;
      const pointList = pending
        ? '<ul class="points pending" data-suggestion="' + esc(card.id) + '"><li class="pending">Drafting…</li></ul>'
        : points.length
          ? '<ul class="points" data-suggestion="' + esc(card.id) + '">' +
            points.map(function (point) { return "<li>" + esc(point) + "</li>"; }).join("") +
            "</ul>"
          : "";
      const error = state.errors[card.id]
        ? '<p class="card-error">' + esc(state.errors[card.id]) + "</p>"
        : "";
      return (
        '<article class="question">' +
        '<div class="q-top"><span class="kicker">Question</span>' +
        '<span class="q-speaker">Asked by ' + esc(asker(card.speaker)) + "</span></div>" +
        '<p class="q-text">' + esc(card.text) + "</p>" +
        pointList +
        error + "</article>"
      );
    }).join("");
    const empty = cards
      ? ""
      : '<p class="empty">When someone else asks a question, short bullets show up here.</p>';
    return '<div class="questions-scroll" id="questions"><div class="questions" aria-live="polite">' +
      (cards || empty) + "</div></div>";
  }

  function asker(speaker) {
    return speaker === "Me" ? "Me" : "Them";
  }

  function cardBullets(card) {
    if (card.done && card.points && card.points.length) {
      return card.points.map(finishBullet).filter(Boolean).slice(0, 5);
    }
    var live = liveBullets(card.suggestion || "");
    if (live.length) return live;
    if (card.points && card.points.length) {
      return card.points.map(finishBullet).filter(Boolean).slice(0, 5);
    }
    if (card.done && card.answer) return liveBullets(card.answer);
    return [];
  }

  function finishBullet(text) {
    var raw = String(text || "");
    var sentences = raw.split(/(?<=[.!?])\s+|\n+/);
    var keptSentences = [];
    sentences.forEach(function (sentence) {
      var trimmed = sentence.trim();
      if (!trimmed || trimmed.indexOf("?") !== -1 || looksLikeQuestion(trimmed)) return;
      keptSentences.push(trimmed);
    });
    var kept = stripMentions(keptSentences.join(" ")).replace(/\?/g, "").replace(/\s+/g, " ").trim();
    if (!kept || looksLikeQuestion(kept)) return "";
    return clipWords(kept, 15);
  }

  function stripMentions(text) {
    var cleaned = String(text == null ? "" : text);
    cleaned = cleaned.replace(/\s*\([^)]*\.(?:md|markdown|txt|rst)\)/gi, "");
    cleaned = cleaned.replace(/\b(?:sources?|filenames?|files?|documents?)\s*:\s*(?:[A-Za-z0-9_.-]+\/)*[A-Za-z0-9][A-Za-z0-9._-]*\.(?:md|markdown|txt|rst)(?:\s*[,;]\s*(?:[A-Za-z0-9_.-]+\/)*[A-Za-z0-9][A-Za-z0-9._-]*\.(?:md|markdown|txt|rst))*/gi, "");
    cleaned = cleaned.replace(/\b(?:[A-Za-z0-9_.-]+\/)*[A-Za-z0-9][A-Za-z0-9._-]*\.(?:md|markdown|txt|rst)\b/gi, "");
    cleaned = cleaned.replace(/\(\s*\)/g, "");
    cleaned = cleaned.replace(/\s+([,.;:!?])/g, "$1");
    cleaned = cleaned.replace(/\s{2,}/g, " ");
    cleaned = cleaned.replace(/\s+\./g, ".");
    return cleaned.replace(/^[\s\t\-;,]+|[\s\t\-;,]+$/g, "");
  }

  function liveBullets(text) {
    var raw = String(text || "").replace(/\r/g, "");
    if (!raw.trim() || /^\s*[{[]/.test(raw)) return [];
    var pointsAt = raw.search(/(?:^|\n)\s*POINTS\s*:/i);
    var section = raw;
    if (pointsAt >= 0) {
      section = raw.slice(pointsAt).replace(/^\s*POINTS\s*:\s*/i, "");
    }
    var cut = section.search(/\n\s*(?:SOURCES|INSIGHT)\s*:/i);
    if (cut >= 0) section = section.slice(0, cut);
    var lines = section.split("\n");
    var bullets = [];
    var sawMarker = false;
    lines.forEach(function (line) {
      var trimmed = line.trim();
      if (!trimmed) return;
      var header = trimmed.match(/^(?:ANSWER|POINTS|SOURCES|INSIGHT)\s*:\s*(.*)$/i);
      if (header) {
        if (!sawMarker && pointsAt < 0 && /^ANSWER\s*:/i.test(trimmed)) {
          var inline = (header[1] || "").trim();
          if (inline) bullets.push(inline);
        }
        return;
      }
      var marker = trimmed.match(/^(?:[-*•]|\d+[.)])\s*(.*)$/);
      if (marker) {
        sawMarker = true;
        var body = (marker[1] || "").trim();
        if (body) bullets.push(body);
        return;
      }
      if (sawMarker && bullets.length) {
        bullets[bullets.length - 1] = (bullets[bullets.length - 1] + " " + trimmed).replace(/\s+/g, " ").trim();
        return;
      }
      if (pointsAt < 0) bullets.push(trimmed);
    });
    if (!sawMarker && pointsAt < 0) {
      var prose = bullets.join(" ").replace(/\s+/g, " ").trim();
      var parts = prose.split(/(?<=[.!?])\s+/).map(function (part) { return part.trim(); }).filter(Boolean);
      if (parts.length) bullets = parts;
    }
    var cleaned = [];
    bullets.forEach(function (bullet) {
      var kept = finishBullet(bullet);
      if (kept) cleaned.push(kept);
    });
    return cleaned.slice(0, 5);
  }

  function looksLikeQuestion(text) {
    var head = String(text || "").trim().replace(/^["'“”]+/, "");
    if (!head) return false;
    if (head.indexOf("?") !== -1) return true;
    var wh = /^(?:what|why|how|when|who|where|which|whose|whom)\s+(?:is|are|was|were|do|does|did|can|could|should|would|will|shall|have|has|had|am|isn't|aren't|don't|doesn't|won't|can't|about)\b/i;
    var aux = /^(?:is|are|was|were|do|does|did|can|could|should|would|will|shall|have|has|had|may|might|must|am)\s+(?:there|it|this|that|he|she|they|we|you|i|not|n't|the|a|an|your|our|their|his|her|its|any|anyone|anything)\b/i;
    return wh.test(head) || aux.test(head);
  }

  function clipWords(text, limit) {
    var words = String(text || "").trim().split(/\s+/).filter(Boolean);
    if (words.length <= limit) return words.join(" ");
    return words.slice(0, limit).join(" ").replace(/[.,;:]+$/, "");
  }

  function controls() {
    const paused = state.paused ? "true" : "false";
    const muted = state.muted ? "true" : "false";
    return (
      '<footer class="controls"><div class="buttons">' +
      '<button type="button" id="pause" aria-pressed="' + paused + '">' + iconPause() +
      "<span>" + (state.paused ? "Resume" : "Pause") + "</span></button>" +
      '<button type="button" id="mute" aria-pressed="' + muted + '">' + iconMic() +
      "<span>" + (state.muted ? "Unmute" : "Mute") + "</span></button>" +
      '<button type="button" id="clear">' + iconClear() + "<span>Clear</span></button>" +
      '<button type="button" id="download-transcript">' + iconDownload() +
      "<span>Download transcript</span></button>" +
      "</div><p class=\"hotkey\">" + hotkeyHint() + "</p></footer>"
    );
  }

  function hotkeyHint() {
    const keys = hotkeyKeys(state.hotkey);
    if (state.mode === "live" && !tauriEventApi()) {
      return "Hotkey " + keys + " pauses listening";
    }
    return "Global hotkey " + keys + " pauses listening";
  }

  function consent() {
    const extra = state.consentError ? '<p class="card-error">' + esc(state.consentError) + "</p>" : "";
    return (
      '<div class="consent-backdrop"><div class="consent" role="dialog" aria-modal="true" aria-labelledby="consent-title">' +
      '<h2 id="consent-title">Before this session</h2>' +
      "<p>This copilot listens on your computer. It does not join the Teams call, and it does not post anything back.</p>" +
      "<ul>" +
      "<li><strong>Them</strong> is meeting audio, captured with WASAPI loopback.</li>" +
      "<li><strong>Me</strong> is your microphone.</li>" +
      "<li>Speech is transcribed locally with Whisper. Audio is not uploaded.</li>" +
      "<li>A short text excerpt is sent to Grok only when a question, decision, number, or commitment is detected.</li>" +
      "<li>Nothing is written to disk unless transcript saving is enabled in config.</li>" +
      "</ul>" + extra +
      '<div class="consent-actions">' +
      '<button type="button" class="primary" id="start-session">Start session</button>' +
      '<button type="button" class="ghost" id="not-now">Not now</button>' +
      "</div></div></div>"
    );
  }

  function formatTime(seconds) {
    const total = Math.max(0, Math.floor(Number(seconds) || 0));
    const minutes = Math.floor(total / 60);
    const rest = total % 60;
    return String(minutes).padStart(2, "0") + ":" + String(rest).padStart(2, "0");
  }

  function formatClock(seconds) {
    const total = Math.max(0, Math.floor(Number(seconds) || 0));
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const rest = total % 60;
    return String(hours).padStart(2, "0") + ":" +
      String(minutes).padStart(2, "0") + ":" +
      String(rest).padStart(2, "0");
  }

  function transcriptFileStamp(date) {
    const when = date || new Date();
    const y = when.getFullYear();
    const m = String(when.getMonth() + 1).padStart(2, "0");
    const d = String(when.getDate()).padStart(2, "0");
    const h = String(when.getHours()).padStart(2, "0");
    const min = String(when.getMinutes()).padStart(2, "0");
    return "" + y + m + d + "-" + h + min;
  }

  function transcriptDownloadName(date) {
    return "meeting-transcript-" + transcriptFileStamp(date) + ".txt";
  }

  function transcriptPlainText(lines) {
    return mergeLines(lines, state.mergeGapS).filter(function (line) {
      return line && !line.partial && !line.drop && String(line.text || "").trim();
    }).map(function (line) {
      const who = line.speaker === "Me" ? "Me" : "Them";
      return "[" + formatClock(line.t || 0) + "] " + who + ": " + String(line.text).replace(/\s+/g, " ").trim();
    }).join("\n");
  }

  function downloadTranscript() {
    const body = transcriptPlainText(state.transcript);
    const name = transcriptDownloadName(new Date());
    if (typeof Blob === "undefined" || typeof document === "undefined" || !document.body) return;
    const blob = new Blob([body ? body + "\n" : ""], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.rel = "noopener";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  function hotkeyKeys(spec) {
    return String(spec || "")
      .split("+")
      .filter(Boolean)
      .map(function (part) { return "<kbd>" + esc(part.trim()) + "</kbd>"; })
      .join(" ");
  }

  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (ch) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch];
    });
  }

  function mark() {
    return '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">' +
      '<rect x="1.2" y="9" width="2.1" height="5" rx="1" fill="#f4fffc"/>' +
      '<rect x="4.5" y="6.2" width="2.1" height="7.8" rx="1" fill="#f4fffc"/>' +
      '<rect x="7.8" y="3.2" width="2.1" height="10.8" rx="1" fill="#f4fffc"/>' +
      '<rect x="11.1" y="5.4" width="2.1" height="8.6" rx="1" fill="#f4fffc" opacity="0.85"/>' +
      '<rect x="14.4" y="8" width="2.1" height="6" rx="1" fill="#f4fffc" opacity="0.7"/></svg>';
  }

  function iconPause() {
    return '<svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true"><rect x="3.2" y="2.4" width="3" height="11.2" rx="0.8" fill="currentColor"/><rect x="9.8" y="2.4" width="3" height="11.2" rx="0.8" fill="currentColor"/></svg>';
  }

  function iconMic() {
    return '<svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true"><rect x="6" y="1.4" width="4" height="7.2" rx="2" fill="none" stroke="currentColor" stroke-width="1.4"/><path d="M4.2 7.2a3.8 3.8 0 0 0 7.6 0M8 11.1V14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>';
  }

  function iconClear() {
    return '<svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.2 4.4h9.6M6.1 4.4V2.8h3.8v1.6M4.4 4.6l.6 8.6h6l.6-8.6" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  }

  function iconDownload() {
    return '<svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.2v7.2M5.2 6.8 8 9.6l2.8-2.8M3.2 12.4h9.6" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  }

  window.MeetingCopilot = {
    bootPreview: bootPreview,
    bootLive: bootLive,
    mergeLines: mergeLines,
    applyEvent: applyEvent,
    cardEventAccepted: cardEventAccepted,
    togglePause: togglePause,
    toggleMute: toggleMute,
    setQuestionsFrom: setQuestionsFrom,
    clearBoard: clearBoard,
    html: function () { return template(); },
    transcriptPlainText: transcriptPlainText,
    transcriptDownloadName: transcriptDownloadName,
    board: function () {
      return {
        questions: state.questions.map(function (item) { return Object.assign({}, item); }),
        transcript: state.transcript.slice(),
        paused: state.paused,
        muted: state.muted,
        questionsFrom: state.questionsFrom,
        sessionActive: state.sessionActive,
        showConsent: state.showConsent,
        rev: state.rev,
        cardFloor: state.cardFloor,
        mode: state.mode,
      };
    },
    _state: state,
  };
})();
