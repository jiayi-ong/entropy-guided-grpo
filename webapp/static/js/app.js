// The web game's page logic: routes, the saved game, the API calls and the timer.
//
// The server keeps no state. This page keeps the player's moves in sessionStorage and sends
// all of them with every move; the server replays them and answers. Closing the tab forgets
// the game. Routes: #/ (landing), #/play/<opponent>/<game id>[?tab=animals] (the game) and
// #/details (both games, once the player's game has ended).

import * as render from "./render.js";

const SESSION_KEY = "tq-game-v1";

let opponents = [];
let current = null; // { game, state, session } for the game on screen.
let openFacts = null; // The animal index whose facts are open, or null.
let busy = false; // A move is being sent; ignore clicks until it is answered.
let timerId = null;
let pendingGuess = null;

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(path, body) {
  const options =
    body === undefined
      ? {}
      : { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new ApiError(response.status, data.error || "The request failed.");
  return data;
}

function loadSession() {
  try {
    return JSON.parse(sessionStorage.getItem(SESSION_KEY));
  } catch {
    return null;
  }
}

function saveSession(session) {
  sessionStorage.setItem(SESSION_KEY, JSON.stringify(session));
}

function clearSession() {
  sessionStorage.removeItem(SESSION_KEY);
}

function newSession(opponent, gameId) {
  return { opponent, game_id: gameId, moves: [], started_at: Date.now(), ended_at: null };
}

function playHash(opponentId, gameId) {
  return `#/play/${encodeURIComponent(opponentId)}/${encodeURIComponent(gameId)}`;
}

/**
 * Go to a route; if the hash is already there, run the route again. With replace, the
 * current history entry is replaced, so Back skips it (a finished game, a redirect).
 */
function go(hash, replace = false) {
  if (replace) {
    history.replaceState(null, "", hash);
    route();
  } else if (location.hash === hash) route();
  else location.hash = hash;
}

function closeDialogs() {
  for (const dialog of document.querySelectorAll("dialog")) if (dialog.open) dialog.close();
}

/** A saved game the server no longer knows (a new deployment): start again. */
function startOver() {
  clearSession();
  current = null;
  closeDialogs();
  go("#/");
}

function fail(error) {
  busy = false;
  if (error instanceof ApiError && error.status === 400) {
    startOver();
    return;
  }
  render.showError("Something went wrong. Check your connection, then try again.");
}

// ---------- Landing ----------

function showLanding() {
  stopTimer();
  closeDialogs();
  render.renderOpponents(opponents, current?.session.opponent ?? loadSession()?.opponent);
  render.showView("landing");
}

async function startGame(opponentId, replace = false) {
  const start = document.getElementById("start");
  start.disabled = true;
  try {
    const game = await api("/api/game", { opponent: opponentId, game_id: null });
    const session = newSession(opponentId, game.game_id);
    saveSession(session);
    current = { game, state: null, session };
    closeDialogs();
    go(playHash(opponentId, game.game_id), replace);
  } catch (error) {
    fail(error);
  } finally {
    start.disabled = false;
  }
}

function playAgain() {
  const opponentId = current ? current.game.opponent.id : document.getElementById("opponent").value;
  clearSession();
  // Replace the finished game's entry, so Back does not reopen it.
  startGame(opponentId, true);
}

// ---------- Game ----------

/** Fetch a game and replay the saved moves; the session starts fresh for a different game. */
async function loadGame(opponentId, gameId) {
  let session = loadSession();
  const other = session && (session.game_id !== gameId || session.opponent !== opponentId);
  if (other && session.moves.length > 0) {
    // An older history entry (Back after "Play again"): stay on the game that has moves.
    opponentId = session.opponent;
    gameId = session.game_id;
    history.replaceState(null, "", playHash(opponentId, gameId));
  }
  if (!session || session.game_id !== gameId || session.opponent !== opponentId) {
    session = newSession(opponentId, gameId);
    saveSession(session);
  }
  const known = current && current.game.game_id === gameId && current.game.opponent.id === opponentId;
  const game = known ? current.game : await api("/api/game", { opponent: opponentId, game_id: gameId });
  const state = await api("/api/play", { game_id: gameId, opponent: opponentId, moves: session.moves });
  current = { game, state, session };
}

async function showGame(opponentId, gameId, tab) {
  await loadGame(opponentId, gameId);
  openFacts = null;
  render.showView("game");
  setTab(tab);
  drawGame();
  startTimer();
  if (current.state.done) showResult();
}

function drawGame() {
  const { game, state, session } = current;
  render.renderTracker(game, state);
  render.renderQuestions(game, state, session.moves, ask);
  render.renderAnimals(game, state, openFacts, confirmGuess, toggleFacts);
  render.renderNudge(state);
  tick();
}

function showResult() {
  render.renderResult(current.game, current.state.result);
  const dialog = document.getElementById("result");
  if (!dialog.open) dialog.showModal();
}

async function sendMove(move) {
  if (busy || current === null || current.state.done) return;
  busy = true;
  render.hideError();
  const { game, session } = current;
  session.moves.push(move);
  try {
    const state = await api("/api/play", {
      game_id: game.game_id,
      opponent: game.opponent.id,
      moves: session.moves,
    });
    if (state.done && session.ended_at === null) session.ended_at = Date.now();
    saveSession(session);
    current.state = state;
    busy = false;
    drawGame();
    if (state.done) {
      showResult();
    } else if (state.answers[state.answers.length - 1] === "already asked") {
      // Wide screens show answers on the question pills, which keep the first answer of a
      // repeat, so a repeat gets a toast there. Phones show every answer in the nudge.
      const left = state.tracker ? ` — ${state.tracker.animals_left} animals left` : "";
      render.showToast(`Already asked${left}`);
    }
  } catch (error) {
    session.moves.pop();
    fail(error);
  }
}

function ask(questionIndex) {
  sendMove({ ask: questionIndex });
}

function toggleFacts(animalIndex) {
  openFacts = openFacts === animalIndex ? null : animalIndex;
  drawGame();
}

function confirmGuess(animal) {
  if (busy || current.state.done) return;
  pendingGuess = animal.index;
  document.getElementById("confirm-title").textContent = `Are you sure you want to guess ${animal.name}?`;
  document.getElementById("confirm-yes").textContent = `Yes, guess ${animal.name}`;
  document.getElementById("confirm").showModal();
}

/** Phones show one panel at a time; the choice is kept in the hash so a reload keeps it. */
function setTab(tab) {
  const name = tab === "animals" ? "animals" : "ask";
  const page = document.getElementById("game");
  page.classList.toggle("tab-ask", name === "ask");
  page.classList.toggle("tab-animals", name === "animals");
  document.getElementById("tab-ask").classList.toggle("active", name === "ask");
  document.getElementById("tab-animals").classList.toggle("active", name === "animals");
  if (current) {
    const hash = playHash(current.game.opponent.id, current.game.game_id) + (name === "animals" ? "?tab=animals" : "");
    if (location.hash !== hash) history.replaceState(null, "", hash);
  }
}

// ---------- Details ----------

async function showDetails() {
  if (!current?.state?.done) {
    const session = loadSession();
    if (!session) {
      go("#/", true);
      return;
    }
    await loadGame(session.opponent, session.game_id);
    if (!current.state.done) {
      go(playHash(session.opponent, session.game_id), true);
      return;
    }
  }
  stopTimer();
  closeDialogs();
  const { game, state, session } = current;
  const time = game.settings.show_timer ? render.formatDuration(session.ended_at - session.started_at) : "";
  render.renderDetails(game, state.result, time);
  render.showView("details");
  window.scrollTo(0, 0);
}

// ---------- Timer ----------

function tick() {
  if (current === null) return;
  const { started_at: started, ended_at: ended } = current.session;
  document.getElementById("timer").textContent = `⏱ ${render.formatClock((ended ?? Date.now()) - started)}`;
}

function startTimer() {
  stopTimer();
  tick();
  timerId = setInterval(tick, 1000);
}

function stopTimer() {
  if (timerId !== null) clearInterval(timerId);
  timerId = null;
}

// ---------- Routes ----------

async function route() {
  const play = location.hash.match(/^#\/play\/([^/?]+)\/([^/?]+)(?:\?tab=(\w+))?/);
  try {
    if (play) await showGame(decodeURIComponent(play[1]), decodeURIComponent(play[2]), play[3]);
    else if (location.hash.startsWith("#/details")) await showDetails();
    else showLanding();
  } catch (error) {
    fail(error);
  }
}

function onClick(id, handler) {
  document.getElementById(id).onclick = handler;
}

async function main() {
  onClick("start", () => startGame(document.getElementById("opponent").value));
  onClick("confirm-no", () => document.getElementById("confirm").close());
  onClick("confirm-yes", () => {
    document.getElementById("confirm").close();
    if (pendingGuess !== null) sendMove({ guess: pendingGuess });
    pendingGuess = null;
  });
  onClick("info-button", () => document.getElementById("info").showModal());
  onClick("details-info", () => document.getElementById("info").showModal());
  onClick("info-close", () => document.getElementById("info").close());
  // The finished board offers nothing to click, so the result stays until the player chooses.
  document.getElementById("result").addEventListener("cancel", (event) => event.preventDefault());
  onClick("result-again", playAgain);
  onClick("result-details", () => go("#/details"));
  onClick("details-again", playAgain);
  onClick("details-home", () => {
    clearSession();
    current = null;
    go("#/");
  });
  onClick("tab-ask", () => setTab("ask"));
  onClick("tab-animals", () => setTab("animals"));
  onClick("nudge-hint", () => setTab("animals"));
  // Open facts close on a click anywhere outside them. A "facts" button's own click opens,
  // switches or closes them, so it is left alone here.
  document.addEventListener("click", (event) => {
    if (openFacts === null || current === null) return;
    if (event.target.closest(".facts, .facts-toggle")) return;
    openFacts = null;
    drawGame();
  });
  try {
    opponents = await api("/api/opponents");
  } catch (error) {
    fail(error);
    return;
  }
  window.addEventListener("hashchange", route);
  route();
}

main();
