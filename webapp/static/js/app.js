// The web game's page logic: routes, the saved game, the API calls and the timer.
//
// The server keeps no state. This page keeps the player's moves in sessionStorage and sends
// all of them with every move; the server replays them and answers. Closing the tab forgets
// the game. Routes: #/ (landing), #/play/<opponent>/<game id> (the game), #/details.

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

/** Go to a route; if the hash is already there, run the route again. */
function go(hash) {
  if (location.hash === hash) route();
  else location.hash = hash;
}

/** A saved game the server no longer knows (a new deployment): start again. */
function startOver() {
  clearSession();
  current = null;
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
  render.renderOpponents(opponents, current?.session.opponent ?? loadSession()?.opponent);
  render.showView("landing");
}

async function startGame(opponentId) {
  const start = document.getElementById("start");
  start.disabled = true;
  try {
    const game = await api("/api/game", { opponent: opponentId, game_id: null });
    const session = newSession(opponentId, game.game_id);
    saveSession(session);
    current = { game, state: null, session };
    go(`#/play/${encodeURIComponent(opponentId)}/${encodeURIComponent(game.game_id)}`);
  } catch (error) {
    fail(error);
  } finally {
    start.disabled = false;
  }
}

// ---------- Game ----------

async function showGame(opponentId, gameId) {
  let session = loadSession();
  if (!session || session.game_id !== gameId || session.opponent !== opponentId) {
    session = newSession(opponentId, gameId);
    saveSession(session);
  }
  const known = current && current.game.game_id === gameId && current.game.opponent.id === opponentId;
  const game = known ? current.game : await api("/api/game", { opponent: opponentId, game_id: gameId });
  const state = await api("/api/play", { game_id: gameId, opponent: opponentId, moves: session.moves });
  current = { game, state, session };
  openFacts = null;
  render.showView("game");
  drawGame();
  startTimer();
}

function drawGame() {
  const { game, state, session } = current;
  render.renderTracker(game, state);
  render.renderQuestions(game, state, session.moves, ask);
  render.renderAnimals(game, state, openFacts, confirmGuess, toggleFacts);
  tick();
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
  const match = location.hash.match(/^#\/play\/([^/?]+)\/([^/?]+)/);
  try {
    if (match) await showGame(decodeURIComponent(match[1]), decodeURIComponent(match[2]));
    else showLanding();
  } catch (error) {
    fail(error);
  }
}

async function main() {
  document.getElementById("start").onclick = () => startGame(document.getElementById("opponent").value);
  document.getElementById("confirm-no").onclick = () => document.getElementById("confirm").close();
  document.getElementById("confirm-yes").onclick = () => {
    document.getElementById("confirm").close();
    if (pendingGuess !== null) sendMove({ guess: pendingGuess });
    pendingGuess = null;
  };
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
