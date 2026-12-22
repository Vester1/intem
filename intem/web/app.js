const form = document.querySelector('#composer');
const input = document.querySelector('#question');
const send = document.querySelector('#send');
const messages = document.querySelector('#messages');
const welcome = document.querySelector('#welcome');
const requestStatus = document.querySelector('#status');
const statusText = document.querySelector('#status-text');
const scroll = document.querySelector('#scroll');
const sessionKey = 'intem-chat-session';

let session;
let request;
let historyRequest;
let historyReady = Promise.resolve();

try {
  session = sessionStorage.getItem(sessionKey);
} catch {
}

function startSession() {
  session = Array.from(crypto.getRandomValues(new Uint8Array(16)),
    byte => byte.toString(16).padStart(2, '0')).join('');
  try {
    sessionStorage.setItem(sessionKey, session);
  } catch {
    // Идентификатор сохранится до обновления страницы.
  }
}

function showStatus(text = '', kind = '') {
  statusText.textContent = text;
  requestStatus.className = kind;
  requestStatus.hidden = !text;
}

function scrollToLatest() {
  scroll.scrollTop = scroll.scrollHeight;
}

function makeMessage(role, text) {
  const turn = document.createElement('article');
  turn.className = 'turn ' + role;
  turn.setAttribute('aria-label', role === 'assistant' ? 'Intem' : 'Вы');

  const message = document.createElement('div');
  message.className = 'message';
  if (role === 'assistant') {
    const name = document.createElement('span');
    name.className = 'author';
    name.textContent = 'Intem';
    turn.append(name);
    let index = 0;
    for (const match of text.matchAll(/\[(\d+)\]\((https?:\/\/[^\s)]+)\)/gi)) {
      message.append(text.slice(index, match.index));
      const link = document.createElement('a');
      link.textContent = '[' + match[1] + ']';
      link.href = match[2];
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      message.append(link);
      index = match.index + match[0].length;
    }
    message.append(text.slice(index));
  } else {
    message.textContent = text;
  }
  turn.append(message);
  return turn;
}

function resizeInput() {
  input.style.height = 'auto';
  input.style.height = input.scrollHeight + 'px';
}

async function restoreConversation(id) {
  const controller = new AbortController();
  historyRequest = controller;
  const timeout = setTimeout(() => controller.abort(), 2500);
  try {
    const response = await fetch('/chat/' + encodeURIComponent(id), { signal: controller.signal });
    if (!response.ok) return;
    const turns = await response.json();
    if (session !== id || !Array.isArray(turns) || !turns.length) return;
    const previous = document.createDocumentFragment();
    for (const turn of turns) {
      previous.append(makeMessage('user', turn.question), makeMessage('assistant', turn.answer));
    }
    messages.prepend(previous);
    welcome.hidden = true;
    scrollToLatest();
  } catch {
    // Новые сообщения доступны даже при ошибке истории.
  } finally {
    clearTimeout(timeout);
    if (historyRequest === controller) historyRequest = undefined;
  }
}

function setBusy(busy) {
  form.classList.toggle('busy', busy);
  send.disabled = busy;
}

input.addEventListener('input', () => {
  resizeInput();
  if (requestStatus.className === 'validation') showStatus();
});

input.addEventListener('keydown', event => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  if (!request) form.requestSubmit();
});

document.querySelector('#new-chat').addEventListener('click', () => {
  request?.abort();
  historyRequest?.abort();
  request = undefined;
  historyReady = Promise.resolve();
  startSession();
  messages.replaceChildren();
  welcome.hidden = false;
  showStatus();
  setBusy(false);
  input.value = '';
  resizeInput();
  input.focus();
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (request) return;
  const question = input.value.trim();
  if (question.length < 3) {
    showStatus('Введите хотя бы три символа.', 'validation');
    input.focus();
    scrollToLatest();
    return;
  }

  const controller = new AbortController();
  const id = session;
  request = controller;
  const turn = makeMessage('user', question);
  welcome.hidden = true;
  messages.append(turn);
  input.value = '';
  resizeInput();
  setBusy(true);
  showStatus('Intem готовит ответ…', 'waiting');
  scrollToLatest();

  try {
    await historyReady;
    if (request !== controller) return;
    const response = await fetch('/chat/' + encodeURIComponent(id), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
      signal: controller.signal,
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || typeof data?.answer !== 'string' || !data.answer.trim()) {
      if (typeof data?.message === 'string') throw new Error(data.message);
      throw new Error('Сервер не вернул ответ. Попробуйте отправить вопрос ещё раз.');
    }
    if (request === controller) {
      showStatus();
      messages.append(makeMessage('assistant', data.answer));
      scrollToLatest();
    }
  } catch (error) {
    if (request === controller) {
      turn.remove();
      if (!input.value) input.value = question;
      resizeInput();
      const text = error instanceof TypeError ? 'Связь с Intem прервалась. Попробуйте отправить вопрос ещё раз.' : error.message;
      showStatus(text, 'error');
      scrollToLatest();
    }
  } finally {
    if (request === controller) {
      request = undefined;
      setBusy(false);
    }
  }
});

if (session) historyReady = restoreConversation(session);
else startSession();
