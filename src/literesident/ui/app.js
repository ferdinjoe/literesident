// This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
// email: ferdinjoe@gmail.com for any enquiry.

    const icons = {
      spark: '<svg viewBox="0 0 24 24"><path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z"/><path d="m19 16 .7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7L19 16Z"/></svg>',
      plus: '<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
      close: '<svg viewBox="0 0 24 24"><path d="m6 6 12 12M18 6 6 18"/></svg>',
      search: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>',
      menu: '<svg viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></svg>',
      chevron: '<svg viewBox="0 0 24 24"><path d="m8 10 4 4 4-4"/></svg>',
      theme: '<svg viewBox="0 0 24 24"><path d="M20.5 14.2A8.5 8.5 0 0 1 9.8 3.5 8.5 8.5 0 1 0 20.5 14.2Z"/></svg>',
      settings: '<svg viewBox="0 0 24 24"><path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/></svg>',
      chart: '<svg viewBox="0 0 24 24"><path d="M4 20v-8M10 20V5M16 20v-6M22 20H2"/></svg>',
      memory: '<svg viewBox="0 0 24 24"><rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9v6M15 9v6M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/></svg>',
      book: '<svg viewBox="0 0 24 24"><path d="M12 6c-2-2-5-2.5-9-2v15c4-.5 7 0 9 2 2-2 5-2.5 9-2V4c-4-.5-7 0-9 2Z"/><path d="M12 6v15"/></svg>',
      lesson: '<svg viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="17" rx="2"/><path d="M8 2v4M16 2v4M4 9h16M8 13h3M8 17h8"/></svg>',
      quiz: '<svg viewBox="0 0 24 24"><path d="M9 4h6M10 2h4v4h-4zM5 6h14v12H5z"/><path d="m8 12 2 2 5-5"/></svg>',
      summary: '<svg viewBox="0 0 24 24"><path d="M5 4h14v16H5zM8 8h8M8 12h8M8 16h5"/></svg>',
      send: '<svg viewBox="0 0 24 24"><path d="m12 19 0-14M6 11l6-6 6 6"/></svg>',
      stop: '<svg viewBox="0 0 24 24"><rect x="7" y="7" width="10" height="10" rx="1"/></svg>',
      info: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>',
      trash: '<svg viewBox="0 0 24 24"><path d="M4 7h16M9 7V4h6v3M7 7l1 13h8l1-13M10 11v5M14 11v5"/></svg>',
      copy: '<svg viewBox="0 0 24 24"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V4H4v12h4"/></svg>',
      refresh: '<svg viewBox="0 0 24 24"><path d="M20 7v5h-5M4 17v-5h5"/><path d="M18.5 9A7 7 0 0 0 6.2 6.2L4 9M5.5 15A7 7 0 0 0 17.8 17.8L20 15"/></svg>',
      pdf: '<svg viewBox="0 0 24 24"><path d="M14 3H7a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V7l-4-4Z"/><path d="M14 3v4h4"/><path d="M9 13h2.5a1.25 1.25 0 0 1 0 2.5H9V13Zm0 2.5V18"/></svg>',
      check: '<svg viewBox="0 0 24 24"><path d="m5 12 4 4L19 6"/></svg>',
      paperclip: '<svg viewBox="0 0 24 24"><path d="M20 11.5 12 19.5a5 5 0 0 1-7-7l8-8a3.4 3.4 0 0 1 4.8 4.8l-8 8a1.8 1.8 0 0 1-2.5-2.5l7.2-7.2"/></svg>',
      library: '<svg viewBox="0 0 24 24"><path d="M4 4v16M9 4v16M14 5l5 15"/><path d="M4 20h16"/></svg>',
      file: '<svg viewBox="0 0 24 24"><path d="M14 3H7a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V7l-4-4Z"/><path d="M14 3v4h4"/></svg>',
      link: '<svg viewBox="0 0 24 24"><path d="M10 14a4 4 0 0 0 6 .5l3-3a4.2 4.2 0 0 0-6-6l-1.5 1.5"/><path d="M14 10a4 4 0 0 0-6-.5l-3 3a4.2 4.2 0 0 0 6 6L12.5 17"/></svg>'
    };
    const $ = (selector, root = document) => root.querySelector(selector);
    const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
    const makeId = () => crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    const storageKey = 'literesident.chats.v1';
    const settingsKey = 'literesident.settings.v1';
    const themeKey = 'literesident.theme.v1';
    const state = {
      chats: [], activeId: null, model: null, bootstrap: null, streaming: false, loading: false,
      controller: null, shardRefreshTimer: null, search: '',
      usage: null, usagePeriod: 'today', usageOpen: false,
      knowledge: null, knowledgeOpen: false, openKb: null, kbLoading: false,
      connectOpen: false, guide: null, guideLoading: false,
      pending: [], pendingKb: null,
      cloud: { open: null, models: {}, labels: {}, loading: false, error: null },
      settings: { temperature: 0.7, maxTokens: 512, thinking: false }
    };

    function hydrateIcons(root = document) {
      $$('[data-icon]', root).forEach(element => {
        const name = element.dataset.icon;
        if (icons[name]) element.innerHTML = icons[name];
      });
    }

    function loadJSON(key, fallback) {
      try {
        const value = JSON.parse(localStorage.getItem(key));
        return value ?? fallback;
      } catch {
        return fallback;
      }
    }

    function saveChats() {
      localStorage.setItem(storageKey, JSON.stringify(state.chats.slice(0, 60)));
    }

    function saveSettings() {
      localStorage.setItem(settingsKey, JSON.stringify(state.settings));
    }

    function activeChat() {
      return state.chats.find(chat => chat.id === state.activeId) || null;
    }

    function makeChat() {
      const now = new Date().toISOString();
      return { id: makeId(), title: 'New chat', createdAt: now, updatedAt: now, model: state.model, messages: [] };
    }

    function ensureChat() {
      let chat = activeChat();
      if (!chat) {
        chat = makeChat();
        state.chats.unshift(chat);
        state.activeId = chat.id;
      }
      return chat;
    }

    function formatTime(value) {
      const date = new Date(value);
      const today = new Date();
      if (date.toDateString() === today.toDateString()) return 'Today';
      const yesterday = new Date(today);
      yesterday.setDate(today.getDate() - 1);
      if (date.toDateString() === yesterday.toDateString()) return 'Yesterday';
      return date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
    }

    function renderChatList() {
      const list = $('#chatList');
      const chats = state.chats.filter(chat => chat.title.toLowerCase().includes(state.search.toLowerCase()));
      list.replaceChildren();
      if (!chats.length) {
        const empty = document.createElement('div');
        empty.className = 'empty-history';
        empty.textContent = state.search ? 'No matching chats' : 'Your conversations will appear here';
        list.append(empty);
        return;
      }
      let group = '';
      chats.forEach(chat => {
        const nextGroup = formatTime(chat.updatedAt);
        if (nextGroup !== group) {
          group = nextGroup;
          const label = document.createElement('div');
          label.className = 'history-label';
          label.textContent = group;
          list.append(label);
        }
        const item = document.createElement('div');
        item.className = `chat-item${chat.id === state.activeId ? ' active' : ''}`;
        const open = document.createElement('button');
        open.className = 'chat-open';
        open.textContent = chat.title;
        open.addEventListener('click', () => selectChat(chat.id));
        const remove = document.createElement('button');
        remove.className = 'icon-button chat-delete';
        remove.setAttribute('aria-label', `Delete ${chat.title}`);
        remove.innerHTML = icons.trash;
        remove.addEventListener('click', () => deleteChat(chat.id));
        item.append(open, remove);
        list.append(item);
      });
    }

    function selectChat(id) {
      if (state.streaming) return;
      setView(null);
      state.activeId = id;
      const chat = activeChat();
      if (chat?.model) state.model = chat.model;
      state.pendingKb = chat?.knowledgeBaseId || null;
      state.pending = [];
      renderAttachmentTray();
      renderKbChip();
      saveChats();
      renderChatList();
      renderMessages();
      updateModelUI();
      closeSidebar();
    }

    function deleteChat(id) {
      if (state.streaming) return;
      state.chats = state.chats.filter(chat => chat.id !== id);
      if (state.activeId === id) state.activeId = state.chats[0]?.id || null;
      saveChats();
      renderChatList();
      renderMessages();
    }

    function newChat() {
      if (state.streaming) return;
      setView(null);
      state.activeId = null;
      state.pending = [];
      state.pendingKb = null;
      renderAttachmentTray();
      renderKbChip();
      $('#prompt').value = '';
      resizePrompt();
      renderChatList();
      renderMessages();
      closeSidebar();
      $('#prompt').focus();
    }

    function escapeHTML(value) {
      return String(value).replace(/[&<>"']/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));
    }

    function hasUnclosedCodeFence(value) {
      return (String(value || '').match(/```/g) || []).length % 2 === 1;
    }

    function nativeShardState(shards) {
      const loading = shards?.loading === true;
      const warming = shards?.warming === true;
      const active = shards?.runtime_attached === true
        && shards?.capability === 'windows-native-layer-stream-v1'
        && (shards.failures || 0) === 0
        && shards.stream_shards > 0;
      return {
        loading,
        warming,
        warmupLabel: shards?.warmup_label || '',
        admissionState: shards?.admission_state || '',
        admissionLabel: shards?.admission_label || '',
        active,
        fault: !loading && !warming && Boolean(shards?.error || (shards?.active_model && !active)),
      };
    }

    function mergeGenerationStats(previous, current) {
      if (!previous) return current;
      const add = (left, right) => left == null ? right : right == null ? left : left + right;
      const max = (left, right) => left == null ? right : right == null ? left : Math.max(left, right);
      const completionTokens = add(previous.completion_tokens, current.completion_tokens);
      const totalLatency = add(previous.total_latency_s, current.total_latency_s);
      const weightedRates = [
        [previous.backend_tokens_per_second, previous.completion_tokens],
        [current.backend_tokens_per_second, current.completion_tokens],
      ].filter(([rate, tokens]) => rate != null && tokens);
      const backendRate = weightedRates.length
        ? weightedRates.reduce((sum, [rate, tokens]) => sum + rate * tokens, 0)
          / weightedRates.reduce((sum, [, tokens]) => sum + tokens, 0)
        : previous.backend_tokens_per_second ?? current.backend_tokens_per_second;
      return {
        ...current,
        prompt_tokens: add(previous.prompt_tokens, current.prompt_tokens),
        completion_tokens: completionTokens,
        prompt_tokens_estimated: add(previous.prompt_tokens_estimated, current.prompt_tokens_estimated),
        time_to_first_token_s: previous.time_to_first_token_s ?? current.time_to_first_token_s,
        total_latency_s: totalLatency,
        tokens_per_second: completionTokens != null && totalLatency > 0
          ? completionTokens / totalLatency
          : current.tokens_per_second,
        backend_tokens_per_second: backendRate,
        load_latency_s: add(previous.load_latency_s, current.load_latency_s),
        peak_backend_rss_gb: max(previous.peak_backend_rss_gb, current.peak_backend_rss_gb),
        peak_cpu_percent: max(previous.peak_cpu_percent, current.peak_cpu_percent),
        system_available_before_gb: previous.system_available_before_gb ?? current.system_available_before_gb,
      };
    }

    function tokenUsageFromStats(stats) {
      if (!stats) return null;
      const input = stats.prompt_tokens != null ? stats.prompt_tokens : (stats.prompt_tokens_estimated ?? null);
      const output = stats.completion_tokens != null ? stats.completion_tokens : null;
      if (input == null && output == null) return null;
      return {
        input_tokens: input ?? 0,
        output_tokens: output ?? 0,
        total_tokens: (input ?? 0) + (output ?? 0),
        input_source: stats.prompt_tokens != null ? 'backend' : 'estimated',
        output_source: stats.token_counts === 'backend' && stats.completion_tokens != null ? 'backend' : 'estimated',
      };
    }

    function tokenUsageFromPayload(payload) {
      const flag = payload?.literesident?.tokens;
      if (flag && flag.input_tokens != null && flag.output_tokens != null) return { ...flag };
      const fromStats = tokenUsageFromStats(payload?.literesident?.stats);
      if (fromStats) return fromStats;
      const usage = payload?.usage;
      if (usage && (usage.prompt_tokens != null || usage.completion_tokens != null)) {
        const input = usage.prompt_tokens ?? 0;
        const output = usage.completion_tokens ?? 0;
        return {
          input_tokens: input,
          output_tokens: output,
          total_tokens: usage.total_tokens ?? input + output,
          input_source: 'backend',
          output_source: 'backend',
        };
      }
      return null;
    }

    function mergeTokenUsage(previous, current) {
      if (!previous) return current || null;
      if (!current) return previous;
      return {
        input_tokens: previous.input_tokens + current.input_tokens,
        output_tokens: previous.output_tokens + current.output_tokens,
        total_tokens: previous.total_tokens + current.total_tokens,
        input_source: previous.input_source === 'backend' && current.input_source === 'backend' ? 'backend' : 'estimated',
        output_source: previous.output_source === 'backend' && current.output_source === 'backend' ? 'backend' : 'estimated',
      };
    }

    function formatTokenUsage(usage) {
      if (!usage) return '';
      const estimated = source => source === 'estimated' ? '~' : '';
      return `Input ${estimated(usage.input_source)}${usage.input_tokens.toLocaleString()} tok · Output ${estimated(usage.output_source)}${usage.output_tokens.toLocaleString()} tok`;
    }

    function messageStatsParts(message) {
      const tokens = formatTokenUsage(message.tokens || tokenUsageFromStats(message.stats));
      const speed = message.stats?.tokens_per_second;
      const latency = message.stats?.total_latency_s;
      const ram = message.stats?.peak_backend_rss_gb;
      const trimmed = message.trimmed
        ? `${message.trimmed} older turn${message.trimmed === 1 ? '' : 's'} dropped`
        : '';
      return {
        text: [tokens, speed ? `${speed.toFixed(1)} tok/s` : '', latency ? `${latency.toFixed(1)} s` : '', ram ? `${ram.toFixed(2)} GB peak` : '', trimmed].filter(Boolean).join(' · '),
        trimmed: Boolean(trimmed),
        estimated: tokens.includes('~'),
      };
    }

    const usagePeriodLabels = { today: 'Today', '7d': 'Last 7 days', '30d': 'Last 30 days', all: 'All time' };

    function formatUsageNumber(value) {
      const number = Number(value) || 0;
      return String(Math.trunc(number)).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
    }

    function usagePeriod(payload, period) {
      return payload?.periods?.[period] || null;
    }

    function renderMarkdown(source) {
      const codeBlocks = [];
      let text = String(source || '').replace(/```([^\n`]*)\n([\s\S]*?)(?:```|$)/g, (_, language, code) => {
        const index = codeBlocks.push(`<pre><code>${escapeHTML(code.replace(/\n$/, ''))}</code></pre>`) - 1;
        return `\n@@LITECODE${index}@@\n`;
      });
      text = escapeHTML(text);
      text = text.replace(/`([^`\n]+)`/g, '<code>$1</code>');
      text = text.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
      text = text.replace(/__([^_\n]+)__/g, '<strong>$1</strong>');
      text = text.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
      text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
      const lines = text.split('\n');
      const output = [];
      let listType = null;
      const closeList = () => {
        if (listType) output.push(`</${listType}>`);
        listType = null;
      };
      const tableCells = line => {
        const match = String(line ?? '').match(/^\s*\|(.+)\|\s*$/);
        return match ? match[1].split('|').map(cell => cell.trim()) : null;
      };
      const isDelimiterRow = cells => !!cells?.length && cells.every(cell => /^:?-{1,}:?$/.test(cell));
      for (let index = 0; index < lines.length; index += 1) {
        const line = lines[index];
        const heading = line.match(/^(#{1,4})\s+(.+)$/);
        const unordered = line.match(/^\s*[-*+]\s+(.+)$/);
        const ordered = line.match(/^\s*\d+[.)]\s+(.+)$/);
        const headerCells = tableCells(line);
        if (headerCells?.length && isDelimiterRow(tableCells(lines[index + 1]))) {
          closeList();
          const rows = [];
          let cursor = index + 2;
          while (cursor < lines.length && tableCells(lines[cursor])) {
            rows.push(tableCells(lines[cursor]));
            cursor += 1;
          }
          const label = value => String(value).replace(/<[^>]+>/g, '').trim();
          const row = cells => `<tr>${headerCells
            .map((head, position) => `<td data-label="${label(head)}">${cells[position] || ''}</td>`)
            .join('')}</tr>`;
          output.push('<div class="guide-table-wrap"><table>',
            `<thead><tr>${headerCells.map(cell => `<th>${cell}</th>`).join('')}</tr></thead>`,
            `<tbody>${rows.map(row).join('')}</tbody>`, '</table></div>');
          index = cursor - 1;
        } else if (heading) {
          closeList();
          const level = heading[1].length;
          output.push(`<h${level}>${heading[2]}</h${level}>`);
        } else if (unordered || ordered) {
          const nextType = unordered ? 'ul' : 'ol';
          if (listType !== nextType) {
            closeList();
            output.push(`<${nextType}>`);
            listType = nextType;
          }
          output.push(`<li>${(unordered || ordered)[1]}</li>`);
        } else if (/^\s*&gt;\s?/.test(line)) {
          closeList();
          output.push(`<blockquote>${line.replace(/^\s*&gt;\s?/, '')}</blockquote>`);
        } else if (/^\s*---+\s*$/.test(line)) {
          closeList();
          output.push('<hr>');
        } else if (/^@@LITECODE\d+@@$/.test(line.trim())) {
          closeList();
          output.push(line.trim());
        } else if (!line.trim()) {
          closeList();
        } else {
          closeList();
          output.push(`<p>${line}</p>`);
        }
      }
      closeList();
      return output.join('').replace(/@@LITECODE(\d+)@@/g, (_, index) => codeBlocks[Number(index)]);
    }

    function thinkingBlock(message) {
      const details = document.createElement('details');
      details.className = 'message-thinking';
      const summary = document.createElement('summary');
      summary.textContent = 'Thinking';
      const body = document.createElement('div');
      body.className = 'message-thinking-body';
      body.textContent = message.reasoning || '';
      details.append(summary, body);
      details.open = !message.content;
      return details;
    }

    function messageElement(message) {
      const article = document.createElement('article');
      article.className = `message ${message.role}${message.error ? ' error' : ''}`;
      article.dataset.messageId = message.id;
      if (message.role === 'assistant') {
        const avatar = document.createElement('div');
        avatar.className = 'avatar';
        avatar.innerHTML = icons.spark;
        article.append(avatar);
      }
      const body = document.createElement('div');
      body.className = 'message-body';
      const label = document.createElement('div');
      label.className = 'message-label';
      label.textContent = message.role === 'user' ? 'You' : 'LiteResident';
      const content = document.createElement('div');
      content.className = 'message-content';
      if (message.streaming && !message.content) {
        content.innerHTML = '<span class="typing" aria-label="Generating"><i></i><i></i><i></i></span>';
      } else {
        content.innerHTML = renderMarkdown(message.content);
      }
      if (message.role === 'assistant' && message.reasoning) {
        body.append(label, thinkingBlock(message), content);
      } else {
        body.append(label, content);
      }
      const evidence = message.role === 'assistant' ? citationRow(message) : attachmentRow(message);
      if (evidence) body.append(evidence);
      if (message.error) {
        const error = document.createElement('div');
        error.className = 'message-error';
        error.setAttribute('role', 'alert');
        error.textContent = message.error;
        body.append(error);
      }
      if (message.role === 'assistant') {
        const actions = document.createElement('div');
        actions.className = 'message-actions';
        const copy = document.createElement('button');
        copy.className = 'icon-button';
        copy.title = 'Copy answer';
        copy.setAttribute('aria-label', 'Copy answer');
        copy.innerHTML = icons.copy;
        copy.addEventListener('click', () => copyText(message.content));
        const regenerate = document.createElement('button');
        regenerate.className = 'icon-button';
        regenerate.title = 'Regenerate answer';
        regenerate.setAttribute('aria-label', 'Regenerate answer');
        regenerate.innerHTML = icons.refresh;
        regenerate.addEventListener('click', () => regenerateMessage(message.id));
        const pdf = document.createElement('button');
        pdf.className = 'icon-button';
        pdf.title = 'Save answer as PDF';
        pdf.setAttribute('aria-label', 'Save answer as PDF');
        pdf.innerHTML = icons.pdf;
        pdf.addEventListener('click', () => saveMessagePdf(message));
        actions.append(copy, regenerate, pdf);
        body.append(actions);
        if (message.stats || message.tokens) {
          const stats = document.createElement('div');
          stats.className = 'message-stats';
          const line = messageStatsParts(message);
          stats.textContent = line.text;
          if (line.trimmed) {
            stats.title = `The conversation outgrew the request ceiling, so the oldest turns were left out of this prompt`;
          }
          if (line.estimated) {
            stats.title = '~ marks a count estimated by the tokenizer fallback because the backend did not report it';
          }
          body.append(stats);
        }
      }
      article.append(body);
      return article;
    }

    function renderMessages() {
      const chat = activeChat();
      const container = $('#messages');
      const welcome = $('#welcome');
      if (!chat || !chat.messages.length) {
        container.hidden = true;
        container.replaceChildren();
        welcome.hidden = false;
        return;
      }
      welcome.hidden = true;
      container.hidden = false;
      const fragment = document.createDocumentFragment();
      chat.messages.forEach(message => fragment.append(messageElement(message)));
      container.replaceChildren(fragment);
      requestAnimationFrame(() => { $('#content').scrollTop = $('#content').scrollHeight; });
    }

    function updateStreamingMessage(message) {
      const element = $(`[data-message-id="${message.id}"]`);
      if (!element) return;
      let thinking = $('.message-thinking', element);
      if (message.reasoning) {
        if (!thinking) {
          thinking = thinkingBlock(message);
          $('.message-content', element).before(thinking);
        } else {
          $('.message-thinking-body', thinking).textContent = message.reasoning;
          thinking.open = !message.content;
        }
      }
      const content = $('.message-content', element);
      content.innerHTML = message.content ? renderMarkdown(message.content) : '<span class="typing"><i></i><i></i><i></i></span>';
      const nearBottom = $('#content').scrollHeight - $('#content').scrollTop - $('#content').clientHeight < 140;
      if (nearBottom) $('#content').scrollTop = $('#content').scrollHeight;
    }

    function resizePrompt() {
      const prompt = $('#prompt');
      prompt.style.height = 'auto';
      prompt.style.height = `${Math.min(prompt.scrollHeight, 160)}px`;
    }

    function setStreaming(value) {
      state.streaming = value;
      $('#sendButton').classList.toggle('stop', value);
      $('#sendButton').innerHTML = value ? icons.stop : icons.send;
      $('#sendButton').setAttribute('aria-label', value ? 'Stop generating' : 'Send message');
      $('#prompt').disabled = value;
      $('#modelButton').disabled = value;
      $('#attachButton').disabled = value;
      $('#kbButton').disabled = value;
      if (value) closeKbMenu();
    }

    function assistantEvidence(chat, assistant) {
      const index = chat.messages.findIndex(message => message.id === assistant.id);
      const search = index < 0 ? chat.messages.length : index;
      for (let cursor = search - 1; cursor >= 0; cursor -= 1) {
        const message = chat.messages[cursor];
        if (message.role !== 'user') continue;
        if (/^Continue the previous assistant answer/.test(message.content)) continue;
        return {
          attachment_ids: (message.attachments || []).map(item => item.id).filter(Boolean),
          knowledge_base_id: message.knowledgeBaseId || null
        };
      }
      return { attachment_ids: [], knowledge_base_id: null };
    }

    // A profile that always reasons is not a preference the user can switch off: thinking=false
    // leaves that model with a stub answer, so the profile decides and the settings row only
    // reports it. Every other model keeps the user's choice.
    function thinkingForModel() {
      const entry = state.bootstrap?.models.find(model => model.id === state.model);
      return entry?.thinking_locked ? true : state.settings.thinking;
    }

    async function streamCompletion(chat, assistant, messages = null) {
      const requestMessages = messages || chat.messages
        .filter(message => message.id !== assistant.id)
        .map(message => ({ role: message.role, content: message.content }));
      const evidence = assistantEvidence(chat, assistant);
      const body = {
        model: state.model,
        messages: requestMessages,
        stream: true,
        max_tokens: state.settings.maxTokens,
        temperature: state.settings.temperature,
        thinking: thinkingForModel()
      };
      if (evidence.attachment_ids.length) body.attachment_ids = evidence.attachment_ids;
      if (evidence.knowledge_base_id) body.knowledge_base_id = evidence.knowledge_base_id;
      const response = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: state.controller.signal
      });
      if (!response.ok) {
        let detail = `Request failed (${response.status})`;
        try {
          const body = await response.json();
          detail = body.error?.message || detail;
        } catch {}
        throw new Error(detail);
      }
      if (!(response.headers.get('content-type') || '').startsWith('text/event-stream')) {
        throw new Error('The server did not return an event stream');
      }
      if (!response.body) throw new Error('Streaming is not available in this browser');
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let finalPayload = null;
      let doneReceived = false;
      const consumeLine = rawLine => {
        const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
        if (!line.startsWith('data:')) return;
        const data = line.slice(5).trim();
        if (!data) return;
        if (data === '[DONE]') {
          if (!finalPayload) throw new Error('Stream ended before the final completion metadata');
          doneReceived = true;
          return;
        }
        const payload = JSON.parse(data);
        if (payload.error) throw new Error(payload.error.message || 'Generation failed');
        const choice = payload.choices?.[0];
        const delta = choice?.delta?.content || '';
        const thinkingDelta = choice?.delta?.reasoning_content || '';
        if (thinkingDelta) {
          assistant.reasoning = `${assistant.reasoning || ''}${thinkingDelta}`;
          assistant.generated = true;
          updateStreamingMessage(assistant);
        }
        if (delta) {
          if (finalPayload) throw new Error('Received answer text after the final completion metadata');
          assistant.content += delta;
          assistant.generated = true;
          updateStreamingMessage(assistant);
        }
        const hasFinalMetadata = choice?.finish_reason != null || payload.usage != null || payload.literesident?.stats != null;
        if (!hasFinalMetadata) return;
        if (finalPayload) throw new Error('Received more than one final completion chunk');
        if (!choice?.finish_reason || !payload.usage || !payload.literesident?.stats) {
          throw new Error('Final completion metadata is incomplete');
        }
        if (!['stop', 'length'].includes(choice.finish_reason)) {
          throw new Error(`Unsupported finish reason: ${choice.finish_reason}`);
        }
        finalPayload = payload;
        assistant.finishReason = choice.finish_reason;
        assistant.stats = payload.literesident.stats;
        assistant.sources = payload.literesident.sources || assistant.sources || [];
        assistant.trimmed = payload.literesident.context_trimmed || 0;
        assistant.tokens = tokenUsageFromPayload(payload);
      };
      try {
        while (true) {
          const { value, done } = await reader.read();
          buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
          const lines = buffer.split(/\r?\n/);
          buffer = lines.pop() || '';
          for (const line of lines) {
            consumeLine(line);
            if (doneReceived) break;
          }
          if (doneReceived) break;
          if (done) {
            if (buffer.trim()) consumeLine(buffer);
            buffer = '';
            break;
          }
        }
      } finally {
        reader.releaseLock();
      }
      if (!doneReceived) throw new Error('Stream ended before [DONE]');
      if (!finalPayload) throw new Error('Stream ended without final completion metadata');
    }

    async function runGeneration(chat, assistant) {
      state.controller = new AbortController();
      setStreaming(true);
      const previousStats = assistant.stats ? { ...assistant.stats } : null;
      const previousTokens = assistant.tokens ? { ...assistant.tokens } : tokenUsageFromStats(assistant.stats);
      let combinedStats = previousStats;
      let combinedTokens = previousTokens;
      let requestMessages = null;
      let continuing = false;
      assistant.error = '';
      try {
        while (true) {
          const contentLength = assistant.content.length;
          await streamCompletion(chat, assistant, requestMessages);
          assistant.stats = mergeGenerationStats(combinedStats, assistant.stats);
          assistant.tokens = mergeTokenUsage(combinedTokens, assistant.tokens);
          combinedStats = assistant.stats;
          combinedTokens = assistant.tokens;
          const needsContinuation = assistant.finishReason === 'length'
            || hasUnclosedCodeFence(assistant.content);
          if (!needsContinuation) break;
          if (continuing && assistant.content.length === contentLength) {
            throw new Error('The model requested another continuation without adding new content');
          }
          requestMessages = chat.messages
            .filter(message => message.id !== assistant.id)
            .map(message => ({ role: message.role, content: message.content }));
          requestMessages.push(
            { role: 'assistant', content: assistant.content },
            {
              role: 'user',
              content: 'Continue the previous assistant answer exactly where it stopped. The previous message already contains all code written so far; do not repeat it. If its last Markdown code fence is open, output only the closing fence, then any missing brief conclusion. Do not explain the continuation. Close every open Markdown code fence and finish the answer.',
            }
          );
          assistant.finishReason = null;
          continuing = true;
        }
      } catch (error) {
        if (error.name === 'AbortError') {
          assistant.content += `${assistant.content ? '\n\n' : ''}*Generation stopped.*`;
        } else {
          assistant.error = error.message;
          assistant.content = assistant.content || `I couldn't complete that request: ${error.message}`;
        }
      } finally {
        assistant.streaming = false;
        state.controller = null;
        setStreaming(false);
        chat.updatedAt = new Date().toISOString();
        saveChats();
        renderMessages();
        renderChatList();
        updateModelUI();
        scheduleNativeShardRefresh();
      }
    }

    async function submitPrompt() {
      const prompt = $('#prompt').value.trim();
      if (!prompt || state.streaming || state.loading) return;
      if (!state.model || !modelAvailable()) {
        openSetupModal();
        return;
      }
      const chat = ensureChat();
      if (state.pending.some(item => item.uploading)) {
        toast('Wait for the file upload to finish');
        return;
      }
      if (!chat.messages.length) chat.title = prompt.length > 52 ? `${prompt.slice(0, 52)}…` : prompt;
      const attachments = state.pending.map(item => ({ id: item.id, name: item.name, sizeBytes: item.size_bytes }));
      const knowledgeBaseId = state.pendingKb || null;
      chat.knowledgeBaseId = knowledgeBaseId;
      const userMessage = {
        id: makeId(), role: 'user', content: prompt, createdAt: new Date().toISOString(),
        attachments, knowledgeBaseId,
        knowledgeBaseName: knowledgeBaseId ? knowledgeBaseName(knowledgeBaseId) : null
      };
      const assistant = { id: makeId(), role: 'assistant', content: '', reasoning: '', streaming: true, createdAt: new Date().toISOString() };
      chat.messages.push(userMessage, assistant);
      chat.model = state.model;
      $('#prompt').value = '';
      resizePrompt();
      state.pending = [];
      renderAttachmentTray();
      saveChats();
      renderMessages();
      renderChatList();
      await runGeneration(chat, assistant);
    }

    async function regenerateMessage(id) {
      if (state.streaming || state.loading) return;
      const chat = activeChat();
      const index = chat?.messages.findIndex(message => message.id === id) ?? -1;
      if (index < 1 || chat.messages[index - 1].role !== 'user') return;
      const prompt = chat.messages[index - 1].content;
      chat.messages.splice(index);
      const assistant = { id: makeId(), role: 'assistant', content: '', reasoning: '', streaming: true, createdAt: new Date().toISOString() };
      chat.messages.push(assistant);
      renderMessages();
      await runGeneration(chat, assistant);
    }

    function stopGeneration() {
      state.controller?.abort();
    }

    function pdfSafeName(value, fallback) {
      const cleaned = String(value || '').replace(/[^\w.\- ]+/g, '').trim().replace(/\s+/g, '-').slice(0, 80);
      return cleaned || fallback;
    }

    function answerQuestion(message) {
      const messages = activeChat()?.messages || [];
      const index = messages.findIndex(item => item.id === message.id);
      if (index < 0) return null;
      return messages.slice(0, index).reverse().find(item => item.role === 'user') || null;
    }

    function answerModelLabel(message) {
      const chat = activeChat();
      const modelId = message.model || chat?.model || state.model;
      const entry = (state.bootstrap?.models || []).find(model => model.id === modelId);
      return entry?.label || entry?.id || modelId || 'unselected model';
    }

    function messagePdfDocument(message) {
      const chat = activeChat();
      const question = answerQuestion(message);
      const title = chat?.title || 'LiteResident answer';
      const stats = messageStatsParts(message).text;
      const when = new Date(chat?.updatedAt || Date.now()).toLocaleString();
      const sources = (message.sources || []).map(source => `<li>${escapeHTML(source.name || source.origin || source.citation || 'source')}`
        + (source.origin ? ` <span class="origin">${escapeHTML(source.origin)}</span>` : '') + '</li>').join('');
      const reasoning = message.reasoning
        ? `<section class="reasoning"><h2>Reasoning</h2>${renderMarkdown(message.reasoning)}</section>`
        : '';
      const style = [
        '@page { size: A4; margin: 18mm 16mm; }',
        'body { margin: 0; color: #14171a; background: #fff; font: 10.5pt/1.6 Georgia, "Times New Roman", serif; }',
        'h1 { margin: 0 0 6px; font: 600 16pt/1.25 system-ui, Segoe UI, sans-serif; }',
        'h2 { margin: 22px 0 8px; font: 600 11pt/1.3 system-ui, Segoe UI, sans-serif; text-transform: uppercase; letter-spacing: .06em; color: #4a5560; }',
        '.meta, footer { font-family: system-ui, Segoe UI, sans-serif; font-size: 9pt; color: #5b6670; }',
        '.meta { margin: 0 0 14px; padding-bottom: 12px; border-bottom: 1px solid #d8dee4; }',
        'blockquote { margin: 0; padding: 4px 0 4px 12px; border-left: 3px solid #c9d2da; color: #33404a; }',
        'code, pre { font-family: "Cascadia Mono", Consolas, monospace; font-size: 9.5pt; }',
        'pre { background: #f4f6f8; border: 1px solid #dde3e8; border-radius: 4px; padding: 10px; white-space: pre-wrap; page-break-inside: avoid; }',
        'table { border-collapse: collapse; width: 100%; font-size: 9.5pt; }',
        'th, td { border: 1px solid #cfd6dc; padding: 5px 7px; text-align: left; }',
        'a { color: #14171a; text-decoration: none; }',
        '.origin { color: #6a7480; }',
        'ol { margin: 0; padding-left: 20px; }',
        'footer { margin-top: 26px; padding-top: 10px; border-top: 1px solid #d8dee4; }',
      ].join(' ');
      return `<!doctype html><html lang="en"><head><meta charset="utf-8">`
        + `<title>${escapeHTML(pdfSafeName(title, 'literesident-answer'))}</title><style>${style}</style></head><body>`
        + `<h1>${escapeHTML(title)}</h1>`
        + `<p class="meta">${escapeHTML(answerModelLabel(message))} · ${escapeHTML(when)}`
        + (stats ? ` · ${escapeHTML(stats)}` : '') + '</p>'
        + (question ? `<h2>Prompt</h2><blockquote>${escapeHTML(question.content)}</blockquote>` : '')
        + `<h2>Answer</h2>${renderMarkdown(message.content)}`
        + reasoning
        + (sources ? `<h2>Sources</h2><ol>${sources}</ol>` : '')
        + `<footer>Exported from LiteResident chat "${escapeHTML(title)}". Token counts marked ~ are estimated`
        + ' by the local tokenizer fallback because the backend did not report them.</footer>'
        + '</body></html>';
    }

    function saveMessagePdf(message) {
      if (message.streaming || !message.content) {
        toast('Wait for the answer to finish before exporting it');
        return;
      }
      let frame;
      try {
        frame = document.createElement('iframe');
        frame.setAttribute('aria-hidden', 'true');
        frame.setAttribute('title', 'PDF print view');
        frame.style.cssText = 'position:fixed;right:0;bottom:0;width:1px;height:1px;border:0;opacity:0';
        frame.srcdoc = messagePdfDocument(message);
        frame.addEventListener('load', () => {
          try {
            frame.contentWindow.focus();
            frame.contentWindow.print();
          } catch {
            toast('The browser blocked the print dialog');
          }
          setTimeout(() => frame.remove(), 4000);
        });
        document.body.append(frame);
      } catch {
        frame?.remove();
        toast('PDF export failed in this browser');
      }
    }

    async function copyText(text) {
      try {
        await navigator.clipboard.writeText(text);
        toast('Copied to clipboard');
      } catch {
        toast('Clipboard access was blocked');
      }
    }

    let toastTimer;
    function toast(message) {
      const element = $('#toast');
      element.textContent = message;
      element.classList.add('show');
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => element.classList.remove('show'), 2400);
    }

    function cloudRefAvailable(ref) {
      const provider = ref.slice(1).split(':')[0];
      return (state.bootstrap?.providers || []).some(
        item => item.name === provider && item.configured
      );
    }

    function isCloudRef(name) {
      return String(name || '').startsWith('@');
    }

    function modelAvailable() {
      if (isCloudRef(state.model)) return cloudRefAvailable(state.model);
      return state.bootstrap?.models.find(model => model.id === state.model)?.available;
    }

    function menuNote(message) {
      const note = document.createElement('div');
      note.className = 'menu-note';
      note.textContent = message;
      return note;
    }

    function cloudLabel(ref) {
      if (state.cloud.labels[ref]) return state.cloud.labels[ref];
      const [provider, ...rest] = ref.slice(1).split(':');
      const name = (state.bootstrap?.providers || [])
        .find(item => item.name === provider)?.display_name || provider;
      return `${rest.join(':')} · ${name}`;
    }

    function selectModel(id, label) {
      state.model = id;
      localStorage.setItem('literesident.model.v2', JSON.stringify(id));
      if (label) state.cloud.labels[id] = label;
      const chat = activeChat();
      if (chat) chat.model = id;
      saveChats();
      updateModelUI();
      closeModelMenu();
      toast(`Using ${label || id}`);
    }

    async function toggleProvider(provider) {
      if (state.cloud.open === provider.name) {
        state.cloud.open = null;
        updateModelUI();
        return;
      }
      state.cloud.open = provider.name;
      state.cloud.error = null;
      if (!state.cloud.models[provider.name]) {
        state.cloud.loading = true;
        updateModelUI();
        try {
          const response = await fetch(`/v1/providers/${provider.name}/models`, { cache: 'no-store' });
          if (!response.ok) throw await readError(response, `cannot list ${provider.display_name}`);
          const body = await response.json();
          state.cloud.models[provider.name] = body.models;
        } catch (error) {
          state.cloud.error = error.message || String(error);
        }
        state.cloud.loading = false;
      }
      updateModelUI();
    }

    function updateModelUI() {
      const models = state.bootstrap?.models || [];
      const selected = models.find(model => model.id === state.model);
      const remoteSelected = Boolean(selected?.remote) || isCloudRef(state.model);
      const thinking = $('#thinking');
      if (thinking) {
        const locked = Boolean(selected?.thinking_locked);
        thinking.checked = locked ? true : state.settings.thinking;
        thinking.disabled = locked;
        thinking.title = locked
          ? 'This model always thinks before it answers, so the choice is not yours to make'
          : '';
      }
      const shards = state.bootstrap?.shards;
      const {
        loading: nativeLoading,
        warming: nativeWarming,
        warmupLabel,
        admissionState: nativeAdmission,
        admissionLabel,
        active: nativeActive,
        fault: nativeFault,
      } = nativeShardState(shards);
      $('#modelLabel').textContent = selected?.label
        || (isCloudRef(state.model) ? cloudLabel(state.model)
          : state.model ? `Model: ${state.model}` : 'Loading model');
      $('#modelBadge').textContent = remoteSelected ? 'Cloud'
        : selected?.external_engine ? 'External'
        : selected?.role === 'deep' ? 'Deep' : 'CPU';
      // Every local profile runs on CPU through the sharded runtime, so the badge follows the
      // selection rather than one hard-coded display name.
      $('#modelBadge').hidden = !selected && !remoteSelected;
      $('#modelButton').disabled = state.streaming || state.loading;
      $('#modelMenu').replaceChildren();
      const menu = $('#modelMenu');
      const appendTitle = text => {
        const section = document.createElement('div');
        section.className = 'menu-title';
        section.textContent = text;
        menu.append(section);
      };
      appendTitle('Local models');
      models.filter(model => !model.remote).forEach(model => {
        const option = document.createElement('button');
        option.className = `model-option${model.id === state.model ? ' selected' : ''}`;
        option.setAttribute('role', 'menuitem');
        option.disabled = !model.available;
        const name = document.createElement('strong');
        name.textContent = model.label;
        const status = document.createElement('span');
        status.className = 'option-state';
        const modelLoading = nativeLoading && model.id === shards.active_model;
        const modelWarming = nativeWarming && model.id === shards.active_model;
        status.textContent = modelLoading
          ? 'Loading…'
          : modelWarming
            ? 'Warming…'
            : model.loaded ? (nativeActive ? 'Loaded · shards active' : 'Loaded') : model.available ? 'Ready · CPU' : 'Not installed';
        const detail = document.createElement('small');
        const external = model.external_engine ? `External engine (${model.external_engine}) · ` : '';
        const runtime = model.backend === 'llama_cpp_sharded' && !external
          ? (modelWarming && warmupLabel ? `${warmupLabel} · `
            : !model.available ? 'Native layer shards not installed · '
            : model.loaded && nativeActive ? 'Native shards active · ' : 'Native layer shards · ')
          : '';
        const context = model.context_tokens ? ` · ${model.context_tokens.toLocaleString()} context` : '';
        // The verdict carries its own numbers, so the row states the shortfall instead of a
        // colour. Only the loaded profile has one: it comes from the artifact's own metadata.
        const admission = admissionLabel && model.id === shards.active_model
          ? `${admissionLabel} · ` : '';
        detail.textContent = `${runtime}${external}${admission}CPU only · ${model.quantization || 'Local model'}${context}${model.estimated_ram_gb ? ` · ~${model.estimated_ram_gb} GB` : ''}`;
        option.append(name, status, detail);
        option.addEventListener('click', () => {
          if (!model.available) {
            openSetupModal();
            return;
          }
          selectModel(model.id, null);
        });
        menu.append(option);
      });
      const cloud = models.filter(model => model.remote);
      const providers = state.bootstrap?.providers || [];
      if (cloud.length || providers.length) appendTitle('Cloud models');
      cloud.forEach(model => {
        const option = document.createElement('button');
        option.className = `model-option${model.id === state.model ? ' selected' : ''}`;
        option.setAttribute('role', 'menuitem');
        option.disabled = !model.available;
        const name = document.createElement('strong');
        name.textContent = model.label;
        const status = document.createElement('span');
        status.className = 'option-state';
        status.textContent = model.available ? 'Cloud' : 'No key';
        const detail = document.createElement('small');
        // A vendor connected from the Connect panel has no known window until it answers, so the
        // row drops the claim instead of inventing one.
        detail.textContent = model.reason
          || `${model.provider || model.backend} · no local RAM${model.context_tokens ? ` · ${model.context_tokens.toLocaleString()} context` : ''}`;
        option.append(name, status, detail);
        option.addEventListener('click', () => {
          if (!model.available) {
            openSetupModal();
            return;
          }
          selectModel(model.id, model.label);
        });
        menu.append(option);
      });
      providers.forEach(provider => {
        if (!provider.configured) {
          const option = document.createElement('button');
          option.className = 'model-option';
          option.setAttribute('role', 'menuitem');
          option.disabled = true;
          const name = document.createElement('strong');
          name.textContent = provider.display_name;
          const status = document.createElement('span');
          status.className = 'option-state';
          status.textContent = 'No key';
          const detail = document.createElement('small');
          detail.textContent = `add ${provider.api_key_env} to .env`;
          option.append(name, status, detail);
          option.addEventListener('click', openSetupModal);
          menu.append(option);
          return;
        }
        const open = state.cloud.open === provider.name;
        const listed = state.cloud.models[provider.name];
        const option = document.createElement('button');
        option.className = 'model-option';
        option.setAttribute('role', 'menuitem');
        option.setAttribute('aria-expanded', String(open));
        const name = document.createElement('strong');
        name.textContent = provider.display_name;
        const status = document.createElement('span');
        status.className = 'option-state';
        status.textContent = open ? (listed ? `${listed.length} listed` : 'Loading…') : 'Show models';
        const detail = document.createElement('small');
        detail.textContent = provider.external
          ? 'Connected from this machine · expanding asks the vendor for its full list'
          : 'Chosen from what this key can reach, so no model names are assumed';
        option.append(name, status, detail);
        option.addEventListener('click', () => toggleProvider(provider));
        menu.append(option);
        if (!open) return;
        if (state.cloud.loading) {
          menu.append(menuNote(`Asking ${provider.display_name} for its models…`));
          return;
        }
        if (state.cloud.error) {
          menu.append(menuNote(state.cloud.error));
          return;
        }
        if (!listed || !listed.length) {
          menu.append(menuNote(`${provider.display_name} reported no models for this key.`));
          return;
        }
        listed.forEach(entry => {
          const modelOption = document.createElement('button');
          modelOption.className = `model-option${state.model === entry.ref ? ' selected' : ''}`;
          modelOption.setAttribute('role', 'menuitem');
          const label = document.createElement('strong');
          label.textContent = entry.label;
          const stateLabel = document.createElement('span');
          stateLabel.className = 'option-state';
          stateLabel.textContent = state.model === entry.ref ? 'Selected' : 'Cloud';
          const detail = document.createElement('small');
          detail.textContent = `${provider.display_name} · runs remotely · no local RAM`;
          modelOption.append(label, stateLabel, detail);
          modelOption.addEventListener('click', () => {
            const text = `${entry.label} · ${provider.display_name}`;
            state.cloud.labels[entry.ref] = text;
            selectModel(entry.ref, text);
          });
          menu.append(modelOption);
        });
      });
      if (!models.length && !providers.length) {
        menu.append(menuNote('No registry models or providers are available yet.'));
      }
      const health = state.bootstrap?.health;
      const online = health?.status === 'ok';
      $('#connectionDot').className = `status-dot ${online && !nativeFault ? 'online' : 'offline'}`;
      $('#localDot').className = `status-dot ${online ? 'online' : 'offline'}`;
      $('#connectionLabel').textContent = !online ? 'Backend offline' : nativeLoading ? 'Loading native model…' : nativeWarming ? 'Warming shard cache…' : nativeFault ? 'Native shard status unavailable' : nativeActive ? `Native shards active · ${shards.stream_shards}${nativeAdmission === 'degraded' ? ' · stream above free RAM' : ''}` : 'Local API ready';
      $('#ramLabel').textContent = health?.ram?.available_gb != null ? `${health.ram.available_gb.toFixed(1)} GB available · ${health.model_budget_gb} GB model budget` : 'RAM status unavailable';
      [$('#loadModel'), $('#drawerLoadModel')].forEach(button => {
        button.disabled = state.streaming || state.loading || nativeLoading || nativeWarming
          || remoteSelected || !modelAvailable() || selected?.loaded;
        button.title = remoteSelected
          ? `${$('#modelLabel').textContent} runs on the provider's servers · nothing to load`
          : selected?.loaded ? `${selected.label} is loaded` : `Load ${selected?.label || 'selected model'} on CPU`;
      });
      [$('#freeRam'), $('#drawerFreeRam')].forEach(button => { button.disabled = state.streaming || state.loading; });
      const deep = state.bootstrap?.models.find(model => model.id === state.bootstrap?.deep_model?.model_name);
      $('#setupBanner').hidden = online && !nativeFault && (!deep || deep.available);
      if (!online) {
        $('#setupBannerText').textContent = 'The local inference backend is unavailable. Build the native sharded runtime and generate the model artifacts, then retry.';
      } else if (nativeFault) {
        $('#setupBannerText').textContent = shards.error
          ? `Native shard status unavailable: ${shards.error}`
          : 'The native model process is loaded but its layer-shard runtime is not attached. Unload it before retrying.';
      } else if (deep && !deep.available) {
        $('#setupBannerText').textContent = 'Qwen3.8 27B is configured but its native runtime shards have not been generated.';
      }
    }

    function closeModelMenu() {
      $('#modelMenu').hidden = true;
      $('#modelButton').setAttribute('aria-expanded', 'false');
    }

    function usageCard(label, value, hint) {
      const card = document.createElement('div');
      card.className = 'usage-card';
      const title = document.createElement('span');
      title.textContent = label;
      const amount = document.createElement('strong');
      amount.textContent = formatUsageNumber(value);
      const note = document.createElement('small');
      note.textContent = hint;
      card.append(title, amount, note);
      return card;
    }

    function usageEmpty(message) {
      const empty = document.createElement('div');
      empty.className = 'usage-empty';
      empty.textContent = message;
      return empty;
    }

    function usageTable(headers, rows) {
      const table = document.createElement('table');
      table.className = 'usage-table';
      const head = document.createElement('thead');
      const headRow = document.createElement('tr');
      headers.forEach(([label, className]) => {
        const cell = document.createElement('th');
        cell.textContent = label;
        if (className) cell.className = className;
        headRow.append(cell);
      });
      head.append(headRow);
      const body = document.createElement('tbody');
      rows.forEach(cells => {
        const row = document.createElement('tr');
        cells.forEach(({ text, className, title }) => {
          const cell = document.createElement('td');
          cell.textContent = text;
          if (className) cell.className = className;
          if (title) cell.title = title;
          row.append(cell);
        });
        body.append(row);
      });
      table.append(head, body);
      return table;
    }

    function renderUsageChart(daily) {
      const totals = daily.map(day => Number(day.total_tokens) || 0);
      const max = Math.max(1, ...totals);
      const chart = $('#usageChart');
      chart.replaceChildren(...daily.map(day => {
        const total = Number(day.total_tokens) || 0;
        const column = document.createElement('div');
        column.className = `usage-bar${total ? '' : ' empty'}`;
        column.title = `${day.day}: ${formatUsageNumber(total)} tokens · ${formatUsageNumber(day.requests)} requests`;
        const bar = document.createElement('i');
        bar.style.height = `${total ? Math.max(3, Math.round((total / max) * 100)) : 1}%`;
        column.append(bar);
        return column;
      }));
      const labels = $('#usageChartLabels');
      labels.replaceChildren();
      [daily[0]?.day, daily.at(-1)?.day].filter(Boolean).forEach(day => {
        const label = document.createElement('span');
        label.textContent = day;
        labels.append(label);
      });
    }

    function renderUsageModelTable(models) {
      const root = $('#usageModelTable');
      if (!models.length) {
        root.replaceChildren(usageEmpty('No tokens recorded for this period yet.'));
        return;
      }
      root.replaceChildren(usageTable(
        [['Model', ''], ['Requests', 'num'], ['Input', 'num'], ['Output', 'num'], ['Total', 'num']],
        models.map(entry => [
          {
            text: entry.model,
            className: 'model-name',
            title: entry.estimated_tokens ? `${formatUsageNumber(entry.estimated_tokens)} estimated` : '',
          },
          { text: formatUsageNumber(entry.requests), className: 'num' },
          { text: formatUsageNumber(entry.input_tokens), className: 'num' },
          { text: formatUsageNumber(entry.output_tokens), className: 'num' },
          {
            text: `${entry.estimated_tokens ? '~' : ''}${formatUsageNumber(entry.total_tokens)}`,
            className: 'num',
          },
        ]),
      ));
    }

    function renderUsageModels(models) {
      const root = $('#usageModels');
      const shards = state.bootstrap?.shards;
      const installed = models.filter(model => model.available).length;
      $('#usageModelCount').textContent = `· ${installed} of ${models.length} installed`;
      if (!models.length) {
        root.replaceChildren(usageEmpty('No registry models are configured.'));
        return;
      }
      root.replaceChildren(usageTable(
        [['Model', ''], ['Status', ''], ['Backend', ''], ['Context', 'num'], ['Est. RAM', 'num']],
        models.map(model => {
          const loading = Boolean(shards?.loading && shards.active_model === model.id);
          const status = loading ? 'Loading' : model.loaded ? 'Loaded' : model.available ? 'Ready' : 'Not installed';
          const statusClass = model.loaded && !loading
            ? 'usage-status loaded'
            : model.available ? 'usage-status ready' : 'usage-status';
          return [
            { text: model.label || model.id, className: 'model-name', title: model.id },
            { text: status, className: statusClass },
            { text: model.backend || 'local' },
            { text: model.context_tokens ? formatUsageNumber(model.context_tokens) : '—', className: 'num' },
            {
              text: model.estimated_ram_gb ? `${Number(model.estimated_ram_gb).toFixed(1)} GB` : '—',
              className: 'num',
            },
          ];
        }),
      ));
    }

    function renderUsage() {
      const payload = state.usage;
      if (!payload) return;
      const breakdown = usagePeriod(payload, state.usagePeriod);
      const usage = breakdown?.usage || {
        input_tokens: 0, output_tokens: 0, total_tokens: 0, requests: 0, estimated_tokens: 0,
      };
      const estimated = Number(usage.estimated_tokens) || 0;
      $('#usageCards').replaceChildren(
        usageCard('Input tokens', usage.input_tokens, 'prompt tokens processed'),
        usageCard('Output tokens', usage.output_tokens, 'tokens generated'),
        usageCard('Total tokens', usage.total_tokens, estimated ? `${formatUsageNumber(estimated)} estimated` : 'input + output'),
        usageCard('Requests', usage.requests, 'completed generations'),
      );
      renderUsageChart(payload.daily || []);
      renderUsageModelTable(breakdown?.models || []);
      $('#usageModelPeriod').textContent = `· ${(usagePeriodLabels[state.usagePeriod] || state.usagePeriod).toLowerCase()}`;
      renderUsageModels(payload.models || []);
      const note = $('#usageNote');
      note.replaceChildren();
      note.append('Counts are appended once per completed generation segment; estimated tokenizer counts are marked with ~. Ledger: ');
      const code = document.createElement('code');
      code.textContent = payload.ledger_path || 'usage_ledger.jsonl';
      note.append(code);
    }

    async function loadUsage() {
      try {
        const response = await fetch('/v1/usage', { cache: 'no-store' });
        if (!response.ok) throw new Error(`Usage request failed (${response.status})`);
        state.usage = await response.json();
        renderUsage();
      } catch (error) {
        state.usage = null;
        $('#usageCards').replaceChildren(usageEmpty(`Usage is unavailable: ${error.message}`));
        ['#usageChart', '#usageChartLabels', '#usageModelTable', '#usageModels'].forEach(selector => {
          $(selector).replaceChildren();
        });
        $('#usageNote').textContent = '';
      }
    }

    function showUsage(open) {
      setView(open ? 'usage' : null);
    }

    function openSidebar() {
      $('#sidebar').classList.add('open');
      $('#backdrop').hidden = false;
      $('#closeSidebar').hidden = false;
    }

    function closeSidebar() {
      $('#sidebar').classList.remove('open');
      $('#backdrop').hidden = true;
      $('#closeSidebar').hidden = true;
    }

    function openSettings() {
      $('#settingsDrawer').hidden = false;
      $('#closeSettings').focus();
    }

    function closeSettings() {
      $('#settingsDrawer').hidden = true;
      $('#openSettings').focus();
    }

    function openModal(title, content, actions = []) {
      $('#modalTitle').textContent = title;
      $('#modalBody').replaceChildren();
      if (typeof content === 'string') $('#modalBody').innerHTML = content;
      else $('#modalBody').append(content);
      if (actions.length) {
        const row = document.createElement('div');
        row.className = 'modal-actions';
        actions.forEach(action => {
          const button = document.createElement('button');
          button.className = action.primary ? 'button-primary' : 'button-secondary';
          button.textContent = action.label;
          button.addEventListener('click', action.onClick);
          row.append(button);
        });
        $('#modalBody').append(row);
      }
      $('#modalLayer').hidden = false;
      $('#closeModal').focus();
    }

    function closeModal() {
      $('#modalLayer').hidden = true;
    }

    function commandBlock(command) {
      return `<div class="command-block"><button class="icon-button copy-command" data-copy-command aria-label="Copy command">${icons.copy}</button>${escapeHTML(command)}</div>`;
    }

    function openSetupModal() {
      const clone = 'git clone https://github.com/ggml-org/llama.cpp .scratch\\llama.cpp';
      const checkout = 'git -C .scratch\\llama.cpp checkout 115deee8ecfbbacb1ab8a6137b62aac1f2f0724d';
      const build = '.\\.venv\\Scripts\\python.exe scripts\\build_sharded_llama_cpp.py --checkout .scratch\\llama.cpp --build-dir build';
      const modelsRoot = '$env:OLLAMA_MODELS = "$env:USERPROFILE\\.ollama\\models"';
      const inventory = '.\\.venv\\Scripts\\python.exe scripts\\inventory_shards.py --context 4096';
      const generate = '.\\.venv\\Scripts\\python.exe scripts\\generate_runtime_shards.py';
      const pull = 'ollama pull hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL';
      const create = '.\\.venv\\Scripts\\python.exe scripts\\create_ollama_model.py --source hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL --name qwen38-27b-cpu --context 4096 --threads 16 --temperature 0.7 --top-p 0.8 --top-k 20';
      const apply = `${create} --apply`;
      const providerRows = (state.bootstrap?.providers || []).map(provider => `<li><strong>${escapeHTML(provider.display_name)}</strong> · ${provider.configured ? 'key found' : `add <code>${escapeHTML(provider.api_key_env)}</code>`}</li>`).join('');
      const content = `
        <p><strong>Qwen3.8-27B is the CPU-optimized chat default.</strong> LiteResident runs registered models through native llama.cpp layer shards. Ollama supplies source GGUF blobs but is not required for chat after runtime artifacts are generated.</p>
        <p>In a fresh checkout, run these PowerShell commands from the repository root. Building requires Git, CMake, and Visual Studio C++ build tools.</p>
        ${commandBlock(clone)}
        ${commandBlock(checkout)}
        ${commandBlock(build)}
        <p>Set <code>OLLAMA_MODELS</code> to your actual Ollama model root, then inventory the installed sources and generate local runtime shards:</p>
        ${commandBlock(modelsRoot)}
        ${commandBlock(inventory)}
        ${commandBlock(generate)}
        <p>If the Qwen3.8 source is missing, approve the separate 9.95 GB download first. Review the dry-run alias command before applying it:</p>
        ${commandBlock(pull)}
        ${commandBlock(create)}
        ${commandBlock(apply)}
        <p>Runtime GGUF splits stay in the Git-ignored <code>data/runtime_shards</code> directory. If RAM admission refuses a switch, unload the active model and keep other model clients closed. The 2.4T-A95B variant is not supported on this laptop.</p>
        <p><strong>Cloud models are optional.</strong> A key in <code>.env</code> turns one provider on, and LiteResident then lists the models that key can actually reach in the Cloud section of the model menu, so no vendor model names are assumed. Keys are read only from <code>.env</code> or the process environment, are never returned by the API or written to a log, and no request leaves the machine until you pick one of that provider's models.</p>
        <ul class="provider-list">${providerRows}</ul>`;
      openModal('Set up native sharded inference and cloud keys', content, [{ label: 'Close', onClick: closeModal }]);
      $$('[data-copy-command]', $('#modalBody')).forEach(button => {
        button.addEventListener('click', () => {
          const command = button.parentElement.textContent.replace(icons.copy, '').trim();
          copyText(command);
        });
      });
    }

    function openClearChatsModal() {
      openModal('Clear all local chats?', '<p>This removes every conversation saved in this browser. It does not delete local model artifacts or LiteResident logs.</p>', [
        { label: 'Cancel', onClick: closeModal },
        { label: 'Clear chats', primary: true, onClick: () => {
          state.chats = [];
          state.activeId = null;
          saveChats();
          renderChatList();
          renderMessages();
          closeModal();
          toast('Local chats cleared');
        } }
      ]);
    }

    function shardPassRunning(shards) {
      // Warming is a second long pass the operator waits on after the load, and the load request
      // itself is still in flight while it runs, so state.loading must not stop the poll.
      return Boolean(shards?.loading || shards?.warming);
    }

    function scheduleNativeShardRefresh() {
      clearTimeout(state.shardRefreshTimer);
      state.shardRefreshTimer = null;
      const shards = state.bootstrap?.shards;
      if (!shardPassRunning(shards) || (!shards.warming && (state.loading || state.streaming))) return;
      state.shardRefreshTimer = setTimeout(refreshNativeShardStatus, 2000);
    }

    async function refreshNativeShardStatus() {
      try {
        const response = await fetch('/v1/shards/status', { cache: 'no-store' });
        if (!response.ok) throw new Error(`Status request failed (${response.status})`);
        const payload = await response.json();
        const shards = payload.executor || payload;
        if (!state.bootstrap) return;
        state.bootstrap = { ...state.bootstrap, shards };
        updateModelUI();
        if (!shardPassRunning(shards)) {
          await refreshBootstrap();
          return;
        }
      } catch (error) {
        state.bootstrap = null;
        updateModelUI();
        $('#setupBannerText').textContent = `LiteResident API is unavailable: ${error.message}`;
        $('#setupBanner').hidden = false;
      }
      scheduleNativeShardRefresh();
    }

    async function refreshBootstrap() {
      clearTimeout(state.shardRefreshTimer);
      state.shardRefreshTimer = null;
      try {
        const response = await fetch('/v1/ui/bootstrap', { cache: 'no-store' });
        if (!response.ok) throw new Error(`Status request failed (${response.status})`);
        state.bootstrap = await response.json();
        const models = state.bootstrap.models.filter(model => model.available);
        const configured = state.bootstrap.configured_model;
        // A cloud ref is never in the local catalogue, so availability is judged by its key.
        if (!state.model || (!models.some(model => model.id === state.model) && !cloudRefAvailable(state.model))) {
          const abandoned = state.model;
          const fallback = models.find(model => model.id === configured)?.id || models[0]?.id || null;
          if (fallback && fallback !== abandoned) {
            state.model = fallback;
            localStorage.setItem('literesident.model.v2', JSON.stringify(fallback));
            if (abandoned) {
              const name = id => state.bootstrap.models
                .find(model => model.id === id)?.label || (isCloudRef(id) ? cloudLabel(id) : id);
              toast(`${name(abandoned)} needs setup, so ${name(fallback)} will answer instead`);
            }
          }
        }
        if (state.settings.maxTokens == null) state.settings.maxTokens = 512;
        updateModelUI();
        scheduleNativeShardRefresh();
      } catch (error) {
        state.bootstrap = null;
        updateModelUI();
        $('#setupBannerText').textContent = `LiteResident API is unavailable: ${error.message}`;
        $('#setupBanner').hidden = false;
      }
    }

    async function loadModel() {
      if (state.streaming || state.loading) return;
      const selected = state.bootstrap?.models.find(model => model.id === state.model);
      if (!selected?.available) {
        openSetupModal();
        return;
      }
      if (selected.loaded) {
        toast(`${selected.label} is already loaded on CPU`);
        return;
      }
      state.loading = true;
      updateModelUI();
      $('#prompt').disabled = true;
      $('#sendButton').disabled = true;
      $('#ramLabel').textContent = `Loading ${selected.label} on CPU…`;
      try {
        const response = await fetch('/v1/models/load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: selected.id })
        });
        const body = await response.json();
        if (!response.ok) throw new Error(body.error?.message || 'Could not load the CPU model');
        toast(`${body.model} loaded on CPU · ${body.num_thread} threads`);
        await refreshBootstrap();
      } catch (error) {
        toast(error.message);
      } finally {
        state.loading = false;
        $('#prompt').disabled = state.streaming;
        $('#sendButton').disabled = state.streaming;
        updateModelUI();
      }
    }

    async function freeRam() {
      if (state.streaming || state.loading) {
        toast('Wait for the current model operation to finish');
        return;
      }
      const buttons = [$('#freeRam'), $('#drawerFreeRam')];
      buttons.forEach(button => { button.disabled = true; });
      try {
        const response = await fetch('/v1/models/unload', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({})
        });
        const body = await response.json();
        if (!response.ok) throw new Error(body.error?.message || 'Could not unload models');
        toast(body.unloaded?.length ? `Unloaded ${body.unloaded.length} model${body.unloaded.length === 1 ? '' : 's'}` : 'No models were loaded');
        await refreshBootstrap();
      } catch (error) {
        toast(error.message);
      } finally {
        buttons.forEach(button => { button.disabled = false; });
      }
    }

    function applyTheme(theme) {
      document.documentElement.dataset.theme = theme;
      localStorage.setItem(themeKey, theme);
      $('#themeToggle').setAttribute('aria-label', theme === 'dark' ? 'Use light theme' : 'Use dark theme');
    }

    function bindSettings() {
      const update = () => {
        state.settings.temperature = Number($('#temperature').value);
        state.settings.maxTokens = Number($('#maxTokens').value);
        state.settings.thinking = $('#thinking').checked;
        $('#temperatureValue').textContent = state.settings.temperature.toFixed(2).replace(/0$/, '');
        $('#maxTokensValue').textContent = state.settings.maxTokens;
        saveSettings();
      };
      ['temperature', 'maxTokens', 'thinking'].forEach(id => $(`#${id}`).addEventListener('input', update));
      const saved = loadJSON(settingsKey, state.settings);
      state.settings = { ...state.settings, ...saved };
      $('#temperature').value = state.settings.temperature;
      $('#maxTokens').value = state.settings.maxTokens;
      $('#thinking').checked = state.settings.thinking;
      update();
    }

    function formatBytes(value) {
      const bytes = Number(value) || 0;
      if (bytes < 1024) return `${bytes} B`;
      if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      return `${(bytes / 1048576).toFixed(1)} MB`;
    }

    function knowledgeBaseName(id) {
      return state.knowledge?.knowledge_bases?.find(item => item.id === id)?.name || id;
    }

    async function readError(response, fallback) {
      let detail = `${fallback} (${response.status})`;
      try {
        const body = await response.json();
        detail = body.error?.message || body.detail || detail;
      } catch {}
      return new Error(detail);
    }

    function renderAttachmentTray() {
      const tray = $('#attachmentTray');
      if (!tray) return;
      tray.replaceChildren();
      tray.hidden = !state.pending.length;
      state.pending.forEach(item => {
        const chip = document.createElement('div');
        chip.className = `attachment-chip${item.uploading ? ' busy' : ''}`;
        chip.title = item.name;
        const icon = document.createElement('span');
        icon.innerHTML = icons.file;
        const name = document.createElement('span');
        name.className = 'chip-name';
        name.textContent = item.uploading ? `Uploading ${item.name}…` : item.name;
        const size = document.createElement('span');
        size.className = 'chip-size';
        size.textContent = item.uploading ? '' : formatBytes(item.size_bytes);
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'chip-remove';
        remove.setAttribute('aria-label', `Remove ${item.name}`);
        remove.innerHTML = icons.close;
        remove.addEventListener('click', () => removePendingAttachment(item.id));
        chip.append(icon, name, size, remove);
        tray.append(chip);
      });
    }

    function removePendingAttachment(id) {
      const item = state.pending.find(entry => entry.id === id);
      state.pending = state.pending.filter(entry => entry.id !== id);
      renderAttachmentTray();
      if (item && !item.uploading && id) {
        fetch(`/v1/attachments/${id}`, { method: 'DELETE' }).catch(() => {});
      }
    }

    async function uploadAttachmentFiles(fileList) {
      const files = [...fileList];
      $('#fileInput').value = '';
      if (!files.length || state.streaming) return;
      const limit = state.knowledge?.limits?.max_attachments_per_request || 5;
      if (state.pending.filter(item => !item.uploading).length + files.length > limit) {
        toast(`Attach at most ${limit} files per message`);
        return;
      }
      for (const file of files) {
        const localId = makeId();
        state.pending.push({ id: localId, name: file.name, size_bytes: file.size, uploading: true });
        renderAttachmentTray();
        const form = new FormData();
        form.append('file', file, file.name);
        try {
          const response = await fetch('/v1/attachments', { method: 'POST', body: form });
          if (!response.ok) throw await readError(response, `Could not read ${file.name}`);
          const entry = await response.json();
          const index = state.pending.findIndex(item => item.id === localId);
          if (index < 0) {
            fetch(`/v1/attachments/${entry.id}`, { method: 'DELETE' }).catch(() => {});
            continue;
          }
          state.pending[index] = { ...entry, uploading: false };
        } catch (error) {
          state.pending = state.pending.filter(item => item.id !== localId);
          toast(error.message);
        }
        renderAttachmentTray();
      }
    }

    function renderKbChip() {
      const button = $('#kbButton');
      if (!button) return;
      const label = $('#kbButtonLabel');
      const active = Boolean(state.pendingKb);
      button.classList.toggle('active', active);
      label.textContent = active ? knowledgeBaseName(state.pendingKb) : 'No knowledge base';
      button.title = active ? 'Answer from the selected knowledge base · click to change' : 'Answer from a knowledge base';
    }

    function closeKbMenu() {
      $('#kbMenu').hidden = true;
      $('#kbButton').setAttribute('aria-expanded', 'false');
    }

    function clampMenu(menu, wrap) {
      const viewport = document.documentElement.clientWidth;
      const width = Math.min(360, viewport - 24);
      const wrapBox = wrap.getBoundingClientRect();
      const left = Math.max(12, Math.min(wrapBox.left, viewport - width - 12));
      menu.style.width = `${width}px`;
      menu.style.left = `${Math.round(left - wrapBox.left)}px`;
    }

    function placeKbMenu() {
      const menu = $('#kbMenu');
      const wrap = menu.closest('.kb-wrap');
      if (!wrap) return;
      clampMenu(menu, wrap);
    }

    function renderKbMenu() {
      const menu = $('#kbMenu');
      if (!menu) return;
      menu.replaceChildren();
      const title = document.createElement('div');
      title.className = 'menu-title';
      title.textContent = 'Knowledge bases';
      menu.append(title);
      const bases = state.knowledge?.knowledge_bases || [];
      const none = document.createElement('button');
      none.className = `kb-option${!state.pendingKb ? ' selected' : ''}`;
      none.type = 'button';
      none.innerHTML = '<strong>None</strong><small>Answer from the model alone</small>';
      none.addEventListener('click', () => { selectKnowledgeBase(null); closeKbMenu(); });
      menu.append(none);
      bases.forEach(base => {
        const option = document.createElement('button');
        option.className = `kb-option${base.id === state.pendingKb ? ' selected' : ''}`;
        option.type = 'button';
        option.setAttribute('role', 'menuitem');
        const name = document.createElement('strong');
        name.textContent = base.name;
        const summary = base.source_count ? `${base.source_count} sources` : 'empty';
        const count = document.createElement('span');
        count.className = 'option-state';
        count.textContent = summary;
        const detail = document.createElement('small');
        detail.textContent = base.description || `${base.chunk_count} chunks · ${formatBytes(base.total_bytes)}`;
        option.append(name, count, detail);
        option.addEventListener('click', () => { selectKnowledgeBase(base.id); closeKbMenu(); });
        menu.append(option);
      });
      const manage = document.createElement('button');
      manage.className = 'kb-option';
      manage.type = 'button';
      manage.innerHTML = '<strong>Manage knowledge bases</strong><small>Add files and links</small>';
      manage.addEventListener('click', () => { closeKbMenu(); showKnowledge(true); });
      menu.append(manage);
    }

    function selectKnowledgeBase(id) {
      state.pendingKb = id;
      const chat = activeChat();
      if (chat) {
        chat.knowledgeBaseId = id;
        saveChats();
      }
      renderKbChip();
      if (!$('#knowledgeView').hidden) renderKnowledgeView();
    }

    async function loadKnowledgeBases() {
      try {
        const response = await fetch('/v1/knowledge/bases', { cache: 'no-store' });
        if (!response.ok) throw await readError(response, 'Knowledge request failed');
        state.knowledge = await response.json();
        if (state.pendingKb && !state.knowledge.knowledge_bases.some(item => item.id === state.pendingKb)) {
          state.pendingKb = null;
        }
      } catch (error) {
        state.knowledge = null;
        toast(error.message);
      }
      renderKbChip();
      renderKbMenu();
      renderKnowledgeView();
    }

    function kbSourceRow(base, source) {
      const row = document.createElement('div');
      row.className = 'source-row';
      const icon = document.createElement('span');
      icon.innerHTML = source.kind === 'link' ? icons.link : icons.file;
      const main = document.createElement('div');
      main.className = 'source-main';
      const name = document.createElement('span');
      name.className = 'source-name';
      name.textContent = source.name;
      name.title = source.origin || source.name;
      const meta = document.createElement('span');
      meta.className = 'source-meta';
      meta.textContent = `${source.format} · ${formatBytes(source.size_bytes)} · ${source.chunk_count} chunks · ${source.text_characters.toLocaleString()} characters`;
      main.append(name, meta);
      row.append(icon, main);
      if (source.kind === 'link' && /^https?:\/\//.test(source.origin || '')) {
        const open = document.createElement('a');
        open.className = 'citation';
        open.href = source.origin;
        open.target = '_blank';
        open.rel = 'noopener noreferrer';
        open.textContent = 'Open';
        row.append(open);
      }
      const remove = document.createElement('button');
      remove.className = 'icon-button';
      remove.type = 'button';
      remove.title = 'Remove source';
      remove.setAttribute('aria-label', `Remove ${source.name}`);
      remove.innerHTML = icons.trash;
      remove.addEventListener('click', () => deleteKbSource(base.id, source.id, source.name));
      row.append(remove);
      return row;
    }

    function kbDetail(base) {
      const host = $('#kbDetailHost');
      host.replaceChildren();
      const panel = document.createElement('section');
      panel.className = 'usage-panel';
      panel.style.marginBottom = '18px';
      const head = document.createElement('div');
      head.className = 'kb-detail-head';
      const heading = document.createElement('div');
      const title = document.createElement('h2');
      title.textContent = base.name;
      const description = document.createElement('p');
      description.textContent = base.description || 'No description.';
      heading.append(title, description);
      const actions = document.createElement('div');
      actions.className = 'usage-actions';
      const use = document.createElement('button');
      use.className = 'button-secondary';
      use.type = 'button';
      use.textContent = state.pendingKb === base.id ? 'In use · stop using' : 'Use in this chat';
      use.addEventListener('click', () => {
        selectKnowledgeBase(state.pendingKb === base.id ? null : base.id);
        toast(state.pendingKb === base.id ? `Using ${base.name}` : 'Knowledge base detached');
        kbDetail(base);
      });
      const back = document.createElement('button');
      back.className = 'button-secondary';
      back.type = 'button';
      back.textContent = 'All libraries';
      back.addEventListener('click', () => { state.openKb = null; renderKnowledgeView(); });
      actions.append(use, back);
      head.append(heading, actions);
      panel.append(head);

      const form = document.createElement('form');
      form.className = 'kb-form';
      form.style.marginBottom = '12px';
      const fileRow = document.createElement('div');
      fileRow.className = 'kb-form-row';
      const fileInput = document.createElement('input');
      fileInput.type = 'file';
      fileInput.multiple = true;
      fileInput.accept = '.txt,.md,.markdown,.csv,.tsv,.json,.jsonl,.html,.htm,.pdf,.docx,.odt';
      fileInput.setAttribute('aria-label', 'Add files to this knowledge base');
      fileInput.addEventListener('change', () => addKbFiles(base.id, fileInput.files, fileInput));
      const linkInput = document.createElement('input');
      linkInput.type = 'url';
      linkInput.placeholder = 'https://public-link.com/article';
      linkInput.setAttribute('aria-label', 'Add a public link');
      const linkButton = document.createElement('button');
      linkButton.className = 'button-secondary';
      linkButton.type = 'button';
      linkButton.textContent = 'Add link';
      linkButton.addEventListener('click', () => addKbLink(base.id, linkInput.value, linkButton));
      fileRow.append(fileInput, linkInput, linkButton);
      form.append(fileRow);
      panel.append(form);

      const list = document.createElement('div');
      list.className = 'usage-table-wrap';
      if (!base.sources.length) {
        list.append(usageEmpty('No sources yet. Add a file or a public link.'));
      } else {
        base.sources.forEach(source => list.append(kbSourceRow(base, source)));
      }
      panel.append(list);
      host.append(panel);
    }

    function renderKnowledgeView() {
      if (!$('#knowledgeView') || $('#knowledgeView').hidden) return;
      const list = $('#kbList');
      const count = $('#kbCount');
      const bases = state.knowledge?.knowledge_bases || [];
      count.textContent = `· ${bases.length}`;
      list.replaceChildren();
      const selected = bases.find(item => item.id === state.openKb);
      if (selected) kbDetail(selected);
      else $('#kbDetailHost').replaceChildren();
      if (!bases.length) {
        list.append(usageEmpty('No knowledge bases yet. Create one to start ingesting files and links.'));
        return;
      }
      bases.forEach(base => {
        const card = document.createElement('div');
        card.className = 'kb-card';
        const head = document.createElement('div');
        head.className = 'kb-card-head';
        const copy = document.createElement('div');
        const title = document.createElement('h3');
        title.textContent = base.name;
        const description = document.createElement('p');
        description.textContent = base.description || 'No description.';
        const meta = document.createElement('span');
        meta.className = 'kb-card-meta';
        meta.textContent = `${base.source_count} sources · ${base.chunk_count} chunks · ${formatBytes(base.total_bytes)}`;
        copy.append(title, description, meta);
        const badge = document.createElement('span');
        badge.className = base.id === state.pendingKb ? 'usage-status loaded' : 'usage-status';
        badge.textContent = base.id === state.pendingKb ? 'In use' : 'Available';
        head.append(copy, badge);
        const actions = document.createElement('div');
        actions.className = 'kb-card-actions';
        const open = document.createElement('button');
        open.className = 'button-secondary';
        open.type = 'button';
        open.textContent = 'Manage sources';
        open.addEventListener('click', () => loadKbDetail(base.id));
        const use = document.createElement('button');
        use.className = 'button-secondary';
        use.type = 'button';
        const detach = base.id === state.pendingKb;
        use.textContent = detach ? 'Stop using' : 'Use in this chat';
        use.addEventListener('click', () => {
          selectKnowledgeBase(detach ? null : base.id);
          toast(detach ? 'Knowledge base detached' : `Using ${base.name}`);
        });
        const remove = document.createElement('button');
        remove.className = 'button-secondary';
        remove.type = 'button';
        remove.textContent = 'Delete';
        remove.addEventListener('click', () => confirmDeleteKb(base));
        actions.append(open, use, remove);
        card.append(head, actions);
        list.append(card);
      });
    }

    async function loadKbDetail(id) {
      state.kbLoading = true;
      renderKnowledgeView();
      try {
        const response = await fetch(`/v1/knowledge/bases/${id}`, { cache: 'no-store' });
        if (!response.ok) throw await readError(response, 'Could not load this knowledge base');
        const detail = await response.json();
        state.knowledge = {
          ...(state.knowledge || { knowledge_bases: [] }),
          knowledge_bases: (state.knowledge?.knowledge_bases || []).map(item => item.id === id ? detail : item)
        };
        state.openKb = id;
      } catch (error) {
        toast(error.message);
      } finally {
        state.kbLoading = false;
        renderKnowledgeView();
      }
    }

    async function addKbFiles(id, fileList, input) {
      const files = [...fileList];
      if (!files.length) return;
      for (const file of files) {
        const form = new FormData();
        form.append('file', file, file.name);
        try {
          const response = await fetch(`/v1/knowledge/bases/${id}/files`, { method: 'POST', body: form });
          if (!response.ok) throw await readError(response, `Could not add ${file.name}`);
          toast(`Added ${file.name}`);
        } catch (error) {
          toast(error.message);
        }
      }
      input.value = '';
      await loadKbDetail(id);
    }

    async function addKbLink(id, url, button) {
      if (!url.trim()) {
        toast('Paste a public web link first');
        return;
      }
      button.disabled = true;
      try {
        const response = await fetch(`/v1/knowledge/bases/${id}/links`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url: url.trim() })
        });
        if (!response.ok) throw await readError(response, 'Could not read that link');
        toast('Link added to the knowledge base');
        await loadKbDetail(id);
      } catch (error) {
        toast(error.message);
      } finally {
        button.disabled = false;
      }
    }

    async function deleteKbSource(id, sourceId, name) {
      try {
        const response = await fetch(`/v1/knowledge/bases/${id}/sources/${sourceId}`, { method: 'DELETE' });
        if (!response.ok) throw await readError(response, `Could not remove ${name}`);
        toast(`Removed ${name}`);
        await loadKbDetail(id);
      } catch (error) {
        toast(error.message);
      }
    }

    function confirmDeleteKb(base) {
      openModal(`Delete ${base.name}?`, `<p>This removes the knowledge base and its ${base.source_count} stored sources from this machine. Chats keep their past answers.</p>`, [
        { label: 'Cancel', onClick: closeModal },
        { label: 'Delete knowledge base', primary: true, onClick: async () => {
          closeModal();
          try {
            const response = await fetch(`/v1/knowledge/bases/${base.id}`, { method: 'DELETE' });
            if (!response.ok) throw await readError(response, 'Could not delete the knowledge base');
            if (state.pendingKb === base.id) selectKnowledgeBase(null);
            state.openKb = null;
            toast(`Deleted ${base.name}`);
            await loadKnowledgeBases();
          } catch (error) {
            toast(error.message);
          }
        } }
      ]);
    }

    function showKnowledge(open) {
      setView(open ? 'knowledge' : null);
    }

    const GUIDE_URL = '/connect-a-model.md';
    const GUIDE_TYPES = [
      { section: 1, name: 'GGUF file on this machine', backend: 'llama_cpp_sharded' },
      { section: 2, name: 'Ollama', backend: 'ollama' },
      { section: 3, name: 'llama.cpp server', backend: 'llama_cpp' },
      { section: 4, name: 'OpenAI-compatible vendor', kind: ['openai_compat'] },
      { section: 5, name: 'Anthropic / Gemini format', kind: ['anthropic', 'gemini'] },
      { section: 6, name: 'A server you host', own_server: true },
      { section: 7, name: 'A protocol you write', any_model: true }
    ];

    function hostOf(url) {
      const authority = String(url || '').split('//')[1]?.split('/')[0] || '';
      return authority.split(']')[0].replace(/^\[/, '').split(':')[0].toLowerCase();
    }

    function guideWired(entry) {
      const models = state.bootstrap?.models || [];
      const providers = state.bootstrap?.providers || [];
      if (entry.backend) return models.some(model => model.backend === entry.backend && model.available);
      if (entry.any_model) return models.length > 0;
      if (entry.own_server) {
        return providers.some(provider => provider.configured &&
          ['127.0.0.1', 'localhost', '::1'].includes(hostOf(provider.base_url)));
      }
      return providers.some(provider => provider.configured && entry.kind.includes(provider.kind));
    }

    function renderGuideJump() {
      const host = $('#guideJump');
      if (!host) return;
      host.replaceChildren(...GUIDE_TYPES.map(entry => {
        const button = document.createElement('button');
        button.type = 'button';
        const badge = document.createElement('b');
        badge.textContent = guideWired(entry) ? 'CONNECTED' : 'ADD IT';
        const label = document.createElement('span');
        label.textContent = entry.name;
        button.append(badge, label);
        button.addEventListener('click', () => {
          const heading = document.getElementById(`guide-section-${entry.section}`);
          if (!heading) return;
          heading.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
        return button;
      }));
    }

    function addGuideCopyButtons(root) {
      $$('pre', root).forEach(block => {
        if (block.querySelector('.code-copy')) return;
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'code-copy';
        button.innerHTML = icons.copy;
        const label = document.createElement('span');
        label.textContent = 'Copy';
        button.append(label);
        button.addEventListener('click', async () => {
          try {
            await copyText(block.querySelector('code')?.innerText ?? block.innerText);
            button.classList.add('done');
            label.textContent = 'Copied';
            setTimeout(() => { button.classList.remove('done'); label.textContent = 'Copy'; }, 1600);
          } catch (error) {
            toast(error.message);
          }
        });
        block.append(button);
      });
    }

    function renderGuide() {
      const body = $('#guideBody');
      if (!state.guide) {
        body.innerHTML = `<p>${escapeHTML(state.guideError || 'The guide has not loaded yet.')}</p>`;
        $('#guideJump').replaceChildren();
        return;
      }
      body.innerHTML = renderMarkdown(state.guide);
      $$('h2', body).forEach(heading => {
        const number = Number((heading.textContent.match(/^(\d+)\./) || [])[1]);
        if (number) heading.id = `guide-section-${number}`;
      });
      addGuideCopyButtons(body);
      renderGuideJump();
      hydrateIcons(body);
      $('#guideNote').textContent = `${state.guide.length.toLocaleString()} characters served from ${GUIDE_URL} · rendered without inline scripts`;
    }

    async function loadGuide(force) {
      if (state.guide && !force) {
        renderGuide();
        return;
      }
      state.guideLoading = true;
      $('#guideBody').innerHTML = '<p>Loading the guide from this machine…</p>';
      try {
        const response = await fetch(GUIDE_URL, { cache: 'no-store' });
        if (!response.ok) throw new Error(`Could not read ${GUIDE_URL} (${response.status})`);
        state.guide = await response.text();
        state.guideError = null;
      } catch (error) {
        state.guide = null;
        state.guideError = error.message;
      } finally {
        state.guideLoading = false;
      }
      renderGuide();
    }

    function setView(name) {
      state.usageOpen = name === 'usage';
      state.knowledgeOpen = name === 'knowledge';
      state.connectOpen = name === 'connect';
      const overlay = name !== null;
      $('#content').hidden = overlay;
      $('#composerArea').hidden = overlay;
      $('#usageView').hidden = !state.usageOpen;
      $('#knowledgeView').hidden = !state.knowledgeOpen;
      $('#connectView').hidden = !state.connectOpen;
      $('#openUsage').classList.toggle('active', state.usageOpen);
      $('#openKnowledge').classList.toggle('active', state.knowledgeOpen);
      $('#openConnect').classList.toggle('active', state.connectOpen);
      history.replaceState(null, '', name ? `#${name}` : location.pathname + location.search);
      closeSidebar();
      if (name === 'usage') loadUsage();
      if (name === 'knowledge') loadKnowledgeBases();
      if (name === 'connect') {
        loadGuide(false);
        renderConnectedList();
      }
    }

    function showConnect(open) {
      setView(open ? 'connect' : null);
    }

    function connectStatus(message, kind) {
      const element = $('#connectExternalStatus');
      element.textContent = message || '';
      element.dataset.kind = kind || '';
    }

    function externalProviders() {
      return (state.bootstrap?.providers || []).filter(provider => provider.external);
    }

    function renderConnectedList() {
      const list = $('#connectedList');
      if (!list) return;
      const vendors = externalProviders();
      if (!vendors.length) {
        const empty = document.createElement('p');
        empty.className = 'connected-empty';
        empty.textContent = 'Nothing connected yet. Vendors added here survive a restart; their keys do not.';
        list.replaceChildren(empty);
        return;
      }
      list.replaceChildren(...vendors.map(provider => {
        const row = document.createElement('div');
        row.className = 'connected-row';
        const heading = document.createElement('strong');
        heading.textContent = provider.display_name;
        const tag = document.createElement('code');
        tag.textContent = `@${provider.name}`;
        const meta = document.createElement('small');
        const ids = (provider.model_ids || []).length;
        meta.textContent = `${provider.kind} · ${provider.base_url} · ${ids} model${ids === 1 ? '' : 's'}`
          + ` · ${provider.configured ? 'key held now' : `add ${provider.api_key_env} to .env`}`;
        const actions = document.createElement('div');
        actions.className = 'connected-actions';
        const test = document.createElement('button');
        test.className = 'button-secondary';
        test.type = 'button';
        test.textContent = 'Test';
        test.addEventListener('click', () => testVendor(provider.name, test));
        const use = document.createElement('button');
        use.className = 'button-secondary';
        use.type = 'button';
        use.textContent = 'Use first model';
        use.disabled = !provider.configured || !(provider.model_ids || []).length;
        use.addEventListener('click', () => {
          const ref = `@${provider.name}:${provider.model_ids[0]}`;
          selectModel(ref, `${provider.model_ids[0]} · ${provider.display_name}`);
          showConnect(false);
        });
        const remove = document.createElement('button');
        remove.className = 'text-button';
        remove.type = 'button';
        remove.textContent = 'Remove';
        remove.addEventListener('click', () => removeVendor(provider.name, remove));
        actions.append(test, use, remove);
        row.append(heading, tag, meta, actions);
        return row;
      }));
    }

    async function testVendor(name, button) {
      if (button) button.disabled = true;
      connectStatus(`Asking ${name} for its model list…`, 'pending');
      try {
        const response = await fetch(`/v1/providers/${encodeURIComponent(name)}/models?refresh=true`);
        if (!response.ok) throw await readError(response, `${name} did not answer`);
        const body = await response.json();
        connectStatus(`${name} answered with ${body.models.length} model${body.models.length === 1 ? '' : 's'}.`, 'ok');
      } catch (error) {
        connectStatus(`${name}: ${error.message}`, 'bad');
      } finally {
        if (button) button.disabled = false;
      }
    }

    async function removeVendor(name, button) {
      button.disabled = true;
      try {
        const response = await fetch(`/v1/providers/external/${encodeURIComponent(name)}`, { method: 'DELETE' });
        if (!response.ok) throw await readError(response, `Could not remove ${name}`);
        connectStatus(`${name} removed, and its key is forgotten.`, 'ok');
        toast(`Removed ${name}`);
        await refreshBootstrap();
        renderConnectedList();
      } catch (error) {
        toast(error.message);
      } finally {
        button.disabled = false;
      }
    }

    async function connectExternalProvider() {
      const displayName = $('#extDisplayName').value.trim();
      const baseUrl = $('#extBaseUrl').value.trim();
      const modelIds = $('#extModelIds').value.split(/[\n,]+/).map(line => line.trim()).filter(Boolean);
      if (!displayName || !baseUrl) {
        connectStatus('A display name and a base URL are both needed.', 'bad');
        return;
      }
      if (!modelIds.length) {
        connectStatus('List at least one model id this key can reach.', 'bad');
        return;
      }
      const body = {
        display_name: displayName,
        base_url: baseUrl,
        model_ids: modelIds,
        kind: $('#extKind').value,
        name: $('#extName').value.trim(),
        api_key: $('#extApiKey').value,
        api_key_env: $('#extApiKeyEnv').value.trim()
      };
      const button = $('#connectExternalButton');
      button.disabled = true;
      connectStatus('Connecting…', 'pending');
      try {
        const response = await fetch('/v1/providers/external', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        if (!response.ok) throw await readError(response, 'Could not connect that vendor');
        const result = await response.json();
        // Wipe the pasted key from the DOM the moment the server holds it.
        $('#extApiKey').value = '';
        const vendor = result.provider.name;
        connectStatus(
          `Added @${vendor} with ${result.models.length} model${result.models.length === 1 ? '' : 's'} in the picker.`
          + (result.key_held ? '' : ` Add ${result.provider.api_key_env} to .env, or paste the key, to send to it.`),
          result.key_held ? 'ok' : 'pending'
        );
        $('#extDisplayName').value = '';
        $('#extModelIds').value = '';
        await refreshBootstrap();
        renderConnectedList();
        if (result.key_held && result.models.length) await testVendor(vendor, button);
        toast(`@${vendor} is in the model list`);
      } catch (error) {
        connectStatus(error.message, 'bad');
      } finally {
        button.disabled = false;
      }
    }

    async function createKnowledgeBase(event) {
      event?.preventDefault();
      const name = $('#kbName').value.trim();
      if (!name) {
        toast('Give the knowledge base a name');
        return;
      }
      const button = $('#kbCreateButton');
      button.disabled = true;
      try {
        const response = await fetch('/v1/knowledge/bases', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, description: $('#kbDescription').value.trim() })
        });
        if (!response.ok) throw await readError(response, 'Could not create the knowledge base');
        const base = await response.json();
        $('#kbName').value = '';
        $('#kbDescription').value = '';
        toast(`Created ${base.name}`);
        await loadKnowledgeBases();
        await loadKbDetail(base.id);
      } catch (error) {
        toast(error.message);
      } finally {
        button.disabled = false;
      }
    }

    function citationRow(message) {
      const sources = message.sources || [];
      if (!sources.length) return null;
      const row = document.createElement('div');
      row.className = 'citations';
      sources.forEach(source => {
        const anchor = document.createElement(source.kind === 'link' && /^https?:\/\//.test(source.origin || '') ? 'a' : 'span');
        anchor.className = 'citation';
        if (anchor.tagName === 'A') {
          anchor.href = source.origin;
          anchor.target = '_blank';
          anchor.rel = 'noopener noreferrer';
        }
        anchor.title = source.origin || source.name;
        const marker = document.createElement('b');
        marker.textContent = source.marker || `[${source.citation}]`;
        const name = document.createElement('span');
        name.textContent = source.name;
        anchor.append(marker, name);
        row.append(anchor);
      });
      return row;
    }

    function attachmentRow(message) {
      const attachments = message.attachments || [];
      const names = attachments.length
        ? attachments
        : (message.attachment_ids || []).map(id => ({ id, name: id }));
      if (!names.length && !message.knowledgeBaseName) return null;
      const row = document.createElement('div');
      row.className = 'citations';
      names.forEach(item => {
        const chip = document.createElement('span');
        chip.className = 'citation';
        chip.title = `Attached file: ${item.name}`;
        const label = document.createElement('b');
        label.textContent = 'FILE';
        const name = document.createElement('span');
        name.textContent = item.name;
        chip.append(label, name);
        row.append(chip);
      });
      if (message.knowledgeBaseName) {
        const chip = document.createElement('span');
        chip.className = 'citation';
        chip.title = `Answered from the ${message.knowledgeBaseName} knowledge base`;
        const label = document.createElement('b');
        label.textContent = 'KB';
        const name = document.createElement('span');
        name.textContent = message.knowledgeBaseName;
        chip.append(label, name);
        row.append(chip);
      }
      return row;
    }

    function bindEvents() {
      hydrateIcons();
      $('#composer').addEventListener('submit', event => { event.preventDefault(); state.streaming ? stopGeneration() : submitPrompt(); });
      $('#sendButton').addEventListener('click', event => {
        if (state.streaming) {
          event.preventDefault();
          stopGeneration();
        }
      });
      $('#prompt').addEventListener('input', resizePrompt);
      $('#prompt').addEventListener('keydown', event => {
        if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
          event.preventDefault();
          if (!state.streaming) submitPrompt();
        }
      });
      $$('.suggestion').forEach(button => button.addEventListener('click', () => {
        $('#prompt').value = button.dataset.prompt;
        resizePrompt();
        $('#prompt').focus();
      }));
      $('#newChat').addEventListener('click', newChat);
      ['#openUsage', '#usageButton'].forEach(selector => $(selector).addEventListener('click', () => showUsage(true)));
      $('#openKnowledge').addEventListener('click', () => showKnowledge(true));
      $('#closeKnowledge').addEventListener('click', () => showKnowledge(false));
      $('#refreshKnowledge').addEventListener('click', loadKnowledgeBases);
      $('#kbCreateForm').addEventListener('submit', createKnowledgeBase);
      $('#openConnect').addEventListener('click', () => showConnect(true));
      $('#welcomeConnect').addEventListener('click', () => showConnect(true));
      $('#closeConnect').addEventListener('click', () => showConnect(false));
      $('#refreshGuide').addEventListener('click', () => loadGuide(true));
      $('#connectExternalButton').addEventListener('click', connectExternalProvider);
      ['#extDisplayName', '#extBaseUrl', '#extName', '#extApiKey', '#extApiKeyEnv'].forEach(selector => {
        $(selector).addEventListener('keydown', event => {
          if (event.key !== 'Enter') return;
          event.preventDefault();
          connectExternalProvider();
        });
      });
      $('#extModelIds').addEventListener('keydown', event => {
        if (event.key !== 'Enter' || !(event.ctrlKey || event.metaKey)) return;
        event.preventDefault();
        connectExternalProvider();
      });
      $('#copyGuide').addEventListener('click', () => {
        if (!state.guide) {
          toast(state.guideError || 'The guide has not loaded yet');
          return;
        }
        copyText(state.guide);
      });
      $('#attachButton').addEventListener('click', () => {
        if (state.streaming || state.loading) return;
        $('#fileInput').click();
      });
      $('#fileInput').addEventListener('change', event => uploadAttachmentFiles(event.target.files));
      $('#kbButton').addEventListener('click', () => {
        const open = $('#kbMenu').hidden;
        if (open) {
          renderKbMenu();
          placeKbMenu();
        }
        $('#kbMenu').hidden = !open;
        $('#kbButton').setAttribute('aria-expanded', String(open));
      });
      $('#composer').addEventListener('dragover', event => {
        event.preventDefault();
        if (!state.streaming) $('#prompt').placeholder = 'Drop files to attach them';
      });
      $('#composer').addEventListener('dragleave', () => { $('#prompt').placeholder = 'Message LiteResident'; });
      $('#composer').addEventListener('drop', event => {
        event.preventDefault();
        $('#prompt').placeholder = 'Message LiteResident';
        if (event.dataTransfer?.files?.length) uploadAttachmentFiles(event.dataTransfer.files);
      });
      $('#closeUsage').addEventListener('click', () => showUsage(false));
      $('#refreshUsage').addEventListener('click', loadUsage);
      $$('.period-tab').forEach(tab => tab.addEventListener('click', () => {
        state.usagePeriod = tab.dataset.period;
        $$('.period-tab').forEach(item => {
          const active = item === tab;
          item.classList.toggle('active', active);
          item.setAttribute('aria-selected', String(active));
        });
        renderUsage();
      }));
      $('#chatSearch').addEventListener('input', event => { state.search = event.target.value; renderChatList(); });
      $('#modelButton').addEventListener('click', () => {
        const menu = $('#modelMenu');
        const open = menu.hidden;
        menu.hidden = !open;
        if (open) {
          const wrap = menu.closest('.model-wrap');
          if (wrap) clampMenu(menu, wrap);
        }
        $('#modelButton').setAttribute('aria-expanded', String(open));
      });
      $('#openSidebar').addEventListener('click', openSidebar);
      $('#closeSidebar').addEventListener('click', closeSidebar);
      $('#backdrop').addEventListener('click', closeSidebar);
      $('#themeToggle').addEventListener('click', () => applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
      $('#openSettings').addEventListener('click', openSettings);
      $('#closeSettings').addEventListener('click', closeSettings);
      $('#openSetup').addEventListener('click', openSetupModal);
      $('#closeModal').addEventListener('click', closeModal);
      $('#modalLayer').addEventListener('click', event => { if (event.target === $('#modalLayer')) closeModal(); });
      $('#clearChats').addEventListener('click', openClearChatsModal);
      $('#loadModel').addEventListener('click', loadModel);
      $('#drawerLoadModel').addEventListener('click', loadModel);
      $('#freeRam').addEventListener('click', freeRam);
      $('#drawerFreeRam').addEventListener('click', freeRam);
      document.addEventListener('keydown', event => {
        if (event.key !== 'Escape') return;
        closeModelMenu();
        closeKbMenu();
        closeSidebar();
        if (state.knowledgeOpen || state.usageOpen || state.connectOpen) setView(null);
        if (!$('#settingsDrawer').hidden) closeSettings();
        if (!$('#modalLayer').hidden) closeModal();
      });
      document.addEventListener('click', event => {
        if (!event.target.closest('.model-wrap')) closeModelMenu();
        if (!event.target.closest('.kb-wrap')) closeKbMenu();
      });
    }

    async function init() {
      const savedChats = loadJSON(storageKey, []);
      state.chats = Array.isArray(savedChats) ? savedChats.filter(chat => chat && Array.isArray(chat.messages)) : [];
      state.activeId = state.chats[0]?.id || null;
      state.pendingKb = activeChat()?.knowledgeBaseId || null;
      // v2 drops the old qwen3.5 default selection while preserving chats and settings.
      state.model = loadJSON('literesident.model.v2', null);
      applyTheme(loadJSON(themeKey, window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
      bindSettings();
      bindEvents();
      renderChatList();
      renderMessages();
      renderAttachmentTray();
      renderKbChip();
      await Promise.all([refreshBootstrap(), loadKnowledgeBases()]);
      if (location.hash === '#usage') showUsage(true);
      if (location.hash === '#knowledge') showKnowledge(true);
      if (location.hash === '#connect') showConnect(true);
    }

    init();
