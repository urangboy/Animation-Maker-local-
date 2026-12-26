import { StudioViewportManager } from '/viewport.js';

const $ = (id) => document.getElementById(id);

const state = {
  character: null,
  generationId: null,
  variations: [],
  selectedTake: 0,
  viewMode: 'grid',
  rawFrameCount: 80,
  isGenerating: false,
  downloadPollTimer: null,
};

let viewport = null;
let processDebounceTimer = null;

function showToast(message, level = 'info', autoHideMs = 6000) {
  const bar = $('toast-bar');
  const msg = $('toast-message');
  bar.className = `toast-bar ${level}`;
  msg.textContent = message;
  bar.classList.remove('hidden');
  if (autoHideMs > 0) {
    clearTimeout(bar._hideTimer);
    bar._hideTimer = setTimeout(() => bar.classList.add('hidden'), autoHideMs);
  }
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }
  if (!resp.ok) {
    const errMsg = (data && (data.detail || data.message)) || `Request failed (${resp.status})`;
    throw new Error(errMsg);
  }
  return data;
}

function getFixingSettings() {
  return {
    loop: $('fix-loop').checked,
    in_place: $('fix-inplace').checked,
    foot_grounding: $('fix-grounding').checked,
    trim_start: Number($('fix-trim-start').value) || 0,
    trim_end: Number($('fix-trim-end').value) || state.rawFrameCount,
    smooth: (Number($('fix-smooth').value) || 0) / 100.0,
  };
}

function updateClipNamePreview() {
  const base = ($('clip-name-input').value || 'animation').trim() || 'animation';
  const loopOn = $('fix-loop').checked;
  const finalName = loopOn && !base.endsWith('_loop') ? `${base}_loop` : base;
  $('clip-name-preview').innerHTML = `Godot clip name: <code>${finalName}</code>`;
}

function updateTrimSlidersBounds(rawFrameCount) {
  state.rawFrameCount = Math.max(8, rawFrameCount || 80);
  const startSlider = $('fix-trim-start');
  const endSlider = $('fix-trim-end');
  startSlider.max = String(Math.max(0, state.rawFrameCount - 4));
  endSlider.max = String(state.rawFrameCount);
  startSlider.value = '0';
  endSlider.value = String(state.rawFrameCount);
  $('fix-trim-val').textContent = `0 — ${state.rawFrameCount}`;
}

function updateSelectionUI(idx) {
  state.selectedTake = idx;
  $('selected-take-label').textContent = `Take ${idx + 1}`;
  document.querySelectorAll('.vp-card').forEach((card) => {
    card.classList.toggle('selected', Number(card.dataset.take) === idx);
  });
  document.querySelectorAll('.take-switch').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.dataset.take) === idx);
  });
  if (viewport) {
    viewport.setSelectedTake(idx);
  }
}

function setViewMode(mode) {
  state.viewMode = mode === 'single' ? 'single' : 'grid';
  $('grid-4up').classList.toggle('hidden', state.viewMode === 'single');
  $('single-stage').classList.toggle('hidden', state.viewMode !== 'single');
  $('tab-view-grid').classList.toggle('active', state.viewMode === 'grid');
  $('tab-view-single').classList.toggle('active', state.viewMode === 'single');
  if (viewport) {
    viewport.setViewMode(state.viewMode);
  }
}

function renderBoneMappingPanel(char) {
  const rowsEl = $('bone-mapping-rows');
  rowsEl.innerHTML = '';
  if (!char || !char.has_skeleton || !char.target_bones || !char.target_bones.length) {
    $('bone-map-summary').classList.add('hidden');
    $('bone-mapping-panel').classList.add('hidden');
    return;
  }

  $('bone-map-summary').classList.remove('hidden');
  const missing = char.unmapped_essential || [];
  const totalSlots = char.essential_slots || [];
  const mappedCount = totalSlots.length - missing.length;
  $('bone-map-text').textContent =
    missing.length === 0
      ? `All ${totalSlots.length} main bones matched automatically.`
      : `${mappedCount}/${totalSlots.length} bones matched — pick ${missing.length} below.`;

  // Show bone mapping panel automatically if essential bones couldn't be auto-detected
  if (missing.length > 0) {
    $('bone-mapping-panel').classList.remove('hidden');
  }

  const allSlots = char.all_slots || Object.keys(char.slot_labels || {});
  const labels = char.slot_labels || {};
  const mapping = char.mapping || {};
  const targetBones = char.target_bones || [];

  for (const slot of allSlots) {
    const row = document.createElement('div');
    const isMissing = missing.includes(slot);
    row.className = `bone-map-item${isMissing ? ' missing' : ''}`;

    const lbl = document.createElement('label');
    lbl.textContent = labels[slot] || slot;

    const sel = document.createElement('select');
    sel.dataset.slot = slot;
    const emptyOpt = document.createElement('option');
    emptyOpt.value = '';
    emptyOpt.textContent = '-- Not Mapped --';
    sel.appendChild(emptyOpt);

    for (const bName of targetBones) {
      const opt = document.createElement('option');
      opt.value = bName;
      opt.textContent = bName;
      if (mapping[slot] === bName) {
        opt.selected = true;
      }
      sel.appendChild(opt);
    }

    row.appendChild(lbl);
    row.appendChild(sel);
    rowsEl.appendChild(row);
  }
}

async function setActiveCharacter(char) {
  state.character = char;
  $('char-name').textContent = char.name || 'Loaded Character';
  $('char-rig-badge').dataset.ready = '0';

  if (!char.has_skeleton) {
    $('char-rig-badge').textContent = 'No Skeleton';
    $('char-meta').textContent = `Height: ${char.height_meters || '?'}m · Needs Auto-Rig`;
    $('autorig-box').classList.remove('hidden');
    $('nonhumanoid-box').classList.add('hidden');
  } else if (!char.is_humanoid) {
    $('char-rig-badge').textContent = 'Unsupported';
    $('char-meta').textContent = `${char.bone_count} bones · Non-humanoid rig`;
    $('autorig-box').classList.add('hidden');
    $('nonhumanoid-box').classList.remove('hidden');
    $('nonhumanoid-msg').textContent = char.warning || 'Only 2-legged humanoid characters are supported.';
  } else {
    $('char-rig-badge').textContent = `${char.bone_count} Bones`;
    $('char-meta').textContent = `Humanoid ready · Height: ${char.height_meters || '?'}m`;
    $('autorig-box').classList.add('hidden');
    $('nonhumanoid-box').classList.add('hidden');
  }

  renderBoneMappingPanel(char);
  if (char.glb_url && viewport) {
    viewport.variations = [];
    await viewport.loadCharacterFromUrl(char.glb_url);
  }

  // If an animation was already generated, re-target it onto the newly loaded character
  if (state.generationId && char.has_skeleton && char.is_humanoid) {
    await reprocessCurrentGeneration();
  }
  $('char-rig-badge').dataset.ready = '1';
}

async function reprocessCurrentGeneration() {
  if (!state.generationId) return;
  try {
    const res = await apiJson('/api/process', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        generation_id: state.generationId,
        character_id: state.character ? state.character.character_id : null,
        fixing: getFixingSettings(),
      }),
    });
    state.variations = res.variations || [];
    viewport.applyVariations(state.variations);
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function scheduleReprocess() {
  if (!state.generationId) return;
  clearTimeout(processDebounceTimer);
  processDebounceTimer = setTimeout(reprocessCurrentGeneration, 90);
}

function updateModelStatusUI(dl) {
  const pill = $('model-status-pill');
  const bar = $('download-progress-bar');
  const text = $('download-status-text');
  const btn = $('btn-start-download');

  bar.style.width = `${dl.percent || 0}%`;
  text.textContent = dl.message || '';

  if (dl.models_ready) {
    pill.textContent = 'AI Ready (Offline)';
    pill.className = 'status-pill ready';
    btn.textContent = 'Models Downloaded';
    btn.disabled = true;
    clearInterval(state.downloadPollTimer);
    state.downloadPollTimer = null;
  } else if (dl.active) {
    pill.textContent = `Downloading AI: ${Math.round(dl.percent || 0)}%`;
    pill.className = 'status-pill warn';
    btn.textContent = `Downloading... ${Math.round(dl.percent || 0)}%`;
    btn.disabled = true;
  } else {
    pill.textContent = 'Download AI Models (~518 MB)';
    pill.className = 'status-pill warn';
    btn.textContent = dl.error ? 'Resume Download (~518 MB)' : 'Download AI Models (~518 MB)';
    btn.disabled = false;
  }
}

async function pollDownloadProgress() {
  try {
    const dl = await apiJson('/api/models/status');
    updateModelStatusUI(dl);
    if (!dl.active && dl.models_ready) {
      showToast('AI models downloaded! Anim Maker is now ready to work 100% offline.', 'success');
    } else if (!dl.active && dl.error) {
      showToast(dl.message, 'error', 9000);
      clearInterval(state.downloadPollTimer);
      state.downloadPollTimer = null;
    }
  } catch {
    // ignore transient poll errors
  }
}

async function refreshLibrary() {
  const q = $('library-search').value || '';
  try {
    const res = await apiJson(`/api/library?q=${encodeURIComponent(q)}`);
    const items = res.items || [];
    $('library-count').textContent = `${items.length} saved`;
    const listEl = $('library-list');
    listEl.innerHTML = '';

    if (!items.length) {
      listEl.innerHTML = `<div class="empty-library">${
        q ? 'No saved animations match that search.' : 'No saved animations yet. Generate a take and click "Save to Library".'
      }</div>`;
      return;
    }

    for (const item of items) {
      const card = document.createElement('div');
      card.className = 'lib-item';

      const title = document.createElement('div');
      title.className = 'lib-item-title';
      title.textContent = item.name;

      const prompt = document.createElement('div');
      prompt.className = 'lib-item-prompt';
      prompt.textContent = `"${item.prompt}"`;

      const meta = document.createElement('div');
      meta.className = 'lib-item-meta';
      meta.textContent = `Seed ${item.seed} · ${item.duration}s · ${item.created_at}`;

      const actions = document.createElement('div');
      actions.className = 'lib-item-actions';

      const btnApply = document.createElement('button');
      btnApply.className = 'btn btn-primary btn-xs';
      btnApply.textContent = 'Apply';
      btnApply.onclick = () => applyLibraryItem(item.id);

      const btnRename = document.createElement('button');
      btnRename.className = 'btn btn-secondary btn-xs';
      btnRename.textContent = 'Rename';
      btnRename.onclick = async () => {
        const nextName = window.prompt('Enter a new name for this animation:', item.name);
        if (!nextName || nextName.trim() === item.name) return;
        try {
          await apiJson(`/api/library/${item.id}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: nextName.trim() }),
          });
          refreshLibrary();
        } catch (err) {
          showToast(err.message, 'error');
        }
      };

      const btnDel = document.createElement('button');
      btnDel.className = 'btn btn-ghost btn-xs';
      btnDel.textContent = 'Delete';
      btnDel.onclick = async () => {
        try {
          await apiJson(`/api/library/${item.id}`, { method: 'DELETE' });
          refreshLibrary();
        } catch (err) {
          showToast(err.message, 'error');
        }
      };

      actions.appendChild(btnApply);
      actions.appendChild(btnRename);
      actions.appendChild(btnDel);

      card.appendChild(title);
      card.appendChild(prompt);
      card.appendChild(meta);
      card.appendChild(actions);
      listEl.appendChild(card);
    }
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function applyLibraryItem(itemId) {
  try {
    const res = await apiJson(`/api/library/${itemId}/apply`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        character_id: state.character ? state.character.character_id : null,
      }),
    });
    state.generationId = res.generation_id;
    const item = res.item;
    $('prompt-input').value = res.prompt;
    $('seed-input').value = res.seed;
    $('clip-name-input').value = res.default_clip_name || item.name;

    const s = item.settings || {};
    $('fix-loop').checked = Boolean(s.loop);
    $('fix-inplace').checked = Boolean(s.in_place);
    $('fix-rootmotion').checked = !Boolean(s.in_place);
    $('fix-grounding').checked = s.foot_grounding !== false;
    $('fix-smooth').value = String(Math.round((s.smooth || 0) * 100));
    $('fix-smooth-val').textContent = `${$('fix-smooth').value}%`;
    updateClipNamePreview();

    const first = res.variations[0];
    updateTrimSlidersBounds(first.raw_frame_count);
    state.variations = [first, first, first, first];
    document.querySelectorAll('.vp-overlay-empty').forEach((el) => el.classList.add('hidden'));
    viewport.applyVariations(state.variations);
    updateSelectionUI(0);
    setViewMode('single');
    showToast(`Applied "${item.name}" onto your current character.`, 'success');
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function handleGenerate() {
  if (state.isGenerating) return;
  const prompt = $('prompt-input').value.trim();
  if (!prompt) {
    showToast('Please type a short English description first.', 'warn');
    return;
  }

  state.isGenerating = true;
  const btn = $('btn-generate');
  btn.disabled = true;
  btn.textContent = 'Generating 4 Takes...';
  $('generate-status').textContent = 'Running local AI model...';

  try {
    const dl = await apiJson('/api/models/status');
    if (!dl.models_ready) {
      $('models-modal').classList.remove('hidden');
      showToast('Please download the local AI models (~518 MB) first.', 'warn');
      $('generate-status').textContent = 'Waiting for AI model download.';
      return;
    }
    const res = await apiJson('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        duration_sec: Number($('length-slider').value),
        seed: Number($('seed-input').value) || 0,
        character_id: state.character ? state.character.character_id : null,
        fixing: getFixingSettings(),
      }),
    });

    state.generationId = res.generation_id;
    state.variations = res.variations || [];
    $('clip-name-input').value = res.default_clip_name || 'generated_motion';
    updateClipNamePreview();

    if (state.variations.length > 0) {
      updateTrimSlidersBounds(state.variations[0].raw_frame_count);
      document.querySelectorAll('.vp-overlay-empty').forEach((el) => el.classList.add('hidden'));
      viewport.applyVariations(state.variations);
      updateSelectionUI(0);
    }

    $('device-badge').textContent = res.device || 'CPU';
    $('generate-status').textContent = `Ready in ${res.elapsed_seconds}s on ${res.device}. Pick your favorite take!`;
    if (res.notice) {
      showToast(res.notice, 'warn', 9000);
    }
    setViewMode('grid');
  } catch (err) {
    $('generate-status').textContent = err.message;
    showToast(err.message, 'error', 9000);
  } finally {
    state.isGenerating = false;
    btn.disabled = false;
    btn.textContent = 'Generate 4 Takes';
  }
}

async function handleCharacterFileUpload(file) {
  if (!file) return;
  const ext = file.name.split('.').pop().toLowerCase();
  if (!['glb', 'gltf', 'fbx'].includes(ext)) {
    showToast('Please select a .GLB or .FBX 3D character file.', 'error');
    return;
  }

  $('char-meta').textContent = `Loading ${file.name}...`;
  try {
    let uploadBlob = file;
    let sendName = file.name;
    if (ext === 'fbx') {
      showToast('Reading FBX character locally...', 'info', 4000);
      uploadBlob = await viewport.convertFbxFileToGlbBlob(file);
      sendName = file.name.replace(/\.fbx$/i, '.glb');
    }

    const form = new FormData();
    form.append('file', uploadBlob, sendName);
    const resp = await fetch(`/api/character/upload?original_name=${encodeURIComponent(file.name)}`, {
      method: 'POST',
      body: form,
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || 'Could not load character.');
    }

    await setActiveCharacter(data);
    if (!data.has_skeleton) {
      showToast('This model has no skeleton. Click "Auto-Rig Character" to add one locally.', 'warn', 8000);
    } else if (!data.is_humanoid) {
      showToast(data.warning, 'error', 9000);
    } else {
      showToast(`Loaded "${data.name}" (${data.bone_count} bones).`, 'success');
    }
  } catch (err) {
    $('char-meta').textContent = 'Load failed — see message above.';
    showToast(`Could not load character: ${err.message}`, 'error', 9000);
  }
}

async function handleAutoRig() {
  if (!state.character) return;
  const btn = $('btn-autorig');
  btn.disabled = true;
  btn.textContent = 'Auto-Rigging locally...';
  try {
    const riggedChar = await apiJson('/api/character/autorig', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ character_id: state.character.character_id }),
    });
    await setActiveCharacter(riggedChar);
    showToast('Auto-Rig added a 22-bone humanoid skeleton locally!', 'success');
  } catch (err) {
    showToast(err.message, 'error', 10000);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Auto-Rig Character';
  }
}

async function handleExport(format) {
  if (!state.generationId) {
    showToast('Generate an animation first before exporting.', 'warn');
    return;
  }
  const btn = format === 'glb' ? $('btn-export-glb') : $('btn-export-bvh');
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Exporting...';
  $('export-status').textContent = 'Exporting...';
  try {
    const res = await apiJson('/api/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        generation_id: state.generationId,
        variation_index: state.selectedTake,
        character_id: state.character ? state.character.character_id : null,
        clip_name: $('clip-name-input').value.trim() || 'animation',
        format,
        fixing: getFixingSettings(),
        open_folder: true,
      }),
    });
    $('export-status').textContent = `Saved: ${res.file_name} (+ licence note)`;
    showToast(`Exported ${res.file_name} into output/ folder!`, 'success', 7000);
  } catch (err) {
    $('export-status').textContent = err.message;
    showToast(err.message, 'error', 9000);
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
}

async function init() {
  const gridSlots = [$('vp-slot-0'), $('vp-slot-1'), $('vp-slot-2'), $('vp-slot-3')];
  viewport = new StudioViewportManager(
    $('webgl-canvas'),
    gridSlots,
    $('vp-slot-main'),
    (cur, dur) => {
      const pct = dur > 0 ? (cur / dur) * 100 : 0;
      $('timeline-scrubber').value = String(pct);
      $('time-readout').textContent = `${cur.toFixed(2)}s / ${dur.toFixed(2)}s`;
    }
  );

  // Wire UI Events
  $('toast-close').onclick = () => $('toast-bar').classList.add('hidden');

  $('length-slider').oninput = () => {
    $('length-value').textContent = `${Number($('length-slider').value).toFixed(1)}s`;
  };
  $('btn-random-seed').onclick = () => {
    $('seed-input').value = String(Math.floor(Math.random() * 900000) + 1000);
  };
  $('btn-generate').onclick = handleGenerate;

  // Character loading
  $('char-file-input').onchange = (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) handleCharacterFileUpload(f);
    e.target.value = '';
  };
  $('btn-sample-rigged').onclick = async () => {
    const c = await apiJson('/api/character/use-sample', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample_name: 'mannequin_rigged.glb' }),
    });
    await setActiveCharacter(c);
  };
  $('btn-sample-unrigged').onclick = async () => {
    const c = await apiJson('/api/character/use-sample', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample_name: 'humanoid_unrigged.glb' }),
    });
    await setActiveCharacter(c);
    showToast('Loaded unrigged sample mesh. Try clicking "Auto-Rig Character"!', 'info');
  };
  $('btn-autorig').onclick = handleAutoRig;

  $('btn-toggle-mapping').onclick = () => {
    $('bone-mapping-panel').classList.toggle('hidden');
  };
  $('btn-save-mapping').onclick = async () => {
    if (!state.character) return;
    const mapping = {};
    $('bone-mapping-rows').querySelectorAll('select').forEach((sel) => {
      if (sel.value) mapping[sel.dataset.slot] = sel.value;
    });
    try {
      const res = await apiJson('/api/character/mapping', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          character_id: state.character.character_id,
          mapping,
          generation_id: state.generationId,
          fixing: getFixingSettings(),
        }),
      });
      state.character = res.character;
      renderBoneMappingPanel(state.character);
      if (res.variations) {
        state.variations = res.variations;
        viewport.applyVariations(state.variations);
      }
      showToast('Bone mapping saved and remembered for next time!', 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  // Grid & single view selection
  document.querySelectorAll('.vp-card').forEach((card) => {
    let downX = 0;
    let downY = 0;
    card.addEventListener('pointerdown', (e) => {
      downX = e.clientX;
      downY = e.clientY;
    });
    card.addEventListener('pointerup', (e) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) < 6) {
        updateSelectionUI(Number(card.dataset.take));
      }
    });
    card.addEventListener('dblclick', () => {
      updateSelectionUI(Number(card.dataset.take));
      setViewMode('single');
    });
  });

  document.querySelectorAll('.take-switch').forEach((btn) => {
    btn.onclick = () => updateSelectionUI(Number(btn.dataset.take));
  });

  $('tab-view-grid').onclick = () => setViewMode('grid');
  $('tab-view-single').onclick = () => setViewMode('single');

  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.onclick = () => viewport.setCameraPreset(btn.dataset.cam);
  });

  $('toggle-skeleton').onchange = (e) => viewport.setShowSkeleton(e.target.checked);
  $('toggle-grid').onchange = (e) => viewport.setShowGrid(e.target.checked);

  $('btn-play-pause').onclick = () => {
    const next = !viewport.isPlaying;
    viewport.setPlaying(next);
    $('btn-play-pause').textContent = next ? 'Pause' : 'Play';
  };
  $('timeline-scrubber').oninput = (e) => {
    const pct = Number(e.target.value) / 100.0;
    viewport.seek(pct * (viewport.duration || 0));
  };
  $('speed-slider').oninput = (e) => {
    const spd = Number(e.target.value);
    $('speed-value').textContent = `${spd.toFixed(1)}x`;
    viewport.setSpeed(spd);
  };

  // Fixing tools (linked In-Place <-> Root Motion + Loop/Grounding/Trim/Smooth)
  $('fix-loop').onchange = () => {
    updateClipNamePreview();
    scheduleReprocess();
  };
  $('fix-inplace').onchange = () => {
    $('fix-rootmotion').checked = !$('fix-inplace').checked;
    scheduleReprocess();
  };
  $('fix-rootmotion').onchange = () => {
    $('fix-inplace').checked = !$('fix-rootmotion').checked;
    scheduleReprocess();
  };
  $('fix-grounding').onchange = scheduleReprocess;
  $('fix-smooth').oninput = () => {
    $('fix-smooth-val').textContent = `${$('fix-smooth').value}%`;
    scheduleReprocess();
  };
  $('fix-trim-start').oninput = () => {
    const s = Number($('fix-trim-start').value);
    const e = Number($('fix-trim-end').value);
    if (s >= e - 3) $('fix-trim-end').value = String(Math.min(state.rawFrameCount, s + 4));
    $('fix-trim-val').textContent = `${$('fix-trim-start').value} — ${$('fix-trim-end').value}`;
    scheduleReprocess();
  };
  $('fix-trim-end').oninput = () => {
    const s = Number($('fix-trim-start').value);
    const e = Number($('fix-trim-end').value);
    if (e <= s + 3) $('fix-trim-start').value = String(Math.max(0, e - 4));
    $('fix-trim-val').textContent = `${$('fix-trim-start').value} — ${$('fix-trim-end').value}`;
    scheduleReprocess();
  };

  // Export & Library
  $('clip-name-input').oninput = updateClipNamePreview;
  $('btn-export-glb').onclick = () => handleExport('glb');
  $('btn-export-bvh').onclick = () => handleExport('bvh');
  $('btn-open-output').onclick = () => apiJson('/api/open-output-folder', { method: 'POST' });

  $('btn-save-library').onclick = async () => {
    if (!state.generationId) {
      showToast('Generate an animation first before saving.', 'warn');
      return;
    }
    try {
      const res = await apiJson('/api/library/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          generation_id: state.generationId,
          variation_index: state.selectedTake,
          name: $('clip-name-input').value.trim() || null,
          fixing: getFixingSettings(),
        }),
      });
      showToast(`Saved "${res.item.name}" to My Animation Library!`, 'success');
      refreshLibrary();
    } catch (err) {
      showToast(err.message, 'error');
    }
  };
  $('library-search').oninput = refreshLibrary;

  // Modals
  $('btn-open-models').onclick = () => $('models-modal').classList.remove('hidden');
  $('btn-close-models').onclick = () => $('models-modal').classList.add('hidden');
  $('btn-close-models-2').onclick = () => $('models-modal').classList.add('hidden');
  $('btn-start-download').onclick = async () => {
    const dl = await apiJson('/api/models/download', { method: 'POST' });
    updateModelStatusUI(dl);
    if (!state.downloadPollTimer) {
      state.downloadPollTimer = setInterval(pollDownloadProgress, 800);
    }
  };

  $('btn-limits-info').onclick = () => $('limits-modal').classList.remove('hidden');
  $('btn-close-limits').onclick = () => $('limits-modal').classList.add('hidden');
  $('btn-close-limits-2').onclick = () => $('limits-modal').classList.add('hidden');

  // Initial server state load
  const status = await apiJson('/api/status');
  $('app-version').textContent = `v${status.version}`;
  $('device-badge').textContent = status.device_info.device_label;
  $('licence-warning-text').textContent = status.licence_warning;
  $('modal-licence-note').textContent = status.licence_warning;
  $('modal-total-size').textContent = `~${status.total_download_mb} MB`;

  // Populate 10 Example Prompt buttons
  const exWrap = $('example-prompts');
  exWrap.innerHTML = '';
  for (const p of status.example_prompts || []) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'chip-btn';
    chip.textContent = p;
    chip.onclick = () => {
      $('prompt-input').value = p;
    };
    exWrap.appendChild(chip);
  }

  updateModelStatusUI(status.download_status);
  if (!status.download_status.models_ready) {
    $('models-modal').classList.remove('hidden');
  }
  if (status.active_character) {
    await setActiveCharacter(status.active_character);
  }
  updateClipNamePreview();
  await refreshLibrary();
}

init().catch((err) => showToast(`Startup error: ${err.message}`, 'error', 0));
