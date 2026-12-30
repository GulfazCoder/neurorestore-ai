(function () {
  const $ = s => document.querySelector(s), root = document.documentElement;
  const img = u => '<img alt="" src="' + u + '">';
  const MRI = '<svg viewBox="0 0 100 100"><use href="#mri"/></svg>';

  $('#theme').addEventListener('click', () => {
    const dark = root.getAttribute('data-theme') === 'dark' ||
      (!root.getAttribute('data-theme') && matchMedia('(prefers-color-scheme: dark)').matches);
    root.setAttribute('data-theme', dark ? 'light' : 'dark');
    drawChart();
  });

  let source = 'upload', picked = null, sampleIdx = 0;
  const drop = $('#drop'), file = $('#file'), note = $('#note'), run = $('#run');
  const tabs = document.querySelectorAll('.tabs button');
  const setNote = (t, err) => { note.textContent = t; note.style.color = err ? '#c0392b' : ''; };

  function setSource(s) {
    source = s;
    tabs.forEach(x => x.setAttribute('aria-pressed', x.dataset.t === s ? 'true' : 'false'));
  }
  tabs.forEach(b => b.addEventListener('click', () => {
    setSource(b.dataset.t);
    if (b.dataset.t === 'sample') {
      sampleIdx += 1;
      setNote('Real Kaggle MRI sample #' + sampleIdx + ' selected. Press Run inpainting.');
    } else if (b.dataset.t !== 'upload') {
      setNote('Built-in ' + b.dataset.t + ' slice selected. Press Run inpainting.');
    }
  }));

  function pick(f) {
    if (!f) return;
    picked = f; setSource('upload');
    $('#dtext').innerHTML = '<span></span><br>Click to choose a different image';
    drop.querySelector('span').textContent = f.name;
    if (/^image\/(png|jpe?g)$/.test(f.type)) $('#t1').innerHTML = img(URL.createObjectURL(f));
    setNote('Ready. Press Run inpainting.');
  }
  file.addEventListener('change', () => pick(file.files[0]));
  ['dragenter', 'dragover'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', ev => pick(ev.dataTransfer.files[0]));
  drop.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); file.click(); } });

  run.addEventListener('click', async () => {
    if (source === 'upload' && !picked) return setNote('Choose an image first.', true);
    const fd = new FormData();
    fd.append('source', source); fd.append('mask', $('#mask').value);
    if (source === 'sample') fd.append('sample_idx', String(sampleIdx));
    if (source === 'upload') fd.append('file', picked);
    run.disabled = true; run.textContent = 'Running…';
    try {
      const r = await fetch('/api/inpaint', { method: 'POST', body: fd });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || 'Request failed.');
      $('#t1').innerHTML = img(d.original);
      $('#t2').innerHTML = img(d.masked);
      $('#t3').innerHTML = img(d.reconstructed);
      $('#s-ssim').textContent = d.metrics.ssim.toFixed(3);
      $('#s-psnr').textContent = d.metrics.psnr.toFixed(1) + ' dB';
      $('#s-time').textContent = d.metrics.seconds.toFixed(2) + ' s';
      setNote('Reconstructed with ' + d.engine + '. Image resized to 256 × 256.');
      $('#result').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (e) { setNote(e.message, true); }
    finally { run.disabled = false; run.textContent = 'Run inpainting'; }
  });

  let exps = [], query = '';
  const COLORS = ['var(--acc)', 'var(--ink)', 'var(--mut)', '#b08d2a', '#2a9d8f'];
  const searchInput = $('.search input');
  if (searchInput) {
    searchInput.addEventListener('input', () => {
      query = searchInput.value.trim().toLowerCase();
      drawChart();
      insights();
    });
  }
  function filteredExps() {
    return query ? exps.filter(e => e.name.toLowerCase().includes(query)) : exps;
  }
  function drawChart() {
    const svg = $('#chart'), cn = $('#chart-note');
    const active = filteredExps();
    if (!active.length) {
      svg.innerHTML = ''; $('#leg').innerHTML = '';
      cn.textContent = exps.length ? 'No experiments match "' + query + '".' : 'No curves yet. Add experiments/<name>/history.json with "epoch" and "ssim" lists.';
      return;
    }
    cn.textContent = '';
    const X0 = 36, X1 = 405, Y0 = 158, Y1 = 20;
    const xs = active.flatMap(e => e.epoch), ys = active.flatMap(e => e.ssim);
    const xmax = Math.max(...xs) || 1, lo = Math.floor(Math.min(...ys) * 10) / 10, hi = 1;
    const px = x => X0 + (x / xmax) * (X1 - X0), py = y => Y0 - ((y - lo) / (hi - lo || 1)) * (Y0 - Y1);
    let s = '';
    for (let i = 0; i <= 3; i++) {
      const v = lo + (hi - lo) * i / 3, y = py(v);
      s += `<path d="M${X0} ${y}H${X1}" stroke="var(--line)"/><text x="28" y="${y + 4}" text-anchor="end">${v.toFixed(2)}</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const v = xmax * i / 4;
      s += `<text x="${px(v)}" y="178" text-anchor="middle">${v >= 1000 ? Math.round(v / 1000) + 'k' : Math.round(v)}</text>`;
    }
    s += `<text x="${(X0 + X1) / 2}" y="195" text-anchor="middle">Epoch</text>`;
    active.forEach((e, i) => {
      const pts = e.epoch.map((x, j) => px(x).toFixed(1) + ',' + py(e.ssim[j]).toFixed(1)).join(' ');
      s += `<polyline points="${pts}" fill="none" stroke="${COLORS[i % COLORS.length]}" stroke-width="1.6"/>`;
    });
    svg.innerHTML = s;
    $('#leg').innerHTML = active.map((e, i) => `<span><i style="background:${COLORS[i % COLORS.length]}"></i>${e.name}</span>`).join('');
  }

  function insights() {
    const active = filteredExps();
    if (!active.length) return;
    const fin = active.map(e => ({ n: e.name, v: e.ssim[e.ssim.length - 1] })).sort((a, b) => b.v - a.v);
    const li = [`${fin[0].n} reaches the highest final SSIM (${fin[0].v.toFixed(3)}).`];
    if (fin.length > 1) li.push(`${fin[0].n} leads ${fin[fin.length - 1].n} by ${(fin[0].v - fin[fin.length - 1].v).toFixed(3)} SSIM.`);
    li.push(`${active.length} experiment${active.length > 1 ? 's' : ''} logged.`);
    $('#ins').innerHTML = li.map(t => '<li></li>').join('');
    document.querySelectorAll('#ins li').forEach((el, i) => el.textContent = li[i]);
  }

  fetch('/api/experiments').then(r => r.json()).then(d => { exps = d; drawChart(); insights(); }).catch(drawChart);
})();
