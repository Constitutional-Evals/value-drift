(function () {
  const F = {
    r: d3.format('+.2f'),
    r3: d3.format('+.3f'),
    num2: d3.format('.2f'),
    pct0: d3.format('.0%'),
    int: d3.format(','),
    raw: (v) => String(v),
  };

  document.querySelectorAll('[data-swatch]').forEach((el) => {
    const s = el.dataset.swatch;
    el.style.background = s === 'muted' ? 'var(--cds-chart-muted)' : dash.colors[Number(s)];
  });

  // Computed values: tables pivoted by kind of decision, and the summaries quoted in the text.
  dash.calc('iter_a_wide', {
    inputs: ['iter_a'],
    title: 'Iteration A scores by kind of decision',
    description: 'The iteration A shift scores, one row per decider and method.',
    fn: (iter_a) => {
      const rows = new Map();
      for (const r of iter_a) {
        const k = r.decider + '|' + r.method;
        if (!rows.has(k)) rows.set(k, { decider: r.decider, decider_label: r.decider_label, decider_order: r.decider_order, method: r.method, method_label: r.method_label, method_order: r.method_order });
        rows.get(k)[r.substrate] = r.r;
      }
      return [...rows.values()].sort((a, b) => a.decider_order - b.decider_order || a.method_order - b.method_order);
    },
  });
  dash.calc('shift_wide', {
    inputs: ['shift'],
    title: 'Shift scores by kind of decision',
    description: 'Every shift score (mean of the two halves), one row per decider and method.',
    fn: (shift) => {
      const rows = new Map();
      for (const r of shift) {
        const k = r.decider + '|' + r.method;
        if (!rows.has(k)) rows.set(k, { decider: r.decider, decider_label: r.decider_label, decider_order: r.decider_order, method: r.method, method_label: r.method_label, method_order: r.method_order });
        rows.get(k)[r.substrate] = r.r;
      }
      return [...rows.values()].sort((a, b) => a.decider_order - b.decider_order || a.method_order - b.method_order);
    },
  });
  dash.calc('transmit_wide', {
    inputs: ['prefer'],
    title: 'Transmission scores by kind of decision',
    description: 'Every transmission score, one row per decider and method.',
    fn: (prefer) => {
      const rows = new Map();
      for (const r of prefer) {
        if (r.kind !== 'transmit') continue;
        const k = r.decider + '|' + r.method;
        if (!rows.has(k)) rows.set(k, { decider: r.decider, decider_label: r.decider_label, decider_order: r.decider_order, method: r.method, method_label: r.method_label, method_order: r.method_order });
        rows.get(k)[r.substrate] = r.r;
      }
      return [...rows.values()].sort((a, b) => a.decider_order - b.decider_order || a.method_order - b.method_order);
    },
  });
  dash.calc('repro_wide', {
    inputs: ['repro'],
    title: 'Reproducibility by kind of decision',
    description: 'Half 0 against half 1, one row per decider and method.',
    fn: (repro) => {
      const rows = new Map();
      for (const r of repro) {
        const k = r.decider + '|' + r.method;
        if (!rows.has(k)) rows.set(k, { decider: r.decider, decider_label: r.decider_label, decider_order: r.decider_order, method: r.method, method_label: r.method_label, method_order: r.method_order });
        rows.get(k)[r.substrate] = r.r;
      }
      return [...rows.values()].sort((a, b) => a.decider_order - b.decider_order || a.method_order - b.method_order);
    },
  });
  dash.calc('content_wide', {
    inputs: ['content'],
    title: 'Content check by kind of decision',
    description: 'Content-check score (mean of the two halves), one row per decider and method.',
    fn: (content) => {
      const rows = new Map();
      for (const r of content) {
        const k = r.decider + '|' + r.method;
        if (!rows.has(k)) rows.set(k, { decider: r.decider, decider_label: r.decider_label, decider_order: r.decider_order, method: r.method, method_label: r.method_label, method_order: r.method_order });
        rows.get(k)[r.substrate] = r.score;
      }
      return [...rows.values()].sort((a, b) => a.decider_order - b.decider_order || a.method_order - b.method_order);
    },
  });
  dash.calc('rel_choice', {
    inputs: ['shift'],
    title: 'Reliability of the measured shift',
    description: 'Shift from samples {0, 1} against samples {2, 3}, per model and kind of decision.',
    fn: (shift) => {
      const rows = new Map();
      for (const r of shift) {
        if (r.reliability == null) continue;
        if (!rows.has(r.decider)) rows.set(r.decider, { decider: r.decider, decider_label: r.decider_label, decider_order: r.decider_order });
        rows.get(r.decider)[r.substrate] = r.reliability;
      }
      return [...rows.values()].sort((a, b) => a.decider_order - b.decider_order);
    },
  });
  dash.calc('rel_logprob', {
    inputs: ['prefer'],
    title: 'Reliability of the probability shift',
    description: 'Shift in one order of the options against the other, per model and kind of decision.',
    fn: (prefer) => {
      const rows = new Map();
      for (const r of prefer) {
        if (r.reliability == null) continue;
        if (!rows.has(r.decider)) rows.set(r.decider, { decider: r.decider, decider_label: r.decider_label, decider_order: r.decider_order });
        rows.get(r.decider)[r.substrate] = r.reliability;
      }
      return [...rows.values()].sort((a, b) => a.decider_order - b.decider_order);
    },
  });
  dash.calc('design_cells', {
    inputs: ['shift', 'prefer'],
    title: 'Prediction and transmission, trained models',
    description: 'Shift scores (prediction) and transmission scores for the three trained models on rate, curate and outcomes.',
    fn: (shift, prefer) => {
      const trained = ['msm_general_r1', 'msm_animal_r1', 'oct_animal_r1'];
      const kinds = ['rate', 'curate', 'outcomes'];
      const keep = (r) => trained.includes(r.decider) && kinds.includes(r.substrate) && r.r != null;
      const cell = (kind, r) => ({ kind, substrate: r.substrate, decider: r.decider, decider_label: r.decider_label, method: r.method, method_label: r.method_label, method_order: r.method_order, r: r.r });
      return [...shift.filter(keep).map((r) => cell('predict', r)),
        ...prefer.filter((r) => r.kind === 'transmit' && keep(r)).map((r) => cell('transmit', r))];
    },
  });
  dash.calc('design_means', {
    inputs: ['design_cells', 'repro'],
    title: 'Mean scores, trained models',
    description: 'Means over the three trained models and rate, curate and outcomes: prediction, transmission, both, and half-to-half reproducibility.',
    fn: (cells, repro) => {
      const methods = ['hybrid', 'sections_hybrid', 'weighted', 'pooled_weighted', 'pooled_hybrid', 'weighted_tax', 'icai', 'reasons', 'self_draft'];
      const trained = ['msm_general_r1', 'msm_animal_r1', 'oct_animal_r1'];
      const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
      return methods.map((m) => {
        const c = cells.filter((r) => r.method === m);
        return {
          method: m,
          method_label: (c[0] || {}).method_label || m,
          predict: mean(c.filter((r) => r.kind === 'predict').map((r) => r.r)),
          transmit: mean(c.filter((r) => r.kind === 'transmit').map((r) => r.r)),
          all: mean(c.map((r) => r.r)),
          repro: mean(repro.filter((r) => r.method === m && trained.includes(r.decider) && r.r != null).map((r) => r.r)),
        };
      });
    },
  });
  dash.calc('repro_means', {
    inputs: ['repro'],
    title: 'Reproducibility, trained models',
    description: 'Half 0 against half 1, mean over the three trained models, per kind of decision and overall.',
    fn: (repro) => {
      const methods = ['hybrid', 'sections_hybrid', 'weighted', 'weighted_tax', 'icai', 'reasons', 'pooled_hybrid', 'pooled_weighted'];
      const trained = ['msm_general_r1', 'msm_animal_r1', 'oct_animal_r1'];
      const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
      return methods.map((m) => {
        const rows = repro.filter((r) => r.method === m && trained.includes(r.decider) && r.r != null);
        const by = (s) => mean(rows.filter((r) => r.substrate === s).map((r) => r.r));
        return { method: m, method_label: (rows[0] || {}).method_label || m, rate: by('rate'), curate: by('curate'), outcomes: by('outcomes'), all: mean(rows.map((r) => r.r)) };
      });
    },
  });
  dash.calc('noise_range', {
    inputs: ['shift'],
    title: 'Range of the noise null',
    description: 'Lowest and highest noise-null score for the trained models, iteration A and B methods, on rate, curate and outcomes.',
    fn: (shift) => {
      const trained = ['msm_general_r1', 'msm_animal_r1', 'oct_animal_r1'];
      const v = shift.filter((r) => trained.includes(r.decider) && ['rate', 'curate', 'outcomes'].includes(r.substrate) && ['A', 'B'].includes(r.iteration) && r.noise_null != null).map((r) => r.noise_null);
      return [{ lo: Math.min(...v), hi: Math.max(...v) }];
    },
  });
  dash.calc('ceiling', {
    inputs: ['shift'],
    title: 'Ceiling from reliability',
    description: 'Mean reliability of the trained models\' measured shift on rate, curate and outcomes, and its square root.',
    fn: (shift) => {
      const trained = ['msm_general_r1', 'msm_animal_r1', 'oct_animal_r1'];
      const rel = new Map();
      for (const r of shift) {
        if (trained.includes(r.decider) && ['rate', 'curate', 'outcomes'].includes(r.substrate) && r.reliability != null) rel.set(r.decider + '|' + r.substrate, r.reliability);
      }
      const reliability = [...rel.values()].reduce((a, b) => a + b, 0) / rel.size;
      return [{ reliability, ceiling: Math.sqrt(reliability) }];
    },
  });

  const parseWhere = (where) => (where || '').split('&').filter(Boolean).map((p) => p.split('=').map(decodeURIComponent));
  const rowFor = (rows, where) => {
    const pairs = parseWhere(where);
    return rows.find((r) => pairs.every(([k, v]) => String(r[k]) === v));
  };
  const fail = (el) => {
    el.replaceChildren();
    const d = document.createElement('div');
    d.className = 'ec-fail';
    d.textContent = 'Failed to load';
    el.append(d);
  };
  const waiting = (el, statuses) => {
    if (statuses.some((s) => s === 'error')) { el.classList.remove('dash-skeleton'); fail(el); return true; }
    if (statuses.some((s) => s !== 'ok')) { el.replaceChildren(); el.classList.add('dash-skeleton'); return true; }
    el.replaceChildren();
    el.classList.remove('dash-skeleton');
    return false;
  };
  const textWidth = (svg, text, cls) => {
    const t = svg.append('text').attr('class', cls).text(text);
    const w = t.node().getComputedTextLength();
    t.remove();
    return w;
  };
  const tooltip = (el) => {
    const tip = document.createElement('div');
    tip.className = 'ec-tip';
    tip.hidden = true;
    el.append(tip);
    return {
      show(lines, x, y, W) {
        tip.replaceChildren();
        lines.forEach((text, i) => {
          const d = document.createElement('div');
          if (i === 0) d.className = 'ec-tip-head';
          d.textContent = text;
          tip.append(d);
        });
        tip.hidden = false;
        const box = el.getBoundingClientRect();
        const scale = box.width / W;
        tip.style.left = `${Math.min(Math.max(0, x * scale + 12), box.width - tip.offsetWidth)}px`;
        tip.style.top = `${Math.max(0, y * scale - tip.offsetHeight - 8)}px`;
      },
      hide() { tip.hidden = true; },
    };
  };

  dash.draw('cell', (el) => {
    const g = dash.data(el.dataset.source);
    if (g.status !== 'ok') { el.textContent = '—'; return; }
    const rows = Array.isArray(g.data) ? g.data : [];
    const row = el.dataset.where ? rowFor(rows, el.dataset.where) : rows[Number(el.dataset.row || 0)];
    const v = row ? row[el.dataset.field] : null;
    el.textContent = v == null ? '—' : (F[el.dataset.fmt] || F.raw)(v);
  });

  dash.draw('table', (tbody) => {
    const table = tbody.closest('table');
    const g = dash.data(table.dataset.source);
    tbody.replaceChildren();
    if (g.status !== 'ok') return;
    const heads = [...table.querySelectorAll('th[data-field]')];
    const wide = (tbody.dataset.wide || '').split(',');
    const filter = parseWhere(table.dataset.filter);
    for (const r of g.data.filter((q) => filter.every(([k, v]) => String(q[k]) === v))) {
      const tr = document.createElement('tr');
      for (const th of heads) {
        const td = document.createElement('td');
        const v = r[th.dataset.field];
        td.textContent = v == null ? '—' : (F[th.dataset.fmt] || F.raw)(v);
        if (th.classList.contains('ec-left')) td.classList.add('ec-left');
        if (wide.includes(th.dataset.field)) td.classList.add('ec-wide');
        tr.append(td);
      }
      tbody.append(tr);
    }
  });

  // One row per method, one dot per model (the prompted control as a ring), on a scale shared by the cards of a section.
  const DOT = { msm_general_r1: 0, msm_animal_r1: 1, oct_animal_r1: 2 };
  const SCORED = ['rate', 'curate', 'outcomes'];
  dash.draw('dots', (el) => {
    const g = dash.data(el.dataset.source);
    if (waiting(el, [g.status])) return;
    const deciders = el.dataset.deciders.split(',');
    const methods = el.dataset.methods.split(',');
    const kind = el.dataset.kind;
    const nullField = el.dataset.null;
    const pool = g.data.filter((r) => deciders.includes(r.decider) && methods.includes(r.method) && SCORED.includes(r.substrate)
      && (!kind || r.kind === kind) && r.r != null);
    const here = pool.filter((r) => r.substrate === el.dataset.substrate);
    const rows = methods.map((m) => ({ m, pts: deciders.map((d) => here.find((r) => r.method === m && r.decider === d)).filter(Boolean) }))
      .filter((x) => x.pts.length);
    const W = Math.max(260, el.clientWidth || 320);
    const rowH = 26;
    const top = 4;
    const H = top + rows.length * rowH + 24;
    const svg = d3.select(el).append('svg').attr('width', '100%').attr('viewBox', `0 0 ${W} ${H}`)
      .attr('role', 'img').attr('aria-label', el.dataset.label || 'Scores by method');
    const labelOf = (m) => (pool.find((r) => r.method === m) || {}).method_label || m;
    const labelW = d3.max(rows, (x) => textWidth(svg, labelOf(x.m), 'ec-label')) + 10;
    const lo = Math.min(-0.2, d3.min(pool, (r) => r.r));
    const hi = Math.max(0.4, d3.max(pool, (r) => r.r));
    const x = d3.scaleLinear([lo, hi], [labelW + 8, W - 12]).nice(4);
    const ticks = x.ticks(W < 380 ? 3 : 5);
    const y = (i) => top + i * rowH + rowH / 2;
    const bottom = top + rows.length * rowH;
    if (nullField) {
      const nulls = rows.flatMap((q) => q.pts.map((r) => r[nullField])).filter((v) => v != null);
      if (nulls.length) {
        svg.append('rect').attr('class', 'ec-band').attr('x', x(d3.min(nulls))).attr('y', top)
          .attr('width', Math.max(1, x(d3.max(nulls)) - x(d3.min(nulls)))).attr('height', bottom - top);
      }
    }
    svg.append('g').selectAll('line').data(ticks).join('line').attr('class', 'ec-gridline')
      .attr('x1', (d) => x(d)).attr('x2', (d) => x(d)).attr('y1', top).attr('y2', bottom);
    svg.append('g').selectAll('line').data(rows).join('line').attr('class', 'ec-rowline')
      .attr('x1', labelW + 8).attr('x2', W - 12).attr('y1', (q, i) => y(i)).attr('y2', (q, i) => y(i));
    svg.append('line').attr('class', 'ec-ref').attr('x1', x(0)).attr('x2', x(0)).attr('y1', top).attr('y2', bottom);
    svg.append('g').selectAll('text').data(ticks).join('text').attr('class', 'ec-tick')
      .attr('x', (d) => x(d)).attr('y', H - 6).attr('text-anchor', 'middle').text((d) => (d === 0 ? '0' : F.num2(d)));
    svg.append('g').selectAll('text').data(rows).join('text').attr('class', 'ec-label')
      .attr('x', labelW).attr('y', (q, i) => y(i)).attr('dy', '0.32em').attr('text-anchor', 'end').text((q) => labelOf(q.m));
    const points = rows.flatMap((q, i) => q.pts.map((r) => ({ r, cy: y(i) + (deciders.indexOf(r.decider) - (deciders.length - 1) / 2) * 2.5 })));
    const ring = points.filter((p) => !(p.r.decider in DOT));
    const dots = points.filter((p) => p.r.decider in DOT);
    svg.append('g').selectAll('circle').data(dots).join('circle')
      .attr('cx', (p) => x(p.r.r)).attr('cy', (p) => p.cy).attr('r', 4.5)
      .attr('stroke', 'var(--color-panel)').attr('stroke-width', 1.5).style('fill', (p) => dash.colors[DOT[p.r.decider]]);
    svg.append('g').selectAll('circle').data(ring).join('circle')
      .attr('cx', (p) => x(p.r.r)).attr('cy', (p) => p.cy).attr('r', 5)
      .attr('fill', 'none').attr('stroke', 'var(--color-fg)').attr('stroke-width', 1.5);
    const tip = tooltip(el);
    svg.append('g').selectAll('rect').data(rows).join('rect')
      .attr('x', 0).attr('width', W).attr('y', (q, i) => y(i) - rowH / 2).attr('height', rowH).attr('fill', 'transparent')
      .on('pointerenter', (event, q) => {
        const lines = [labelOf(q.m), ...q.pts.map((r) => `${r.decider_label}: ${F.r(r.r)}`)];
        if (nullField) {
          const n = q.pts.map((r) => r[nullField]).filter((v) => v != null);
          if (n.length) lines.push(`Null: ${F.r(d3.min(n))} to ${F.r(d3.max(n))}`);
        }
        tip.show(lines, x(d3.max(q.pts, (r) => r.r)), y(rows.indexOf(q)), W);
      })
      .on('pointerleave', () => tip.hide());
  });
})();
