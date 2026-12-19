// Presentation deck for the course report (UET identity). node build_deck.js OUT.pptx
const path = require('path');
const pptxgen = require('pptxgenjs');
const React = require('react');
const ReactDOMServer = require('react-dom/server');
const sharp = require('sharp');
const fa = require('react-icons/fa');
const { applyTheme } = require('/root/.claude/skills/synced/46eae347-0f95-4942-a516-c2fa98c8688c_6891a993-ee58-4d41-b172-f78806103011/pptx/scripts/apply_theme.js');

const OUT = process.argv[2] || 'deck.pptx';
const IMG = path.join(__dirname, 'img');

// UET navy (sampled from the university logo) dominates; the report's colour code is kept for the models.
const THEME = {
  name: 'UET Scientific Project', headFontFace: 'Cambria', bodyFontFace: 'Calibri',
  colors: {
    dk1: '1A1A1A', lt1: 'FFFFFF', dk2: '00477F', lt2: 'EDF3F9',
    accent1: '257DE0',   // PartiSet
    accent2: 'F47230',   // ViT Baseline
    accent3: '00B894',   // vision-language model
    accent4: 'A6A6A6',   // other models and controlled variants
    accent5: '1757AC',   // development partition, slot A
    accent6: 'F9A66C',   // Baseline with PartiSet features
    hlink: '257DE0', folHlink: '6A4CE2',
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';           // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = 'Phạm Trung Hiếu';
pres.title = 'Participant-Level Visual Evidence Preservation for Multimodal Affective Forecasting in Conversation';
const C = pres.SchemeColor;

async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: '#' + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).resize(size, size).png().toBuffer();
  return 'image/png;base64,' + buf.toString('base64');
}

// ------------------------------------------------------------------ layouts
const FOOT = 'Phạm Trung Hiếu  ·  Scientific Project  ·  University of Engineering and Technology, 2026';
pres.defineSlideMaster({
  title: 'UET_TITLE', background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.7, y: 1.55, w: 8.6, h: 2.3, fontFace: 'Cambria', fontSize: 34, bold: true, color: C.background1, valign: 'top', align: 'left', margin: 0 }, text: '' } },
    { placeholder: { options: { name: 'subtitle', type: 'body', x: 0.7, y: 3.95, w: 8.6, h: 0.5, fontSize: 18, color: 'CADCF0', align: 'left', margin: 0 }, text: '' } },
    { placeholder: { options: { name: 'people', type: 'body', x: 0.7, y: 4.9, w: 8.6, h: 1.6, fontSize: 16, color: C.background1, valign: 'top', align: 'left', margin: 0 }, text: '' } },
  ],
});
pres.defineSlideMaster({
  title: 'UET_CONTENT', background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.7, 0.6],
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.3, w: 12.1, h: 0.85, fontFace: 'Cambria', fontSize: 32, bold: true, color: C.text2, valign: 'middle', align: 'left', margin: 0 }, text: '' } },
    { image: { x: 0.6, y: 6.93, w: 0.36, h: 0.36, path: path.join(IMG, 'UET_logo.png') } },
    { text: { text: FOOT, options: { x: 1.05, y: 6.93, w: 9.5, h: 0.36, fontSize: 10, color: '6B7A89', valign: 'middle', margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 6.93, w: 0.5, h: 0.36, fontSize: 10, color: '6B7A89', align: 'right' },
});
pres.defineSlideMaster({
  title: 'UET_CLOSING', background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.7, y: 2.4, w: 11.9, h: 1.3, fontFace: 'Cambria', fontSize: 44, bold: true, color: C.background1, align: 'center', margin: 0 }, text: '' } },
    { placeholder: { options: { name: 'body', type: 'body', x: 1.5, y: 3.8, w: 10.3, h: 1.2, fontSize: 18, color: 'CADCF0', align: 'center', valign: 'top', margin: 0 }, text: '' } },
  ],
});

// ------------------------------------------------------------------ helpers
let objN = 0;
const name = (s) => `${s}-${++objN}`;
function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { type: 'none' }, objectName: name('card') });
}
function text(slide, t, o) { slide.addText(t, { isTextBox: true, margin: 0, objectName: name('text'), ...o }); }
function badge(slide, label, x, y, d = 0.5, fill = C.text2) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: 'none' }, objectName: name('badge') });
  text(slide, label, { x, y, w: d, h: d, fontSize: 14, bold: true, color: C.background1, align: 'center', valign: 'middle' });
}
const CHART_TXT = { catAxisLabelColor: '404040', valAxisLabelColor: '404040', catAxisLabelFontFace: '+mn-lt', valAxisLabelFontFace: '+mn-lt',
  dataLabelFontFace: '+mn-lt', catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 12, dataLabelColor: '1A1A1A',
  valGridLine: { color: 'E3E8EE', size: 0.75 }, catGridLine: { style: 'none' }, showLegend: false, titleFontFace: '+mn-lt', titleColor: '404040', titleFontSize: 13 };
// stacked bars with one value per category: colours follow model families, zero segments hide their labels
function familyBars(slide, cats, values, fams, famColors, o) {
  const data = famColors.map((_, fi) => ({ name: `f${fi}`, labels: cats, values: values.map((v, i) => (fams[i] === fi ? v : 0)) }));
  slide.addChart(pres.charts.BAR, data, {
    barGrouping: 'stacked', chartColors: famColors, showValue: true, dataLabelPosition: 'inEnd', dataLabelFormatCode: '0.00;;;',
    valAxisMinVal: 0, valAxisMaxVal: o.max, valAxisMajorUnit: o.unit ?? 5, barGapWidthPct: 45,
    ...CHART_TXT, ...o.extra, x: o.x, y: o.y, w: o.w, h: o.h, barDir: o.dir || 'bar', objectName: name('chart'),
    showTitle: !!o.title, title: o.title,
  });
}

(async () => {
  const ic = {
    eye: await icon(fa.FaEye, HEX.lt1), users: await icon(fa.FaUsers, HEX.lt1), clock: await icon(fa.FaHourglassHalf, HEX.lt1),
    check: await icon(fa.FaCheck, HEX.lt1), layer: await icon(fa.FaLayerGroup, HEX.lt1), user: await icon(fa.FaUserSecret, HEX.lt1),
    cube: await icon(fa.FaCubes, HEX.lt1), bolt: await icon(fa.FaBolt, HEX.lt1), flask: await icon(fa.FaFlask, HEX.lt1),
  };
  function iconBadge(slide, data, x, y, d = 0.55, fill = C.text2) {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: 'none' }, objectName: name('icon-bg') });
    slide.addImage({ data, x: x + d * 0.25, y: y + d * 0.25, w: d * 0.5, h: d * 0.5, objectName: name('icon'), altText: 'icon' });
  }

  // ================================================================ title
  pres.addSection({ title: 'Opening' });
  let s = pres.addSlide({ masterName: 'UET_TITLE', sectionTitle: 'Opening' });
  s.addText('Participant-Level Visual Evidence Preservation for Multimodal Affective Forecasting in Conversation', { placeholder: 'title' });
  s.addText('Báo cáo học phần: Dự án Khoa Học', { placeholder: 'subtitle' });
  s.addText([
    { text: 'Phạm Trung Hiếu', options: { bold: true, breakLine: true } },
    { text: 'MSV: 23020070', options: { breakLine: true } },
    { text: 'Supervisor: TS. Nguyễn Thị Cẩm Vân', options: { breakLine: true } },
    { text: 'University of Engineering and Technology  ·  Hanoi, 2026' },
  ], { placeholder: 'people' });
  s.addShape(pres.shapes.OVAL, { x: 9.85, y: 1.85, w: 2.9, h: 2.9, fill: { color: C.background1 }, line: { type: 'none' }, objectName: 'logo-disc' });
  s.addImage({ path: path.join(IMG, 'UET_logo.png'), x: 10.0, y: 2.0, w: 2.6, h: 2.6, objectName: 'uet-logo', altText: 'UET logo' });
  s.addNotes('Good morning. My project studies how to forecast the emotion of the next speaker in a multi-party video conversation, and argues that visual evidence should be kept separate for each participant until the model fuses it with speech and scene information.');

  pres.addSection({ title: 'Problem' });
  // ================================================================ 1. motivation
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Problem' });
  s.addText('Forecasting an emotion that has not happened yet', { placeholder: 'title' });
  const rows = [
    [ic.eye, 'Recognition sees its target', 'Emotion recognition labels an utterance that is already observed, together with its speaker.'],
    [ic.clock, 'Forecasting does not', 'The next turn, its words, voice, face and even its speaker are unknown when we predict.'],
    [ic.users, 'Evidence is spread over people', 'Edited videos alternate between speaker and listeners; the useful cue may be on a listener\'s face.'],
  ];
  rows.forEach(([ico, h, b], i) => {
    const y = 1.5 + i * 1.6;
    iconBadge(s, ico, 0.6, y, 0.6);
    text(s, h, { x: 1.4, y: y - 0.05, w: 4.4, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
    text(s, b, { x: 1.4, y: y + 0.4, w: 4.4, h: 0.95, fontSize: 14, color: C.text1, valign: 'top' });
  });
  s.addImage({ path: path.join(IMG, 'diag_motivation.png'), x: 6.2, y: 1.75, w: 6.5, h: 6.5 / 2.825, objectName: 'fig-motivation', altText: 'Turn-level aggregation versus participant-level preservation' });
  text(s, 'Turn-level fusion compresses each turn into one vector, so the person with the most screen time dominates. Keeping one token per person and turn lets the model use the listener\'s reaction.',
    { x: 6.2, y: 4.25, w: 6.5, h: 1.0, fontSize: 13, italic: true, color: '4D5A66', valign: 'top' });
  s.addNotes('Recognition and forecasting differ in what is observed. In forecasting, the target turn has not happened and in Hi-EF we do not even know who will speak next. In edited TV conversations the camera cuts between speaker and listeners, so the cue that best predicts the next response may sit on a listener. Existing models compress each turn into one vector, and the dominant face wins.');

  // ================================================================ 2. distributed evidence
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Problem' });
  s.addText('Visual evidence in Hi-EF is distributed across people', { placeholder: 'title' });
  const stats = [
    ['47.2%', 'of samples show three or more people', 'a nominally dyadic task with extra participants'],
    ['87.9%', 'of responders are already visible in clips I–III', 'their earlier reactions can be observed'],
    ['0.7%', 'of samples show A and B in the same frame', 'shot/reverse-shot: evidence arrives at different moments'],
    ['38.6%', 'of earlier speakers are a third person', 'turn order alone does not reveal the responder'],
  ];
  stats.forEach(([n, l, sub], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.45 + Math.floor(i / 2) * 2.35;
    card(s, x, y, 5.95, 2.1);
    text(s, n, { x: x + 0.35, y: y + 0.3, w: 2.3, h: 1.0, fontFace: 'Cambria', fontSize: 44, bold: true, color: i < 2 ? C.accent1 : C.text2, valign: 'middle' });
    text(s, l, { x: x + 2.75, y: y + 0.35, w: 2.95, h: 0.9, fontSize: 16, bold: true, color: C.text1, valign: 'middle' });
    text(s, sub, { x: x + 0.35, y: y + 1.35, w: 5.3, h: 0.5, fontSize: 13, color: '4D5A66', valign: 'top' });
  });
  text(s, 'Turn-level aggregation mixes these sources: a mismatch between the turn as a unit of time and the participant as a source of evidence.',
    { x: 0.6, y: 6.25, w: 12.1, h: 0.5, fontSize: 14, italic: true, color: C.text2 });
  s.addNotes('Before building a model, we checked whether the premise holds. Almost half of the samples show at least three people. The future responder is already visible in nearly 88% of the samples, but almost never in the same frame as the speaker. And in more than a third of the cases the earlier speaker is someone else entirely, so we cannot simply guess the responder from turn order. This is what we call the turn–participant mismatch.');

  // ================================================================ 3. RQs
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Problem' });
  s.addText('One claim, four research questions', { placeholder: 'title' });
  card(s, 0.6, 1.35, 12.1, 0.95, 'DCE9F6');
  text(s, [{ text: 'Central claim  ', options: { bold: true, color: C.text2 } },
    { text: 'When the responder is unknown, preserving participant-separated visual evidence until fusion forecasts emotions better than turn-level aggregation.', options: { color: C.text1 } }],
    { x: 0.9, y: 1.4, w: 11.5, h: 0.85, fontSize: 16, valign: 'middle' });
  const rqs = [
    ['RQ1', 'Effectiveness', 'Does participant-level evidence improve forecasting?', 'H1  PartiSet beats retrained ViT models and a VLM'],
    ['RQ2', 'Source of the gain', 'Features, capacity, or evidence organisation?', 'H2  With matched features and tokens, separation still wins'],
    ['RQ3', 'Whose evidence', 'Do listeners and earlier turns matter; must we know the responder?', 'H3  Listener content counts; identity is not needed'],
    ['RQ4', 'Generality, cost', 'Does it hold on MELD and at low cost?', 'H4  UAR advantage on MELD; much lighter fusion'],
  ];
  rqs.forEach(([k, h, q, hyp], i) => {
    const x = 0.6 + i * 3.08;
    card(s, x, 2.6, 2.9, 3.95);
    badge(s, k, x + 0.25, 2.85, 0.75);
    text(s, h, { x: x + 0.25, y: 3.75, w: 2.45, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
    text(s, q, { x: x + 0.25, y: 4.2, w: 2.45, h: 1.1, fontSize: 14, color: C.text1, valign: 'top' });
    text(s, hyp, { x: x + 0.25, y: 5.35, w: 2.45, h: 1.05, fontSize: 13, italic: true, color: C.accent5, valign: 'top' });
  });
  s.addNotes('The project is organised around one central claim, split into four falsifiable hypotheses. RQ1 asks whether the approach works; RQ2 asks where the gain comes from; RQ3 asks whose evidence matters and whether we need to identify the responder; RQ4 asks about generality and cost. Each result slide answers one of these.');

  pres.addSection({ title: 'Method' });
  // ================================================================ 4. architecture
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Method' });
  s.addText('PartiSet: one token per participant and turn', { placeholder: 'title' });
  s.addImage({ path: path.join(IMG, 'diag_architecture.png'), x: 1.0, y: 1.3, w: 11.3, h: 11.3 / 2.373, objectName: 'fig-architecture', altText: 'PartiSet architecture' });
  const chips = [['15 evidence tokens + a query', 'three face tokens, one speech and one scene token per turn'],
    ['2 set-attention layers', 'no positional encoding; turn embeddings carry order'],
    ['0.71M parameters', 'compact fusion on precomputed features']];
  chips.forEach(([h, b], i) => {
    const x = 0.6 + i * 4.1;
    text(s, [{ text: h, options: { bold: true, color: C.text2, breakLine: true } }, { text: b, options: { color: '4D5A66', fontSize: 12 } }],
      { x, y: 6.15, w: 3.9, h: 0.7, fontSize: 14, valign: 'top' });
  });
  s.addNotes('PartiSet has three stages. Faces of the three observed turns are grouped into anonymous participants. Each participant-turn cell is attention-pooled into one token, giving three face tokens per turn, plus a speech and a scene token. A small set encoder with two attention layers reads all 15 tokens through a learned query and predicts the responder\'s emotion. The whole fusion model has 0.71 million parameters.');

  // ================================================================ 5. grouping
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Method' });
  s.addText('Grouping participants without identity labels', { placeholder: 'title' });
  s.addImage({ path: path.join(IMG, 'diag_grouping.png'), x: 0.75, y: 1.45, w: 11.8, h: 11.8 / 3.731, objectName: 'fig-grouping', altText: 'Participant grouping and slot assignment' });
  const props = [[ic.user, 'Anonymous, sample-local', 'ArcFace embeddings clustered within each sample; no names, no annotations.'],
    [ic.layer, 'Slots by visibility', 'A = most visible in the last turn, L = second (listener proxy), O = everyone else.'],
    [ic.cube, 'Fixed, compact structure', 'Empty cells get an absence token, so every sample has the same nine face tokens.']];
  props.forEach(([ico, h, b], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 4.95, 3.9, 1.75);
    iconBadge(s, ico, x + 0.25, 5.15, 0.55);
    text(s, h, { x: x + 0.95, y: 5.15, w: 2.8, h: 0.55, fontSize: 16, bold: true, color: C.text2, valign: 'middle' });
    text(s, b, { x: x + 0.25, y: 5.8, w: 3.45, h: 0.8, fontSize: 13, color: C.text1, valign: 'top' });
  });
  s.addNotes('The grouping step uses only what is observed. Faces are embedded with ArcFace and clustered inside each sample, so the method needs no identity labels. Clusters are ranked by how often they appear in the last observed clip: the most visible becomes slot A, the second becomes the listener slot L, and all others share slot O. Slot L is only a proxy for a possible responder; we never use the target clip.');

  // ================================================================ 6. evaluation design
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Method' });
  s.addText('Evaluation design: episodes as the unit of evidence', { placeholder: 'title' });
  const ds = [['Hi-EF', '2,830 samples · 53 TV episodes · 7 emotions', 'episode-disjoint split 1,993 / 428 / 409; 5-fold CV on 45 development episodes'],
    ['MELD (forecasting windows)', '5,405 / 595 / 1,341 windows', 'official dialogue partitions; target speaker differs from the previous one'],
    ['Metrics and inference', 'UAR (primary) and WAR', '95% intervals by resampling whole episodes; controls retrained with the same folds and seeds']];
  ds.forEach(([h, a, b], i) => {
    const y = 1.4 + i * 1.75;
    card(s, 0.6, y, 5.6, 1.55);
    text(s, h, { x: 0.85, y: y + 0.15, w: 5.1, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
    text(s, a, { x: 0.85, y: y + 0.55, w: 5.1, h: 0.35, fontSize: 14, bold: true, color: C.accent1 });
    text(s, b, { x: 0.85, y: y + 0.9, w: 5.1, h: 0.6, fontSize: 13, color: C.text1, valign: 'top' });
  });
  s.addImage({ path: path.join(IMG, 'diag_protocol.png'), x: 6.6, y: 1.55, w: 6.1, h: 6.1 / 2.067, objectName: 'fig-protocol', altText: 'Episode-level evaluation protocol' });
  text(s, 'Samples of one episode share characters and scenes, so all uncertainty is computed over episodes, not samples. The 45-episode cross-validation carries the controlled comparisons.',
    { x: 6.6, y: 4.75, w: 6.1, h: 1.2, fontSize: 13, italic: true, color: '4D5A66', valign: 'top' });
  s.addNotes('We evaluate on Hi-EF and on a forecasting version of MELD. Because consecutive Hi-EF samples share clips, every split is made by episode, and all confidence intervals resample whole episodes. The main metric is UAR, which weights every emotion equally. Every controlled variant is retrained from scratch with the same folds, seeds and early-stopping episodes as the full model.');

  pres.addSection({ title: 'Results' });
  // ================================================================ 7. RQ1 main result
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Results' });
  s.addText('RQ1  PartiSet forecasts best on the Hi-EF test set', { placeholder: 'title' });
  const models = [['Qwen2.5-VL zero-shot', 15.75, 1], ['Qwen2.5-VL few-shot', 17.80, 1], ['ViT Avg/LSTM+Trans', 19.01, 0], ['ViT F,B,S,T', 20.82, 0],
    ['ViT Baseline', 21.30, 2], ['ViT F,B,S', 21.62, 0], ['ViT F,B,S,A', 22.72, 0], ['ViT Avg/Avg', 22.84, 0], ['ViT Trans/Avg', 24.23, 0], ['PartiSet', 25.24, 3]];
  familyBars(s, models.map((m) => m[0]), models.map((m) => m[1]), models.map((m) => m[2]), [HEX.accent4, HEX.accent3, HEX.accent2, HEX.accent1],
    { x: 0.5, y: 1.3, w: 7.3, h: 5.45, max: 30, unit: 5, title: 'UAR (%) on the Hi-EF test set (409 samples)' });
  const call = [['+3.94', 'UAR points over the ViT Baseline', '95% CI [1.22, 7.91]; better in 6 of 8 test episodes'],
    ['+5.13', 'WAR points over the ViT Baseline', '36.43% vs. 31.30% accuracy'],
    ['+5.35', 'UAR points on 45 development episodes', 'CI [3.20, 7.41]; better in 32 of 45 episodes']];
  call.forEach(([n, l, sub], i) => {
    const y = 1.45 + i * 1.75;
    card(s, 8.1, y, 4.6, 1.55);
    text(s, n, { x: 8.35, y: y + 0.2, w: 1.75, h: 0.75, fontFace: 'Cambria', fontSize: 32, bold: true, color: C.accent1, valign: 'middle' });
    text(s, l, { x: 10.1, y: y + 0.2, w: 2.45, h: 0.75, fontSize: 14, bold: true, color: C.text1, valign: 'middle' });
    text(s, sub, { x: 8.35, y: y + 1.0, w: 4.2, h: 0.45, fontSize: 12, color: '4D5A66', valign: 'top' });
  });
  s.addNotes('On the held-out Hi-EF test set PartiSet reaches 25.24% UAR and 36.43% WAR, the best values among all ten models: seven retrained ViT configurations and Qwen2.5-VL used zero-shot and few-shot. The gain over the ViT Baseline is about 4 UAR points and 5 WAR points, and it holds at the episode level. On the 45 development episodes the advantage is 5.35 points.');

  // ================================================================ 8. RQ1 robustness
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Results' });
  s.addText('RQ1  The advantage holds across episodes and seeds', { placeholder: 'title' });
  s.addImage({ path: path.join(IMG, 'fig_forest_main.png'), x: 0.5, y: 1.3, w: 7.6, h: 7.6 / 1.828, objectName: 'fig-forest', altText: 'Paired differences with episode-level confidence intervals' });
  const pts = [[ic.check, 'Intervals exclude zero', 'against the ViT Baseline, four of seven ViT configurations and the zero-shot VLM'],
    [ic.users, '29 of 45 episodes', 'favour PartiSet over the Baseline that uses the same features'],
    [ic.flask, 'No seed overlap', 'every PartiSet seed (23.9–25.6% UAR) lies above every Baseline seed (≤ 22.3%)']];
  pts.forEach(([ico, h, b], i) => {
    const y = 1.5 + i * 1.7;
    iconBadge(s, ico, 8.45, y, 0.55);
    text(s, h, { x: 9.2, y: y - 0.02, w: 3.5, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
    text(s, b, { x: 9.2, y: y + 0.45, w: 3.5, h: 0.95, fontSize: 13, color: C.text1, valign: 'top' });
  });
  s.addNotes('Here each point is a paired difference with a 95% interval from resampling whole episodes; filled points exclude zero. The gain is not driven by a few episodes or a lucky seed: PartiSet wins in 29 of 45 development episodes against the feature-matched Baseline, and all of its seeds lie above all Baseline seeds. Against the strongest ViT configuration on the small test set the interval includes zero, which is why the 45-episode cross-validation is our main evidence.');

  // ================================================================ 9. RQ2
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Results' });
  s.addText('RQ2  The gain comes from organising evidence by person', { placeholder: 'title' });
  familyBars(s, ['Baseline, original features', 'Baseline, PartiSet features', 'PartiSet'], [21.27, 23.25, 26.62], [0, 1, 2], [HEX.accent2, HEX.accent6, HEX.accent1],
    { x: 0.5, y: 1.3, w: 6.0, h: 3.9, max: 30, unit: 5, dir: 'col', title: 'Same features, different organisation (UAR %, dev. CV)' });
  text(s, [{ text: '+1.98', options: { bold: true, color: C.accent2 } }, { text: ' from better features,  ', options: {} },
    { text: '+3.37', options: { bold: true, color: C.accent1 } }, { text: ' [1.70, 4.85] from representation and fusion', options: {} }],
    { x: 0.7, y: 5.35, w: 5.7, h: 0.6, fontSize: 14, color: C.text1 });
  familyBars(s, ['Replicated pooling', 'Random grouping', 'Faces pooled per clip', 'Grouped by participant'], [24.87, 25.04, 25.80, 26.24], [0, 0, 0, 1], [HEX.accent4, HEX.accent1],
    { x: 6.85, y: 1.3, w: 5.95, h: 3.9, max: 30, unit: 5, title: 'Same features, tokens and frames (UAR %, 10 seeds)' });
  text(s, 'At an equal token budget, grouping faces by participant beats replicated pooling by +1.37 [0.23, 2.56] and random grouping by +1.20 [0.00, 2.43]. Removing or swapping role labels changes UAR by less than 0.7 points.',
    { x: 7.05, y: 5.35, w: 5.65, h: 1.3, fontSize: 13, color: C.text1, valign: 'top' });
  s.addNotes('First, we fed the Baseline with PartiSet\'s own features. That explains about 2 points; the remaining 3.4 points come from how PartiSet organises and fuses the evidence. Second, keeping features, token count and frames fixed, we only changed how faces are distributed over slots. Grouping by participant beats replicated pooling and random grouping, which do not differ from each other. Role labels themselves matter little: it is the separation that counts.');

  // ================================================================ 10. RQ3
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Results' });
  s.addText('RQ3  Listener content matters, responder identity does not', { placeholder: 'title' });
  familyBars(s, ['From another sample (sham)', 'Replaced by slot O', 'Listener slot emptied', 'Own listener slot'], [23.36, 23.98, 24.51, 26.24], [0, 0, 0, 1], [HEX.accent4, HEX.accent1],
    { x: 0.5, y: 1.3, w: 7.0, h: 4.4, max: 30, unit: 5, title: 'Retrained listener controls (UAR %, 10 seeds, same token count)' });
  text(s, 'Each control is trained and evaluated under the same change, so a drop reflects missing information, not a test-time shift.',
    { x: 0.7, y: 5.85, w: 6.7, h: 0.7, fontSize: 13, italic: true, color: '4D5A66', valign: 'top' });
  const r3 = [['−2.88', 'UAR with a sham listener', 'CI [−4.22, −1.39]; even below an empty slot (−1.15)'],
    ['26.44 vs 26.62', 'oracle responder vs. visibility proxy', 'knowing who will speak brings no aggregate gain'],
    ['26.62 vs 24.86', 'listener from all turns vs. clip III only', 'earlier turns add complementary evidence']];
  r3.forEach(([n, l, sub], i) => {
    const y = 1.45 + i * 1.75;
    card(s, 7.85, y, 4.85, 1.55);
    text(s, n, { x: 8.1, y: y + 0.15, w: 4.4, h: 0.55, fontFace: 'Cambria', fontSize: 26, bold: true, color: C.accent1, valign: 'middle' });
    text(s, l, { x: 8.1, y: y + 0.7, w: 4.4, h: 0.35, fontSize: 14, bold: true, color: C.text1 });
    text(s, sub, { x: 8.1, y: y + 1.05, w: 4.4, h: 0.4, fontSize: 12, color: '4D5A66', valign: 'top' });
  });
  s.addNotes('If the listener slot only added capacity, any content would do. It does not: emptying it, filling it with the other participants, or taking the listener from another conversation all lower UAR, and the sham listener is the worst, even below an empty slot. At the same time, placing the true responder in the slot does not help, and listener evidence from earlier turns complements the last turn. What matters is keeping the evidence of the people in this conversation, not identifying them.');

  // ================================================================ 11. RQ4
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Results' });
  s.addText('RQ4  Holds on MELD in UAR, at a fraction of the cost', { placeholder: 'title' });
  familyBars(s, ['ViT Baseline', 'ViT Trans/Avg', 'PartiSet'], [15.27, 16.42, 16.85], [0, 1, 2], [HEX.accent2, HEX.accent4, HEX.accent1],
    { x: 0.5, y: 1.3, w: 5.6, h: 3.3, max: 20, unit: 5, dir: 'col', title: 'MELD test UAR (%), supervised models' });
  card(s, 0.6, 4.85, 5.4, 1.85);
  text(s, [{ text: 'Why WAR differs on MELD', options: { bold: true, color: C.text2, breakLine: true } },
    { text: 'The ViT Baseline predicts neutral for 90.8% of windows and recalls none of five classes; PartiSet predicts neutral for 70.5% and recalls angry, happy, fear and surprise.', options: { fontSize: 13, color: C.text1 } }],
    { x: 0.85, y: 5.0, w: 4.95, h: 1.6, fontSize: 15, valign: 'top' });
  slideEff(s);
  s.addNotes('On MELD, PartiSet has the highest UAR among the supervised models. WAR tells a different story because MELD is dominated by neutral: the Baseline answers neutral for 91% of windows, close to a trivial classifier, while PartiSet spreads its predictions over more classes. On cost, the fusion stage is 48 times smaller and needs 63 to 111 times fewer FLOPs than the ViT Baseline.');

  function slideEff(sl) {
    const cats = ['Peak GPU memory', 'Forward + backward', 'Forward time', 'FLOPs per sample', 'Parameters'];
    sl.addChart(pres.charts.BAR, [{ name: 'reduction', labels: cats, values: [4.1, 13.1, 15.3, 62.9, 48.0] }], {
      barDir: 'bar', chartColors: [HEX.accent1], showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0"×"',
      valAxisMinVal: 0, valAxisMaxVal: 80, valAxisMajorUnit: 20, barGapWidthPct: 50, ...CHART_TXT,
      x: 6.45, y: 1.3, w: 6.3, h: 4.4, showTitle: true, title: 'Fusion stage: reduction vs. ViT Baseline (times)', objectName: name('chart'),
    });
    text(sl, '34.1M → 0.71M parameters; 1.9 GFLOPs → 17–30 MFLOPs per sample (63–111× depending on face frames).',
      { x: 6.65, y: 5.85, w: 6.05, h: 0.7, fontSize: 13, color: '4D5A66', valign: 'top' });
  }

  pres.addSection({ title: 'Conclusion' });
  // ================================================================ 12. conclusion
  s = pres.addSlide({ masterName: 'UET_CONTENT', sectionTitle: 'Conclusion' });
  s.addText('Preserve the sources, let fusion decide', { placeholder: 'title' });
  const ver = [['H1', 'Best Hi-EF UAR and WAR; gains hold across episodes and seeds'],
    ['H2', 'Separation by participant beats pooling and random grouping at equal tokens'],
    ['H3', 'Listener content contributes; responder identity is unnecessary'],
    ['H4', 'Best supervised UAR on MELD; fusion 48× smaller']];
  ver.forEach(([h, t], i) => {
    const y = 1.45 + i * 1.12;
    iconBadge(s, ic.check, 0.6, y, 0.55, C.accent1);
    text(s, [{ text: h + '  supported   ', options: { bold: true, color: C.text2 } }, { text: t, options: { color: C.text1 } }],
      { x: 1.35, y: y - 0.05, w: 5.6, h: 0.7, fontSize: 14, valign: 'middle' });
  });
  card(s, 7.3, 1.35, 5.4, 2.4, 'DCE9F6');
  text(s, [{ text: 'Take-away', options: { bold: true, color: C.text2, breakLine: true } },
    { text: 'When the responder is unknown, keep each person\'s evidence apart until fusion; the model learns which source matters from the content itself.', options: { color: C.text1, fontSize: 15 } }],
    { x: 7.6, y: 1.55, w: 4.85, h: 2.0, fontSize: 17, valign: 'top' });
  card(s, 7.3, 3.95, 5.4, 2.75);
  text(s, [{ text: 'Next steps', options: { bold: true, color: C.text2, breakLine: true } },
    { text: 'Stronger participant-level affect recognition (oracle: 27.4 → 39.2 UAR)', options: { bullet: true, breakLine: true } },
    { text: 'Models of emotional change between participants', options: { bullet: true, breakLine: true } },
    { text: 'Unedited recordings and longer conversation histories', options: { bullet: true } }],
    { x: 7.6, y: 4.15, w: 4.85, h: 2.4, fontSize: 14, color: C.text1, valign: 'top', paraSpaceAfter: 6 });
  text(s, 'Limitation: the Hi-EF test set has 8 episodes, so controlled comparisons rely on 45-episode cross-validation.',
    { x: 0.6, y: 6.05, w: 6.4, h: 0.65, fontSize: 12, italic: true, color: '4D5A66', valign: 'top' });
  s.addNotes('All four hypotheses are supported. The broader lesson is a representation principle: preserve the sources of evidence and let fusion decide which one matters. The main remaining difficulty is recovering participants\' affective states and anticipating changes of emotion, which points to stronger participant-level affect recognition as the next step.');

  // ================================================================ closing
  s = pres.addSlide({ masterName: 'UET_CLOSING', sectionTitle: 'Conclusion' });
  s.addText('Thank you', { placeholder: 'title' });
  s.addText('Questions and discussion', { placeholder: 'body' });
  s.addShape(pres.shapes.OVAL, { x: 6.07, y: 5.0, w: 1.2, h: 1.2, fill: { color: C.background1 }, line: { type: 'none' }, objectName: 'logo-disc-closing' });
  s.addImage({ path: path.join(IMG, 'UET_logo.png'), x: 6.17, y: 5.1, w: 1.0, h: 1.0, objectName: 'uet-logo-closing', altText: 'UET logo' });
  s.addNotes('Thank you for your attention. I am happy to take questions.');

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log('wrote', OUT);
})();
