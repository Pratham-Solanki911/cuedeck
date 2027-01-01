// SPDX-License-Identifier: MIT OR Apache-2.0
'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const assert = require('node:assert');
const { OpenDjEngine } = require('./index.js');

function ensureFixtureWav(preferredPath, fallbackName, bpm, toneHz) {
  if (fs.existsSync(preferredPath)) {
    return { filePath: preferredPath, temp: false };
  }
  const sr = 48000;
  const durationSec = 8;
  const totalFrames = sr * durationSec;
  const dataBytes = totalFrames * 4;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVEfmt ', 8);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(2, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 4, 28);
  buf.writeUInt16LE(4, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);

  const fpb = Math.round((60 * sr) / bpm);
  for (let n = 0; n < totalFrames; n++) {
    const t = n / sr;
    const tb = (n % fpb) / sr;
    const kick = Math.exp(-tb * 26) * Math.sin(2 * Math.PI * 62 * tb);
    const tone = 0.25 * Math.sin(2 * Math.PI * toneHz * t);
    const s = Math.max(-1, Math.min(1, 0.65 * kick + tone));
    const i16 = Math.round(s * 32767);
    buf.writeInt16LE(i16, 44 + n * 4);
    buf.writeInt16LE(i16, 44 + n * 4 + 2);
  }
  const outPath = path.join(os.tmpdir(), fallbackName);
  fs.writeFileSync(outPath, buf);
  return { filePath: outPath, temp: true };
}

async function main() {
  const devices = OpenDjEngine.enumerateAudioDevices();
  console.log('Enumerated Audio Devices:', devices.length, devices.map((d) => d.name));
  assert(Array.isArray(devices), 'devices array');

  const engine = new OpenDjEngine({
    sampleRate: 48000,
    bufferFrames: 128,
    preferHardwareAudio: true,
    requireExplicitApprove: true,
  });

  const fx1 = ensureFixtureWav(
    path.resolve(__dirname, '..', '..', '..', 'tracks', 'track1.wav'),
    'cuedeck_smoke_a.wav',
    128.0,
    220.0
  );
  const fx2 = ensureFixtureWav(
    path.resolve(__dirname, '..', '..', '..', 'tracks', 'track2.wav'),
    'cuedeck_smoke_b.wav',
    126.0,
    330.0
  );
  const t1Path = fx1.filePath;
  const t2Path = fx2.filePath;

  const [loadedA, loadedB] = await Promise.all([
    engine.loadTrack('A', t1Path, true),
    engine.loadTrack('B', t2Path, true),
  ]);

  console.log(
    'Loaded Deck A:',
    loadedA.metadata.title,
    '| BPM:',
    loadedA.detectedBpm.toFixed(2),
    '| LUFS:',
    loadedA.metadata.integratedLufs.toFixed(2),
    '| Trim dB:',
    loadedA.metadata.autogainTrimDb.toFixed(2),
    '| Mipmaps:',
    loadedA.mipmaps.map(
      (m) =>
        `L${m.level}(${m.samplesPerTexel}spt):${m.texelCount}[f32=${m.packedF32.length},rgba16f=${m.rgba16fSpectral.length}]`
    )
  );
  console.log(
    'Loaded Deck B:',
    loadedB.metadata.title,
    '| BPM:',
    loadedB.detectedBpm.toFixed(2),
    '| LUFS:',
    loadedB.metadata.integratedLufs.toFixed(2),
    '| Trim dB:',
    loadedB.metadata.autogainTrimDb.toFixed(2),
    '| Mipmaps:',
    loadedB.mipmaps.map((m) => `L${m.level}(${m.samplesPerTexel}spt):${m.texelCount}`)
  );

  assert.strictEqual(loadedA.mipmaps.length, 4);
  assert.deepStrictEqual(
    loadedA.mipmaps.map((m) => m.samplesPerTexel),
    [128, 512, 4096, 32768]
  );
  assert(loadedA.mipmaps[0].packedF32 instanceof Float32Array);
  assert.strictEqual(loadedA.mipmaps[0].packedF32.length, loadedA.mipmaps[0].texelCount * 6);
  assert(loadedA.mipmaps[0].rgba16fSpectral instanceof Uint16Array);
  assert.strictEqual(loadedA.mipmaps[0].rgba16fSpectral.length, loadedA.mipmaps[0].texelCount * 4);
  assert(Array.isArray(loadedA.phrases) && loadedA.phrases.length >= 1, 'real phrases array');
  assert(Array.isArray(loadedA.acousticBars) && loadedA.acousticBars.length >= 2, 'acousticBars');
  assert(typeof loadedA.optimalMixInBar === 'number' && typeof loadedA.optimalMixOutBar === 'number');
  console.log(
    'Deck A Phrases:',
    loadedA.phrases.map((p) => p.label),
    '| AcousticBars:',
    loadedA.acousticBars.length,
    '| MixIn/Out:',
    loadedA.optimalMixInBar,
    loadedA.optimalMixOutBar
  );

  const transition = engine.analyzeDeckTransition('A', 'B', 16, '8A', '3A');
  assert(transition.choreographyLanes.length >= 6, 'choreographyLanes');
  assert.strictEqual(transition.recommendedKeyShiftSemitones, -1, '3A -> 8A is -1st');

  const choreoTxId = engine.stageCustomChoreography(
    'A',
    16,
    16,
    'Smoke Custom Choreography',
    transition.choreographyLanes
  );
  assert(choreoTxId.startsWith('choreo_'));
  engine.abortTransaction(choreoTxId);

  const recPath = path.join(os.tmpdir(), 'opendj_napi_smoke_rec.wav');
  try { fs.unlinkSync(recPath); } catch {}
  engine.startRecording(recPath);
  assert.strictEqual(engine.isRecording, true);

  await new Promise((r) => setTimeout(r, 50));

  const batchCount = engine.dispatchCommandsBatch([
    { type: 'set_pitch_ratio', deck: 'deck_a', ratio: 1.02 },
    { type: 'set_key_lock', deck: 'deck_a', enabled: true },
    { type: 'set_stem_gain', deck: 'deck_a', stem: 'bass', gain: 0.0 },
    { type: 'set_dub_echo_send', deck: 'deck_a', send: 0.35 },
    { type: 'set_auto_carve', enabled: true, vocalDuckDb: 3.5, bassDuckDb: 4.0 },
    { type: 'play_toggle', deck: 'deck_a', shift_override: true },
    { type: 'auto_loop', deck: 'deck_a', beats: 4.0 },
  ]);
  assert.strictEqual(batchCount, 7, 'dispatchCommandsBatch must return count');

  const staged = engine.stageTransaction({
    tx_id: 'node_smoke_tx1',
    anchor: { reference_deck: 'deck_a', bar: 4, beat: 1, quantize_grid: 'bar' },
    envelopes: [
      { target: 'deck_b.transport', start_beat_offset: 0.0, op: 'play' },
      {
        target: 'deck_b.fader',
        start_beat_offset: 0.0,
        duration_beats: 8.0,
        from: 0.0,
        to: 1.0,
        curve: 's_curve',
      },
    ],
  });
  assert.strictEqual(staged.status, 'staged', 'must stage without auto-arming by default');
  engine.approveTransaction('node_smoke_tx1');

  await new Promise((r) => setTimeout(r, 300));

  const vis = engine.pollVisualAnalysis();
  assert(vis.spectrumDb instanceof Float32Array && vis.spectrumDb.length === 64);
  assert(vis.vectorscopePairs instanceof Float32Array && vis.vectorscopePairs.length === 256);
  assert(
    typeof vis.phaseCorrelation === 'number' &&
      vis.phaseCorrelation >= -1 &&
      vis.phaseCorrelation <= 1 &&
      Math.abs(vis.phaseCorrelation) > 0.01,
    `Expected live non-zero phaseCorrelation while playing, got ${vis.phaseCorrelation}`
  );
  assert(engine.recordedSeconds > 0, 'recordedSeconds must advance while recording');

  const recSummary = engine.stopRecording();
  assert.strictEqual(engine.isRecording, false);
  assert(recSummary.totalFrames > 0 && recSummary.dataBytes > 0);
  const wavStat = fs.statSync(recPath);
  assert.strictEqual(wavStat.size, recSummary.dataBytes + 44);
  try { fs.unlinkSync(recPath); } catch {}

  const flatBuf = engine.pollTelemetryBuffer();
  assert(flatBuf instanceof Float64Array && flatBuf.length === 96);
  const snap = engine.getSnapshot();
  console.log(
    'Live Telemetry Snapshot:',
    JSON.stringify({
      backend: snap.telemetry.backend_mode,
      sample_clock: snap.telemetry.sample_clock,
      callbacks: snap.telemetry.callbacks_executed,
      xruns: snap.telemetry.xruns,
      latency_us: snap.latency_us,
      phase_correlation: Number(vis.phaseCorrelation.toFixed(3)),
      deckA_playhead: Math.round(snap.telemetry.decks[0].playhead_sample),
      deckA_transport: snap.telemetry.decks[0].transport,
      deckA_on_air_locked: snap.telemetry.decks[0].on_air_locked,
      master_peak_dbfs: Number(snap.telemetry.master_peak_dbfs.toFixed(2)),
      master_dbtp: Number(snap.telemetry.master_true_peak_dbtp.toFixed(2)),
      ghost_tx_status: snap.ghost_transactions.map((t) => ({
        id: t.spec.tx_id,
        status: t.status,
      })),
    })
  );
  const maxAllowedXruns = process.env.CI ? 5 : 0;
  assert(
    snap.telemetry.xruns <= maxAllowedXruns,
    `Expected xruns <= ${maxAllowedXruns}, got ${snap.telemetry.xruns}`
  );
  assert.strictEqual(snap.telemetry.decks[0].playhead_sample > 0, true);
  assert.strictEqual(snap.auto_carve.enabled, true, 'auto_carve enabled in snapshot');
  assert(typeof engine.activeSampleRate === 'number' && engine.activeSampleRate >= 8000);
  assert.strictEqual(snap.active_sample_rate, engine.activeSampleRate);
  assert('backend_error' in snap && (engine.backendError === null || typeof engine.backendError === 'string'));

  // Verify live Cross-Deck Auto-Carve on real simultaneous Deck A + Deck B playback with positive duck dB inputs
  engine.dispatchCommand({ type: 'set_stem_gain', deck: 'deck_a', stem: 'bass', gain: 1.0 });
  engine.dispatchCommand({ type: 'play_toggle', deck: 'deck_b', shift_override: true });
  await new Promise((r) => setTimeout(r, 250));
  const overlapSnap = engine.getSnapshot();
  console.log('Auto-Carve Overlap Status:', JSON.stringify(overlapSnap.auto_carve));
  assert(
    overlapSnap.auto_carve.active_vocal_duck_db < -0.5 ||
      overlapSnap.auto_carve.active_bass_duck_db < -0.5,
    `Expected live non-zero Auto-Carve ducking on overlapping Deck A + Deck B, got ${JSON.stringify(overlapSnap.auto_carve)}`
  );

  const nullMode = engine.setAudioBackendMode('null_clock');
  assert.strictEqual(nullMode, 'null_clock');
  const backShared = engine.setAudioBackendMode('wasapi_shared');
  assert(['wasapi_shared', 'wasapi_exclusive', 'core_audio', 'pipe_wire_alsa', 'null_clock'].includes(backShared));

  engine.dispatchCommand({ type: 'panic_override' });
  await new Promise((r) => setTimeout(r, 40));
  const postPanic = engine.getSnapshot();
  assert.strictEqual(postPanic.telemetry.manual_override_active, true);

  // Verify zero-alloc region overdub stem load + set_overdub_params + snapshot overdubs metadata
  const ovFx = ensureFixtureWav(
    path.join(os.tmpdir(), 'cuedeck_smoke_overdub_missing.wav'),
    'cuedeck_smoke_overdub.wav',
    128.0,
    660.0
  );
  engine.loadDeckOverdub('A', 0, ovFx.filePath, 0.0, 0.85, 'AI Lead Guitar', 'electric_guitar');
  await new Promise((r) => setTimeout(r, 150));
  engine.dispatchCommand({ type: 'set_overdub_params', deck: 'deck_a', slot: 0, gain: 0.9, muted: false });
  await new Promise((r) => setTimeout(r, 40));
  const ovSnap = engine.getSnapshot();
  const ov0 = ovSnap.telemetry.decks[0].overdubs[0];
  assert.strictEqual(ov0.loaded, true, 'overdub slot 0 should be loaded');
  assert.strictEqual(ov0.label, 'AI Lead Guitar');
  assert.strictEqual(ov0.instrument, 'electric_guitar');
  assert(Math.abs(ov0.gain - 0.9) < 0.02, `expected overdub gain ~0.9, got ${ov0.gain}`);
  engine.dispatchCommand({ type: 'clear_overdub', deck: 'deck_a', slot: 0 });
  if (ovFx.temp) { try { fs.unlinkSync(ovFx.filePath); } catch {} }

  // Verify v0.5.0 TransitionPlan JSON submission (lanes + E4/E5 targets + masker check)
  assert.strictEqual(typeof engine.submitTransitionPlan, 'function', 'submitTransitionPlan must be exported');
  engine.abortTransaction('node_smoke_tx1');
  const planJson = JSON.stringify({
    schema_version: 'cddp-automation/0.2',
    plan_id: '01SMOKEPLAN00000000000000',
    anchor_deck: 'DeckA',
    anchor_bar: 12,
    technique: 'eq_swap',
    technique_params: { fade_bars: 8 },
    lanes: [
      {
        deck: 'DeckA',
        target: 'fader',
        keyframes: [
          { beat_offset: 0.0, value: 1.0, curve: 's_curve' },
          { beat_offset: 16.0, value: 0.0, curve: 's_curve' },
        ],
      },
      {
        deck: 'DeckB',
        target: 'fader',
        keyframes: [
          { beat_offset: 0.0, value: 0.0, curve: 's_curve' },
          { beat_offset: 16.0, value: 1.0, curve: 's_curve' },
        ],
      },
      {
        deck: 'DeckB',
        target: 'unmask_depth_db',
        keyframes: [
          { beat_offset: 0.0, value: 0.0, curve: 'linear' },
          { beat_offset: 8.0, value: 4.5, curve: 'linear' },
          { beat_offset: 16.0, value: 0.0, curve: 'linear' },
        ],
      },
      {
        deck: 'DeckA',
        target: 'room_send_db',
        keyframes: [
          { beat_offset: 0.0, value: -120.0, curve: 'linear' },
          { beat_offset: 8.0, value: -18.0, curve: 'linear' },
        ],
      },
      {
        deck: 'DeckA',
        target: 'tilt_db_per_oct',
        keyframes: [{ beat_offset: 0.0, value: 1.5, curve: 'linear' }],
      },
      {
        deck: 'DeckA',
        target: 'mixer.master_glue_threshold_db',
        keyframes: [{ beat_offset: 0.0, value: -12.0, curve: 'linear' }],
      },
      {
        deck: 'DeckA',
        target: 'mixer.master_ceiling_dbtp',
        keyframes: [{ beat_offset: 0.0, value: -1.0, curve: 'linear' }],
      },
    ],
    pre_rendered_maskers: [],
    bad_mix_report: null,
  });
  const planAccepted = engine.submitTransitionPlan(planJson);
  assert.strictEqual(planAccepted, true, 'submitTransitionPlan must return true');
  const postPlanSnap = engine.getSnapshot();
  assert(
    postPlanSnap.ghost_transactions.some(
      (t) => typeof t.spec?.summary === 'string' && t.spec.summary.includes('eq_swap')
    ),
    'TransitionPlan choreography must appear in ghost_transactions'
  );
  assert(
    postPlanSnap.telemetry.xruns <= maxAllowedXruns,
    `Expected xruns <= ${maxAllowedXruns} after submitTransitionPlan, got ${postPlanSnap.telemetry.xruns}`
  );

  if (fx1.temp) { try { fs.unlinkSync(fx1.filePath); } catch {} }
  if (fx2.temp) { try { fs.unlinkSync(fx2.filePath); } catch {} }
  console.log('Node .node Addon Smoke Test PASSED!');
  process.exit(0);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
