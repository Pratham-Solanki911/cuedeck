import React, { useEffect, useState } from 'react';
import { BoothEngineState, BoothStore, PreferencesTabId } from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import { PersistedPreferences } from '../bridge/types';
import { CloseGlyph } from './Icons';
import { StudioSelect } from './StudioSelect';

interface PreferencesModalProps {
  state: BoothEngineState;
  store: BoothStore;
  onTracksChanged: () => void;
}

type McpClientProfileId = 'Claude Desktop' | 'Claude Code' | 'Codex CLI' | 'Cursor';

interface MidiDeviceInfo {
  id: string;
  name: string;
  manufacturer: string;
}

const KEYMAP_SUMMARY = [
  { zone: 'Workspaces', keys: 'F1 (Library), F2 (Perform), F3 (Arrange)', action: 'Instant workspace switch' },
  { zone: 'Booth Panels', keys: 'Shift+F2 (4D), Tab (Crate), F4 (Master), Ctrl+, (Prefs)', action: 'Drawers & modals' },
  { zone: 'Deck A (Left)', keys: 'A (Play), S (CUE), D (Sync), F (PFL)', action: 'Shift overrides On-Air Lock' },
  { zone: 'Deck A Pads', keys: '1-4 (Cues), Q/W/E/R (Stems), T/Z/X/C/V, G (A/C)', action: 'Alt+R Momentary Censor' },
  { zone: 'Deck B (Right)', keys: 'J (Play), K (CUE), L (Sync), ; (PFL)', action: 'Shift overrides On-Air Lock' },
  { zone: 'Deck B Pads', keys: '7-0 (Cues), U/I/O/P (Stems), Y/M/,/./\\/, H (B/D)', action: 'Alt+U Momentary Censor' },
  { zone: 'Safety', keys: 'Space UNBOUND in Perform | Shift + Esc', action: 'Focus-Trap & Hardware Panic' },
];

function buildClientConfigSnippets(
  bridgePath: string,
): Record<McpClientProfileId, string> {
  return {
    'Claude Desktop': JSON.stringify(
      {
        mcpServers: {
          cuedeck: {
            command: 'node',
            args: [bridgePath],
            env: { CUEDECK_ENDPOINT: 'http://127.0.0.1:49200/mcp' },
          },
        },
      },
      null,
      2,
    ),
    'Claude Code': JSON.stringify(
      {
        mcpServers: {
          cuedeck: {
            type: 'stdio',
            command: 'node',
            args: [bridgePath],
          },
        },
      },
      null,
      2,
    ),
    'Codex CLI': JSON.stringify(
      {
        mcp_servers: {
          cuedeck: {
            command: 'node',
            args: [bridgePath],
            env: { CUEDECK_ENDPOINT: 'http://127.0.0.1:49200/mcp' },
          },
        },
      },
      null,
      2,
    ),
    Cursor: JSON.stringify(
      {
        mcpServers: {
          cuedeck: {
            command: 'node',
            args: [bridgePath],
          },
        },
      },
      null,
      2,
    ),
  };
}

const TABS: Array<{ id: PreferencesTabId; label: string }> = [
  { id: 'audio', label: 'Audio & Routing' },
  { id: 'controllers', label: 'Controllers & Shortcuts' },
  { id: 'ai', label: 'AI & MCP Bridge' },
  { id: 'library', label: 'Library & Recording' },
];

export const PreferencesModal: React.FC<PreferencesModalProps> = ({
  state,
  store,
  onTracksChanged,
}) => {
  const [prefs, setPrefs] = useState<PersistedPreferences>({
    audioDriverMode: state.audioDriverMode,
    audioDevice: state.audioDevices[0] ?? 'Default System Audio',
    splitCueMono: state.splitCueMono,
    autoGainTargetLufs: -14.0,
    watchedFolders: [],
    recordingsDir: '',
    aiEndpointUrl: 'http://127.0.0.1:11434/v1',
    aiModelName: 'qwen2.5:7b',
    aiApiKey: '',
  });
  const [selectedClient, setSelectedClient] = useState<McpClientProfileId>('Claude Desktop');
  const [copiedClient, setCopiedClient] = useState<McpClientProfileId | null>(null);
  const [mcpBridgePath, setMcpBridgePath] = useState<string>('scripts/mcp-bridge.mjs');
  const clientSnippets = buildClientConfigSnippets(mcpBridgePath);

  const [midiSupported, setMidiSupported] = useState<boolean>(
    typeof navigator !== 'undefined' && typeof navigator.requestMIDIAccess === 'function',
  );
  const [midiDevices, setMidiDevices] = useState<MidiDeviceInfo[]>([]);
  const [midiScanNotice, setMidiScanNotice] = useState<string>('');
  const [midiLearningTarget, setMidiLearningTarget] = useState<string | null>(null);
  const [midiMappings, setMidiMappings] = useState<Record<string, string>>({});
  const [lastMidiPacket, setLastMidiPacket] = useState<string>('');

  useEffect(() => {
    if (!state.preferencesOpen) return;
    void engineBridge.getPreferences().then((loaded) => {
      if (loaded) setPrefs(loaded);
    });
    void engineBridge.getEngineStatus().then((st) => {
      if (st.audioDevices && st.audioDevices.length > 0) {
        store.setAudioDevices(st.audioDevices);
      }
      if (st.mcpBridgePath) {
        setMcpBridgePath(st.mcpBridgePath);
      }
    });
  }, [state.preferencesOpen, store]);

  const scanMidiDevices = async () => {
    if (typeof navigator === 'undefined' || typeof navigator.requestMIDIAccess !== 'function') {
      setMidiSupported(false);
      setMidiDevices([]);
      setMidiScanNotice('WebMIDI API not available in this environment.');
      return;
    }
    setMidiSupported(true);
    try {
      const access = await navigator.requestMIDIAccess();
      const found: MidiDeviceInfo[] = [];
      access.inputs.forEach((input) => {
        found.push({
          id: input.id,
          name: input.name || 'USB MIDI Input',
          manufacturer: input.manufacturer || 'Generic',
        });
        input.onmidimessage = (ev: MIDIMessageEvent) => {
          const data = ev.data;
          if (!data || data.length < 2) return;
          const status = data[0];
          const d1 = data[1];
          const d2 = data[2] ?? 0;
          const ch = (status & 0x0f) + 1;
          const msgType = status & 0xf0;
          const label =
            msgType === 0xb0
              ? `Ch ${ch} CC ${String(d1).padStart(3, '0')}`
              : `Ch ${ch} Note ${String(d1).padStart(3, '0')}`;
          setLastMidiPacket(`${label} (val ${d2})`);

          setMidiLearningTarget((curTarget) => {
            if (curTarget) {
              setMidiMappings((prev) => ({ ...prev, [curTarget]: label }));
              return null;
            }
            return null;
          });
        };
      });
      setMidiDevices(found);
      setMidiScanNotice(
        found.length === 0
          ? 'No USB MIDI controller connected.'
          : `${found.length} MIDI input device(s) connected.`,
      );
    } catch {
      setMidiDevices([]);
      setMidiScanNotice('MIDI permission denied or no USB MIDI controller connected.');
    }
  };

  useEffect(() => {
    if (state.preferencesOpen && state.preferencesTab === 'controllers') {
      void scanMidiDevices();
    }
  }, [state.preferencesOpen, state.preferencesTab]);

  if (!state.preferencesOpen) {
    return null;
  }

  const updatePref = <K extends keyof PersistedPreferences>(
    key: K,
    value: PersistedPreferences[K],
  ) => {
    setPrefs((prev) => ({ ...prev, [key]: value }));
    void engineBridge.savePreferences({ [key]: value });
  };

  const handleCopyConfig = async (client: McpClientProfileId) => {
    setSelectedClient(client);
    try {
      await navigator.clipboard?.writeText(clientSnippets[client]);
    } catch {
      // Clipboard unavailable in headless env
    }
    setCopiedClient(client);
    window.setTimeout(() => {
      setCopiedClient((cur) => (cur === client ? null : cur));
    }, 1500);
  };

  const deviceOptions =
    state.audioDevices.length > 0
      ? state.audioDevices.map((d) => ({ value: d, label: d }))
      : [
          {
            value: prefs.audioDevice || 'Default System Audio',
            label: prefs.audioDevice || 'Default System Audio',
          },
        ];

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) {
          store.closePreferences();
        }
      }}
    >
      <div
        className="preferences-modal"
        role="dialog"
        aria-modal="true"
        aria-label="CueDeck Preferences"
      >
        <div className="modal-header">
          <div className="modal-tabs" role="tablist" aria-label="Preferences Sections">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                role="tab"
                aria-selected={state.preferencesTab === t.id}
                className={`view-tab ${state.preferencesTab === t.id ? 'is-selected' : ''}`}
                onClick={() => store.openPreferences(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            className="hw-btn"
            aria-label="Close Preferences"
            onClick={() => store.closePreferences()}
          >
            <CloseGlyph size={13} />
          </button>
        </div>

        <div className="modal-body">
          {state.preferencesTab === 'audio' && (
            <div className="prefs-grid">
              <section className="well-block">
                <span className="rotary-label">Output Device &amp; Driver</span>
                <div className="prefs-row">
                  <span className="prefs-field-label">Audio Output Device</span>
                  <StudioSelect
                    ariaLabel="Audio Output Device"
                    value={prefs.audioDevice}
                    options={deviceOptions}
                    onChange={(val) => updatePref('audioDevice', val)}
                  />
                </div>

                <div className="prefs-row">
                  <span className="prefs-field-label">Backend Mode</span>
                  <StudioSelect
                    ariaLabel="Audio Backend Mode"
                    value={prefs.audioDriverMode}
                    options={[
                      { value: 'WASAPI Shared', label: 'WASAPI Shared (OS Mixer)' },
                      { value: 'WASAPI Exclusive', label: 'WASAPI Exclusive (Low Latency)' },
                      { value: 'Null Clock', label: 'Null Clock (Offline)' },
                    ]}
                    onChange={(val) => {
                      updatePref('audioDriverMode', val);
                      store.setAudioDriverMode(val);
                    }}
                  />
                </div>

                <label className="prefs-checkbox-row">
                  <input
                    type="checkbox"
                    checked={state.splitCueMono}
                    onChange={() => {
                      store.toggleSplitCueMono();
                      updatePref('splitCueMono', !state.splitCueMono);
                    }}
                  />
                  <span>Split-Cue Mono (Master Left -3 dB / PFL Right)</span>
                </label>

                <div className="prefs-row">
                  <label htmlFor="pref-autogain-lufs" className="prefs-field-label">
                    Auto-Gain LUFS Target
                  </label>
                  <div className="knob-row-compact">
                    <input
                      id="pref-autogain-lufs"
                      aria-label="Auto-Gain LUFS Target"
                      type="range"
                      min={-18}
                      max={-9}
                      step={0.5}
                      value={prefs.autoGainTargetLufs}
                      onChange={(e) => updatePref('autoGainTargetLufs', Number(e.target.value))}
                    />
                    <span className="telemetry-num">{prefs.autoGainTargetLufs.toFixed(1)} LUFS</span>
                  </div>
                </div>
              </section>

              <section className="well-block">
                <span className="rotary-label">Real-Time Engine Telemetry</span>
                <dl className="dl-rail">
                  <dt>Backend</dt>
                  <dd className="telemetry-num">
                    {state.nativeEngineActive
                      ? `opendj-napi (${state.nativeBackendMode})`
                      : 'Node WAV Simulation Bridge'}
                  </dd>
                  <dt>Sample Rate / Buffer</dt>
                  <dd className="telemetry-num">
                    {state.sampleRateHz} Hz / {state.bufferFrames} frames
                  </dd>
                  <dt>Callback Latency p50 / p99</dt>
                  <dd className="telemetry-num">
                    {state.nativeEngineActive
                      ? `${state.callbackP50Us} µs / ${state.callbackP99Us} µs`
                      : 'N/A (Simulation)'}
                  </dd>
                  <dt>XRUN Count</dt>
                  <dd className="telemetry-num">{state.xrunCount}</dd>
                  <dt>GPU Waveform Pipeline</dt>
                  <dd>{state.gpuBackendLabel}</dd>
                </dl>
              </section>
            </div>
          )}

          {state.preferencesTab === 'controllers' && (
            <div className="prefs-grid">
              <section className="well-block">
                <div className="knob-row-compact">
                  <span className="rotary-label">USB MIDI Hardware (WebMIDI)</span>
                  <button
                    type="button"
                    className="hw-btn"
                    onClick={() => void scanMidiDevices()}
                  >
                    Scan MIDI Devices
                  </button>
                </div>

                {midiDevices.length === 0 ? (
                  <div className="empty-state-box">
                    <span>
                      {midiSupported
                        ? midiScanNotice || 'No USB MIDI controller connected.'
                        : 'WebMIDI unavailable.'}
                    </span>
                    <span className="rotary-val">
                      Connect a class-compliant USB MIDI controller and click Scan MIDI Devices to enable live CC Learn.
                    </span>
                  </div>
                ) : (
                  <>
                    <div className="midi-devices-list">
                      {midiDevices.map((d) => (
                        <div key={d.id} className="hw-pill is-play-active">
                          {d.name} ({d.manufacturer})
                        </div>
                      ))}
                    </div>
                    {lastMidiPacket && (
                      <span className="rotary-val telemetry-num">Last MIDI: {lastMidiPacket}</span>
                    )}
                    <div className="midi-learn-grid">
                      {[
                        { id: 'deckA_play', label: 'Deck A Play' },
                        { id: 'deckA_cue', label: 'Deck A Cue' },
                        { id: 'deckB_play', label: 'Deck B Play' },
                        { id: 'xfader', label: 'Crossfader' },
                      ].map((row) => (
                        <button
                          key={row.id}
                          type="button"
                          className={`hw-btn ${
                            midiLearningTarget === row.id ? 'is-cue-active' : ''
                          }`}
                          style={{ justifyContent: 'space-between' }}
                          onClick={() =>
                            setMidiLearningTarget((cur) => (cur === row.id ? null : row.id))
                          }
                        >
                          <span>{row.label}</span>
                          <span className="telemetry-num">
                            {midiLearningTarget === row.id
                              ? 'MOVE CONTROL...'
                              : midiMappings[row.id] ?? 'Unassigned'}
                          </span>
                        </button>
                      ))}
                    </div>
                  </>
                )}

                <label className="prefs-checkbox-row">
                  <input
                    type="checkbox"
                    checked={state.onAirLockEnabled}
                    onChange={() => store.toggleOnAirLock()}
                  />
                  <span>On-Air Deck Lock (Require Shift to stop/load playing decks)</span>
                </label>
              </section>

              <section className="well-block">
                <span className="rotary-label">Conflict-Free QWERTY Keymap</span>
                <table className="crate-table">
                  <colgroup>
                    <col style={{ width: '24%' }} />
                    <col style={{ width: '48%' }} />
                    <col style={{ width: '28%' }} />
                  </colgroup>
                  <thead>
                    <tr>
                      <th>Zone</th>
                      <th>Keys</th>
                      <th>Behavior</th>
                    </tr>
                  </thead>
                  <tbody>
                    {KEYMAP_SUMMARY.map((row) => (
                      <tr key={row.zone}>
                        <td>{row.zone}</td>
                        <td className="telemetry-num" title={row.keys}>
                          {row.keys}
                        </td>
                        <td title={row.action}>{row.action}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            </div>
          )}

          {state.preferencesTab === 'ai' && (
            <div className="prefs-grid">
              <section className="well-block">
                <span className="rotary-label">Embedded Loopback MCP Server</span>
                <dl className="dl-rail">
                  <dt>HTTP / SSE Endpoint</dt>
                  <dd className="telemetry-num">http://127.0.0.1:49200/mcp</dd>
                  <dt>Stdio Bridge Script</dt>
                  <dd className="telemetry-num">scripts/mcp-bridge.mjs</dd>
                  <dt>On-Air Protection</dt>
                  <dd>Enforced (force_on_air stripped)</dd>
                </dl>

                <span className="rotary-label">Capability Scopes</span>
                <label className="prefs-checkbox-row">
                  <input
                    type="checkbox"
                    checked={state.mcpCapabilities.read_library_and_analysis}
                    onChange={(e) =>
                      store.setMcpCapability('read_library_and_analysis', e.target.checked)
                    }
                  />
                  <span className="telemetry-num">read_library_and_analysis</span>
                </label>
                <label className="prefs-checkbox-row">
                  <input
                    type="checkbox"
                    checked={state.mcpCapabilities.read_live_telemetry}
                    onChange={(e) =>
                      store.setMcpCapability('read_live_telemetry', e.target.checked)
                    }
                  />
                  <span className="telemetry-num">read_live_telemetry</span>
                </label>
                <label className="prefs-checkbox-row">
                  <input
                    type="checkbox"
                    checked={state.mcpCapabilities.stage_ghost_curves_and_crates}
                    onChange={(e) =>
                      store.setMcpCapability('stage_ghost_curves_and_crates', e.target.checked)
                    }
                  />
                  <span className="telemetry-num">stage_ghost_curves_and_crates</span>
                </label>
                <label className="prefs-checkbox-row">
                  <input
                    type="checkbox"
                    checked={state.mcpCapabilities.control_live_transport_and_mixer}
                    onChange={(e) =>
                      store.setMcpCapability('control_live_transport_and_mixer', e.target.checked)
                    }
                  />
                  <span>
                    <span className="telemetry-num">control_live_transport_and_mixer</span> (Default OFF)
                  </span>
                </label>

                <span className="rotary-label">Optional Local Ollama / OpenAI-Compatible Endpoint</span>
                <div className="prefs-row">
                  <span className="prefs-field-label">Base URL</span>
                  <input
                    type="text"
                    data-focus-trap="true"
                    className="studio-input"
                    value={prefs.aiEndpointUrl}
                    onChange={(e) => updatePref('aiEndpointUrl', e.target.value)}
                    placeholder="http://127.0.0.1:11434/v1"
                  />
                </div>
                <div className="prefs-row">
                  <span className="prefs-field-label">Model</span>
                  <input
                    type="text"
                    data-focus-trap="true"
                    className="studio-input"
                    value={prefs.aiModelName}
                    onChange={(e) => updatePref('aiModelName', e.target.value)}
                    placeholder="qwen2.5:7b"
                  />
                </div>
              </section>

              <section className="well-block">
                <div className="knob-row-compact">
                  <span className="rotary-label">1-Click MCP Client Config</span>
                  <button
                    type="button"
                    className={`hw-btn ${copiedClient === selectedClient ? 'is-play-active' : ''}`}
                    onClick={() => void handleCopyConfig(selectedClient)}
                  >
                    {copiedClient === selectedClient ? 'Copied JSON' : 'Copy Config'}
                  </button>
                </div>

                <div className="client-profile-grid" role="tablist">
                  {(['Claude Desktop', 'Claude Code', 'Codex CLI', 'Cursor'] as McpClientProfileId[]).map(
                    (c) => (
                      <button
                        key={c}
                        type="button"
                        role="tab"
                        aria-selected={selectedClient === c}
                        className={`hw-btn ${selectedClient === c ? 'is-ghost-active' : ''}`}
                        onClick={() => void handleCopyConfig(c)}
                      >
                        {c}
                      </button>
                    ),
                  )}
                </div>

                <pre className="mcp-config-pre telemetry-num">
                  {clientSnippets[selectedClient]}
                </pre>

                <span className="rotary-label">Live MCP JSON-RPC Audit Log</span>
                {state.mcpAuditLog.length === 0 ? (
                  <div className="empty-state-box">
                    <span>No incoming MCP requests yet.</span>
                    <span className="rotary-val">
                      Connect a client to http://127.0.0.1:49200/mcp to inspect real tool traffic.
                    </span>
                  </div>
                ) : (
                  <div className="audit-table-wrap">
                    <table className="crate-table audit-log-table">
                      <colgroup>
                        <col style={{ width: '18%' }} />
                        <col style={{ width: '40%' }} />
                        <col style={{ width: '28%' }} />
                        <col style={{ width: '14%' }} />
                      </colgroup>
                      <thead>
                        <tr>
                          <th>Time</th>
                          <th>Tool</th>
                          <th>Status</th>
                          <th className="num-col">ms</th>
                        </tr>
                      </thead>
                      <tbody>
                        {state.mcpAuditLog.map((entry) => {
                          const compactStatus =
                            entry.status === 'REJECTED_ON_AIR'
                              ? 'ON-AIR LOCK'
                              : entry.status === 'DENIED_CAPABILITY'
                                ? 'DENIED'
                                : entry.status === 'CLAMPED_GAIN'
                                  ? 'CLAMPED'
                                  : entry.status === 'STAGE_ONLY'
                                    ? 'STAGED'
                                    : entry.status;
                          const pillClass =
                            entry.status === 'OK' || entry.status === 'STAGE_ONLY'
                              ? 'is-play-active'
                              : entry.status === 'REJECTED_ON_AIR' || entry.status === 'DENIED_CAPABILITY'
                                ? 'is-clip-active'
                                : 'is-cue-active';
                          return (
                            <tr key={entry.id}>
                              <td className="telemetry-num">{entry.timestampIso}</td>
                              <td className="telemetry-num" title={entry.paramsSummary}>
                                {entry.tool}
                              </td>
                              <td title={entry.status}>
                                <span className={`audit-status-chip telemetry-num ${pillClass}`}>
                                  {compactStatus}
                                </span>
                              </td>
                              <td className="num-col telemetry-num">{entry.durationMs.toFixed(1)}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            </div>
          )}

          {state.preferencesTab === 'library' && (
            <div className="prefs-grid">
              <section className="well-block">
                <span className="rotary-label">Watched Track Folders</span>
                <div className="folder-list">
                  {(prefs.watchedFolders.length > 0
                    ? prefs.watchedFolders
                    : ['Demo & User Library Folders']
                  ).map((dir) => (
                    <div key={dir} className="hw-pill telemetry-num" title={dir}>
                      {dir}
                    </div>
                  ))}
                </div>
                <div className="popover-btn-row">
                  <button
                    type="button"
                    className="hw-btn"
                    onClick={async () => {
                      await engineBridge.openFolderDialog();
                      const updated = await engineBridge.getPreferences();
                      if (updated) setPrefs(updated);
                      onTracksChanged();
                    }}
                  >
                    + Add Music Folder
                  </button>
                  <button
                    type="button"
                    className="hw-btn"
                    onClick={async () => {
                      await engineBridge.openFilesDialog();
                      onTracksChanged();
                    }}
                  >
                    + Import Audio Files
                  </button>
                </div>
              </section>

              <section className="well-block">
                <span className="rotary-label">Live Recording Output</span>
                <div className="prefs-row">
                  <span className="prefs-field-label">Recordings Folder</span>
                  <input
                    type="text"
                    data-focus-trap="true"
                    className="studio-input telemetry-num"
                    value={prefs.recordingsDir}
                    onChange={(e) => updatePref('recordingsDir', e.target.value)}
                  />
                </div>
                {state.lastRecordingNotice && (
                  <span className="rotary-val telemetry-num">{state.lastRecordingNotice}</span>
                )}
                <dl className="dl-rail">
                  <dt>Engine Core</dt>
                  <dd>
                    {state.nativeEngineActive
                      ? 'opendj-napi (Rust Symphonia + Rubato + BS.1770-4)'
                      : 'Node WAV Mipmap Simulation Bridge'}
                  </dd>
                  <dt>Supported Formats</dt>
                  <dd className="telemetry-num">.wav, .mp3, .flac, .ogg, .m4a</dd>
                </dl>
              </section>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
