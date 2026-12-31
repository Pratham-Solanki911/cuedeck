import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { ExternalMcpClientStatus } from '../src/bridge/types';

export type McpClientId = ExternalMcpClientStatus['id'];

export function getDefaultMcpClientPaths(
  homeDir = os.homedir(),
  platform: NodeJS.Platform = process.platform,
  appData = process.env.APPDATA || path.join(homeDir, 'AppData', 'Roaming'),
): Record<McpClientId, { name: string; configPath: string; appDir: string }> {
  const claudeDesktopPath =
    platform === 'win32'
      ? path.join(appData, 'Claude', 'claude_desktop_config.json')
      : platform === 'darwin'
        ? path.join(homeDir, 'Library', 'Application Support', 'Claude', 'claude_desktop_config.json')
        : path.join(homeDir, '.config', 'Claude', 'claude_desktop_config.json');

  return {
    'claude-desktop': {
      name: 'Claude Desktop',
      configPath: claudeDesktopPath,
      appDir: path.dirname(claudeDesktopPath),
    },
    cursor: {
      name: 'Cursor',
      configPath: path.join(homeDir, '.cursor', 'mcp.json'),
      appDir: path.join(homeDir, '.cursor'),
    },
    'claude-code': {
      name: 'Claude Code',
      configPath: path.join(homeDir, '.claude.json'),
      appDir: homeDir,
    },
    'codex-cli': {
      name: 'Codex CLI',
      configPath: path.join(homeDir, '.codex', 'config.toml'),
      appDir: path.join(homeDir, '.codex'),
    },
  };
}

function isClientConnectedInFile(id: McpClientId, configPath: string): boolean {
  if (!fs.existsSync(configPath)) return false;
  try {
    const raw = fs.readFileSync(configPath, 'utf8');
    if (id === 'codex-cli') {
      return /\[mcp_servers\.cuedeck\]/m.test(raw);
    }
    const parsed = JSON.parse(raw) as { mcpServers?: Record<string, unknown> };
    return Boolean(parsed?.mcpServers && Object.prototype.hasOwnProperty.call(parsed.mcpServers, 'cuedeck'));
  } catch {
    return false;
  }
}

export function listExternalMcpClients(
  overrides?: Partial<Record<McpClientId, string>>,
): ExternalMcpClientStatus[] {
  const defaults = getDefaultMcpClientPaths();
  const ids: McpClientId[] = ['claude-desktop', 'cursor', 'claude-code', 'codex-cli'];
  return ids.map((id) => {
    const meta = defaults[id];
    const configPath = overrides?.[id] ?? meta.configPath;
    const detected = fs.existsSync(configPath) || fs.existsSync(path.dirname(configPath));
    const connected = isClientConnectedInFile(id, configPath);
    return {
      id,
      name: meta.name,
      configPath,
      detected,
      connected,
    };
  });
}

export function installMcpClientConfig(
  clientId: McpClientId,
  bridgePath: string,
  overrides?: Partial<Record<McpClientId, string>>,
): { ok: boolean; backupPath?: string; message: string; configPath: string } {
  const defaults = getDefaultMcpClientPaths();
  const configPath = overrides?.[clientId] ?? defaults[clientId].configPath;
  const dir = path.dirname(configPath);
  fs.mkdirSync(dir, { recursive: true });

  let backupPath: string | undefined;
  if (fs.existsSync(configPath)) {
    backupPath = `${configPath}.bak`;
    fs.copyFileSync(configPath, backupPath);
  }

  if (clientId === 'codex-cli') {
    const existing = fs.existsSync(configPath) ? fs.readFileSync(configPath, 'utf8') : '';
    const cleaned = existing.replace(
      /\r?\n?\[mcp_servers\.cuedeck\][\s\S]*?(?=\r?\n\[|$)/g,
      '',
    );
    const escapedBridge = bridgePath.replace(/\\/g, '\\\\');
    const block = [
      '',
      '[mcp_servers.cuedeck]',
      'command = "node"',
      `args = ["${escapedBridge}"]`,
      'env = { CUEDECK_ENDPOINT = "http://127.0.0.1:49200/mcp" }',
      '',
    ].join('\n');
    const nextToml = `${cleaned.trimEnd()}${block}`.trimStart();
    fs.writeFileSync(configPath, nextToml, 'utf8');
    return {
      ok: true,
      backupPath,
      configPath,
      message: `Installed CueDeck MCP server into ${defaults[clientId].name}${backupPath ? ' (backup saved)' : ''}.`,
    };
  }

  let jsonObj: Record<string, unknown> = {};
  if (fs.existsSync(configPath)) {
    const raw = fs.readFileSync(configPath, 'utf8').trim();
    if (raw.length > 0) {
      jsonObj = JSON.parse(raw) as Record<string, unknown>;
    }
  }

  const prevServers =
    jsonObj.mcpServers && typeof jsonObj.mcpServers === 'object'
      ? (jsonObj.mcpServers as Record<string, unknown>)
      : {};

  const entry: Record<string, unknown> =
    clientId === 'claude-code'
      ? {
          type: 'stdio',
          command: 'node',
          args: [bridgePath],
          env: { CUEDECK_ENDPOINT: 'http://127.0.0.1:49200/mcp' },
        }
      : {
          command: 'node',
          args: [bridgePath],
          env: { CUEDECK_ENDPOINT: 'http://127.0.0.1:49200/mcp' },
        };

  const nextJson = {
    ...jsonObj,
    mcpServers: {
      ...prevServers,
      cuedeck: entry,
    },
  };

  fs.writeFileSync(configPath, `${JSON.stringify(nextJson, null, 2)}\n`, 'utf8');
  return {
    ok: true,
    backupPath,
    configPath,
    message: `Installed CueDeck MCP server into ${defaults[clientId].name}${backupPath ? ' (.bak saved)' : ''}.`,
  };
}
