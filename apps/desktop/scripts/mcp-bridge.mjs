#!/usr/bin/env node
/**
 * Zero-dependency CueDeck MCP stdio <-> HTTP JSON-RPC 2.0 forwarder.
 * Connects Claude Desktop, Claude Code, Codex CLI, and Cursor to http://127.0.0.1:49200/mcp.
 */
import * as http from 'node:http';
import * as readline from 'node:readline';

const endpoint =
  process.env.CUEDECK_ENDPOINT ||
  process.env.OPENDJ_ENDPOINT ||
  'http://127.0.0.1:49200/mcp';
const target = new URL(endpoint);

function forwardJsonRpc(line) {
  return new Promise((resolve) => {
    const req = http.request(
      {
        hostname: target.hostname,
        port: Number(target.port || 49200),
        path: target.pathname + target.search,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': Buffer.byteLength(line, 'utf8'),
        },
      },
      (res) => {
        let out = '';
        res.setEncoding('utf8');
        res.on('data', (chunk) => {
          out += chunk;
        });
        res.on('end', () => {
          if (out.trim().length > 0) {
            process.stdout.write(out.trim() + '\n');
          }
          resolve();
        });
      },
    );

    req.on('error', (err) => {
      let parsedId = null;
      try {
        parsedId = JSON.parse(line).id ?? null;
      } catch {
        parsedId = null;
      }
      if (parsedId !== null) {
        process.stdout.write(
          JSON.stringify({
            jsonrpc: '2.0',
            id: parsedId,
            error: {
              code: -32000,
              message: `CueDeck desktop app not reachable at ${endpoint}: ${err.message}`,
            },
          }) + '\n',
        );
      }
      resolve();
    });

    req.write(line, 'utf8');
    req.end();
  });
}

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

let queue = Promise.resolve();
rl.on('line', (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  queue = queue.then(() => forwardJsonRpc(trimmed));
});
