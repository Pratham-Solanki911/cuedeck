// SPDX-License-Identifier: MIT OR Apache-2.0
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..', '..');

const args = ['build', '-p', 'opendj-napi', '--release'];
if (process.env.CARGO_BUILD_TARGET) {
  args.push('--target', process.env.CARGO_BUILD_TARGET);
}

console.log(`[CueDeck N-API] Running: cargo ${args.join(' ')}`);
execFileSync('cargo', args, { cwd: repoRoot, stdio: 'inherit' });

const targetTriple = process.env.CARGO_BUILD_TARGET;
const releaseDir = targetTriple
  ? path.join(repoRoot, 'target', targetTriple, 'release')
  : path.join(repoRoot, 'target', 'release');

const libName =
  process.platform === 'win32'
    ? 'opendj_napi.dll'
    : process.platform === 'darwin'
      ? 'libopendj_napi.dylib'
      : 'libopendj_napi.so';

const srcPath = path.join(releaseDir, libName);
if (!fs.existsSync(srcPath)) {
  throw new Error(`Expected built native library not found at ${srcPath}`);
}

const destPrimary = path.join(__dirname, 'opendj-napi.node');
fs.copyFileSync(srcPath, destPrimary);
console.log(`[CueDeck N-API] Staged ${srcPath} -> ${destPrimary}`);
