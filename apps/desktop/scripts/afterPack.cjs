// SPDX-License-Identifier: MIT OR Apache-2.0
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

function collectTargets(rootDir) {
  const binaries = [];
  const frameworks = [];
  const nestedApps = [];

  function walk(dir) {
    if (!fs.existsSync(dir)) return;
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    for (const entry of entries) {
      const fullPath = path.join(dir, entry.name);
      if (entry.isSymbolicLink()) continue;
      if (entry.isDirectory()) {
        if (entry.name.endsWith('.framework')) {
          walk(fullPath);
          frameworks.push(fullPath);
        } else if (entry.name.endsWith('.app') || entry.name.endsWith('.xpc')) {
          walk(fullPath);
          nestedApps.push(fullPath);
        } else {
          walk(fullPath);
        }
      } else if (
        entry.isFile() &&
        (entry.name.endsWith('.dylib') ||
          entry.name.endsWith('.so') ||
          entry.name.endsWith('.node'))
      ) {
        binaries.push(fullPath);
      }
    }
  }

  walk(rootDir);
  const byDepthDesc = (a, b) => b.split(path.sep).length - a.split(path.sep).length;
  binaries.sort(byDepthDesc);
  frameworks.sort(byDepthDesc);
  nestedApps.sort(byDepthDesc);
  return { binaries, frameworks, nestedApps };
}

function adHocSign(execFn, targetPath, entitlementsPath) {
  const args = ['--force', '--sign', '-', '--timestamp=none'];
  if (entitlementsPath) {
    args.push('--entitlements', entitlementsPath);
  }
  args.push(targetPath);
  execFn('codesign', args, { stdio: 'inherit' });
}

async function runAfterSign(context, execFn = execFileSync) {
  if (context.electronPlatformName !== 'darwin') {
    return;
  }
  if (process.env.CSC_LINK && process.env.CSC_LINK.trim().length > 0) {
    console.log('[afterSign] CSC_LINK detected; skipping ad-hoc signing.');
    return;
  }

  const productFilename = context.packager.appInfo.productFilename;
  const appPath = path.join(context.appOutDir, `${productFilename}.app`);
  const entitlementsPath = path.resolve(__dirname, '..', 'build', 'entitlements.mac.plist');
  if (!fs.existsSync(appPath)) {
    throw new Error(`[afterSign] Missing macOS bundle at ${appPath}`);
  }
  if (!fs.existsSync(entitlementsPath)) {
    throw new Error(`[afterSign] Missing entitlements file at ${entitlementsPath}`);
  }

  console.log(`[afterSign] Inside-out ad-hoc signing ${appPath}`);

  // 1. Explicitly sign bundled native N-API Mach-O addon first (no executable entitlements on .node)
  const nativeAddonPath = path.join(appPath, 'Contents', 'Resources', 'native', 'opendj-napi.node');
  if (fs.existsSync(nativeAddonPath)) {
    adHocSign(execFn, nativeAddonPath, null);
  }

  // 2. Sign nested frameworks, dylibs, and helper apps inside-out
  const frameworksDir = path.join(appPath, 'Contents', 'Frameworks');
  const resourcesDir = path.join(appPath, 'Contents', 'Resources');
  const fwTargets = collectTargets(frameworksDir);
  const resTargets = collectTargets(resourcesDir);

  for (const binPath of [...resTargets.binaries, ...fwTargets.binaries]) {
    if (binPath !== nativeAddonPath) {
      adHocSign(execFn, binPath, null);
    }
  }
  for (const fwPath of fwTargets.frameworks) {
    adHocSign(execFn, fwPath, entitlementsPath);
  }
  for (const helperApp of fwTargets.nestedApps) {
    adHocSign(execFn, helperApp, entitlementsPath);
  }

  // 3. Sign top-level .app bundle with entitlements (no --deep, since nested targets were signed inside-out)
  execFn(
    'codesign',
    ['--force', '--sign', '-', '--timestamp=none', '--entitlements', entitlementsPath, appPath],
    { stdio: 'inherit' }
  );

  execFn('codesign', ['--verify', '--deep', '--strict', '--verbose=2', appPath], {
    stdio: 'inherit',
  });
  console.log(`[afterSign] Verified macOS ad-hoc signature for ${appPath}`);
}

exports.runAfterSign = runAfterSign;
exports.default = async function afterSign(context) {
  return runAfterSign(context);
};
