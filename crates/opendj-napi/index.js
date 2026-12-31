// SPDX-License-Identifier: MIT OR Apache-2.0
'use strict';

const fs = require('node:fs');
const path = require('node:path');

function resolveAddonPath() {
  const candidates = [
    path.join(__dirname, 'cuedeck-napi.node'),
    path.join(__dirname, 'opendj-napi.node'),
    path.join(__dirname, `cuedeck-napi.${process.platform}-${process.arch}.node`),
    path.join(__dirname, `opendj-napi.${process.platform}-${process.arch}.node`),
    path.join(__dirname, '..', '..', 'target', 'release', 'opendj_napi.node'),
    path.join(__dirname, '..', '..', 'target', 'debug', 'opendj_napi.node'),
  ];

  // Auto-stage freshly built cargo cdylib (.dll / .dylib / .so) if needed
  const libNames =
    process.platform === 'win32'
      ? ['opendj_napi.dll']
      : process.platform === 'darwin'
        ? ['libopendj_napi.dylib']
        : ['libopendj_napi.so'];

  for (const cand of candidates) {
    if (fs.existsSync(cand)) {
      return cand;
    }
  }

  for (const profile of ['release', 'debug']) {
    for (const libName of libNames) {
      const builtPath = path.join(__dirname, '..', '..', 'target', profile, libName);
      if (fs.existsSync(builtPath)) {
        const destNode = path.join(__dirname, 'opendj-napi.node');
        fs.copyFileSync(builtPath, destNode);
        return destNode;
      }
    }
  }

  throw new Error(
    'CueDeck native addon (opendj-napi.node / cuedeck-napi.node) not found. Build with `node crates/opendj-napi/build-addon.mjs`.'
  );
}

const nativeBinding = require(resolveAddonPath());

module.exports = nativeBinding;
module.exports.OpenDjEngine = nativeBinding.OpenDjEngine;
