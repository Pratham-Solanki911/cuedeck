// SPDX-License-Identifier: MIT OR Apache-2.0

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { describe, expect, it } from 'vitest';

const require = createRequire(import.meta.url);
const desktopRoot = path.resolve(__dirname, '..', '..');
const repoRoot = path.resolve(desktopRoot, '..', '..');

describe('macOS packaging signing order and artifact naming', () => {
  it('uses afterSign (not afterPack) so inside-out ad-hoc codesign is the final seal', () => {
    const pkg = JSON.parse(
      fs.readFileSync(path.join(desktopRoot, 'package.json'), 'utf8'),
    ) as {
      version: string;
      build: {
        afterPack?: string;
        afterSign?: string;
        appImage?: { artifactName?: string };
        mac?: { identity?: string; entitlements?: string; entitlementsInherit?: string };
      };
    };

    expect(pkg.build.afterSign).toBe('./scripts/afterPack.cjs');
    expect(pkg.build.afterPack).toBeUndefined();
    expect(pkg.build.mac?.identity).toBe('-');
    expect(pkg.build.mac?.entitlements).toBe('build/entitlements.mac.plist');
    expect(fs.existsSync(path.join(desktopRoot, 'build', 'entitlements.mac.plist'))).toBe(true);

    const expectedAppImage = `CueDeck-${pkg.version}.AppImage`;
    expect(pkg.build.appImage?.artifactName).toBe('${productName}-${version}.${ext}');
    expect(fs.readFileSync(path.join(repoRoot, 'README.md'), 'utf8')).toContain(expectedAppImage);
    expect(fs.readFileSync(path.join(repoRoot, 'docs', 'index.html'), 'utf8')).toContain(
      expectedAppImage,
    );
  });

  it('signs opendj-napi.node first, nested frameworks/helpers next, and CueDeck.app last when CSC_LINK is unset', async () => {
    const { runAfterSign } = require(path.join(desktopRoot, 'scripts', 'afterPack.cjs')) as {
      runAfterSign: (
        ctx: {
          electronPlatformName: string;
          appOutDir: string;
          packager: { appInfo: { productFilename: string } };
        },
        execFn?: (cmd: string, args: string[], opts: unknown) => void,
      ) => Promise<void>;
    };

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cuedeck-aftersign-'));
    const prevCscLink = process.env.CSC_LINK;
    try {
      const appPath = path.join(tmpDir, 'CueDeck.app');
      const nativePath = path.join(appPath, 'Contents', 'Resources', 'native', 'opendj-napi.node');
      const dylibPath = path.join(
        appPath,
        'Contents',
        'Frameworks',
        'Electron Framework.framework',
        'Versions',
        'A',
        'Libraries',
        'libffmpeg.dylib',
      );
      const fwPath = path.join(appPath, 'Contents', 'Frameworks', 'Electron Framework.framework');
      const helperPath = path.join(appPath, 'Contents', 'Frameworks', 'CueDeck Helper.app');

      fs.mkdirSync(path.dirname(nativePath), { recursive: true });
      fs.mkdirSync(path.dirname(dylibPath), { recursive: true });
      fs.mkdirSync(path.join(helperPath, 'Contents', 'MacOS'), { recursive: true });
      fs.writeFileSync(nativePath, 'stub-node');
      fs.writeFileSync(dylibPath, 'stub-dylib');

      const calls: Array<{ cmd: string; args: string[] }> = [];
      const mockExec = (cmd: string, args: string[]) => {
        calls.push({ cmd, args: [...args] });
      };

      delete process.env.CSC_LINK;
      await runAfterSign(
        {
          electronPlatformName: 'darwin',
          appOutDir: tmpDir,
          packager: { appInfo: { productFilename: 'CueDeck' } },
        },
        mockExec,
      );

      const targets = calls.map((c) => c.args[c.args.length - 1]);
      expect(calls.every((c) => c.cmd === 'codesign')).toBe(true);
      expect(targets[0]).toBe(nativePath);
      expect(targets.indexOf(dylibPath)).toBeGreaterThan(0);
      expect(targets.indexOf(fwPath)).toBeGreaterThan(targets.indexOf(dylibPath));
      expect(targets.indexOf(helperPath)).toBeGreaterThan(targets.indexOf(dylibPath));

      // Top-level sign must NOT pass --deep (which would clobber inner entitlements),
      // while the final strict verification step MUST pass --verify --deep --strict.
      const appSignCall = calls[calls.length - 2];
      const appVerifyCall = calls[calls.length - 1];
      expect(appSignCall.args[appSignCall.args.length - 1]).toBe(appPath);
      expect(appSignCall.args).not.toContain('--deep');
      expect(appVerifyCall.args).toEqual(['--verify', '--deep', '--strict', '--verbose=2', appPath]);

      // When CSC_LINK is set, ad-hoc signing must be skipped cleanly.
      calls.length = 0;
      process.env.CSC_LINK = 'file:///fake-cert.p12';
      await runAfterSign(
        {
          electronPlatformName: 'darwin',
          appOutDir: tmpDir,
          packager: { appInfo: { productFilename: 'CueDeck' } },
        },
        mockExec,
      );
      expect(calls).toHaveLength(0);
    } finally {
      if (prevCscLink === undefined) {
        delete process.env.CSC_LINK;
      } else {
        process.env.CSC_LINK = prevCscLink;
      }
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
