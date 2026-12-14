/**
 * `findLibDirs` locates the runtime's CUDA DLLs by FILE NAME, the way the
 * vendor's `cuda_lib_dirs()` does: the cu13 wheels keep them at
 * `nvidia/cu13/bin/x86_64` (Windows) / `nvidia/cu13/lib` (Linux), so the old
 * `.../<pkg>/bin` guess returned a directory the loader never reads. cu12
 * wheels (per-package namespace) must keep working through the same scan.
 */
import { afterAll, afterEach, beforeAll, describe, expect, test } from 'bun:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { findLibDirs } from '../src/helpers.js';
import { installStrataForTests, uninstallStrataForTests } from '../test-boot.js';

const WINDOWS = process.platform === 'win32';
const roots: string[] = [];
const previousHome = process.env.OCR_HOME;
let home = '';

beforeAll(() => {
  home = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-libs-'));
  process.env.OCR_HOME = home;
  installStrataForTests();
});

afterAll(() => {
  uninstallStrataForTests();
  if (previousHome === undefined) delete process.env.OCR_HOME;
  else process.env.OCR_HOME = previousHome;
  fs.rmSync(home, { recursive: true, force: true });
});

afterEach(() => {
  for (const dir of roots.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});

function workspaceWithVenv(): { workspace: string; site: string } {
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-libs-ws-'));
  roots.push(workspace);
  const site = WINDOWS
    ? path.join(workspace, '.venv', 'Lib', 'site-packages')
    : path.join(workspace, '.venv', 'lib', 'python3.12', 'site-packages');
  fs.mkdirSync(site, { recursive: true });
  return { workspace, site };
}

describe('findLibDirs', () => {
  test('finds the cu13 wheels at the arch-level bin dir', () => {
    const { workspace, site } = workspaceWithVenv();
    const dir = WINDOWS
      ? path.join(site, 'nvidia', 'cu13', 'bin', 'x86_64')
      : path.join(site, 'nvidia', 'cu13', 'lib');
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, WINDOWS ? 'cublas64_13.dll' : 'libcublas.so.13'), '');
    expect(findLibDirs(workspace)).toEqual([dir]);
  });

  test('finds the cu12 wheels in their per-package namespace', () => {
    const { workspace, site } = workspaceWithVenv();
    const cublas = WINDOWS
      ? path.join(site, 'nvidia', 'cublas', 'bin')
      : path.join(site, 'nvidia', 'cublas', 'lib');
    const runtime = WINDOWS
      ? path.join(site, 'nvidia', 'cuda_runtime', 'bin')
      : path.join(site, 'nvidia', 'cuda_runtime', 'lib');
    fs.mkdirSync(cublas, { recursive: true });
    fs.mkdirSync(runtime, { recursive: true });
    fs.writeFileSync(path.join(cublas, WINDOWS ? 'cublas64_12.dll' : 'libcublas.so.12'), '');
    fs.writeFileSync(path.join(runtime, WINDOWS ? 'cudart64_12.dll' : 'libcudart.so.12'), '');
    expect(new Set(findLibDirs(workspace))).toEqual(new Set([cublas, runtime]));
  });

  test('the control bundle python layout is scanned too', () => {
    const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-libs-ws-'));
    roots.push(workspace);
    const site = WINDOWS
      ? path.join(workspace, 'python', 'Lib', 'site-packages')
      : path.join(workspace, 'python', 'lib', 'python3.12', 'site-packages');
    const dir = WINDOWS
      ? path.join(site, 'nvidia', 'cu13', 'bin', 'x86_64')
      : path.join(site, 'nvidia', 'cu13', 'lib');
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, WINDOWS ? 'cublas64_13.dll' : 'libcublas.so.13'), '');
    expect(findLibDirs(workspace)).toEqual([dir]);
  });

  test('a tree without wheels yields no directories', () => {
    const { workspace } = workspaceWithVenv();
    expect(findLibDirs(workspace)).toEqual([]);
  });
});
