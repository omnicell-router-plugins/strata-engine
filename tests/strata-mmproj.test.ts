/**
 * Projector pairing never crosses into a stranger's repo folder.
 *
 * The generic scan used to read every `<modelsRoot>/<owner>/<repo>` folder on
 * the machine, so an Ornith launch picked up magnitudedev/d1-2B's projector and
 * the vision encoder failed on every start. Weights already inside the models
 * tree are answered by their own neighbourhood only; the sibling-repo scan is
 * kept for in-place imports (weights outside the tree), where the install's own
 * repo folder is the one other place its projector can land — and when several
 * candidates are found there, a shortlist that names none of the model's
 * identity words is refused instead of guessed.
 */
import './sandbox-home.js';
import { installStrataForTests, uninstallStrataForTests } from '../test-boot.js';
import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { resolveModelsDir } from '../../../backend/src/local/settings.js';
import { discoverMmprojFiles, resolveMmproj } from '../src/helpers.js';

let root = '';

beforeAll(() => {
  installStrataForTests();
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-mmproj-'));
});

afterAll(() => {
  uninstallStrataForTests();
  fs.rmSync(root, { recursive: true, force: true });
});

function write(file: string): string {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, '');
  return path.resolve(file);
}

describe('mmproj discovery', () => {
  test('a projector in an unrelated repo is never paired', () => {
    const models = resolveModelsDir().dir;
    const model = write(path.join(models, 'ornith-ai', 'Ornith-1.5-35B-A3B-GGUF', 'Ornith-1.5-35B-Q4_K_M.gguf'));
    write(path.join(models, 'magnitudedev', 'd1-2B-GGUF', 'mmproj-d1-2B-BF16.gguf'));

    const found = discoverMmprojFiles(root, model);
    expect(found.some((file) => file.includes('d1-2B'))).toBe(false);
    expect(resolveMmproj({ dataRoot: root, profile: {}, modelPath: model, discover: true })).toBeUndefined();
  });

  test("the model repo's own projector is found for weights imported from elsewhere", () => {
    const models = resolveModelsDir().dir;
    const projector = write(path.join(models, 'acme', 'Falcon-7B-GGUF', 'mmproj-Falcon-7B-BF16.gguf'));
    const external = write(path.join(root, 'vendor', 'Falcon-7B-GGUF', 'falcon-7b-q4_k_m.gguf'));

    expect(discoverMmprojFiles(root, external)).toContain(projector);
    expect(resolveMmproj({ dataRoot: root, profile: {}, modelPath: external, discover: true })).toBe(projector);
  });

  test('several projectors, none naming the model: no pairing, not a guess', () => {
    // The wrong projector loads and fails per launch (or garbles vision
    // silently). Text-only is a state the engine can actually honour.
    const models = resolveModelsDir().dir;
    const dir = path.join(models, 'acme', 'Zephyr-7B-GGUF');
    const first = write(path.join(dir, 'mmproj-A-3B-BF16.gguf'));
    const second = write(path.join(dir, 'mmproj-B-4B-BF16.gguf'));
    const model = write(path.join(dir, 'zephyr-7b-q4.gguf'));
    const found = discoverMmprojFiles(root, model);
    expect(found).toEqual(expect.arrayContaining([first, second]));
    expect(resolveMmproj({ dataRoot: root, profile: {}, modelPath: model, discover: true })).toBeUndefined();
  });
});
