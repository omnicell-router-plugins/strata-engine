/**
 * Strata's package-owned resource budgets for the dedicated shape families
 * (ADR-0045, resource-budget amendment 2026-12-15).
 *
 * The fit numbers are the vendor's own CUDA figures (qwen4_fit.py, hy4_fit.py,
 * inkling_fit.py, ling32_fit.py) translated into the package so the runtime
 * never reads the vendor tree. The cases below pin the vendor's math across
 * every family, build and placement mode, plus the two places the gateway
 * consumes the projection: the profile declaration's RAM chip and the
 * `estimateResources` hook.
 */
import './sandbox-home.js';
import { afterAll, afterEach, beforeAll, describe, expect, test } from 'bun:test';
import fs from 'node:fs';
import path from 'node:path';
import { getOcrHomeDir } from '../../../backend/src/cli/paths.js';
import { installStrataForTests, uninstallStrataForTests } from '../test-boot.js';
import {
  STRATA_PROFILE,
  STRATA_RUNTIME,
  setStrataCatalogForTests,
  strataPackTarget,
  strataShapeFit,
} from '../src/index.js';
import { strataEstimateDetail } from '../src/locale.js';
import type { StrataProfile } from '../src/types.js';
import { makeStrataWorkspace, type StrataFixture } from './strata-fixture.js';

const GIB = 2 ** 30;
const fixtures: StrataFixture[] = [];

beforeAll(() => installStrataForTests());
afterAll(() => uninstallStrataForTests());
afterEach(() => {
  for (const ws of fixtures.splice(0)) fs.rmSync(ws.root, { recursive: true, force: true });
  setStrataCatalogForTests(undefined);
});

function plantShapeEngine(component: string): void {
  const dir = path.join(getOcrHomeDir(), 'engines', 'strata', 'shapes', component, 'cuda13');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, `${component}.exe`), '');
}

function plantPreparedTokenizer(ws: StrataFixture): void {
  const dir = path.join(strataPackTarget(ws.dataRoot, ws.modelPath), 'tokenizer');
  fs.mkdirSync(dir, { recursive: true });
  for (const name of ['vocab.json', 'chat_template.jinja']) fs.writeFileSync(path.join(dir, name), '');
}

function qwenFixture(
  build: 'Compact' | 'Balanced' | 'Ultra',
  flags?: { mtp?: boolean; vision?: boolean },
): StrataFixture {
  const ws = makeStrataWorkspace({
    modelDir: `qwen4-${build.toLowerCase()}`,
    fileName: `Qwen4-35B-A3B-${build}.strata`,
    withPack: false,
  });
  fixtures.push(ws);
  const dir = path.dirname(ws.modelPath);
  fs.writeFileSync(path.join(dir, 'Qwen4-35B-A3B-PLE-Q4.gguf'), '');
  if (flags?.mtp) fs.writeFileSync(path.join(dir, 'Qwen4-35B-A3B-MTP.strata'), '');
  if (flags?.vision) fs.writeFileSync(path.join(dir, 'Qwen4-35B-A3B-Vision.strata'), '');
  plantShapeEngine('strata-q4-lite');
  plantPreparedTokenizer(ws);
  return ws;
}

function lingFixture(): StrataFixture {
  const ws = makeStrataWorkspace({
    modelDir: 'ling-air',
    fileName: 'Ling-3.2-Air-SQ-96.strata.part-aa',
    withPack: false,
  });
  fixtures.push(ws);
  plantShapeEngine('strata-ling32');
  return ws;
}

describe('strataShapeFit: vendor CUDA estimates', () => {
  test('qwen4-35b-a3b: builds, KV modes, parallel slots, MTP and vision', () => {
    const profile = { kv: 'fp16' } as StrataProfile;
    expect(
      strataShapeFit({ familyId: 'qwen4-35b-a3b', modelId: 'Compact', ctx: 32768, vramMb: 8192 }),
    ).toEqual({ vramBytes: 8589934592, ramBytes: 16481121264 });
    expect(
      strataShapeFit({ familyId: 'qwen4-35b-a3b', modelId: 'Balanced', ctx: 32768, vramMb: 16384, profile }),
    ).toEqual({ vramBytes: 17179869184, ramBytes: 19363116016 });
    expect(
      strataShapeFit({
        familyId: 'qwen4-35b-a3b',
        modelId: 'Ultra',
        ctx: 131072,
        vramMb: 40960,
        mtp: true,
        vision: true,
      }),
    ).toEqual({ vramBytes: 32967445709, ramBytes: 11520226288 });
    expect(
      strataShapeFit({
        familyId: 'qwen4-35b-a3b',
        modelId: 'Ultra',
        ctx: 131072,
        vramMb: 8192,
        vision: true,
      }),
    ).toEqual({ vramBytes: 8589934592, ramBytes: 35522511037 });
    expect(
      strataShapeFit({
        familyId: 'qwen4-35b-a3b',
        modelId: 'Ultra',
        ctx: 65536,
        vramMb: 16384,
        profile: { kv: 'k8v4', parallel: 4 },
      }),
    ).toEqual({ vramBytes: 17179869184, ramBytes: 26755576816 });
    // An unknown KV word falls back to the vendor's fp16 branch rather than
    // being floored or refused.
    const fp16 = strataShapeFit({
      familyId: 'qwen4-35b-a3b',
      modelId: 'Compact',
      ctx: 32768,
      vramMb: 16384,
      profile,
    });
    const bogus = strataShapeFit({
      familyId: 'qwen4-35b-a3b',
      modelId: 'Compact',
      ctx: 32768,
      vramMb: 16384,
      profile: { kv: 'bogus' } as never,
    });
    expect(bogus).toEqual({ vramBytes: 13875888128, ramBytes: 11520226288 });
    expect(bogus).toEqual(fp16);
  });

  test('hy4-flash: builds, author context, engine plan above it and vision', () => {
    expect(
      strataShapeFit({ familyId: 'hy4-flash', modelId: 'SQ-64', ctx: 32768, vramMb: 8192, vision: false }),
    ).toEqual({ vramBytes: 8589934592, ramBytes: 55884065408 });
    expect(
      strataShapeFit({ familyId: 'hy4-flash', modelId: 'SQ-96', ctx: 8192, vramMb: 8192, vision: false }),
    ).toEqual({ vramBytes: 8589934592, ramBytes: 83740065408 });
    expect(
      strataShapeFit({ familyId: 'hy4-flash', modelId: 'SQ-96', ctx: 131072, vramMb: 24576, vision: true }),
    ).toEqual({ vramBytes: 25769803776, ramBytes: 69116196224 });
    expect(
      strataShapeFit({ familyId: 'hy4-flash', modelId: 'SQ-128', ctx: 32768, vramMb: 122880, vision: false }),
    ).toEqual({ vramBytes: 117746000000, ramBytes: 900000000 });
  });

  test('inkling-2-mini: host KV, vision placement and slot counts', () => {
    const ram64 = 64 * GIB;
    expect(
      strataShapeFit({
        familyId: 'inkling-2-mini',
        modelId: 'SQ-20',
        ctx: 32768,
        vramMb: 16384,
        ramBytes: ram64,
        profile: { parallel: 1 } as never,
        vision: false,
      }),
    ).toEqual({ vramBytes: 16879869184, ramBytes: 5811130816 });
    // The same build holds the 0.637 GB vision shard on the card once it is
    // above 12.5 GiB.
    expect(
      strataShapeFit({
        familyId: 'inkling-2-mini',
        modelId: 'SQ-20',
        ctx: 32768,
        vramMb: 16384,
        ramBytes: ram64,
        profile: { parallel: 1 } as never,
        vision: true,
      }),
    ).toEqual({ vramBytes: 16879869184, ramBytes: 6448130816 });
    // Below 12.5 GiB the vision shard lands on the host instead.
    expect(
      strataShapeFit({
        familyId: 'inkling-2-mini',
        modelId: 'SQ-15',
        ctx: 32768,
        vramMb: 8192,
        ramBytes: ram64,
        profile: { parallel: 1 } as never,
        vision: true,
      }),
    ).toEqual({ vramBytes: 8289934592, ramBytes: 9719065408 });
    const par8 = strataShapeFit({
      familyId: 'inkling-2-mini',
      modelId: 'SQ-20',
      ctx: 131072,
      vramMb: 32768,
      ramBytes: ram64,
      profile: { parallel: 8 },
      vision: false,
    });
    const par4 = strataShapeFit({
      familyId: 'inkling-2-mini',
      modelId: 'SQ-20',
      ctx: 131072,
      vramMb: 32768,
      ramBytes: ram64,
      profile: { parallel: 4 },
      vision: false,
    });
    expect(par8).toEqual({ vramBytes: 22541000000, ramBytes: 17180000000 });
    expect(par4).toEqual({ vramBytes: 21649000000, ramBytes: 8590000000 });
  });

  test('ling-3.2-air: pool, hybrid and full-card tiers agree with the vendor planner', () => {
    expect(
      strataShapeFit({
        familyId: 'ling-3.2-air',
        modelId: 'SQ-96',
        ctx: 32768,
        vramMb: 8192,
        ramBytes: 16 * GIB,
        vision: false,
      }),
    ).toEqual({ vramBytes: 8237239448, ramBytes: 84103397376 });
    expect(
      strataShapeFit({
        familyId: 'ling-3.2-air',
        modelId: 'SQ-96',
        ctx: 131072,
        vramMb: 32768,
        ramBytes: 64 * GIB,
        vision: false,
      }),
    ).toEqual({ vramBytes: 33749197024, ramBytes: 84103397376 });
    expect(
      strataShapeFit({
        familyId: 'ling-3.2-air',
        modelId: 'SQ-96',
        ctx: 32768,
        vramMb: 81920,
        ramBytes: 128 * GIB,
        vision: false,
      }),
    ).toEqual({ vramBytes: 83074357376, ramBytes: 11671535616 });
    expect(
      strataShapeFit({
        familyId: 'ling-3.2-air',
        modelId: 'SQ-96',
        ctx: 32768,
        vramMb: 24576,
        ramBytes: 16 * GIB,
        vision: true,
      }),
    ).toEqual({ vramBytes: 25243362326, ramBytes: 84103397376 });
    expect(
      strataShapeFit({
        familyId: 'ling-3.2-air',
        modelId: 'SQ-96',
        ctx: 32768,
        vramMb: 98304,
        ramBytes: 128 * GIB,
        vision: false,
      }),
    ).toEqual({ vramBytes: 92881950848, ramBytes: 1610612736 });
    expect(
      strataShapeFit({
        familyId: 'ling-3.2-air',
        modelId: 'SQ-96',
        ctx: 32768,
        vramMb: 98304,
        ramBytes: 64 * GIB,
        vision: true,
      }),
    ).toEqual({ vramBytes: 94599937766, ramBytes: 1610612736 });
    expect(
      strataShapeFit({
        familyId: 'ling-3.2-air',
        modelId: 'SQ-96',
        ctx: 32768,
        vramMb: 65536,
        ramBytes: 128 * GIB,
        vision: false,
      }),
    ).toEqual({ vramBytes: 66228246656, ramBytes: 28517646336 });
  });

  test('missing or invalid readings answer null instead of a guessed number', () => {
    expect(strataShapeFit({ familyId: 'unknown', modelId: 'Compact', ctx: 32768, vramMb: 8192 })).toBeNull();
    expect(strataShapeFit({ familyId: 'qwen4-35b-a3b', modelId: 'Nope', ctx: 32768, vramMb: 8192 })).toBeNull();
    expect(strataShapeFit({ familyId: 'hy4-flash', modelId: 'Nope', ctx: 32768, vramMb: 8192 })).toBeNull();
    expect(
      strataShapeFit({ familyId: 'inkling-2-mini', modelId: 'Nope', ctx: 32768, vramMb: 8192, ramBytes: 64 * GIB }),
    ).toBeNull();
    expect(
      strataShapeFit({ familyId: 'ling-3.2-air', modelId: 'SQ-64', ctx: 32768, vramMb: 8192, ramBytes: 64 * GIB }),
    ).toBeNull();

    for (const ctx of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(strataShapeFit({ familyId: 'qwen4-35b-a3b', modelId: 'Compact', ctx, vramMb: 8192 })).toBeNull();
    }
    for (const vramMb of [undefined, 0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(
        strataShapeFit({ familyId: 'qwen4-35b-a3b', modelId: 'Compact', ctx: 32768, vramMb }),
      ).toBeNull();
    }
    // Inkling and Ling place experts against the host RAM, so the reading is
    // required; Qwen / Hy4 do not need it.
    expect(
      strataShapeFit({ familyId: 'inkling-2-mini', modelId: 'SQ-20', ctx: 32768, vramMb: 16384 }),
    ).toBeNull();
    expect(
      strataShapeFit({ familyId: 'ling-3.2-air', modelId: 'SQ-96', ctx: 32768, vramMb: 8192 }),
    ).toBeNull();
    expect(
      strataShapeFit({ familyId: 'ling-3.2-air', modelId: 'SQ-96', ctx: 32768, vramMb: 8192, ramBytes: 0 }),
    ).toBeNull();
  });
});

describe('strataEstimateDetail', () => {
  test('ships every console locale with a non-empty explanation', () => {
    expect(Object.keys(strataEstimateDetail).sort()).toEqual(
      ['de-DE', 'en-US', 'es-ES', 'fr-FR', 'ja-JP', 'ko-KR', 'pt-BR', 'zh-CN'].sort(),
    );
    for (const text of Object.values(strataEstimateDetail)) {
      expect(typeof text).toBe('string');
      expect(text.length).toBeGreaterThan(20);
      expect(text).toContain('Strata');
    }
  });
});

describe('shape packs through the engine declaration and estimate hook', () => {
  test('the profile declaration adds the vendor RAM need and fit chip for a shape pack', () => {
    const ws = qwenFixture('Compact');
    const fit = strataShapeFit({
      familyId: 'qwen4-35b-a3b',
      modelId: 'Compact',
      ctx: 32768,
      vramMb: 8192,
      profile: {},
      mtp: false,
      vision: false,
    });
    expect(fit).toEqual({ vramBytes: 8589934592, ramBytes: 16481121264 });

    const ramBytes = 32 * GIB;
    const roomy = STRATA_PROFILE.describe(undefined, 32768, true, {
      modelPath: ws.modelPath,
      vramMb: 8192,
      ramBytes,
      ramAvailableBytes: ramBytes,
    } as never);
    // q4-lite keeps a fifth of the machine at "leave room": 6 GiB of 32 GiB.
    expect(roomy.ramResident).toEqual({
      bytes: fit!.ramBytes,
      availableBytes: 26 * GIB,
      fits: true,
    });
    expect(roomy.features.find((chip) => chip.label === `RAM ${(fit!.ramBytes / GIB).toFixed(1)} GiB`))
      .toEqual({ label: `RAM ${(fit!.ramBytes / GIB).toFixed(1)} GiB`, on: true });

    const tight = STRATA_PROFILE.describe(undefined, 32768, true, {
      modelPath: ws.modelPath,
      vramMb: 8192,
      ramBytes,
      ramAvailableBytes: 8 * GIB,
    } as never);
    expect(tight.ramResident).toEqual({
      bytes: fit!.ramBytes,
      availableBytes: 2 * GIB,
      fits: false,
    });
    expect(tight.features.find((chip) => chip.label === `RAM ${(fit!.ramBytes / GIB).toFixed(1)} GiB`))
      .toEqual({ label: `RAM ${(fit!.ramBytes / GIB).toFixed(1)} GiB`, on: false });

    // No card reading = no shape projection, and no RAM need chip either.
    const noGpu = STRATA_PROFILE.describe(undefined, 32768, true, {
      modelPath: ws.modelPath,
      ramBytes,
      ramAvailableBytes: ramBytes,
    } as never);
    expect(noGpu.ramResident).toBeUndefined();
    expect(noGpu.features.some((chip) => /^RAM [\d.]+ GiB$/.test(chip.label))).toBe(false);
  });

  test('the profile declaration marks a Ling host need that does not fit as off', () => {
    const ws = lingFixture();
    const ramBytes = 64 * GIB;
    const decl = STRATA_PROFILE.describe(undefined, 32768, true, {
      modelPath: ws.modelPath,
      vramMb: 8192,
      ramBytes,
      ramAvailableBytes: ramBytes,
    } as never);
    expect(decl.ramResident).toEqual({
      bytes: 84103397376,
      availableBytes: 56 * GIB,
      fits: false,
    });
    expect(decl.features.find((chip) => chip.label === `RAM ${(84103397376 / GIB).toFixed(1)} GiB`))
      .toEqual({ label: `RAM ${(84103397376 / GIB).toFixed(1)} GiB`, on: false });
  });

  test('estimateResources projects a resolved Qwen shape pack (layout flags and profile)', async () => {
    const ws = qwenFixture('Compact');
    const estimate = await STRATA_RUNTIME.estimateResources!({
      modelPath: ws.modelPath,
      ctx: 32768,
      vramMb: 8192,
      ramBytes: 32 * GIB,
      profile: {},
    });
    expect(estimate).toEqual({ vramBytes: 8589934592, detail: strataEstimateDetail });
    expect((estimate?.detail as Record<string, string>)['zh-CN']).toContain('Strata');

    // Without a detected card the estimate cannot be projected.
    expect(
      await STRATA_RUNTIME.estimateResources!({
        modelPath: ws.modelPath,
        ctx: 32768,
        ramBytes: 32 * GIB,
        profile: {},
      }),
    ).toBeNull();
    // A file no catalog family pins has no shape fit.
    expect(
      await STRATA_RUNTIME.estimateResources!({
        modelPath: path.join(ws.dataRoot, 'models', 'unpinned.gguf'),
        ctx: 32768,
        vramMb: 8192,
        ramBytes: 32 * GIB,
      }),
    ).toBeNull();
  });

  test('estimateResources reads MTP and vision from the resolved shape layout', async () => {
    const ws = qwenFixture('Ultra', { mtp: true, vision: true });
    const estimate = await STRATA_RUNTIME.estimateResources!({
      modelPath: ws.modelPath,
      ctx: 131072,
      vramMb: 40960,
      ramBytes: 64 * GIB,
      profile: {},
    });
    expect(estimate?.vramBytes).toBe(32967445709);

    const decl = STRATA_PROFILE.describe(undefined, 131072, true, {
      modelPath: ws.modelPath,
      vramMb: 40960,
      ramBytes: 64 * GIB,
      ramAvailableBytes: 64 * GIB,
    } as never);
    expect(decl.ramResident?.bytes).toBe(11520226288);
    expect(decl.features.find((chip) => chip.label === 'MTP')?.on).toBe(true);
  });

  test('estimateResources projects a resolved Ling shape pack from host RAM', async () => {
    const ws = lingFixture();
    const estimate = await STRATA_RUNTIME.estimateResources!({
      modelPath: ws.modelPath,
      ctx: 32768,
      vramMb: 8192,
      ramBytes: 64 * GIB,
      profile: {},
    });
    expect(estimate?.vramBytes).toBe(8237239448);
    expect((estimate?.detail as Record<string, string>)['en-US']).toContain('CUDA');
  });

  test('estimateResources leaves ready-made packs to their pack declaration', async () => {
    setStrataCatalogForTests({
      families: [
        {
          id: 'fixture-ready',
          title: 'Fixture ready pack',
          by: 'vendor',
          about: '',
          layout: { kind: 'ready-pack', roles: ['pack', 'dense'] },
          models: [
            {
              id: 'fixture',
              about: '',
              repo: 'vendor/fixture',
              revision: 'a'.repeat(40),
              files: [{ path: 'fixture.gguf', size: 1, sha256: 'a'.repeat(64), role: 'dense' }],
              downloadBytes: 1,
            },
          ],
        },
      ],
    } as never);
    expect(
      await STRATA_RUNTIME.estimateResources!({
        modelPath: path.join(getOcrHomeDir(), 'fixture.gguf'),
        ctx: 32768,
        vramMb: 8192,
        ramBytes: 32 * GIB,
      }),
    ).toBeNull();
  });
});
