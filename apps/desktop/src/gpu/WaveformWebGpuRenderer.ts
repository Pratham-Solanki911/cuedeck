import { GhostTransitionState, MipmapLevelSamples, ThemeMode, TrackMipmapPyramid } from '../bridge/types';
import { DeckState } from '../engine/boothStore';
import { getSamplesPerPixel, pixelXForSample, selectMipmapLevel } from '../engine/waveformMath';
import { THEME_GPU_PALETTES, RgbaTuple } from './themeUniforms';

export interface WaveformRenderFrameInput {
  deck: DeckState;
  pyramid: TrackMipmapPyramid | null;
  theme: ThemeMode;
  playheadAnchorRatio: 0.25 | 0.5;
  slipOverlayVisible: boolean;
  ghostTransition: GhostTransitionState;
}

const WGSL_WAVEFORM_SHADER = /* wgsl */ `
struct Params {
  widthPx: f32,
  heightPx: f32,
  anchorSample: f32,
  samplesPerPixel: f32,
  anchorX: f32,
  samplesPerTexel: f32,
  texelCount: f32,
  samplesPerBeat: f32,
  gridOffsetSamples: f32,
  slipX: f32,
  slipVisible: f32,
  loopActive: f32,
  loopInX: f32,
  loopOutX: f32,
  bassMute: f32,
  vocalMute: f32,
  drumsMute: f32,
  otherMute: f32,
  ghostStatus: f32, // 0 = none, 1 = staged (dashed), 2 = armed (solid)
  ghostStartX: f32,
  ghostEndX: f32,
  isDeckB: f32,
  isNativeLayout: f32,
  pad1: f32,
  bgCol: vec4<f32>,
  hairlineCol: vec4<f32>,
  beatCol: vec4<f32>,
  downbeatCol: vec4<f32>,
  lowCol: vec4<f32>,
  midCol: vec4<f32>,
  highCol: vec4<f32>,
  cueCol: vec4<f32>,
  slipCol: vec4<f32>,
  ghostCol: vec4<f32>,
  loopCol: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> mipmapData: array<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0)
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let x = in.uv.x * u.widthPx;
  let y = in.uv.y * u.heightPx;
  let centerY = u.heightPx * 0.5;
  let distNorm = abs(y - centerY) / max(1.0, centerY * 0.90);

  var color = u.bgCol.rgb;

  // Active Loop region background fill
  if (u.loopActive > 0.5 && x >= u.loopInX && x <= u.loopOutX) {
    color = mix(color, u.loopCol.rgb, u.loopCol.a);
  }

  // Beatgrid & downbeat lines
  let sampleAtX = u.anchorSample + (x - u.anchorX) * u.samplesPerPixel;
  if (sampleAtX >= 0.0 && u.samplesPerBeat > 10.0) {
    let relSample = sampleAtX - u.gridOffsetSamples;
    let beatIdxF = relSample / u.samplesPerBeat;
    let nearestBeat = round(beatIdxF);
    let beatSample = u.gridOffsetSamples + nearestBeat * u.samplesPerBeat;
    let beatPxDist = abs(sampleAtX - beatSample) / max(0.001, u.samplesPerPixel);
    if (beatPxDist < 0.85) {
      let beatInt = i32(nearestBeat);
      if (beatInt % 16 == 0) {
        color = mix(color, u.downbeatCol.rgb, 0.9);
      } else if (beatInt % 4 == 0) {
        color = mix(color, u.downbeatCol.rgb, 0.55);
      } else {
        color = mix(color, u.beatCol.rgb, 0.35);
      }
    }
  }

  // Zero-crossing horizontal hairline
  if (abs(y - centerY) < 0.75) {
    color = mix(color, u.hairlineCol.rgb, 0.8);
  }

  // Sample 4-level mipmap storage buffer [minLow, maxLow, midRms, highRms, vocalRms, bassRms]
  let totalTrackSamples = u.texelCount * u.samplesPerTexel;
  if (sampleAtX >= 0.0 && sampleAtX < totalTrackSamples && u.texelCount > 1.0) {
    let tStart = i32(clamp(floor(sampleAtX / u.samplesPerTexel), 0.0, u.texelCount - 1.0));
    let spanTexels = clamp(i32(ceil(u.samplesPerPixel / u.samplesPerTexel)), 1, 16);
    let tEnd = min(i32(u.texelCount) - 1, tStart + spanTexels - 1);

    var peakLow = 0.0;
    var midAmp = 0.0;
    var highAmp = 0.0;

    for (var ti = tStart; ti <= tEnd; ti = ti + 1) {
      let base = ti * 6;
      if (u.isNativeLayout > 0.5) {
        let env = max(mipmapData[base + 5], max(abs(mipmapData[base + 0]), abs(mipmapData[base + 1])));
        peakLow = max(peakLow, min(1.0, max(env * 0.62, mipmapData[base + 2] * 2.2)));
        midAmp = max(midAmp, min(1.0, max(env * 0.82, mipmapData[base + 3] * 2.6)));
        highAmp = max(highAmp, min(1.0, max(env, mipmapData[base + 4] * 3.2)));
      } else {
        let lo = max(abs(mipmapData[base + 0]), abs(mipmapData[base + 1]));
        peakLow = max(peakLow, lo);
        midAmp = max(midAmp, mipmapData[base + 2]);
        highAmp = max(highAmp, mipmapData[base + 3]);
      }
    }

    // Modulate spectral bands by 4-stem mutes (dashed pattern when muted!)
    let dashMask = select(1.0, 0.25, (i32(x) / 4) % 2 == 0);
    let lowScale = select(1.0, dashMask * 0.45, u.bassMute > 0.5);
    let midScale = select(1.0, dashMask * 0.45, u.vocalMute > 0.5 && u.otherMute > 0.5);
    let highScale = select(1.0, dashMask * 0.45, u.drumsMute > 0.5);

    let totalEnv = max(peakLow * lowScale, max(midAmp * midScale * 0.85, highAmp * highScale * 0.72));

    if (distNorm <= totalEnv) {
      if (distNorm <= peakLow * lowScale * 0.52) {
        color = u.lowCol.rgb;
      } else if (distNorm <= max(peakLow * lowScale * 0.78, midAmp * midScale * 0.74)) {
        color = u.midCol.rgb;
      } else {
        color = u.highCol.rgb;
      }
    }
  }

  // Loop In / Loop Out crisp 2px brackets
  if (u.loopActive > 0.5) {
    if (abs(x - u.loopInX) < 1.2 || abs(x - u.loopOutX) < 1.2) {
      color = u.loopCol.rgb * 1.3;
    }
  }

  // Ghost-Fader Bezier envelope overlay (Violet-Orchid 300 deg: dashed STAGED, solid ARMED)
  if (u.ghostStatus > 0.5 && u.ghostEndX > u.ghostStartX + 4.0 && x >= u.ghostStartX && x <= u.ghostEndX) {
    let t = clamp((x - u.ghostStartX) / (u.ghostEndX - u.ghostStartX), 0.0, 1.0);
    let s = t * t * (3.0 - 2.0 * t);
    let curveVal = select(1.0 - s, s, u.isDeckB > 0.5);
    let curveY = u.heightPx - (0.12 + curveVal * 0.76) * u.heightPx;
    let isDashedHidden = u.ghostStatus < 1.5 && ((i32(x) / 6) % 2 == 1);

    if (!isDashedHidden && abs(y - curveY) < 1.6) {
      color = mix(color, u.ghostCol.rgb, 0.95);
    } else if (y > curveY) {
      color = mix(color, u.ghostCol.rgb, 0.09);
    }
  }

  // 2px Signal Vermilion Virtual Slip Background Playhead
  if (u.slipVisible > 0.5 && abs(x - u.slipX) < 1.1) {
    color = u.slipCol.rgb;
  }

  // Locked Playhead Needle (25% left or 50% center) + Sharp Triangular Cap in Tungsten Amber
  let capDist = abs(x - u.anchorX);
  if (abs(x - u.anchorX) < 1.25 || (y < 7.0 && capDist <= (7.0 - y) * 0.85)) {
    color = u.cueCol.rgb;
  }

  return vec4<f32>(color, 1.0);
}
`;

/**
 * Genuine 120 FPS WebGPU Mipmap Waveform Renderer with truthful Canvas2D fallback
 * when navigator.gpu adapter is unavailable in headless environments.
 */
export class WaveformWebGpuRenderer {
  private readonly canvas: HTMLCanvasElement;
  private mode: 'initializing' | 'webgpu' | 'canvas2d' = 'initializing';
  private device: GPUDevice | null = null;
  private context: GPUCanvasContext | null = null;
  private pipeline: GPURenderPipeline | null = null;
  private uniformBuffer: GPUBuffer | null = null;
  private mipmapGpuBuffer: GPUBuffer | null = null;
  private bindGroup: GPUBindGroup | null = null;
  private uploadedTrackKey = '';
  private ctx2d: CanvasRenderingContext2D | null = null;
  private lastInput: WaveformRenderFrameInput | null = null;
  private destroyed = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  public getMode(): 'initializing' | 'webgpu' | 'canvas2d' {
    return this.mode;
  }

  public getBackendLabel(): string {
    if (this.mode === 'webgpu') return 'WebGPU Dawn WGSL';
    if (this.mode === 'canvas2d') return 'Canvas2D Fallback';
    return 'Initializing GPU';
  }

  public async init(): Promise<string> {
    if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({
          powerPreference: 'high-performance',
        });
        if (this.destroyed) {
          return this.getBackendLabel();
        }
        if (adapter) {
          const device = await adapter.requestDevice();
          if (this.destroyed) {
            device.destroy();
            return this.getBackendLabel();
          }
          const context = this.canvas.getContext('webgpu');
          if (context) {
            const format = navigator.gpu.getPreferredCanvasFormat();
            context.configure({
              device,
              format,
              alphaMode: 'opaque',
            });

            const shaderModule = device.createShaderModule({
              label: 'CueDeck Dual-Zoom Mipmap Waveform Shader',
              code: WGSL_WAVEFORM_SHADER,
            });

            const pipeline = device.createRenderPipeline({
              label: 'CueDeck Waveform Pipeline',
              layout: 'auto',
              vertex: {
                module: shaderModule,
                entryPoint: 'vs_main',
              },
              fragment: {
                module: shaderModule,
                entryPoint: 'fs_main',
                targets: [{ format }],
              },
              primitive: {
                topology: 'triangle-list',
              },
            });

            // 68 floats (272 bytes) aligned to 16-byte uniform boundary -> 288 bytes
            const uniformBuffer = device.createBuffer({
              size: 288,
              usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });

            // Initial placeholder storage buffer (24 bytes = 1 texel)
            const mipmapGpuBuffer = device.createBuffer({
              size: 24,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });

            const bindGroup = device.createBindGroup({
              layout: pipeline.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uniformBuffer } },
                { binding: 1, resource: { buffer: mipmapGpuBuffer } },
              ],
            });

            this.device = device;
            this.context = context;
            this.pipeline = pipeline;
            this.uniformBuffer = uniformBuffer;
            this.mipmapGpuBuffer = mipmapGpuBuffer;
            this.bindGroup = bindGroup;
            this.mode = 'webgpu';
            if (this.lastInput) {
              this.render(this.lastInput);
            }
            return this.getBackendLabel();
          }
        }
      } catch {
        // Fallback cleanly to Canvas2D only after WebGPU adapter/device acquisition genuinely fails
      }
    }

    if (this.destroyed) {
      return this.getBackendLabel();
    }
    this.ctx2d = this.canvas.getContext('2d');
    this.mode = 'canvas2d';
    if (this.lastInput) {
      this.render(this.lastInput);
    }
    return this.getBackendLabel();
  }

  public render(input: WaveformRenderFrameInput): number {
    this.lastInput = input;
    // Never touch getContext('2d') while async WebGPU init() is in flight!
    if (this.mode === 'initializing' || this.destroyed) {
      return 0;
    }

    const t0 = performance.now();
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    const cssW = Math.max(1, this.canvas.clientWidth || 640);
    const cssH = Math.max(1, this.canvas.clientHeight || 96);
    const pixelW = Math.max(1, Math.floor(cssW * dpr));
    const pixelH = Math.max(1, Math.floor(cssH * dpr));

    if (this.canvas.width !== pixelW || this.canvas.height !== pixelH) {
      this.canvas.width = pixelW;
      this.canvas.height = pixelH;
    }

    if (this.mode === 'webgpu' && this.device && this.context && this.pipeline && this.uniformBuffer) {
      this.renderWebGpu(input, pixelW, pixelH);
    } else if (this.mode === 'canvas2d') {
      if (!this.ctx2d) {
        this.ctx2d = this.canvas.getContext('2d');
      }
      if (this.ctx2d) {
        this.renderCanvas2dFallback(this.ctx2d, input, pixelW, pixelH);
      }
    }

    return performance.now() - t0;
  }

  private ensureMipmapUploaded(pyramid: TrackMipmapPyramid | null, level: MipmapLevelSamples): number {
    if (!this.device || !this.pipeline || !this.uniformBuffer) return 1;
    if (!pyramid) return 1;

    const levelData = pyramid.levels[level];
    const key = `${pyramid.trackId}:${level}:${levelData.texelCount}`;
    if (key === this.uploadedTrackKey && this.mipmapGpuBuffer) {
      return levelData.texelCount;
    }

    const srcF32 = new Float32Array(levelData.buffer);
    const byteSize = Math.max(24, srcF32.byteLength);

    this.mipmapGpuBuffer?.destroy();
    const nextBuf = this.device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    // Copy from SharedArrayBuffer / ArrayBuffer into staging ArrayBuffer if needed by writeBuffer
    const uploadCopy = new Float32Array(srcF32.length);
    uploadCopy.set(srcF32);
    this.device.queue.writeBuffer(nextBuf, 0, uploadCopy.buffer);

    this.mipmapGpuBuffer = nextBuf;
    this.bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: nextBuf } },
      ],
    });
    this.uploadedTrackKey = key;
    return levelData.texelCount;
  }

  private renderWebGpu(input: WaveformRenderFrameInput, widthPx: number, heightPx: number): void {
    if (!this.device || !this.context || !this.pipeline || !this.uniformBuffer || !this.bindGroup) {
      return;
    }

    const { deck, pyramid, theme, playheadAnchorRatio, slipOverlayVisible, ghostTransition } = input;
    const palette = THEME_GPU_PALETTES[theme];
    const sr = deck.track?.sampleRate ?? 48000;
    const bpm = deck.track?.bpm ?? 126.0;
    const samplesPerBeat = (sr * 60) / bpm;
    const anchorSample = deck.playheadSample + deck.zoomOffsetSamples;
    const samplesPerPx = getSamplesPerPixel(deck.waveformZoom, widthPx, sr);
    const level = selectMipmapLevel(samplesPerPx);
    const texelCount = this.ensureMipmapUploaded(pyramid, level);
    if (!this.bindGroup) return;

    const anchorX = playheadAnchorRatio * widthPx;
    const slipX = pixelXForSample(
      deck.slipPlayheadSample,
      anchorSample,
      deck.waveformZoom,
      widthPx,
      sr,
      playheadAnchorRatio,
    );
    const loopInX = pixelXForSample(
      deck.loopInSample,
      anchorSample,
      deck.waveformZoom,
      widthPx,
      sr,
      playheadAnchorRatio,
    );
    const loopOutX = pixelXForSample(
      deck.loopOutSample,
      anchorSample,
      deck.waveformZoom,
      widthPx,
      sr,
      playheadAnchorRatio,
    );

    const ghostStartSample = ghostTransition.startSampleDeckA;
    const ghostEndSample = ghostStartSample + ghostTransition.durationBeats * samplesPerBeat;
    const ghostStartX = pixelXForSample(
      ghostStartSample,
      anchorSample,
      deck.waveformZoom,
      widthPx,
      sr,
      playheadAnchorRatio,
    );
    const ghostEndX = pixelXForSample(
      ghostEndSample,
      anchorSample,
      deck.waveformZoom,
      widthPx,
      sr,
      playheadAnchorRatio,
    );
    const ghostStatusNum =
      ghostTransition.status === 'STAGED' ? 1 : ghostTransition.status === 'ARMED' ? 2 : 0;

    const u = new Float32Array(72);
    u[0] = widthPx;
    u[1] = heightPx;
    u[2] = anchorSample;
    u[3] = samplesPerPx;
    u[4] = anchorX;
    u[5] = level;
    u[6] = pyramid ? texelCount : 0;
    u[7] = samplesPerBeat;
    u[8] = (deck.gridOffsetMs / 1000) * sr;
    u[9] = slipX;
    u[10] = slipOverlayVisible ? 1 : 0;
    u[11] = deck.loopActive ? 1 : 0;
    u[12] = loopInX;
    u[13] = loopOutX;
    u[14] = deck.stems.bass.muted ? 1 : 0;
    u[15] = deck.stems.vocals.muted ? 1 : 0;
    u[16] = deck.stems.drums.muted ? 1 : 0;
    u[17] = deck.stems.other.muted ? 1 : 0;
    u[18] = ghostStatusNum;
    u[19] = ghostStartX;
    u[20] = ghostEndX;
    u[21] = deck.id === 'B' || deck.id === 'D' ? 1 : 0;
    u[22] = pyramid?.source === 'native-napi' ? 1 : 0;
    u[23] = 0;

    writeVec4(u, 24, palette.surfaceWell);
    writeVec4(u, 28, palette.borderHairline);
    writeVec4(u, 32, palette.beatTick);
    writeVec4(u, 36, palette.downbeatTick);
    writeVec4(u, 40, palette.waveLow);
    writeVec4(u, 44, palette.waveMid);
    writeVec4(u, 48, palette.waveHigh);
    writeVec4(u, 52, palette.accentCue);
    writeVec4(u, 56, palette.accentSlip);
    writeVec4(u, 60, palette.accentGhost);
    writeVec4(u, 64, palette.loopFill);

    this.device.queue.writeBuffer(this.uniformBuffer, 0, u.buffer);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: palette.surfaceWell,
        },
      ],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(6, 1, 0, 0);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private renderCanvas2dFallback(
    ctx: CanvasRenderingContext2D,
    input: WaveformRenderFrameInput,
    widthPx: number,
    heightPx: number,
  ): void {
    const { deck, pyramid, theme, playheadAnchorRatio, slipOverlayVisible, ghostTransition } = input;
    const p = THEME_GPU_PALETTES[theme];
    const toCss = (c: RgbaTuple, alphaOverride?: number) =>
      `rgba(${Math.round(c.r * 255)}, ${Math.round(c.g * 255)}, ${Math.round(c.b * 255)}, ${alphaOverride ?? c.a})`;

    ctx.fillStyle = toCss(p.surfaceWell);
    ctx.fillRect(0, 0, widthPx, heightPx);

    const sr = deck.track?.sampleRate ?? 48000;
    const bpm = deck.track?.bpm ?? 126.0;
    const samplesPerBeat = (sr * 60) / bpm;
    const anchorSample = deck.playheadSample + deck.zoomOffsetSamples;
    const samplesPerPx = getSamplesPerPixel(deck.waveformZoom, widthPx, sr);
    const anchorX = playheadAnchorRatio * widthPx;
    const centerY = heightPx * 0.5;

    // Active Loop background
    if (deck.loopActive) {
      const lx0 = pixelXForSample(deck.loopInSample, anchorSample, deck.waveformZoom, widthPx, sr, playheadAnchorRatio);
      const lx1 = pixelXForSample(deck.loopOutSample, anchorSample, deck.waveformZoom, widthPx, sr, playheadAnchorRatio);
      ctx.fillStyle = toCss(p.loopFill);
      ctx.fillRect(lx0, 0, Math.max(2, lx1 - lx0), heightPx);
    }

    // Beatgrid lines
    const startSample = anchorSample - anchorX * samplesPerPx;
    const endSample = startSample + widthPx * samplesPerPx;
    const gridOffsetSamples = (deck.gridOffsetMs / 1000) * sr;
    const firstBeat = Math.floor((startSample - gridOffsetSamples) / samplesPerBeat);
    const lastBeat = Math.ceil((endSample - gridOffsetSamples) / samplesPerBeat);

    if (lastBeat - firstBeat < 256) {
      for (let b = firstBeat; b <= lastBeat; b++) {
        const bs = gridOffsetSamples + b * samplesPerBeat;
        if (bs < 0) continue;
        const bx = anchorX + (bs - anchorSample) / samplesPerPx;
        ctx.fillStyle = b % 16 === 0 ? toCss(p.downbeatTick, 0.9) : b % 4 === 0 ? toCss(p.downbeatTick, 0.5) : toCss(p.beatTick, 0.3);
        ctx.fillRect(Math.round(bx), 0, 1, heightPx);
      }
    }

    // Mipmap 3-band spectral bars
    if (pyramid) {
      const level = selectMipmapLevel(samplesPerPx);
      const levelData = pyramid.levels[level];
      const f32 = new Float32Array(levelData.buffer);
      const maxH = centerY * 0.88;

      const isNative = pyramid.source === 'native-napi';
      for (let x = 0; x < widthPx; x += 2) {
        const sAtX = startSample + x * samplesPerPx;
        const ti = Math.floor(sAtX / level);
        if (ti < 0 || ti >= levelData.texelCount) continue;
        const base = ti * 6;
        let rawLow: number;
        let rawMid: number;
        let rawHigh: number;
        if (isNative) {
          const env = Math.max(f32[base + 5] ?? 0, Math.abs(f32[base] ?? 0), Math.abs(f32[base + 1] ?? 0));
          rawLow = Math.min(1, Math.max(env * 0.62, (f32[base + 2] ?? 0) * 2.2));
          rawMid = Math.min(1, Math.max(env * 0.82, (f32[base + 3] ?? 0) * 2.6));
          rawHigh = Math.min(1, Math.max(env, (f32[base + 4] ?? 0) * 3.2));
        } else {
          rawLow = Math.max(Math.abs(f32[base]), Math.abs(f32[base + 1]));
          rawMid = f32[base + 2];
          rawHigh = f32[base + 3];
        }
        const low = rawLow * (deck.stems.bass.muted ? 0.3 : 1);
        const mid = rawMid * (deck.stems.vocals.muted ? 0.4 : 1);
        const high = rawHigh * (deck.stems.drums.muted ? 0.35 : 1);

        const hHigh = Math.max(low, mid * 0.85, high * 0.75) * maxH;
        const hMid = Math.max(low * 0.78, mid * 0.72) * maxH;
        const hLow = low * 0.52 * maxH;

        ctx.fillStyle = toCss(p.waveHigh);
        ctx.fillRect(x, centerY - hHigh, 2, hHigh * 2);
        ctx.fillStyle = toCss(p.waveMid);
        ctx.fillRect(x, centerY - hMid, 2, hMid * 2);
        ctx.fillStyle = toCss(p.waveLow);
        ctx.fillRect(x, centerY - hLow, 2, hLow * 2);
      }
    }

    // Ghost-Fader Curve
    if (ghostTransition.status !== 'NONE') {
      const gx0 = pixelXForSample(
        ghostTransition.startSampleDeckA,
        anchorSample,
        deck.waveformZoom,
        widthPx,
        sr,
        playheadAnchorRatio,
      );
      const gx1 = pixelXForSample(
        ghostTransition.startSampleDeckA + ghostTransition.durationBeats * samplesPerBeat,
        anchorSample,
        deck.waveformZoom,
        widthPx,
        sr,
        playheadAnchorRatio,
      );
      ctx.save();
      ctx.strokeStyle = toCss(p.accentGhost);
      ctx.lineWidth = 2;
      if (ghostTransition.status === 'STAGED') {
        ctx.setLineDash([6, 5]);
      }
      ctx.beginPath();
      const isB = deck.id === 'B' || deck.id === 'D';
      for (let i = 0; i <= 24; i++) {
        const t = i / 24;
        const s = t * t * (3 - 2 * t);
        const val = isB ? s : 1 - s;
        const px = gx0 + (gx1 - gx0) * t;
        const py = heightPx - (0.12 + val * 0.76) * heightPx;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Slip Virtual Playhead
    if (slipOverlayVisible) {
      const sx = pixelXForSample(deck.slipPlayheadSample, anchorSample, deck.waveformZoom, widthPx, sr, playheadAnchorRatio);
      ctx.fillStyle = toCss(p.accentSlip);
      ctx.fillRect(Math.round(sx) - 1, 0, 2, heightPx);
    }

    // Playhead Needle + Sharp Triangular Cap
    const ax = Math.round(anchorX);
    ctx.fillStyle = toCss(p.accentCue);
    ctx.fillRect(ax - 1, 0, 2, heightPx);
    ctx.beginPath();
    ctx.moveTo(ax - 5, 0);
    ctx.lineTo(ax + 5, 0);
    ctx.lineTo(ax, 7);
    ctx.closePath();
    ctx.fill();
  }

  public destroy(): void {
    this.destroyed = true;
    this.uniformBuffer?.destroy();
    this.mipmapGpuBuffer?.destroy();
    this.device = null;
  }
}

function writeVec4(arr: Float32Array, offset: number, c: RgbaTuple): void {
  arr[offset + 0] = c.r;
  arr[offset + 1] = c.g;
  arr[offset + 2] = c.b;
  arr[offset + 3] = c.a;
}
