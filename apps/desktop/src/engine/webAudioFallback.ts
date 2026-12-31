import { BoothEngineState, computeDeckAudibleWeight, getDeckEffectiveBpm } from './boothStore';

/**
 * Zero-Silence WebAudio Safety Net:
 * Whenever the native Rust hardware audio thread is inactive (`!nativeEngineActive`)
 * or running in `null_clock` simulation, mirrors Deck A and Deck B playback via
 * HTMLAudioElement reading from `http://127.0.0.1:49200/preview/:trackId`.
 */
export class WebAudioFallbackPlayer {
  private audioA: HTMLAudioElement | null = null;
  private audioB: HTMLAudioElement | null = null;
  private trackIdA: string | null = null;
  private trackIdB: string | null = null;

  public sync(state: BoothEngineState): void {
    if (typeof window === 'undefined' || typeof Audio === 'undefined') return;

    const shouldPlayViaWeb =
      !state.nativeEngineActive || state.nativeBackendMode === 'null_clock';

    if (!shouldPlayViaWeb) {
      this.pauseDeck('A');
      this.pauseDeck('B');
      return;
    }

    this.syncDeck('A', state);
    this.syncDeck('B', state);
  }

  private syncDeck(deckId: 'A' | 'B', state: BoothEngineState): void {
    const deck = state.decks[deckId];
    const track = deck.track;
    const isPlaying =
      deck.transportState === 'PLAYING_LATCHED' ||
      deck.transportState === 'CUE_PREVIEW_HOLD';

    if (!track || !isPlaying) {
      this.pauseDeck(deckId);
      return;
    }

    let audio = deckId === 'A' ? this.audioA : this.audioB;
    const currentId = deckId === 'A' ? this.trackIdA : this.trackIdB;

    if (!audio) {
      audio = new Audio();
      audio.preload = 'auto';
      if (deckId === 'A') this.audioA = audio;
      else this.audioB = audio;
    }

    if (currentId !== track.id) {
      if (deckId === 'A') this.trackIdA = track.id;
      else this.trackIdB = track.id;
      audio.src = `http://127.0.0.1:49200/preview/${encodeURIComponent(track.id)}`;
    }

    const masterGain = Math.max(0, Math.min(1, Math.pow(10, state.masterLevelDb / 20)));
    const weight = Math.max(0, Math.min(1, computeDeckAudibleWeight(state, deckId)));
    audio.volume = Math.max(0, Math.min(1, weight * masterGain));

    const rate = Math.max(0.5, Math.min(2, getDeckEffectiveBpm(deck) / Math.max(30, track.bpm || 126)));
    if (Math.abs(audio.playbackRate - rate) > 0.01) {
      audio.playbackRate = rate;
    }

    const targetSec = deck.playheadSample / Math.max(8000, track.sampleRate);
    if (Number.isFinite(targetSec) && Math.abs((audio.currentTime || 0) - targetSec) > 0.4) {
      try {
        audio.currentTime = targetSec;
      } catch {
        // Ignore seek before metadata loaded
      }
    }

    if (audio.paused) {
      void audio.play().catch(() => {
        // Ignore headless autoplay rejection cleanly
      });
    }
  }

  private pauseDeck(deckId: 'A' | 'B'): void {
    const audio = deckId === 'A' ? this.audioA : this.audioB;
    if (audio && !audio.paused) {
      try {
        audio.pause();
      } catch {
        // Ignore
      }
    }
  }

  public dispose(): void {
    this.pauseDeck('A');
    this.pauseDeck('B');
    this.audioA = null;
    this.audioB = null;
    this.trackIdA = null;
    this.trackIdB = null;
  }
}
