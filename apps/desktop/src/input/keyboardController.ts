import { BoothStore } from '../engine/boothStore';
import { DeckId, TrackMetadata } from '../bridge/types';

export interface KeyboardUiHooks {
  focusSearchInput?: () => void;
  focusAiCommandInput?: () => void;
  returnFocusToBooth?: () => void;
  getAvailableTracks?: () => TrackMetadata[];
}

const TEXT_INPUT_TYPES = new Set([
  'text',
  'search',
  'number',
  'password',
  'email',
  'url',
  'tel',
  '',
]);

export function isEditableFocusTarget(target: EventTarget | null): boolean {
  const candidates: Array<Element | null> = [];
  if (target && typeof (target as Element).tagName === 'string') {
    candidates.push(target as Element);
  }
  if (typeof document !== 'undefined' && document.activeElement) {
    candidates.push(document.activeElement);
  }

  for (const el of candidates) {
    if (!el) continue;
    if (el.getAttribute?.('data-focus-trap') === 'true') {
      return true;
    }
    if ((el as HTMLElement).isContentEditable || el.getAttribute?.('contenteditable') === 'true') {
      return true;
    }
    const tag = el.tagName.toUpperCase();
    if (tag === 'TEXTAREA' || tag === 'SELECT') {
      return true;
    }
    if (tag === 'INPUT') {
      const inputType = ((el as HTMLInputElement).type || 'text').toLowerCase();
      if (TEXT_INPUT_TYPES.has(inputType)) {
        return true;
      }
    }
  }
  return false;
}

function isButtonFocusTarget(target: EventTarget | null): boolean {
  const el =
    (target && typeof (target as Element).tagName === 'string' ? (target as Element) : null) ??
    (typeof document !== 'undefined' ? document.activeElement : null);
  if (!el) return false;
  const tag = el.tagName.toUpperCase();
  if (tag === 'BUTTON') return true;
  if (tag === 'INPUT') {
    const t = ((el as HTMLInputElement).type || '').toLowerCase();
    return t === 'button' || t === 'submit' || t === 'checkbox' || t === 'range';
  }
  return false;
}

function normalizeToken(e: KeyboardEvent): string {
  const code = e.code || '';
  if (code.startsWith('Key') && code.length === 4) {
    return code.slice(3).toLowerCase();
  }
  if (code.startsWith('Digit') && code.length === 6) {
    return code.slice(5);
  }
  if (code === 'Semicolon') return ';';
  if (code === 'Comma') return ',';
  if (code === 'Period') return '.';
  if (code === 'Slash') return '/';
  if (code === 'Backslash') return '\\';
  if (code === 'Equal') return '=';
  if (code === 'Minus') return '-';
  if (code === 'Space') return ' ';

  const k = e.key || '';
  if (k === ':') return ';';
  if (k === '<') return ',';
  if (k === '>') return '.';
  if (k === '?') return '/';
  if (k === '+') return '=';
  if (k === '_') return '-';
  if (k === '!') return '1';
  if (k === '@') return '2';
  if (k === '#') return '3';
  if (k === '$') return '4';
  if (k === '&') return '7';
  if (k === '*') return '8';
  if (k === '(') return '9';
  if (k === ')') return '0';
  return k.length === 1 ? k.toLowerCase() : k;
}

export class BoothKeyboardController {
  private readonly store: BoothStore;
  private readonly hooks: KeyboardUiHooks;
  private readonly heldTokens = new Set<string>();
  private lastSyncTapMs: Record<DeckId, number> = { A: 0, B: 0, C: 0, D: 0 };

  constructor(store: BoothStore, hooks: KeyboardUiHooks = {}) {
    this.store = store;
    this.hooks = hooks;
  }

  public handleKeyDown = (e: KeyboardEvent): void => {
    const key = e.key || '';
    const token = normalizeToken(e);
    const ctrlOrMeta = e.ctrlKey || e.metaKey;
    const editableFocused = isEditableFocusTarget(e.target);

    // 1. Unconditional Emergency Hardware Panic: Shift + Esc works everywhere
    if (key === 'Escape' && e.shiftKey) {
      e.preventDefault();
      if (editableFocused && typeof document !== 'undefined') {
        (document.activeElement as HTMLElement | null)?.blur?.();
        this.hooks.returnFocusToBooth?.();
      }
      this.store.triggerHardwarePanic();
      return;
    }

    // 2. Strict Input Focus-Trap: Suspend 100% of single-key and Shift+Letter deck bindings
    if (editableFocused) {
      if (key === 'Escape') {
        e.preventDefault();
        if (typeof document !== 'undefined') {
          (document.activeElement as HTMLElement | null)?.blur?.();
        }
        const curState = this.store.getState();
        if (curState.aiSpotlightOpen) {
          this.store.toggleAiSpotlight(false);
        } else if (curState.preferencesOpen) {
          this.store.closePreferences();
        }
        this.hooks.returnFocusToBooth?.();
      }
      return;
    }

    // Ignore OS key auto-repeat on momentary hold keys (CUE, Play, Censor)
    if (e.repeat && (token === 's' || token === 'k' || token === 'a' || token === 'j' || token === 'r' || token === 'u')) {
      e.preventDefault();
      return;
    }

    this.heldTokens.add(token);
    const state = this.store.getState();

    // 3. Global Function Views, Drawers & Modals (<= 16ms swap)
    if (key === 'F1') {
      e.preventDefault();
      this.store.setView('F1');
      return;
    }
    if (key === 'F2') {
      e.preventDefault();
      if (e.shiftKey) {
        if (state.activeView !== 'F2') {
          this.store.setView('F2');
        }
        this.store.toggleFourDeckMode();
      } else {
        this.store.setView('F2');
      }
      return;
    }
    if (key === 'F3') {
      e.preventDefault();
      this.store.setView('F3');
      return;
    }
    if (key === 'F4') {
      e.preventDefault();
      this.store.toggleMasterDrawer();
      return;
    }
    if (key === 'F5' || (ctrlOrMeta && token === ',')) {
      e.preventDefault();
      this.store.openPreferences(key === 'F5' ? 'ai' : undefined);
      return;
    }
    if (key === 'Tab' && state.activeView === 'F2') {
      e.preventDefault();
      this.store.toggleQuickCrate();
      return;
    }

    // 4. Global Search, AI Command Spotlight (\ / Ctrl+K), Escape, Enter Approve
    if (ctrlOrMeta && token === 'f') {
      e.preventDefault();
      if (state.activeView === 'F2' && !state.quickCrateOpen) {
        this.store.toggleQuickCrate(true);
      }
      this.hooks.focusSearchInput?.();
      return;
    }
    if (token === '\\' || (ctrlOrMeta && (token === ' ' || token === 'k'))) {
      e.preventDefault();
      this.store.toggleAiSpotlight(true);
      this.hooks.focusAiCommandInput?.();
      return;
    }
    if (key === 'Escape') {
      e.preventDefault();
      if (state.activePopover !== 'none') {
        this.store.closeActivePopover();
        return;
      }
      if (state.aiSpotlightOpen) {
        this.store.toggleAiSpotlight(false);
        return;
      }
      if (state.preferencesOpen) {
        this.store.closePreferences();
        return;
      }
      if (state.masterDrawerOpen) {
        this.store.toggleMasterDrawer(false);
        return;
      }
      if (state.quickCrateOpen) {
        this.store.toggleQuickCrate(false);
        return;
      }
      this.store.abortGhostTransition();
      return;
    }
    if (key === 'Enter' && state.ghostTransition.status === 'STAGED') {
      e.preventDefault();
      this.store.approveGhostTransition();
      return;
    }

    // 5. Spacebar Universal Play/Pause across AutoMix, Library, Pro Decks, and Studio!
    // (Respect focused buttons so Space clicks the focused button naturally)
    if (token === ' ' || key === ' ') {
      if (isButtonFocusTarget(e.target)) {
        return;
      }
      e.preventDefault();
      if (state.activeView === 'F3') {
        this.store.toggleTimelinePlay();
        return;
      }
      if (state.activeView === 'F2') {
        if (
          state.autoMix.runState === 'playing' ||
          state.autoMix.runState === 'transitioning'
        ) {
          this.store.toggleAutoMixPlay();
        } else {
          this.store.pressPlayPause(state.leftFocusDeck, false);
        }
        return;
      }
      this.store.toggleAutoMixPlay();
      return;
    }

    // 6. Instant Doubles (Ctrl+Shift+Left/Right) & Selected Crate Track Load (Shift+Left/Right)
    const leftDeck: DeckId = state.leftFocusDeck;
    const rightDeck: DeckId = state.rightFocusDeck;

    if (key === 'ArrowRight' && e.shiftKey) {
      e.preventDefault();
      if (ctrlOrMeta) {
        this.store.triggerInstantDoubles(leftDeck, rightDeck);
      } else {
        this.loadSelectedCrateTrack(rightDeck, false);
      }
      return;
    }
    if (key === 'ArrowLeft' && e.shiftKey) {
      e.preventDefault();
      if (ctrlOrMeta) {
        this.store.triggerInstantDoubles(rightDeck, leftDeck);
      } else {
        this.loadSelectedCrateTrack(leftDeck, false);
      }
      return;
    }

    // Avoid hijacking Ctrl/Cmd shortcuts like Ctrl+C / Ctrl+V / Ctrl+Z
    if (ctrlOrMeta) {
      return;
    }

    // 7. Global Quantize (Shift + Q), Focal Zoom (= / -), Elastic Warp Anchor (Alt + W)
    if (e.shiftKey && token === 'q') {
      e.preventDefault();
      this.store.toggleGlobalQuantize();
      return;
    }
    if (token === '=') {
      e.preventDefault();
      this.store.zoomActiveWaveformsStep(1.25);
      return;
    }
    if (token === '-') {
      e.preventDefault();
      this.store.zoomActiveWaveformsStep(0.8);
      return;
    }
    if (e.altKey && token === 'w') {
      e.preventDefault();
      this.store.dropWarpAnchor(leftDeck);
      return;
    }

    // 8. Momentary Censor / Slip-Reverse: Alt + R (Left Deck), Alt + U (Right Deck)
    if (e.altKey && token === 'r') {
      e.preventDefault();
      this.store.setCensorActive(leftDeck, true);
      return;
    }
    if (e.altKey && token === 'u') {
      e.preventDefault();
      this.store.setCensorActive(rightDeck, true);
      return;
    }

    // 9. Left Hand Deck Matrix (Deck A or C)
    switch (token) {
      case 'a': {
        e.preventDefault();
        const d = state.decks[leftDeck];
        if (e.shiftKey && d.transportState !== 'PLAYING_LATCHED') {
          this.store.toggleDeckFlag(leftDeck, 'vinylMode');
        } else {
          this.store.pressPlayPause(leftDeck, e.shiftKey);
        }
        return;
      }
      case 's': {
        e.preventDefault();
        this.store.pressCueDown(leftDeck, { shift: e.shiftKey, alt: e.altKey });
        return;
      }
      case 'd': {
        e.preventDefault();
        if (e.shiftKey) {
          this.store.toggleDeckFlag(leftDeck, 'keylock');
        } else {
          this.handleSyncKey(leftDeck);
        }
        return;
      }
      case 'f': {
        e.preventDefault();
        this.store.toggleDeckFlag(leftDeck, e.shiftKey ? 'slipMode' : 'pflCue');
        return;
      }
      case '1':
      case '2':
      case '3':
      case '4': {
        e.preventDefault();
        this.store.triggerHotCue(leftDeck, parseInt(token, 10) - 1, e.shiftKey);
        return;
      }
      case 'q':
        e.preventDefault();
        this.store.toggleStemMute(leftDeck, 'drums', false);
        return;
      case 'w':
        e.preventDefault();
        this.store.toggleStemMute(leftDeck, 'bass', e.shiftKey);
        return;
      case 'e':
        e.preventDefault();
        this.store.toggleStemMute(leftDeck, 'vocals', e.shiftKey);
        return;
      case 'r':
        e.preventDefault();
        this.store.toggleStemMute(leftDeck, 'other', e.shiftKey);
        return;
      case 't':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.toggleDeckFlag(leftDeck, 'savedLoopAutoEngage');
        } else {
          this.store.toggleAutoLoop(leftDeck, 4);
        }
        return;
      case 'z':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.beatJump(leftDeck, -4);
        } else {
          this.store.scaleLoop(leftDeck, 0.5);
        }
        return;
      case 'x':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.beatJump(leftDeck, 4);
        } else {
          this.store.scaleLoop(leftDeck, 2);
        }
        return;
      case 'c':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.setSoftwarePitchPct(leftDeck, state.decks[leftDeck].pitchPctSw - 0.5);
        } else {
          this.store.beatJump(leftDeck, -4);
        }
        return;
      case 'v':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.setSoftwarePitchPct(leftDeck, state.decks[leftDeck].pitchPctSw + 0.5);
        } else {
          this.store.beatJump(leftDeck, 4);
        }
        return;
      case 'g':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.triggerInstantDoubles('A', 'C');
        } else {
          this.store.toggleLeftFocusDeck();
        }
        return;
    }

    // 10. Right Hand Deck Matrix (Deck B or D)
    switch (token) {
      case 'j': {
        e.preventDefault();
        const d = state.decks[rightDeck];
        if (e.shiftKey && d.transportState !== 'PLAYING_LATCHED') {
          this.store.toggleDeckFlag(rightDeck, 'vinylMode');
        } else {
          this.store.pressPlayPause(rightDeck, e.shiftKey);
        }
        return;
      }
      case 'k': {
        e.preventDefault();
        this.store.pressCueDown(rightDeck, { shift: e.shiftKey, alt: e.altKey });
        return;
      }
      case 'l': {
        e.preventDefault();
        if (e.shiftKey) {
          this.store.toggleDeckFlag(rightDeck, 'keylock');
        } else {
          this.handleSyncKey(rightDeck);
        }
        return;
      }
      case ';': {
        e.preventDefault();
        this.store.toggleDeckFlag(rightDeck, e.shiftKey ? 'slipMode' : 'pflCue');
        return;
      }
      case '7':
      case '8':
      case '9':
      case '0': {
        e.preventDefault();
        const slot = token === '0' ? 3 : parseInt(token, 10) - 7;
        this.store.triggerHotCue(rightDeck, slot, e.shiftKey);
        return;
      }
      case 'u':
        e.preventDefault();
        this.store.toggleStemMute(rightDeck, 'drums', e.shiftKey);
        return;
      case 'i':
        e.preventDefault();
        this.store.toggleStemMute(rightDeck, 'bass', e.shiftKey);
        return;
      case 'o':
        e.preventDefault();
        this.store.toggleStemMute(rightDeck, 'vocals', e.shiftKey);
        return;
      case 'p':
        e.preventDefault();
        this.store.toggleStemMute(rightDeck, 'other', e.shiftKey);
        return;
      case 'y':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.toggleDeckFlag(rightDeck, 'savedLoopAutoEngage');
        } else {
          this.store.toggleAutoLoop(rightDeck, 4);
        }
        return;
      case 'm':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.beatJump(rightDeck, -4);
        } else {
          this.store.scaleLoop(rightDeck, 0.5);
        }
        return;
      case ',':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.beatJump(rightDeck, 4);
        } else {
          this.store.scaleLoop(rightDeck, 2);
        }
        return;
      case '.':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.setSoftwarePitchPct(rightDeck, state.decks[rightDeck].pitchPctSw - 0.5);
        } else {
          this.store.beatJump(rightDeck, -4);
        }
        return;
      case '/':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.setSoftwarePitchPct(rightDeck, state.decks[rightDeck].pitchPctSw + 0.5);
        } else {
          this.store.beatJump(rightDeck, 4);
        }
        return;
      case 'h':
        e.preventDefault();
        if (e.shiftKey) {
          this.store.triggerInstantDoubles('B', 'D');
        } else {
          this.store.toggleRightFocusDeck();
        }
        return;
    }
  };

  public handleKeyUp = (e: KeyboardEvent): void => {
    const token = normalizeToken(e);
    this.heldTokens.delete(token);

    if (isEditableFocusTarget(e.target)) {
      return;
    }

    const state = this.store.getState();
    const leftDeck: DeckId = state.leftFocusDeck;
    const rightDeck: DeckId = state.rightFocusDeck;

    if (token === 's') {
      e.preventDefault();
      this.store.releaseCueUp(leftDeck);
      return;
    }
    if (token === 'k') {
      e.preventDefault();
      this.store.releaseCueUp(rightDeck);
      return;
    }
    if (token === 'r' && state.decks[leftDeck].censorActive) {
      e.preventDefault();
      this.store.setCensorActive(leftDeck, false);
      return;
    }
    if (token === 'u' && state.decks[rightDeck].censorActive) {
      e.preventDefault();
      this.store.setCensorActive(rightDeck, false);
    }
  };

  private handleSyncKey(deckId: DeckId): void {
    const now = performance.now();
    if (now - this.lastSyncTapMs[deckId] <= 300) {
      this.store.setMasterDeck(deckId);
    } else {
      this.store.toggleDeckSync(deckId);
    }
    this.lastSyncTapMs[deckId] = now;
  }

  private loadSelectedCrateTrack(deckId: DeckId, shiftOverride: boolean): void {
    const tracks = this.hooks.getAvailableTracks?.() ?? [];
    const selId = this.store.getState().selectedCrateTrackId;
    const found = tracks.find((t) => t.id === selId) ?? tracks[0];
    if (found) {
      this.store.loadTrackToDeck(deckId, found, shiftOverride);
    }
  }

  public attach(target: Window | Document = window): () => void {
    target.addEventListener('keydown', this.handleKeyDown as EventListener);
    target.addEventListener('keyup', this.handleKeyUp as EventListener);
    return () => {
      target.removeEventListener('keydown', this.handleKeyDown as EventListener);
      target.removeEventListener('keyup', this.handleKeyUp as EventListener);
    };
  }
}
