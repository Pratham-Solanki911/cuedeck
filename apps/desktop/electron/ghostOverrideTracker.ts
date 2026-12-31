import { DeckId } from '../src/bridge/types';
import {
  OVERRIDE_ALL_MANUAL_PANIC,
  OVERRIDE_LANE_CROSSFADER,
  OVERRIDE_LANE_DECK_A_FADER,
  OVERRIDE_LANE_DECK_A_FILTER,
  OVERRIDE_LANE_DECK_A_HIGH,
  OVERRIDE_LANE_DECK_A_LOW,
  OVERRIDE_LANE_DECK_A_MID,
  OVERRIDE_LANE_DECK_B_FADER,
  OVERRIDE_LANE_DECK_B_FILTER,
  OVERRIDE_LANE_DECK_B_HIGH,
  OVERRIDE_LANE_DECK_B_LOW,
  OVERRIDE_LANE_DECK_B_MID,
} from '../src/bridge/sharedMemory';

export function parseRustDeckId(raw: unknown): DeckId | null {
  if (typeof raw === 'number') {
    if (raw === 0) return 'A';
    if (raw === 1) return 'B';
    if (raw === 2) return 'C';
    if (raw === 3) return 'D';
  }
  switch (String(raw ?? '').trim().toLowerCase()) {
    case 'deck_a':
    case 'decka':
    case 'a':
      return 'A';
    case 'deck_b':
    case 'deckb':
    case 'b':
      return 'B';
    case 'deck_c':
    case 'deckc':
    case 'c':
      return 'C';
    case 'deck_d':
    case 'deckd':
    case 'd':
      return 'D';
    default:
      return null;
  }
}

export function mapYieldEventToUiBit(deckRaw: unknown, laneRaw: unknown): number {
  const lane = String(laneRaw ?? '').trim().toLowerCase();
  if (lane === 'crossfader') {
    return OVERRIDE_LANE_CROSSFADER;
  }
  const deck = parseRustDeckId(deckRaw);
  if (deck === 'A') {
    if (lane === 'fader') return OVERRIDE_LANE_DECK_A_FADER;
    if (lane === 'eq_low_db' || lane === 'low') return OVERRIDE_LANE_DECK_A_LOW;
    if (lane === 'eq_mid_db' || lane === 'mid') return OVERRIDE_LANE_DECK_A_MID;
    if (lane === 'eq_high_db' || lane === 'high') return OVERRIDE_LANE_DECK_A_HIGH;
    if (lane === 'filter_norm' || lane === 'filter') return OVERRIDE_LANE_DECK_A_FILTER;
  } else if (deck === 'B') {
    if (lane === 'fader') return OVERRIDE_LANE_DECK_B_FADER;
    if (lane === 'eq_low_db' || lane === 'low') return OVERRIDE_LANE_DECK_B_LOW;
    if (lane === 'eq_mid_db' || lane === 'mid') return OVERRIDE_LANE_DECK_B_MID;
    if (lane === 'eq_high_db' || lane === 'high') return OVERRIDE_LANE_DECK_B_HIGH;
    if (lane === 'filter_norm' || lane === 'filter') return OVERRIDE_LANE_DECK_B_FILTER;
  }
  return 0;
}

function normalizeTxStatus(rawStatus: unknown): string {
  if (typeof rawStatus === 'string') {
    return rawStatus.trim().toLowerCase();
  }
  if (rawStatus && typeof rawStatus === 'object' && 'status' in rawStatus) {
    return String((rawStatus as Record<string, unknown>).status ?? '')
      .trim()
      .toLowerCase();
  }
  return '';
}

export interface ReconcileGhostTelemetryInput {
  rawManualOverride: boolean;
  ghostTransactions: Array<Record<string, unknown>>;
  recentEvents: Array<Record<string, unknown>>;
  snapIsFresh: boolean;
}

export interface ReconcileGhostTelemetryOutput {
  manualOverrideActive: boolean;
  uiOverrideMask: number;
  ghostStatus: 'NONE' | 'STAGED' | 'ARMED';
  ghostTxId: string | null;
  onAirRejectedDecks: DeckId[];
}

export class GhostOverrideTracker {
  private activeGhostTxId: string | null = null;
  private lastGhostStatus: 'NONE' | 'STAGED' | 'ARMED' = 'NONE';
  private uiOverrideMask = 0;
  private manualPanicLatched = false;
  private panicClearedUntilNativeAck = false;
  private readonly lastDeckEqKills: Record<
    DeckId,
    { low: boolean; mid: boolean; high: boolean }
  > = {
    A: { low: false, mid: false, high: false },
    B: { low: false, mid: false, high: false },
    C: { low: false, mid: false, high: false },
    D: { low: false, mid: false, high: false },
  };

  public getActiveGhostTxId(): string | null {
    return this.activeGhostTxId;
  }

  public getUiOverrideMask(): number {
    return this.uiOverrideMask;
  }

  public isManualPanicLatched(): boolean {
    return this.manualPanicLatched;
  }

  public onStage(txId: string): void {
    this.activeGhostTxId = txId;
    this.lastGhostStatus = 'STAGED';
    this.uiOverrideMask = 0;
    this.manualPanicLatched = false;
    this.panicClearedUntilNativeAck = true;
  }

  public onApprove(txId?: string): string | null {
    const id = txId || this.activeGhostTxId;
    if (!id) return null;
    this.activeGhostTxId = id;
    this.lastGhostStatus = 'ARMED';
    this.manualPanicLatched = false;
    this.panicClearedUntilNativeAck = true;
    return id;
  }

  public onAbort(txId?: string): string | null {
    const id = txId || this.activeGhostTxId;
    if (!txId || txId === this.activeGhostTxId) {
      this.activeGhostTxId = null;
      this.lastGhostStatus = 'NONE';
      if (!this.manualPanicLatched) {
        this.uiOverrideMask = 0;
      }
    }
    return id;
  }

  public onCommand(cmd: Record<string, unknown>): void {
    const type = String(cmd.type ?? '').trim().toLowerCase();
    if (type === 'panic_override') {
      this.manualPanicLatched = true;
      this.panicClearedUntilNativeAck = false;
      this.uiOverrideMask = OVERRIDE_ALL_MANUAL_PANIC;
      this.activeGhostTxId = null;
      this.lastGhostStatus = 'NONE';
      return;
    }

    if (type === 'clear_manual_override') {
      this.manualPanicLatched = false;
      this.panicClearedUntilNativeAck = true;
      this.uiOverrideMask = 0;
      return;
    }

    const deck = parseRustDeckId(cmd.deck);

    // Always track per-deck EQ kill states so single-band kill toggles diff accurately
    if ((type === 'set_eq_kills' || type === 'set_eq_kill') && deck) {
      const prev = this.lastDeckEqKills[deck];
      const explicitBand = String(cmd.band ?? '').trim().toLowerCase();
      let lowChanged = false;
      let midChanged = false;
      let highChanged = false;

      if (explicitBand === 'low' || explicitBand === 'killlow') {
        lowChanged = true;
        prev.low = cmd.killed !== undefined ? Boolean(cmd.killed) : !prev.low;
      } else if (explicitBand === 'mid' || explicitBand === 'killmid') {
        midChanged = true;
        prev.mid = cmd.killed !== undefined ? Boolean(cmd.killed) : !prev.mid;
      } else if (explicitBand === 'high' || explicitBand === 'killhigh') {
        highChanged = true;
        prev.high = cmd.killed !== undefined ? Boolean(cmd.killed) : !prev.high;
      } else {
        const nextLow = Boolean(cmd.low_kill);
        const nextMid = Boolean(cmd.mid_kill);
        const nextHigh = Boolean(cmd.high_kill);
        lowChanged = nextLow !== prev.low;
        midChanged = nextMid !== prev.mid;
        highChanged = nextHigh !== prev.high;
        if (!lowChanged && !midChanged && !highChanged) {
          lowChanged = nextLow;
          midChanged = nextMid;
          highChanged = nextHigh;
        }
        prev.low = nextLow;
        prev.mid = nextMid;
        prev.high = nextHigh;
      }

      if (this.activeGhostTxId) {
        if (deck === 'A') {
          if (lowChanged) this.uiOverrideMask |= OVERRIDE_LANE_DECK_A_LOW;
          if (midChanged) this.uiOverrideMask |= OVERRIDE_LANE_DECK_A_MID;
          if (highChanged) this.uiOverrideMask |= OVERRIDE_LANE_DECK_A_HIGH;
        } else if (deck === 'B') {
          if (lowChanged) this.uiOverrideMask |= OVERRIDE_LANE_DECK_B_LOW;
          if (midChanged) this.uiOverrideMask |= OVERRIDE_LANE_DECK_B_MID;
          if (highChanged) this.uiOverrideMask |= OVERRIDE_LANE_DECK_B_HIGH;
        }
      }
      return;
    }

    if (!this.activeGhostTxId) return;

    if (type === 'set_crossfader_position') {
      this.uiOverrideMask |= OVERRIDE_LANE_CROSSFADER;
      return;
    }

    if (type === 'set_channel_fader') {
      if (deck === 'A') this.uiOverrideMask |= OVERRIDE_LANE_DECK_A_FADER;
      if (deck === 'B') this.uiOverrideMask |= OVERRIDE_LANE_DECK_B_FADER;
    } else if (type === 'set_eq_band_db') {
      const band = String(cmd.band ?? '').trim().toLowerCase();
      if (deck === 'A') {
        if (band === 'low') this.uiOverrideMask |= OVERRIDE_LANE_DECK_A_LOW;
        if (band === 'mid') this.uiOverrideMask |= OVERRIDE_LANE_DECK_A_MID;
        if (band === 'high') this.uiOverrideMask |= OVERRIDE_LANE_DECK_A_HIGH;
      } else if (deck === 'B') {
        if (band === 'low') this.uiOverrideMask |= OVERRIDE_LANE_DECK_B_LOW;
        if (band === 'mid') this.uiOverrideMask |= OVERRIDE_LANE_DECK_B_MID;
        if (band === 'high') this.uiOverrideMask |= OVERRIDE_LANE_DECK_B_HIGH;
      }
    } else if (type === 'set_eq_db') {
      if (deck === 'A') {
        this.uiOverrideMask |=
          OVERRIDE_LANE_DECK_A_LOW | OVERRIDE_LANE_DECK_A_MID | OVERRIDE_LANE_DECK_A_HIGH;
      } else if (deck === 'B') {
        this.uiOverrideMask |=
          OVERRIDE_LANE_DECK_B_LOW | OVERRIDE_LANE_DECK_B_MID | OVERRIDE_LANE_DECK_B_HIGH;
      }
    } else if (type === 'set_filter_norm') {
      if (deck === 'A') this.uiOverrideMask |= OVERRIDE_LANE_DECK_A_FILTER;
      if (deck === 'B') this.uiOverrideMask |= OVERRIDE_LANE_DECK_B_FILTER;
    }
  }

  public reconcileTelemetry(
    input: ReconcileGhostTelemetryInput,
  ): ReconcileGhostTelemetryOutput {
    const { rawManualOverride, ghostTransactions, recentEvents, snapIsFresh } = input;
    const onAirRejectedDecks: DeckId[] = [];

    if (snapIsFresh) {
      for (const ev of recentEvents) {
        const evKind = String(ev.event ?? '').trim().toLowerCase();
        if (evKind === 'on_air_lock_rejected') {
          const dk = parseRustDeckId(ev.deck);
          if (dk && !onAirRejectedDecks.includes(dk)) {
            onAirRejectedDecks.push(dk);
          }
        } else if (evKind === 'tx_yielded_to_human') {
          if (!this.manualPanicLatched) {
            this.uiOverrideMask |= mapYieldEventToUiBit(ev.deck, ev.lane);
          }
        } else if (evKind === 'panic_override_triggered') {
          if (!this.panicClearedUntilNativeAck) {
            this.manualPanicLatched = true;
            this.uiOverrideMask = OVERRIDE_ALL_MANUAL_PANIC;
            this.activeGhostTxId = null;
            this.lastGhostStatus = 'NONE';
          }
        }
      }
    }

    if (this.panicClearedUntilNativeAck) {
      if (!rawManualOverride) {
        this.panicClearedUntilNativeAck = false;
      }
      this.manualPanicLatched = false;
    } else {
      this.manualPanicLatched = rawManualOverride;
      if (this.manualPanicLatched) {
        this.uiOverrideMask = OVERRIDE_ALL_MANUAL_PANIC;
        this.activeGhostTxId = null;
        this.lastGhostStatus = 'NONE';
      }
    }

    let ghostStatus: 'NONE' | 'STAGED' | 'ARMED' = 'NONE';
    let ghostTxId: string | null = null;

    if (!this.manualPanicLatched) {
      for (let i = ghostTransactions.length - 1; i >= 0; i--) {
        const g = ghostTransactions[i];
        const st = normalizeTxStatus(g.status);
        const spec = (g.spec ?? {}) as Record<string, unknown>;
        const id = String(spec.tx_id ?? g.tx_id ?? '').trim();
        if (st === 'armed' || st === 'executing' || st === 'yielded_to_human') {
          ghostStatus = 'ARMED';
          ghostTxId = id || this.activeGhostTxId;
          break;
        }
        if (st === 'staged') {
          ghostStatus = 'STAGED';
          ghostTxId = id || this.activeGhostTxId;
          break;
        }
      }

      if (ghostStatus !== 'NONE' && ghostTxId) {
        this.activeGhostTxId = ghostTxId;
        this.lastGhostStatus = ghostStatus;
      } else if (!snapIsFresh && this.activeGhostTxId) {
        ghostTxId = this.activeGhostTxId;
        ghostStatus = this.lastGhostStatus === 'NONE' ? 'STAGED' : this.lastGhostStatus;
      } else if (snapIsFresh && ghostStatus === 'NONE') {
        this.activeGhostTxId = null;
        this.lastGhostStatus = 'NONE';
        this.uiOverrideMask = 0;
      }
    }

    return {
      manualOverrideActive: this.manualPanicLatched,
      uiOverrideMask: this.uiOverrideMask,
      ghostStatus,
      ghostTxId,
      onAirRejectedDecks,
    };
  }
}
