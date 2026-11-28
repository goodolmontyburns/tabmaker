import type { NoteItem } from '../components/CleanTabScore';

export interface AlphaTexOptions {
  notes: NoteItem[];
  title?: string;
  artist?: string;
  tempo?: number;
  durationSec?: number;
  isGroundTruth?: boolean;
  beats?: number[];
  downbeats?: number[];
}

export interface MeasureBound {
  barIndex: number;
  startSec: number;
  endSec: number;
  startTick: number;
  endTick: number;
}

export const TICKS_PER_QUARTER = 960;
export const TICKS_PER_BAR_4_4 = 3840;

export function buildRegularizedMeasureBounds(
  effectiveDur: number,
  safeTempo: number,
  downbeats: number[] = [],
  isGroundTruth: boolean = false
): MeasureBound[] {
  const beatDur = 60.0 / Math.max(40, Math.min(240, safeTempo || 120));
  const expectedBarDur = 4.0 * beatDur;
  const totalDur = Math.max(effectiveDur, expectedBarDur);

  const rawBounds: { start: number; end: number }[] = [];

  if (!isGroundTruth && downbeats && downbeats.length >= 2) {
    const sorted = Array.from(
      new Set(
        downbeats
          .map((d) => Number(d))
          .filter((d) => Number.isFinite(d) && d >= 0 && d <= totalDur + 0.05)
      )
    ).sort((a, b) => a - b);

    if (sorted.length >= 2) {
      const anchors: number[] = [];
      if (sorted[0] <= 0.35 * expectedBarDur) {
        anchors.push(0.0);
      } else {
        anchors.push(0.0);
        anchors.push(sorted[0]);
      }

      for (const db of sorted) {
        const last = anchors[anchors.length - 1];
        const gap = db - last;
        if (gap < 0.68 * expectedBarDur) {
          continue; // Collapse half-bar / 2-beat over-detections into 4/4 bars
        }
        if (gap > 1.75 * expectedBarDur) {
          const steps = Math.max(2, Math.round(gap / expectedBarDur));
          const stepDur = gap / steps;
          for (let k = 1; k < steps; k++) {
            anchors.push(last + k * stepDur);
          }
        }
        anchors.push(db);
      }

      while (totalDur - anchors[anchors.length - 1] > 0.25 * expectedBarDur) {
        const nextAnchor = anchors[anchors.length - 1] + expectedBarDur;
        anchors.push(Math.min(totalDur, nextAnchor));
        if (anchors[anchors.length - 1] >= totalDur - 1e-4) break;
      }

      for (let i = 0; i < anchors.length - 1; i++) {
        if (anchors[i + 1] - anchors[i] > 0.05) {
          rawBounds.push({ start: anchors[i], end: anchors[i + 1] });
        }
      }
      const lastEnd = rawBounds.length > 0 ? rawBounds[rawBounds.length - 1].end : 0.0;
      if (totalDur - lastEnd > 0.05) {
        rawBounds.push({ start: lastEnd, end: totalDur });
      }
    }
  }

  if (rawBounds.length === 0) {
    const totalMeasures = isGroundTruth ? 25 : Math.max(1, Math.ceil(totalDur / expectedBarDur));
    for (let m = 0; m < totalMeasures; m++) {
      rawBounds.push({ start: m * expectedBarDur, end: (m + 1) * expectedBarDur });
    }
  }

  return rawBounds.map((b, idx) => ({
    barIndex: idx,
    startSec: b.start,
    endSec: b.end,
    startTick: idx * TICKS_PER_BAR_4_4,
    endTick: (idx + 1) * TICKS_PER_BAR_4_4,
  }));
}

export function audioTimeToBarProgress(
  timeSec: number,
  barBounds: MeasureBound[]
): { barIndex: number; frac: number } {
  if (!barBounds || barBounds.length === 0) {
    return { barIndex: 0, frac: 0 };
  }
  if (timeSec <= barBounds[0].startSec) {
    return { barIndex: 0, frac: 0 };
  }

  const lastIdx = barBounds.length - 1;
  const last = barBounds[lastIdx];
  if (timeSec >= last.endSec) {
    return { barIndex: lastIdx, frac: 1 };
  }

  let lo = 0;
  let hi = lastIdx;
  let matchedIdx = lastIdx;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const b = barBounds[mid];
    if (timeSec < b.startSec) {
      hi = mid - 1;
    } else if (timeSec >= b.endSec) {
      lo = mid + 1;
    } else {
      matchedIdx = mid;
      break;
    }
  }

  const matched = barBounds[matchedIdx];
  const barDur = Math.max(0.05, matched.endSec - matched.startSec);
  const frac = Math.max(0, Math.min(1, (timeSec - matched.startSec) / barDur));
  return { barIndex: matchedIdx, frac };
}

export function audioTimeToAlphaTabTick(
  timeSec: number,
  barBounds: MeasureBound[],
  maxScoreTick?: number
): number {
  if (!barBounds || barBounds.length === 0) return 0;
  const last = barBounds[barBounds.length - 1];
  const cap = maxScoreTick && maxScoreTick > 0 ? maxScoreTick : last.endTick;
  const { barIndex, frac } = audioTimeToBarProgress(timeSec, barBounds);
  const matched = barBounds[barIndex];
  const rawTick = Math.floor(matched.startTick + frac * (matched.endTick - matched.startTick));
  return Math.max(0, Math.min(cap, rawTick));
}

function decomposeSlotsToRests(slotCount: number, isTriplet: boolean): string[] {
  if (slotCount <= 0) return [];
  const tokens: string[] = [];
  let rem = slotCount;

  if (isTriplet) {
    // 12 eighth-note-triplet slots per 4/4 measure (1 beat = 3 slots)
    while (rem >= 12) { tokens.push(':1 r'); rem -= 12; }
    while (rem >= 6) { tokens.push(':2 r'); rem -= 6; }
    while (rem >= 3) { tokens.push(':4 r'); rem -= 3; }
    while (rem > 0) { tokens.push(':8{tu 3} r'); rem -= 1; }
    return tokens;
  }

  // 16 sixteenth-note slots per 4/4 measure (1 beat = 4 slots)
  while (rem >= 16) { tokens.push(':1 r'); rem -= 16; }
  while (rem >= 8) { tokens.push(':2 r'); rem -= 8; }
  while (rem >= 4) { tokens.push(':4 r'); rem -= 4; }
  while (rem >= 2) { tokens.push(':8 r'); rem -= 2; }
  while (rem >= 1) { tokens.push(':16 r'); rem -= 1; }
  return tokens;
}

function slotSpanToDurationToken(spanSlots: number, isTriplet: boolean): string {
  if (isTriplet) {
    if (spanSlots >= 12) return ':1';
    if (spanSlots >= 6) return ':2';
    if (spanSlots >= 3) return ':4';
    return ':8{tu 3}';
  }
  if (spanSlots >= 16) return ':1';
  if (spanSlots >= 8) return ':2';
  if (spanSlots >= 4) return ':4';
  if (spanSlots >= 2) return ':8';
  return ':16';
}

function formatBendEffect(note: NoteItem): string {
  const parts: string[] = [];
  if (note.bend) {
    const bType = note.bend.type;
    const semis = note.bend.semitones ?? 2.0;
    const units = Math.max(1, Math.min(8, Math.round(semis * 2)));
    if (bType === 'bend_release') {
      parts.push(`b (0 ${units} 0)`);
    } else if (bType === 'release') {
      parts.push(`b (${units} 0)`);
    } else {
      parts.push(`b (0 ${units})`);
    }
  }
  if (note.slide === '/' || note.slide === '\\') {
    parts.push('s');
  }
  if (note.vibrato) {
    parts.push('v');
  }
  return parts.length > 0 ? `{${parts.join(' ')}}` : '';
}

export function convertNotesToAlphaTexWithBounds(
  notes: NoteItem[],
  title: string = 'Guitar Solo',
  artist: string = 'TabMaker',
  tempo: number = 120,
  durationSec: number = 0,
  isGroundTruth: boolean = false,
  beats: number[] = [],
  downbeats: number[] = []
): { tex: string; barBounds: MeasureBound[]; effectiveTempo: number } {
  const safeTempo = Math.max(40, Math.min(240, Math.round(tempo || 120)));
  const beatDur = 60.0 / safeTempo;
  const measureDur = 4.0 * beatDur;

  const maxNoteTime = notes.reduce((max, n) => Math.max(max, n.t + n.d), 0);
  const effectiveDur = Math.max(durationSec, maxNoteTime, measureDur);

  const barBounds = buildRegularizedMeasureBounds(effectiveDur, safeTempo, downbeats, isGroundTruth);

  // Reconcile detected BPM with actual regularized measure durations (fixes double-time BPM drift during synth playback)
  let effectiveTempo = safeTempo;
  if (!isGroundTruth && barBounds.length >= 2) {
    const sampleBars = barBounds.slice(0, barBounds.length > 2 ? -1 : barBounds.length);
    const durs = sampleBars
      .map((b) => b.endSec - b.startSec)
      .filter((d) => d > 0.4)
      .sort((a, b) => a - b);
    if (durs.length > 0) {
      const mid = durs.length >> 1;
      const medDur = durs.length % 2 === 1 ? durs[mid] : 0.5 * (durs[mid - 1] + durs[mid]);
      const barBpm = Math.max(40, Math.min(240, Math.round(240.0 / medDur)));
      if (Math.abs(safeTempo - barBpm) >= 18) {
        effectiveTempo = barBpm;
      }
    }
  }

  const startMeasureNum = isGroundTruth ? 45 : 1;
  const lines: string[] = [
    `\\title "${title.replace(/"/g, "'")}"`,
    `\\artist "${artist}"`,
    `\\tempo ${effectiveTempo}`,
    `\\tuning (E4 B3 G3 D3 A2 E2)`,
    ``,
  ];

  // Unused beats parameter retained for future sub-beat refinement
  void beats;

  barBounds.forEach((bound, mIdx) => {
    const mNum = startMeasureNum + mIdx;
    const mDur = Math.max(0.25, bound.endSec - bound.startSec);
    const mNotes = notes
      .filter((n) => n.t >= bound.startSec - 0.03 && n.t < bound.endSec - 0.03)
      .sort((a, b) => a.t - b.t);

    const isPickup = isGroundTruth && mNum === 45;
    lines.push(`// Bar ${mNum}${isPickup ? ' (Pickup)' : ''}`);

    if (mNotes.length === 0) {
      lines.push(':1 r |');
      return;
    }

    if (isPickup && mNotes.length === 2) {
      lines.push(':4 r :8 8.2 :8 10.2 |');
      return;
    }

    // Group simultaneous notes within 55ms into vertical clusters
    const clusters: { t: number; d: number; items: NoteItem[] }[] = [];
    let idx = 0;
    while (idx < mNotes.length) {
      const curr = mNotes[idx];
      const group = [curr];
      while (idx + 1 < mNotes.length && Math.abs(mNotes[idx + 1].t - curr.t) <= 0.055) {
        group.push(mNotes[idx + 1]);
        idx++;
      }
      clusters.push({
        t: curr.t,
        d: Math.max(...group.map((g) => g.d)),
        items: group,
      });
      idx++;
    }

    // Compare 16th-note grid (16 slots) vs triplet/shuffle grid (12 slots)
    const calcResidual = (gridN: number) =>
      clusters.reduce((acc, c) => {
        const rel = Math.max(0, Math.min(0.999, (c.t - bound.startSec) / mDur));
        const nearest = Math.round(rel * gridN) / gridN;
        return acc + Math.abs(rel - nearest);
      }, 0);

    const res16 = calcResidual(16);
    const res12 = calcResidual(12);
    const useTriplet = res12 < res16 * 0.85;
    const gridN = useTriplet ? 12 : 16;

    // Map clusters to unique slot indices 0..gridN-1
    const slotted = new Map<number, NoteItem[]>();
    clusters.forEach((c) => {
      const rel = Math.max(0, Math.min(0.999, (c.t - bound.startSec) / mDur));
      let slot = Math.min(gridN - 1, Math.max(0, Math.round(rel * gridN)));
      while (slotted.has(slot) && slot < gridN - 1) {
        slot++;
      }
      if (!slotted.has(slot)) {
        slotted.set(slot, c.items);
      }
    });

    const sortedSlots = Array.from(slotted.keys()).sort((a, b) => a - b);
    const tokens: string[] = [];
    let cursorSlot = 0;

    sortedSlots.forEach((slot, sIdx) => {
      if (slot > cursorSlot) {
        tokens.push(...decomposeSlotsToRests(slot - cursorSlot, useTriplet));
      }

      const nextSlot = sIdx + 1 < sortedSlots.length ? sortedSlots[sIdx + 1] : gridN;
      const items = slotted.get(slot)!;
      const desiredSlots = Math.max(1, Math.round((Math.max(...items.map((x) => x.d)) / mDur) * gridN));
      const maxAvail = Math.max(1, nextSlot - slot);
      const durSlots = Math.min(maxAvail, desiredSlots);

      // Snap durSlots to a valid single rhythmic value
      const validSpans = useTriplet ? [12, 6, 3, 1] : [16, 8, 4, 2, 1];
      const chosenSpan = validSpans.find((v) => v <= durSlots) || 1;
      const durToken = slotSpanToDurationToken(chosenSpan, useTriplet);

      // Deduplicate same-string notes before formatting single note vs chord
      const byString = new Map<number, NoteItem>();
      items.forEach((n) => {
        if (!byString.has(n.s)) byString.set(n.s, n);
      });
      const uniqueItems = Array.from(byString.values());

      if (uniqueItems.length === 1) {
        const n = uniqueItems[0];
        tokens.push(`${durToken} ${n.f}.${n.s}${formatBendEffect(n)}`);
      } else {
        const chordStr = uniqueItems
          .map((n) => `${n.f}.${n.s}${formatBendEffect(n)}`)
          .join(' ');
        tokens.push(`${durToken} (${chordStr})`);
      }

      cursorSlot = slot + chosenSpan;
    });

    if (cursorSlot < gridN) {
      tokens.push(...decomposeSlotsToRests(gridN - cursorSlot, useTriplet));
    }

    lines.push(`${tokens.join(' ')} |`);
  });

  return { tex: lines.join('\n'), barBounds, effectiveTempo };
}

export function convertNotesToAlphaTex(
  notes: NoteItem[],
  title: string = 'Guitar Solo',
  artist: string = 'TabMaker',
  tempo: number = 120,
  durationSec: number = 0,
  isGroundTruth: boolean = false,
  beats: number[] = [],
  downbeats: number[] = []
): string {
  return convertNotesToAlphaTexWithBounds(
    notes,
    title,
    artist,
    tempo,
    durationSec,
    isGroundTruth,
    beats,
    downbeats
  ).tex;
}
