export function safeSetPointerCapture(
  el: Element | null | undefined,
  pointerId: number,
): void {
  if (!el || typeof el.setPointerCapture !== 'function') return;
  try {
    el.setPointerCapture(pointerId);
  } catch {
    // Synthetic or already-released pointer IDs can throw NotFoundError in Chromium/jsdom
  }
}

export function safeReleasePointerCapture(
  el: Element | null | undefined,
  pointerId: number,
): void {
  if (!el || typeof el.releasePointerCapture !== 'function') return;
  try {
    if (typeof el.hasPointerCapture === 'function' && !el.hasPointerCapture(pointerId)) {
      return;
    }
    el.releasePointerCapture(pointerId);
  } catch {
    // Ignore already-released pointer capture
  }
}
