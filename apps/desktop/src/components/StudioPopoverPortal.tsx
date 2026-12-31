import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

interface StudioPopoverPortalProps {
  open: boolean;
  anchorEl: HTMLElement | null;
  centerWithinEl?: HTMLElement | null;
  onClose: () => void;
  preferredAlign?: 'left' | 'right';
  preferredVertical?: 'down' | 'up';
  width?: number;
  className?: string;
  role?: 'dialog' | 'listbox';
  ariaLabel: string;
  children: React.ReactNode;
}

export const StudioPopoverPortal: React.FC<StudioPopoverPortalProps> = ({
  open,
  anchorEl,
  centerWithinEl,
  onClose,
  preferredAlign = 'right',
  preferredVertical = 'down',
  width = 276,
  className = 'studio-popover',
  role = 'dialog',
  ariaLabel,
  children,
}) => {
  const panelRef = useRef<HTMLDivElement | null>(null);
  const [coords, setCoords] = useState<{ top: number; left: number; maxHeight: number }>({
    top: 48,
    left: 16,
    maxHeight: 420,
  });

  useLayoutEffect(() => {
    if (!open || !anchorEl) return;

    const updatePosition = () => {
      const rect = anchorEl.getBoundingClientRect();
      const vw = typeof window !== 'undefined' ? window.innerWidth : 1280;
      const vh = typeof window !== 'undefined' ? window.innerHeight : 800;
      const panelH = panelRef.current?.offsetHeight || 240;
      const actualW = Math.min(width, vw - 16);

      let left: number;
      if (centerWithinEl) {
        const hostRect = centerWithinEl.getBoundingClientRect();
        left = hostRect.left + (hostRect.width - actualW) / 2;
      } else {
        left = preferredAlign === 'right' ? rect.right - actualW : rect.left;
      }
      left = Math.max(8, Math.min(vw - actualW - 8, left));

      let top: number;
      if (preferredVertical === 'up') {
        top = rect.top - panelH - 6;
        if (top < 46) {
          top = Math.min(vh - panelH - 8, rect.bottom + 6);
        }
      } else {
        top = rect.bottom + 6;
        if (top + panelH > vh - 10 && rect.top - panelH - 6 >= 46) {
          top = rect.top - panelH - 6;
        }
      }

      top = Math.max(46, Math.min(vh - 60, top));
      const maxHeight = Math.max(140, vh - top - 12);
      setCoords({ top, left, maxHeight });
    };

    updatePosition();
    const raf = window.requestAnimationFrame(updatePosition);
    window.addEventListener('resize', updatePosition);
    window.addEventListener('scroll', updatePosition, true);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener('resize', updatePosition);
      window.removeEventListener('scroll', updatePosition, true);
    };
  }, [anchorEl, centerWithinEl, open, preferredAlign, preferredVertical, width]);

  useEffect(() => {
    if (!open) return;
    const onDocDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (panelRef.current?.contains(target)) return;
      if (anchorEl?.contains(target)) return;
      onClose();
    };
    document.addEventListener('mousedown', onDocDown);
    return () => {
      document.removeEventListener('mousedown', onDocDown);
    };
  }, [anchorEl, onClose, open]);

  if (!open || typeof document === 'undefined') {
    return null;
  }

  return createPortal(
    <div
      ref={panelRef}
      className={className}
      role={role}
      aria-label={ariaLabel}
      style={{
        position: 'fixed',
        top: `${coords.top}px`,
        left: `${coords.left}px`,
        width: `${width}px`,
        maxWidth: 'calc(100vw - 16px)',
        maxHeight: `${coords.maxHeight}px`,
        overflowY: 'auto',
        zIndex: 900,
      }}
    >
      {children}
    </div>,
    document.body,
  );
};
