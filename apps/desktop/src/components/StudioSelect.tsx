import React, { useEffect, useRef, useState } from 'react';
import { ChevronGlyph } from './Icons';
import { StudioPopoverPortal } from './StudioPopoverPortal';

export interface StudioSelectOption<T extends string> {
  value: T;
  label: string;
  hint?: string;
}

interface StudioSelectProps<T extends string> {
  value: T;
  options: Array<StudioSelectOption<T>>;
  onChange: (value: T) => void;
  ariaLabel: string;
  className?: string;
  align?: 'left' | 'right';
}

export function StudioSelect<T extends string>({
  value,
  options,
  onChange,
  ariaLabel,
  className = '',
  align = 'left',
}: StudioSelectProps<T>): React.ReactElement {
  const [open, setOpen] = useState(false);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopImmediatePropagation();
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => {
      window.removeEventListener('keydown', onKey, true);
    };
  }, [open]);

  const current = options.find((o) => o.value === value) ?? options[0];

  return (
    <div className={`studio-select ${className}`}>
      <button
        ref={triggerRef}
        type="button"
        className="studio-select-trigger"
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="studio-select-value">{current?.label ?? value}</span>
        <ChevronGlyph direction={open ? 'up' : 'down'} size={10} />
      </button>

      <StudioPopoverPortal
        open={open}
        anchorEl={triggerRef.current}
        onClose={() => setOpen(false)}
        preferredAlign={align}
        width={240}
        className="studio-select-menu"
        role="listbox"
        ariaLabel={ariaLabel}
      >
        {options.map((opt) => {
          const selected = opt.value === value;
          return (
            <button
              key={opt.value}
              type="button"
              role="option"
              aria-selected={selected}
              className={`studio-select-option ${selected ? 'is-selected' : ''}`}
              onClick={() => {
                onChange(opt.value);
                setOpen(false);
              }}
            >
              <span>{opt.label}</span>
              {opt.hint && <span className="studio-select-hint telemetry-num">{opt.hint}</span>}
            </button>
          );
        })}
      </StudioPopoverPortal>
    </div>
  );
}
