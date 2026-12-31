import React from 'react';

interface IconProps {
  size?: number;
  label?: string;
}

export const PlayGlyph: React.FC<IconProps> = ({ size = 14, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <polygon
      points="4,2.5 13.5,8 4,13.5"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinejoin="round"
      fill="currentColor"
    />
  </svg>
);

export const PauseGlyph: React.FC<IconProps> = ({ size = 14, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <line x1="5" y1="3" x2="5" y2="13" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
    <line x1="11" y1="3" x2="11" y2="13" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
  </svg>
);

export const CueGlyph: React.FC<IconProps> = ({ size = 14, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.5" />
    <circle cx="8" cy="8" r="2" fill="currentColor" />
  </svg>
);

export const HeadphoneGlyph: React.FC<IconProps> = ({ size = 13, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <path
      d="M3 9V8a5 5 0 0 1 10 0v1"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
    />
    <rect x="2" y="9" width="2.5" height="4.5" rx="1" stroke="currentColor" strokeWidth="1.5" />
    <rect x="11.5" y="9" width="2.5" height="4.5" rx="1" stroke="currentColor" strokeWidth="1.5" />
  </svg>
);

export const ChevronGlyph: React.FC<{ direction: 'up' | 'down'; size?: number }> = ({
  direction,
  size = 11,
}) => (
  <svg width={size} height={size} viewBox="0 0 12 12" fill="none" aria-hidden="true">
    {direction === 'up' ? (
      <polyline
        points="2.5,7.5 6,4 9.5,7.5"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    ) : (
      <polyline
        points="2.5,4.5 6,8 9.5,4.5"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    )}
  </svg>
);

export const LockGlyph: React.FC<IconProps> = ({ size = 12, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <rect x="3.5" y="7" width="9" height="6.5" rx="1" stroke="currentColor" strokeWidth="1.5" />
    <path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2" stroke="currentColor" strokeWidth="1.5" />
  </svg>
);

export const RecordDotGlyph: React.FC<{ active: boolean; size?: number }> = ({
  active,
  size = 10,
}) => (
  <svg width={size} height={size} viewBox="0 0 12 12" fill="none" aria-hidden="true">
    <circle
      cx="6"
      cy="6"
      r="4"
      stroke="currentColor"
      strokeWidth="1.5"
      fill={active ? 'currentColor' : 'none'}
    />
  </svg>
);

/** Proper 6-tooth Preferences Cog Icon (strictly for top-right Preferences) */
export const GearGlyph: React.FC<IconProps> = ({ size = 14, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <path
      d="M6.8 1.6h2.4l.4 1.6c.4.1.8.3 1.1.5l1.5-.8 1.7 1.7-.8 1.5c.2.3.4.7.5 1.1l1.6.4v2.4l-1.6.4c-.1.4-.3.8-.5 1.1l.8 1.5-1.7 1.7-1.5-.8c-.3.2-.7.4-1.1.5l-.4 1.6H6.8l-.4-1.6c-.4-.1-.8-.3-1.1-.5l-1.5.8-1.7-1.7.8-1.5c-.2-.3-.4-.7-.5-1.1L.8 9.2V6.8l1.6-.4c.1-.4.3-.8.5-1.1l-.8-1.5L3.8 2.1l1.5.8c.3-.2.7-.4 1.1-.5l.4-1.6Z"
      stroke="currentColor"
      strokeWidth="1.25"
      strokeLinejoin="round"
    />
    <circle cx="8" cy="8" r="2.1" stroke="currentColor" strokeWidth="1.25" />
  </svg>
);

/** Dedicated Sliders Icon strictly for Mixer Setup Popover */
export const SlidersGlyph: React.FC<IconProps> = ({ size = 14, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <line x1="3" y1="4" x2="13" y2="4" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    <circle cx="6" cy="4" r="1.6" fill="var(--surface-panel)" stroke="currentColor" strokeWidth="1.4" />
    <line x1="3" y1="8" x2="13" y2="8" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    <circle cx="10.5" cy="8" r="1.6" fill="var(--surface-panel)" stroke="currentColor" strokeWidth="1.4" />
    <line x1="3" y1="12" x2="13" y2="12" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    <circle cx="5.5" cy="12" r="1.6" fill="var(--surface-panel)" stroke="currentColor" strokeWidth="1.4" />
  </svg>
);

export const MoreDotsGlyph: React.FC<IconProps> = ({ size = 14, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <circle cx="3.5" cy="8" r="1.3" fill="currentColor" />
    <circle cx="8" cy="8" r="1.3" fill="currentColor" />
    <circle cx="12.5" cy="8" r="1.3" fill="currentColor" />
  </svg>
);

export const CloseGlyph: React.FC<IconProps> = ({ size = 13, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <line x1="3.5" y1="3.5" x2="12.5" y2="12.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    <line x1="12.5" y1="3.5" x2="3.5" y2="12.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
  </svg>
);

export const CommandGlyph: React.FC<IconProps> = ({ size = 13, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.4" />
    <path d="M8 4.8v6.4M4.8 8h6.4" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
  </svg>
);

export const NextMixGlyph: React.FC<IconProps> = ({ size = 14, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <polygon points="3,3.5 9.5,8 3,12.5" fill="currentColor" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" />
    <line x1="12" y1="3.5" x2="12" y2="12.5" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
  </svg>
);

export const VolumeGlyph: React.FC<IconProps> = ({ size = 14, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <polygon points="2.5,6 5.5,6 9,3 9,13 5.5,10 2.5,10" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" fill="currentColor" />
    <path d="M11.5 5.5a3.5 3.5 0 0 1 0 5M13.2 4a5.5 5.5 0 0 1 0 8" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
  </svg>
);

export const PlusGlyph: React.FC<IconProps> = ({ size = 13, label }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    aria-hidden={label ? undefined : true}
    aria-label={label}
    role={label ? 'img' : undefined}
  >
    <path d="M8 3v10M3 8h10" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
  </svg>
);
